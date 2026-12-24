"""Matched intervention on the archived handoff. Lock a duration-aware row with
a given information cutoff, apply it through T, re-simulate observations and deadlines.
Only the information available to the selector changes. No rescheduling."""
import argparse, json, hashlib, gzip, sys
from pathlib import Path
import numpy as np
from collections import Counter
from itertools import combinations

cli=argparse.ArgumentParser()
cli.add_argument('--geometry',type=Path,required=True)
cli.add_argument('--registry',type=Path,required=True)
cli.add_argument('--output',type=Path,required=True)
args=cli.parse_args()
if not any((args.geometry / "results/v92_native_holdout_pairs").glob("*.json.gz")):
    cli.error("This replay requires the original flight archive. See geometry/README.md.")
sys.path.insert(0,str(args.geometry.resolve()))
from experiments.verify_windows_v2 import observation_tokens_scalar, _fresh_tracking, _tracking_reference
from experiments.verify_windows_v4 import audit_cubic_segment, audit_committed_cubic_safety
lock=json.loads(args.registry.read_bytes())
cfg=lock['config']
assert (cfg['dt'],cfg['recovery_s'],cfg['loss_frames'],cfg['reid_frames'])==(.1,4.,3,2)
times=np.arange(1,101)*.1
records=[]
cache={}
def complete(hits):
    status=_fresh_tracking()
    for t,b in zip(times,hits,strict=True):
        status=_tracking_reference(status,b,float(t),cfg)
        if status['failed']:return False
        if status['recovered']:status=_fresh_tracking()
    return not status['lost'] and status['misses']==0

def subset(hist,cut,mode):
    return [m for m,h in enumerate(hist) if h[:cut]==hist[mode][:cut]]

def choose(ok,hits,modes):
    # Equal weighting of the registered modes. No subset of executed outcomes
    # is used for optimization, even when only some starts got the bank.
    return min(range(len(ok)),key=lambda j:(-int(ok[j,modes].sum()),-int(hits[j][:,modes].sum()),j))

def evaluate(world,states,bank):
    prefix=states[:11]
    assert bank.shape==(7,90,5) and np.allclose(bank[:,:61],bank[0,:61],atol=1e-8,rtol=0.)
    assert np.allclose(prefix[-1],bank[0,0],atol=1e-8,rtol=0.)
    histories=[];obs=[]
    for path in bank:
        full=np.concatenate((prefix,path[1:]))
        for k in range(70,99):
            a,b=full[k:k+2]
            audit_cubic_segment(a,b,.1)
            audit_committed_cubic_safety(world,cfg,a,b,times[k],times[k+1],63)
        h,hits,_=observation_tokens_scalar(world,full,times)
        histories.append(h);obs.append(hits)
    assert all([a[:71] for a in h]==[a[:71] for a in histories[0]] for h in histories)
    hits=np.array(obs,dtype=bool)
    ok=np.array([[complete(hits[j,:,m]) for m in range(6)] for j in range(7)])
    return histories[0],hits,ok

def read(p):
    with gzip.open(p,'rt',encoding='utf8') as f:return json.load(f)
for case in lock['cases']:
    g=case['geometry'];world=case['world']
    for m in range(6):
        prefix=args.geometry/'results/v92_native_holdout_pairs'/f'{g}_{m}_archived_exact_'
        a,b=[read(Path(str(prefix)+f+'.json.gz')) for f in ('late_gate_v69','dense_q24')]
        r=dict(geometry=g,mode=m)
        for name,raw in [('observed',a),('dense',b)]:
            log=raw['sensors']; assert len(log)==100 and np.allclose(times,[s['t'] for s in log])
            hs=[bool(s['target_detection']) for s in log]
            mt=raw['metrics']; assert not any(mt[k] for k in ('clearance_violations','dynamics_violations','deadline_failed'))
            assert complete(hs)==mt['mission_success']
            r[name]=complete(hs);r[name+'_hits']=sum(hs);r[name+'_tail']=all(hs[-10:])
            r[name+'_at_T']=log[-1]['tracking']['recovered']
        suffix=next((q for q in a['decisions'] if q['info'].get('early_window',{}).get('stage')=='suffix'
                     and q['info']['early_window'].get('issued')),None)
        r['executed']=suffix is not None
        if suffix is None:
            r['fixed']=r['prior_tick']=r['observed']
        else:
            q=a['decisions'][1]; w=q['info']['early_window']
            assert np.allclose([q['t'],q['release_t'],suffix['t'],suffix['release_t']],[.8,1.1,6.8,7.1])
            bank=np.asarray(w['paths'])
            actual,=suffix['info']['early_window']['active_rows']
            states=np.array([s['state'] for s in a['sensors']])
            assert np.allclose(states[10:],bank[actual],atol=1e-8,rtol=0.)
            key=hashlib.sha256(bank.astype('<f8').tobytes()+states[:11].astype('<f8').tobytes()).hexdigest()
            if (g,key) not in cache:cache[g,key]=evaluate(world,states,bank)
            h,obs,ok=cache[g,key]
            assert np.array_equal(obs[actual,:,m],[s['target_detection'] for s in a['sensors']])
            assert r['observed']==ok[actual,m]
            assert subset(h,8,m)==list(range(6)) and subset(h,68,m)==[m]
            r.update(sha256=key,actual_row=actual,coverage=ok.astype(int).tolist())
            for cut,label in ((8,'fixed'),(67,'prior_tick')):
                admissible=subset(h,cut,m)
                assert sum(1<<i for i in admissible)==a['sensors'][cut-1]['mask_after']
                j=choose(ok,obs,admissible)
                r[label]=bool(ok[j,m]);r[label+'_row']=j
                r[label+'_group']=admissible
                r[label+'_hits']=int(obs[j,:,m].sum())
        records.append(r)
assert len(records)==96 and sum(r['executed'] for r in records)==70
def field(k):return np.array([r[k] for r in records],dtype=float)
rng=np.random.default_rng(7601)
draws=rng.integers(0,16,(20000,16))
def paired(x,y):
    groups=(x-y).reshape(16,6).mean(1)
    return dict(counts=[float(x.sum()),float(y.sum())],means=[x.mean(),y.mean()],difference=float(groups.mean()),
                ci=np.quantile(groups[draws].mean(1),[.025,.975]).tolist(),wins=int((x>y).sum()),losses=int((x<y).sum()))
def partitions(h,horizon,target_only):
    catalog={}
    for m in range(6):
        key=tuple(s[:2] if target_only else s for s in h[m][:horizon])
        catalog.setdefault(key,[]).append(m)
    return list(catalog.values())

def summarize_bank(h,hits,ok):
    data={'coverage':ok.astype(int).tolist()}
    data['minimum_rows']=next(k for k in range(1,8) if any(
        ok[list(rows)].any(axis=0).all() for rows in combinations(range(7),k)))
    for title,cut,coarse in [('all_67',67,False),('all_68',68,False),('target_68',68,True)]:
        groups=partitions(h,cut,coarse)
        best=[choose(ok,hits,c) for c in groups]
        cover=sum(int(ok[j,c].sum()) for j,c in zip(best,groups))
        data[title]=dict(groups=groups,rows=best,covered=cover)
    return data

profile={g+'_'+key:summarize_bank(*values) for (g,key),values in cache.items()}
summary={k:paired(field('observed'),field(k)) for k in ['dense','fixed','prior_tick']}
summary.update(tail=paired(field('observed_tail'),field('dense_tail')),
               rate=paired(field('observed_hits')/100,field('dense_hits')/100),
               activated={k:int(sum(r[k] for r in records if r['executed'])) for k in ('observed','fixed','prior_tick')},
               banks=len(cache),layouts=len({g for g,k in cache}),
               best_fixed_modes=dict(Counter(int(ok.sum(axis=1).max()) for h,obs,ok in cache.values())))
report=dict(protocol='Post-hoc exact finite-bank replay. Held issuance and activation fixed. Ties prefer more total detections then lower index. Resampling paired by layout, seed 7601, 20000 draws.',
            registry_sha256=hashlib.sha256(args.registry.read_bytes()).hexdigest(),summary=summary,records=records,profiles=profile)
args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
print(json.dumps(summary))
