"""Causally replay a certified peer13 contingency from the V59 branch boundary."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gzip
import json
import multiprocessing as mp
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments import replay_branch_observations_v59 as prior
from experiments.audit_late_replan_release_v55 import episode, fresh
from experiments.extract_recovery_checkpoints_v19 import write
from experiments.probe_release_slack_v56 import verify_intervals
from experiments.probe_peer13_shared_v60 import evaluate
from ravp import execution_recovery_resume_v21 as runtime, planner_corridor_v40, shared_prescreen_v55
from ravp.planner_early_window_v39 import TAIL
from ravp.planner_natural_window_v35 import task_risk


ARMS=('v59_release','v60_peer13')
CHANNELS=('false_negative_6p8','archived_exact','late_6p8_exact')
PEERS=(1,3)


def exact_status(a,b):
    return all(v==b[k] or (isinstance(v,float) and isinstance(b[k],float) and abs(v-b[k])<1.e-8)
               for k,v in a.items())


def contingency_planner(contract,prepare):
    base=prior.planner_type('release_selection',contract)

    class Planner(base):
        def reset_episode(self):
            super().reset_episode()
            self.peer13=None

        def decide(self,method,t,state,mask,status):
            self.peer13=None
            existing=self._early_contract
            origin=round(t/self.d.dt)
            if (existing is None or mask!=10 or origin!=existing.get('events',{}).get('peer_release')):
                return super().decide(method,t,state,mask,status)
            began=perf_counter()
            candidate=prepare(self,t,state,existing)
            if candidate is None:
                return super().decide(method,t,state,mask,status)
            paths,sense,split,details=candidate
            charge=len(paths)
            reserve=round(.3/self.d.dt)
            clock=(origin+np.arange(paths.shape[1]))*self.d.dt
            first=split-origin
            assert paths.shape[0]==len(PEERS) and first>2*reserve+1
            assert np.array_equal(paths[0,:first+1],paths[1,:first+1])
            assert np.allclose(paths[:,0],state,atol=1.e-8,rtol=0.)
            assert sense==split-reserve
            tokens,_,_=self.w.observation_tokens(paths[0,:sense-origin+1],clock[:sense-origin+1])
            clear,_,tracking=self._check_early(paths,clock,list(PEERS))
            accepted=tokens[1]!=tokens[3] and all(clear[i,i] and not task_risk(tracking[i][i]) for i in range(charge))
            nominal_quota=self.work_quota
            self.work_quota-=charge
            try:
                record,info=super().decide(method,t,state,mask,status)
            finally:
                self.work_quota=nominal_quota
            ledger=info['candidate_work']
            ledger.update(cap=nominal_quota,peer13_charge=charge,total=ledger['total']+charge)
            info['peer13_prepare']=dict(accepted=bool(accepted),observed_request_s=clock[sense-origin],
                                       split_release_s=clock[first],initial_release_s=clock[0],
                                       elapsed_ms=(perf_counter()-began)*1000.,**details)
            if accepted:
                commit=min(round(self.c.prefix_s/self.d.dt),first-2*reserve-1)
                assert 1<=commit<=round(self.c.prefix_s/self.d.dt)
                self.peer13=dict(origin=origin,sense=sense,cut=first,bank=paths,root=0,rows={1:0,3:1},
                                 expected=[asdict(self.wait_tracking[m]) for m in PEERS],
                                 first_command=paths[0,:commit+reserve+1])
            return record,info

        def onboard_select(self,decision,state,mask,status):
            proposed,branch,ordinary=super().onboard_select(decision,state,mask,status)
            live=self.peer13
            if live is None or mask!=10 or (ordinary and ordinary.get('applied')):
                return proposed,branch,ordinary
            self.peer13=None
            assert round(decision['release_t']/self.d.dt)==live['origin']
            path=live['first_command']
            if not np.allclose(path[0],state,atol=1.e-8,rtol=0.) or not all(
                    exact_status(asdict(status),s) for s in live['expected']):
                return proposed,branch,dict(ordinary or {},peer13_reason='release_state_or_tracker_changed')
            self._early_contract={k:live[k] for k in ('origin','cut','bank','root','rows')}
            branch=dict(mask=mask,nominal_branch_mask=mask,tail_id=TAIL+1,anchor=path[-1,:2])
            return path,branch,dict(ordinary or {},peer13_applied=True,peer13_support=mask,
                peer13_later_request_s=live['sense']*self.d.dt,peer13_later_release_s=(live['origin']+live['cut'])*self.d.dt,
                peer13_paths=live['bank'])

    return Planner


def stored_candidate(witness):
    clock=round(witness['split_s']/.1),round(witness['observe_s']/.1)
    paths=np.asarray(witness['commands'])
    assert witness['qualified'] and witness['closure_prefix_exact']
    def prepare(_planner,_t,state,_contract):
        if not np.allclose(state,paths[0,0],atol=1.e-9,rtol=0.):
            return None
        return paths,clock[1],clock[0],dict(offline_candidate=True,source_kernel_ms=witness['wall_s']*1000.)
    return prepare


def check_peer(raw,cfg,meta,report):
    rows=fresh(raw)
    first=rows[0]
    note=first.get('onboard_release',{})
    prepared=first['info'].get('peer13_prepare',{})
    out=dict(peer13_used=bool(note.get('peer13_applied')),peer13_prepared=bool(prepared.get('accepted')))
    if not out['peer13_used']:
        return out
    dt=cfg['dt']
    mode=raw['metrics']['mode']
    assert mode in PEERS and first['release_mask']==10
    pose=round(first['release_t']/dt)
    sense=round(note['peer13_later_request_s']/dt)
    split=round(note['peer13_later_release_s']/dt)
    assert split-sense==3
    branch,=[r for r in rows if round(r['t']/dt)==sense]
    assert round(branch['release_t']/dt)==split and branch['mask']==1<<mode
    assert branch['mask']==raw['sensors'][sense-1]['mask_after']
    assert branch['info']['early_window']['stage']=='suffix'
    paths=np.asarray(note['peer13_paths'])
    clocks=(pose+np.arange(paths.shape[1]))*dt
    assert np.array_equal(paths[0,:split-pose+1],paths[1,:split-pose+1])
    measured=np.asarray([s['state'] for s in raw['sensors'][pose-1:split]])
    np.testing.assert_allclose(measured,paths[0,:split-pose+1],atol=1.e-8,rtol=0.)
    expected=paths[PEERS.index(mode),split-pose:]
    np.testing.assert_allclose(branch['execution_states'][:len(expected)],expected,atol=1.e-8,rtol=0.)
    reports=[]
    for i,m in enumerate(PEERS):
        verify_intervals(paths[i],clocks,meta,cfg,1<<m)
        records=evaluate(paths[i],clocks,meta,cfg,first['planned_mode_tracking'],physical=False)
        assert records[i]['passed']
        reports.append(records[i])
    assert first['info']['candidate_work']['peer13_charge']==2 and report['peak_q']<=24
    return dict(out,actual_request_s=branch['t'],actual_release_s=branch['release_t'],
                actual_support=branch['mask'],candidate_validations=reports,additional_plan_ms=prepared['elapsed_ms'])


def pair(spec):
    seed,record,archive,witness,conditions,out = spec
    entry,cfg,paths,_=seed
    meta=prior.read(paths[1])
    reference=episode(archive,record['staggered_v58'])
    anchor,contract=prior.boundary(reference,cfg)
    mode=record['mode']
    name=record['geometry']
    prepare=stored_candidate(witness)
    records=[]
    for channel in conditions:
        cell=dict(geometry=name,mode=mode,source_condition=record['condition'],channel=channel,
                  archived_record_sha256=record['staggered_v58']['sha256'])
        order=ARMS if mode==1 else ARMS[::-1]
        for arm in order:
            sensor=prior.Sensor(prior.CHANNELS[channel])
            planner=prior.planner_type('release_selection',contract) if arm=='v59_release' else contingency_planner(contract,prepare)
            resume=prior.sensor_runtime(sensor,planner)
            with (patch.object(runtime,'resume_episode',resume),patch.object(planner_corridor_v40,'Planner',planner)):
                raw=prior.clean(prior.execute(shared_prescreen_v55.build_corridor,meta,cfg,anchor))
            stats=prior.audit(raw,reference,meta,cfg,anchor,sensor,contract)
            stats.update(check_peer(raw,cfg,meta,stats))
            target=out/f'{name}_{mode}_{record["condition"]}_{channel}_{arm}.json.gz'
            with gzip.open(target,'wt',encoding='utf8') as handle:
                json.dump(raw,handle,separators=(',',':'),allow_nan=False)
            stats.update(file=target.name,sha256=prior.sha(target))
            cell[arm]=stats
        records.append(cell)
    print(name,mode,record['condition'],[(c['channel'],c['v59_release']['success'],c['v60_peer13']['success'],
                                           c['v60_peer13']['peer13_used']) for c in records],flush=True)
    return records


def summary(data,channels):
    out={}
    for channel in channels:
        rows=[r for r in data if r['channel']==channel]
        out[channel]={}
        for arm in ARMS:
            result=[r[arm] for r in rows]
            out[channel][arm]=dict(n=len(result),success=sum(r['success'] for r in result),
                rescued_peer13=sum(r['peer13_used'] for r in result),secondary=sum(r['secondary'] for r in result),
                peak_q=max(r['peak_q'] for r in result),cubic_failures=sum(len(r['cubic_failures']) for r in result),
                physical_failures=sum(bool(r['physical_failure']) for r in result),
                cut_p95_ms=float(np.quantile([r['cut_planning_ms'] for r in result],.95)),
                all_p95_ms=float(np.quantile([t for r in result for t in r['all_planning_ms']],.95)),
                confirmation_s=Counter(t for r in result for t in r['confirmed']))
    return out


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folders',nargs=2,type=Path)
    p.add_argument('--archive',required=True,type=Path)
    p.add_argument('--witness',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--channels',nargs='+',choices=CHANNELS,default=CHANNELS)
    args=p.parse_args()
    prior.CHANNELS['late_6p8_exact']=prior.Condition('late_6p8_exact',tolerant=False,delay_tick=68)
    original=prior.read(args.archive/'summary.json')['rows']
    records={(r['geometry'],r['condition'],r['mode']):r for r in original}
    witnesses=prior.read(args.witness)['rows']
    verified={(r['geometry'],r['condition']):r for r in witnesses}
    seeds,pins=prior.source_cases(args.folders,('hard_5612','hard_5613'),'shared_prescreen_v55','development_v55')
    jobs=[]
    for seed in seeds:
        entry=seed[0]
        name,mode=entry['geometry_id'],entry['source_mode']
        if mode not in PEERS:
            continue
        for cond in ('natural','two_overruns'):
            jobs.append((seed,records[name,cond,mode],args.archive,verified[name,cond],args.channels,args.out))
    args.out.mkdir(parents=True,exist_ok=False)
    # Workers fork one pinned, previously certified bank dictionary. The candidate
    # is bound to checkpoint pose, never indexed by the hidden target outcome.
    ctx=mp.get_context('fork')
    assigned=ctx.Value('i',0)
    with ProcessPoolExecutor(max_workers=2,mp_context=ctx,initializer=prior.worker_pin,initargs=(assigned,(22,23))) as pool:
        data=[row for bundle in pool.map(pair,jobs) for row in bundle]
    outcome=summary(data,args.channels)
    write(args.out/'summary.json',prior.clean(dict(schema='v60_peer13_causal_stored_two_branch_replay',source_sha256=prior.sha(__file__),
        witness_sha256=prior.sha(args.witness),input_sha256=prior.sha(args.archive/'summary.json'),pins=pins,
        transport_ms=200,compute_slot_ms=100,budget=24,scope='Offline two-branch candidate, timed validation and native commands online.',
        summary=outcome,rows=data)))
    print(outcome,flush=True)
