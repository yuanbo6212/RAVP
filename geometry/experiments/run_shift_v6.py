"""E1 matched phase-completion and continuation experiment."""
import argparse,csv,hashlib,json,os,platform,sys,time,traceback
from dataclasses import asdict
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ravp.scenes_v2 import FAMILIES,make_world
from ravp.planner_v2 import Config,Tracking,mask_update
from ravp.planner_shift_v6 import Planner,METHODS_V6 as METHODS
from ravp.windows_v2 import safe_segments

def serial(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v).__name__)

def save(path,data):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,default=serial,ensure_ascii=False)

def episode(planner,method,mode):
    planner.reset_episode()
    w,c=planner.w,planner.c;state=w.initial.copy();t=0.;status=Tracking();mask=63
    toks,_,_=w.observation_tokens(state[None],np.array([0.]))
    mask=mask_update(toks,mask,mode)
    history=hashlib.sha256(repr(toks[mode]).encode()).hexdigest()
    sensors=[];decisions=[];events=[];path=0.;maxmiss=0;run=0;failure=None
    while t<c.episode_s-1e-8 and not status.failed:
        oldstate=state.copy();oldmask=mask;before=asdict(status)
        status.raw_miss_count=run;status.raw_miss_age=run*c.dt
        try:record,info=planner.decide(method,t,state,mask,status)
        except RuntimeError as e:failure=str(e);break
        n=len(record['states'])-1
        times=t+np.arange(n+1)*c.dt
        tokens,det,busdet=w.observation_tokens(record['states'][1:],times[1:])
        _,bus=w.predict(times)
        inflation=(planner.d.amax+w.bus_amax)*c.dt*c.dt/8
        safe=bool(safe_segments(record['states'],bus[:,mode],w.static,w.bus_half,
            altitude=w.altitude,margin=c.margin+inflation))
        if not safe:raise RuntimeError('Selected prefix failed independent execution admission')
        decision=dict(t=t,state=oldstate,mask=oldmask,tracking=before,history_key=history,
                      info=info,prefix_states=record['states'],prefix_accel=record['accel'],
                      prefix_dt=record['dt'],committed_until=float(times[-1]))
        decisions.append(decision)
        for j in range(n):
            state=record['states'][j+1].copy();now=float(times[j+1])
            current=[z[j] for z in tokens]
            oldmask=mask;mask=mask_update(current,mask,mode)
            if not mask&(1<<mode):raise RuntimeError('Sensor posterior excluded actual world')
            d=bool(det[j,mode]);status.update(d,now,c)
            run=0 if d else run+1;maxmiss=max(maxmiss,run)
            path+=float(np.linalg.norm(record['states'][j+1,:2]-record['states'][j,:2]))
            history=hashlib.sha256((history+repr((now,info['prefix_id'],current[mode]))).encode()).hexdigest()
            sensors.append(dict(t=now,state=state.copy(),target_detection=d,
                observation=current[mode],bus_detection=bool(busdet[j,mode]),
                mask_before=oldmask,mask_after=mask,tracking=asdict(status),history_key=history,
                reset_after_recovery=bool(status.recovered)))
            t=now
            if status.recovered:
                events.append(dict(first_miss=status.first_miss,trigger=status.loss_trigger,
                    deadline=status.deadline,recovered_at=now,recovery_time_s=now-status.first_miss))
                status=Tracking()
            if status.failed or t>=c.episode_s-1e-8:break
    uncached=[d['info']['wall_ms'] for d in decisions if not d['info']['cache_hit']]
    feedback=[d for d in decisions if len(d['info']['observation_partition'])>1]
    nonterminal=0
    for d in feedback:
        if not d['info']['bus_refines_observation']:continue
        # A genuine branch before target re-ID may come from occluder evidence.
        for s in sensors:
            if d['t']<s['t']<=d['committed_until'] and (not s['target_detection']) and s['bus_detection']:
                nonterminal+=1;break
    success=failure is None and not status.failed and not status.lost and status.misses==0
    metrics=dict(method=method,mode=mode,mission_success=bool(success),lost=bool(status.lost or events),
        recovered=bool(events),recovery_events=len(events),deadline_failed=bool(status.failed),execution_failure=failure,
        end_time=t,path_m=path,max_no_detection_s=maxmiss*c.dt,
        visible_fraction=sum(s['target_detection'] for s in sensors)/max(1,len(sensors)),
        recovery_time_s=float(np.mean([e['recovery_time_s'] for e in events])) if events else None,
        fixed_deadline=status.deadline if status.deadline is not None else events[-1]['deadline'] if events else None,
        planning_calls=len(decisions),uncached_calls=len(uncached),
        planning_uncached_ms_p95=float(np.percentile(uncached,95)) if uncached else None,
        predicted_feedback_decisions=len(feedback),nonterminal_feedback_decisions=nonterminal)
    return dict(metrics=metrics,decisions=decisions,sensors=sensors,recovery_events=events,final_tracking=asdict(status))


def summarize(out,rows,timing,latencies):
    table=[]
    for family in list(FAMILIES)+['all']:
        for method in METHODS:
            rr=[r for r in rows if r['method']==method and (family=='all' or r['family']==family)]
            if not rr:continue
            norm=sum(r['weight'] for r in rr)
            avg=lambda k:sum(float(r[k])*r['weight'] for r in rr)/norm
            valid=[r for r in rr if r['planning_uncached_ms_p95'] is not None]
            measurements=[v for (fam,met),vv in latencies.items() if met==method and (family=='all' or family==fam) for v in vv]
            table.append(dict(family=family,method=method,episodes=len(rr),
                mission_success=avg('mission_success'),mean_max_no_detection_s=avg('max_no_detection_s'),
                path_m=avg('path_m'),visible_fraction=avg('visible_fraction'),
                deadline_failures=sum(r['deadline_failed'] for r in rr),
                execution_failures=sum(r['execution_failure'] is not None for r in rr),
                lost_episodes=sum(r['lost'] for r in rr),recovered_episodes=sum(r['recovered'] for r in rr),
                nonterminal_feedback_decisions=sum(r['nonterminal_feedback_decisions'] for r in rr),
                planning_uncached_ms_p95=float(np.percentile(measurements,95)) if measurements else None,
                planning_uncached_ms_mean=float(np.mean(measurements)) if measurements else None,
                median_episode_planning_p95_ms=float(np.median([r['planning_uncached_ms_p95'] for r in valid])) if valid else None))
    save(out/'summary.json',dict(status='completed',table=table,geometry_count=len(timing),
         episode_count=len(rows),timing=timing,stage='development',all_prespecified_conditions_reported=True))
    with (out/'episodes.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def run_geometry(job):
    out_name,family,seed,methods,config=job
    out=Path(out_name);w=make_world(family,seed);planner=Planner(w,Config(**config))
    case=out/f'{family}_{seed:03d}';case.mkdir();save(case/'world.json',w.metadata())
    rows=[];latencies={};started=time.perf_counter()
    for method in methods:
        # Clear frozen baseline action/window caches between methods. Actual
        # world episodes may share deterministic observation-history decisions.
        planner.cache.clear();planner.windows_cache.clear()
        for mode in range(6):
            result=episode(planner,method,mode)
            save(case/f'{method}_mode{mode}.json',result)
            rows.append(dict(family=family,seed=seed,weight=float(w.weights[mode]),**result['metrics']))
            latencies.setdefault((family,method),[]).extend(d['info']['wall_ms'] for d in result['decisions'] if not d['info']['cache_hit'])
        print(json.dumps(dict(case=case.name,method=method,completed=6,elapsed_s=time.perf_counter()-started)),flush=True)
    timing=dict(family=family,seed=seed,elapsed_s=time.perf_counter()-started,**planner.counts)
    return rows,timing,latencies


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--seeds',type=int,default=2)
    ap.add_argument('--families',nargs='+',default=list(FAMILIES));ap.add_argument('--methods',nargs='+',default=list(METHODS))
    ap.add_argument('--technical',action='store_true');ap.add_argument('--workers',type=int,default=3);a=ap.parse_args()
    if a.workers<1:ap.error('--workers must be positive')
    if any(m not in METHODS for m in a.methods):ap.error('Unknown V6 method')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[1];cfg=Config();started=time.perf_counter()
    files=[p for folder in ('ravp','experiments','tests') for p in (root/folder).glob('*.py')
           if any(v in p.stem for v in ('v2','v3','v4','v5','v6'))]
    hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    plan=dict(algorithm_revision='phase_completion_and_continuation_v6',stage='technical' if a.technical else 'fixed_development',date='2026-11-17',
        families=a.families,seeds=list(range(a.seeds)),modes=list(range(6)),methods=a.methods,
        config=asdict(cfg),source_sha256=hashes,python=sys.version,numpy=np.__version__,host=platform.node(),
        workers=a.workers,
        finite_candidate_policy='shared 0.5s prefix plus observation-conditioned continuations',
        objective='loss_seconds + .01*path_m + .002*integral(acceleration_squared)',
        factors={'library':['open:1.5/2.0','closed:0.5/1.0/1.5/2.0'],
                 'memory':['none','nominal trajectory seed','all conditional branches']},
        retention='all stored paths rechecked under current belief; nominal seed may cross original nominal group; absolute end fixed when continuing',
        numerical_optimization='shared forecasts, vectorized flow/yaw generation, active-belief geometry evaluation',
        closure_diagnostics='separate acceleration-phase coverage from exact position-velocity and full-state trajectory regeneration',
        world_information='known local map, finite joint target/bus predictions; real mode only in environment',
        observation='rectangular fixed camera; noiseless geometric detection and quantized measured target/bus',
        safety='bounded-acceleration curve enclosed by inflated sensor-sample chords',
        primary_metric='mission_success under fixed loss-origin deadline; no-loss episodes retained',
        update_rate='0.1s sensor; 0.5s committed control prefix; solver latency measured separately')
    save(out/'plan.json',plan);rows=[];timing=[];latencies={}
    try:
        from concurrent.futures import ProcessPoolExecutor,as_completed
        jobs=[(str(out),family,seed,a.methods,asdict(cfg)) for family in a.families for seed in range(a.seeds)]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            futures=[pool.submit(run_geometry,job) for job in jobs]
            for future in as_completed(futures):
                rr,tt,ll=future.result();rows.extend(rr);timing.append(tt)
                for key,values in ll.items():latencies.setdefault(key,[]).extend(values)
                progress=dict(completed_episodes=len(rows),total_episodes=len(a.families)*a.seeds*6*len(a.methods),
                    family=tt['family'],seed=tt['seed'],elapsed_s=time.perf_counter()-started)
                (out/'progress.json').write_text(json.dumps(progress),encoding='utf-8')
                print(json.dumps(progress),flush=True)
        order={(family,seed,method,mode):i for i,(family,seed,method,mode) in enumerate(
            (f,s,m,k) for f in a.families for s in range(a.seeds) for m in a.methods for k in range(6))}
        rows.sort(key=lambda r:order[(r['family'],r['seed'],r['method'],r['mode'])])
        timing.sort(key=lambda r:(a.families.index(r['family']),r['seed']))
        summarize(out,rows,timing,latencies)
        save(out/'complete.json',dict(status='completed',episodes=len(rows),elapsed_s=time.perf_counter()-started))
    except Exception as e:
        save(out/'failure.json',dict(error=repr(e),traceback=traceback.format_exc(),episodes=len(rows)))
        raise

if __name__=='__main__':main()
