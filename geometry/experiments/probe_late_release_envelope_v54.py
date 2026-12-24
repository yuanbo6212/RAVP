"""Sweep clock-matched joins to the V53 early-release bank from held controls."""
from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.benchmark_axis_slabs_v37 import axis_slabs
from experiments.diagnose_prospective_survey_v46 import inputs
from experiments.extract_recovery_checkpoints_v19 import write
from experiments.replay_integrated_bridge_v53 import source_cases
from experiments.verify_reposition_physics_v25 import chamber,clean,read,sha
from experiments.verify_windows_v2 import observation_tokens_scalar
from experiments.verify_windows_v4 import audit_committed_cubic_safety,audit_cubic_segment
from ravp import late_bridge_v52 as bridge,window_candidates_v53 as former,windows_v2
from ravp.execution_schedule_v13 import buffer_slice
from ravp.execution_window_v14 import predict_wait_tracking
from ravp.fast_convex_v44 import FixedSplitLP
from ravp.fast_witness_v44 import compact_bank
from ravp.joint_survey_v47 import collision_faces


def review(paths,assigned,root,clock,meta,cfg,q,pending,forecast,request_tick,*,alternate_rows=False):
    request_n=request_tick-round(clock[0]/cfg["dt"])
    measured=np.vstack((pending,paths[root,1:request_n+1]))
    timeline=(round(q["t"]/cfg["dt"])+np.arange(len(measured)))*cfg["dt"]
    assert np.isclose(timeline[-1],request_tick*cfg["dt"])
    tokens,_,_=observation_tokens_scalar(meta,measured,timeline)
    observed={}
    for mode in range(6):
        observed.setdefault(tokens[mode],[]).append(mode)
    group_result=list(observed.values())
    supported=all(len({assigned[m] for m in group})==1 for group in group_result)
    report=dict(supported=supported,groups=group_result)
    if not supported:
        return report
    def evaluate(mode,index):
        try:
            trace,loss,events,status,prior=chamber(meta,cfg,paths[index],clock[0],mode,
                                                  task=asdict(forecast[mode]))
        except AssertionError:
            return dict(mode=mode,row=index,physical=False,qualified=False)
        recovered=len(loss)+int(prior)==len(events)<=1
        task=bool(recovered and trace[-1][1] and not any(status[k] for k in ("lost","failed","misses")))
        return dict(mode=mode,row=index,physical=True,qualified=task,intervals=len(trace),
                    final_seen=bool(trace[-1][1]),first_confirmation_s=(events[0]["recovered_at"]
                                                                     if events else None),
                    losses=[entry["trigger"] for entry in loss],started_lost=bool(prior))

    modes,alternatives=[],[]
    for mode,index in enumerate(assigned):
        result=evaluate(mode,index)
        if alternate_rows and not result["qualified"]:
            for i in range(len(paths)):
                if i==index:
                    continue
                trial=evaluate(mode,i)
                alternatives.append(trial)
                if trial["qualified"]:
                    result=trial
                    break
        modes.append(result)
    return dict(report,mode_results=modes,alternative_assignments=alternatives,
                task_pass=all(x["qualified"] for x in modes))


def envelope(job):
    entry,cfg,files,digest=job
    _,meta,raw=map(read,files)
    name=entry["geometry_id"]
    q=raw["decisions"][raw["resume"]["inherited_requests"]]
    previous=former.previous
    nominal=q["info"]["early_window"]
    paths=np.array(nominal["paths"])
    selection=nominal["selection"]
    root,assignment=selection["root"],selection["assignment"]
    assert nominal["issued"] and nominal["corridor"]["v48_dispatch"]=="window_search"
    config=cfg.copy()
    request=inputs(meta,cfg,q)
    world,_,times,_,modes,cfg,d=request
    base_tick=round(times[0]/d.dt)
    request_tick=round(nominal["corridor"]["split_request_s"]/d.dt)
    split_tick=round(nominal["corridor"]["split_release_s"]/d.dt)
    current_tick=round(q["t"]/d.dt)
    pending_start=round(q["pending_start_t"]/d.dt)
    pre_release=[s for s in raw["sensors"] if s["t"]<=q["t"]+1.e-8]
    raw_misses=0
    for item in reversed(pre_release):
        if item["target_detection"]:
            break
        raw_misses+=1
    _,wait_original=predict_wait_tracking(world,cfg,np.array(q["waiting_states"]),q["t"],
                                          q["mask"],q["tracking"],raw_misses)
    assert clean(wait_original["planned_mode_tracking"])==q["planned_mode_tracking"]
    assert modes==list(range(6)) and current_tick==8 and base_tick==11
    geometry=previous.frozen.corridor_geometry(*request)
    outcomes=[]
    with (patch.object(windows_v2,"segment_aabb_intersects",axis_slabs),
          patch.object(bridge,"safe_segments",windows_v2.safe_segments)):
        search=previous.frozen.LateSurvey(*request,geometry)
        primary=search.primary()
        immediate=replace(primary,cut=primary.step+search.wait)
        optics,swept=previous.ready(search,immediate)
        exact=search.solve(immediate,optics,swept)
        assert np.array_equal(exact[0],paths)
        for offset in (1,2):
            late_tick=base_tick+offset
            pending=buffer_slice(np.array(q["pending_buffer"]),pending_start,current_tick,
                                 late_tick-current_tick,d.dt)
            assert np.array_equal(pending[:len(q["waiting_states"])],q["waiting_states"])
            wait_clock=(current_tick+np.arange(len(pending)))*d.dt
            for a,b,t0,t1 in zip(pending,pending[1:],wait_clock,wait_clock[1:]):
                audit_cubic_segment(a,b,d.dt)
                audit_committed_cubic_safety(meta,config,a,b,t0,t1,q["mask"])
            forecast,_=predict_wait_tracking(world,cfg,pending,q["t"],q["mask"],q["tracking"],raw_misses)
            clock=times[offset:]
            release=pending[-1]
            rows=[]
            for join in range(late_tick+1,request_tick+1):
                end=join-late_tick+1
                start=perf_counter()
                prefix=bridge._projected_bridge(world,paths[root,offset:offset+end],release,
                                                clock[:end],modes,cfg,d)
                elapsed=(perf_counter()-start)*1000.
                row=dict(join_s=join*d.dt,projected=prefix is not None,solve_ms=elapsed,
                         inside_native_join_guard=join<request_tick)
                rows.append(row)
                if prefix is None:
                    continue
                row["all_mode_bridge_physical"]=bridge._physical_bridge(world,prefix,clock[:end],modes,cfg,d)
                if not row["all_mode_bridge_physical"]:
                    continue
                amended=paths[:,offset:].copy()
                amended[:,:end]=prefix
                assert np.array_equal(amended[:,end-1:],paths[:,offset+end-1:])
                row.update(review(amended,assignment,root,clock,meta,config,q,pending,forecast,request_tick))
            certified=[r["join_s"] for r in rows if r.get("task_pass")]
            supplemental=[]
            if not certified:
                basis=geometry["basis"]
                body=np.r_[release[:2]@basis.T,release[2:4]@basis.T]
                rel_cut=split_tick-late_tick
                faces,(centres,halves)=swept
                ray_scope=[(np.array(k)-offset,group) for k,group in optics[0]]
                model=FixedSplitLP(clock,rel_cut,body,d,directions=24)
                profiles=[{},dict(far=.05),dict(far=-.05),dict(upper=-.05),dict(lower=-.05),dict(lower=.05),
                          dict(upper=-.05,lower=-.05),dict(upper=-.05,lower=.05),
                          dict(upper=.05,lower=-.05)]
                wing_indices=np.flatnonzero(np.any(faces[0]==0,axis=1)&(np.arange(len(halves))>=2))
                wing,=wing_indices
                for shift in profiles:
                    scheme=replace(immediate.handover,**{
                        key:getattr(immediate.handover,key)+value for key,value in shift.items()})
                    schedule=collision_faces(clock,scheme,len(halves),int(wing)) if shift else faces[:,:,2*offset:]
                    start=perf_counter()
                    program=model.assemble(ray_scope,schedules=schedule,obstacles=(centres[offset:],halves))
                    answer=program.solve()
                    item=dict(shift=shift,feasible=answer is not None,solve_ms=(perf_counter()-start)*1000.)
                    supplemental.append(item)
                    if answer is None:
                        continue
                    commands,margin=model.unpack(answer)
                    b,block=compact_bank(commands,basis,world,release,clock,pending[-4:],rel_cut,d)
                    item["optical_slack_m"]=margin
                    if sorted(block["groups"])==[[mode] for mode in modes]:
                        surviving=[None]*len(modes)
                        for index,group in zip(block["rows"][1:],block["groups"],strict=True):
                            surviving[group[0]]=index
                        item.update(review(b,surviving,0,clock,meta,config,q,pending,forecast,request_tick,
                                           alternate_rows=True))
                    else:
                        item.update(task_pass=False,groups=block["groups"])
                    if item.get("task_pass"):
                        break
            outcome=dict(release_s=late_tick*d.dt,delay_ticks=offset,known_release_state=release,
                         nominal_at_release=paths[root,offset],joined_and_task_pass_s=certified,
                         same_suffix_candidates=rows,supplemental_exact_lp=supplemental)
            outcomes.append(outcome)
            print(name,"release",outcome["release_s"],"projected",
                  [r["join_s"] for r in rows if r["projected"]],"physical",
                  [r["join_s"] for r in rows if r.get("all_mode_bridge_physical")],
                  "certified",certified,"whole_lp",
                  [(r["shift"],r["feasible"],r.get("task_pass")) for r in supplemental],flush=True)
    return dict(geometry=name,source_raw_sha256=digest,mode_anchor=entry["source_mode"],
                first_request_s=q["t"],nominal_release_s=times[0],observation_request_s=request_tick*d.dt,
                split_release_s=split_tick*d.dt,scans=outcomes)


def main(args):
    maps=("hard_5612","hard_5613")
    jobs,pins=source_cases(args.folders,maps,"window_candidates_v53","development_v53")
    representative=[j for j in jobs if j[0]["source_mode"]==0]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(envelope,representative))
    write(args.out,clean(dict(schema="v54_late_release_envelope_development",source_sha256=sha(__file__),
                             source_receipts=pins,rows=rows)))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("folders",nargs=2,type=Path)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args())
