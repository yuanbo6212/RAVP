"""Test earlier geometric confirmation windows on four public held-control starts."""
from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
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
from experiments.probe_late_release_envelope_v54 import review
from experiments.replay_integrated_bridge_v53 import source_cases
from experiments.verify_reposition_physics_v25 import chamber,clean,read,sha
from dataclasses import asdict
from ravp import window_candidates_v53 as former,windows_v2
from ravp.execution_schedule_v13 import buffer_slice
from ravp.execution_window_v14 import predict_wait_tracking
from ravp.fast_convex_v44 import FixedSplitLP
from ravp.fast_witness_v44 import OpticalCache,compact_bank,terminal_nodes
from ravp.joint_survey_v47 import collision_faces


def choices(world,clock,geometry,state,d,physical,target_modes,branch):
    """Use stock terminal probes and nearby advanced guides to select ray exterior faces."""
    cache=OpticalCache(clock,world,geometry["basis"],state,d,target_modes)
    starts=[(f"forward_{x:+g}_lateral_{y:+g}",physical[branch,:len(clock),:2]+[x,y])
            for x,y in ((.3,0.),(.6,0.),(.1,0.),(.3,-.12),(.3,.12),(.6,-.2),(.6,.2),
                        (.9,0.),(.45,-.35),(.45,.35),(1.,-.4),(1.,.4))]
    lo,hi=cache.window
    for mode in target_modes:
        for i,node in enumerate(terminal_nodes(world,clock,geometry,mode,branch,d,3,True)):
            guide=physical[branch,:len(clock),:2].copy()
            guide[[lo,hi]]=node[:2]-(clock[-1]-clock[[lo,hi],None])*node[2:]
            starts.append((f"grid_{mode}_{i}",guide))
    seen=set()
    for label,guide in starts:
        support=cache.select([guide@geometry["basis"] for _ in target_modes])
        if support is None:
            continue
        merged=[tuple(f for window in support for f in window[1][k]) for k in range(2)]
        key=tuple(tuple((tuple(n),float(b)) for n,b in frame) for frame in merged)
        if key not in seen:
            seen.add(key)
            yield label,cache.window,merged


def add_window(program,branch,frames,facets):
    result=list(program)
    prior_frames,prior_facets=result[branch]
    result[branch]=(np.r_[prior_frames,frames],[*prior_facets,*facets])
    return result


def early_rows(paths,meta,config,clock,mode,forecast,confirm):
    winners=[]
    visited=[]
    for row,path in enumerate(paths):
        if any(np.array_equal(path,old) for old in visited):
            continue
        visited.append(path)
        try:
            trace,loss,events,status,prior=chamber(meta,config,path,clock[0],mode,
                                                  task=asdict(forecast[mode]))
        except AssertionError:
            continue
        if not (len(loss)+int(prior)==len(events)<=1 and trace[-1][1] and
                not any(status[k] for k in ("lost","failed","misses"))):
            continue
        arrival=events[0]["recovered_at"] if events else None
        if arrival is None or arrival<=confirm+1.e-8:
            winners.append(dict(row=row,first_confirmation_s=arrival))
    return winners


def assay(job):
    entry,config,sources,digest=job
    _,meta,raw=map(read,sources)
    q=raw["decisions"][raw["resume"]["inherited_requests"]]
    request=inputs(meta,config,q)
    world,_,times,_,modes,cfg,d=request
    previous=former.previous
    with patch.object(windows_v2,"segment_aabb_intersects",axis_slabs):
        geometry=previous.frozen.corridor_geometry(*request)
        search=previous.frozen.LateSurvey(*request,geometry)
        primary=search.primary()
        immediate=replace(primary,cut=primary.step+search.wait)
        optical,swept=previous.ready(search,immediate)
        faces,(centres,halves)=swept
        wing,=np.flatnonzero(np.any(faces[0]==0,axis=1)&(np.arange(len(halves))>=2))
        assert q["info"]["early_window"]["corridor"]["split_release_s"]==times[immediate.cut]
        base=round(times[0]/d.dt)
        first=round(q["t"]/d.dt)
        request_tick=base+immediate.cut-search.wait
        original=round(q["pending_start_t"]/d.dt)
        misses=0
        for frame in reversed([s for s in raw["sensors"] if s["t"]<=q["t"]+1.e-8]):
            if frame["target_detection"]:
                break
            misses+=1
        basis=geometry["basis"]
        out=[]
        for offset in (1,2):
            clock=times[offset:]
            pending=buffer_slice(np.asarray(q["pending_buffer"]),original,first,base+offset-first,d.dt)
            release=pending[-1]
            forecast,_=predict_wait_tracking(world,cfg,pending,q["t"],q["mask"],q["tracking"],misses)
            body=np.r_[release[:2]@basis.T,release[2:4]@basis.T]
            local_geometry=dict(geometry,body=body)
            rel_cut=immediate.cut-offset
            model=FixedSplitLP(clock,rel_cut,body,d,directions=24)
            stock=[(np.array(k)-offset,g) for k,g in optical[0]]
            def materialize(program):
                answer=program.solve()
                return None if answer is None else model.unpack(answer)
            base_result=materialize(model.assemble(stock,schedules=faces[:,:,2*offset:],
                                                   obstacles=(centres[offset:],halves)))
            assert base_result is not None
            physical,stock_margin=base_result
            attempts=[]
            for confirm in (9.9,9.8):
                witnessed=False
                subset=clock[np.searchsorted(clock,confirm+1.e-8):]
                horizon=clock[:len(clock)-len(subset)]
                ray_options={ (branch,targets):list(choices(world,horizon,local_geometry,release,d,
                                                            physical,targets,branch))
                              for branch in (1,0) for targets in ((4,5),(4,),(5,)) }
                public=[]
                for branch in (1,0):
                    for targets in ((4,5),(4,),(5,)):
                        for label,frames,facets in ray_options[(branch,targets)]:
                            public.append((branch,targets,label,add_window(stock,branch,frames,facets)))
                    for a in ray_options[(branch,(4,))][:3]:
                        for b in ray_options[(1-branch,(5,))][:3]:
                            cross=add_window(add_window(stock,branch,a[1],a[2]),1-branch,b[1],b[2])
                            public.append((branch,(4,5),f"split_{a[0]}_{b[0]}",cross))
                for shift in ({},dict(lower=.05),dict(upper=-.05,lower=.05),dict(lower=.10)):
                    if witnessed:
                        break
                    handover=replace(immediate.handover,**{k:getattr(immediate.handover,k)+v for k,v in shift.items()})
                    tail_faces=collision_faces(clock,handover,len(halves),int(wing)) if shift else faces[:,:,2*offset:]
                    for branch,targets,ray_choice,amended in public:
                        start=perf_counter()
                        result=materialize(model.assemble(amended,schedules=tail_faces,obstacles=(centres[offset:],halves)))
                        row=dict(confirm_by_s=confirm,branch=branch,targets=targets,ray_proposal=ray_choice,shift=shift,
                                 feasible=result is not None,lp_ms=(perf_counter()-start)*1000.)
                        attempts.append(row)
                        if result is None:
                            continue
                        solution,margin=result
                        paths,block=compact_bank(solution,basis,world,release,clock,pending[-4:],rel_cut,d)
                        row["optical_slack_m"]=margin
                        if sorted(block["groups"])!=[[m] for m in modes]:
                            row["groups"]=block["groups"]
                            continue
                        assigned=[None]*6
                        for index,group in zip(block["rows"][1:],block["groups"],strict=True):
                            assigned[group[0]]=index
                        outcome=review(paths,assigned,0,clock,meta,config,q,pending,forecast,request_tick,
                                       alternate_rows=True)
                        row.update(outcome)
                        if not outcome.get("task_pass"):
                            continue
                        early={mode:early_rows(paths,meta,config,clock,mode,forecast,confirm) for mode in (4,5)}
                        row["early_assignments"]=early
                        row["terminal_window_pass"]=all(early.values())
                        if row["terminal_window_pass"]:
                            witnessed=True
                            break
            print(entry["geometry_id"],clock[0],len(attempts),[(r["confirm_by_s"],r["branch"],
                  r["ray_proposal"],r.get("terminal_window_pass"),r["shift"]) for r in attempts
                  if r["feasible"]],flush=True)
            out.append(dict(release_s=clock[0],baseline_optical_slack_m=stock_margin,attempts=attempts))
    return dict(geometry=entry["geometry_id"],source_record_sha256=digest,scans=out)


def main(args):
    jobs,pins=source_cases(args.folders,("hard_5612","hard_5613"),"window_candidates_v53","development_v53")
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(assay,[j for j in jobs if j[0]["source_mode"]==0]))
    write(args.out,clean(dict(schema="v55_late_terminal_margin_development",source_sha256=sha(__file__),
                             source_receipts=pins,rows=rows)))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("folders",nargs=2,type=Path)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args())
