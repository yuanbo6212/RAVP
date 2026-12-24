"""Find a common observed-near prefix for early mode 5 and both peer modes."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.audit_late_replan_release_v55 import episode,fresh
from experiments.benchmark_axis_slabs_v37 import axis_slabs
from experiments.diagnose_prospective_survey_v46 import inputs
from experiments.extract_recovery_checkpoints_v19 import write
from experiments.probe_mode5_corner_v56 import early_program
from experiments.probe_near_approach_v57 import survey_sectors
from experiments.probe_traffic_branch_v56 import validate
from experiments.verify_reposition_physics_v25 import clean,read,sha
from ravp import online_handover_v52 as planning,windows_v2
from ravp.execution_window_v14 import predict_wait_tracking
from ravp.fast_convex_v44 import FixedSplitLP
from ravp.fast_witness_v44 import OpticalCache
from ravp.joint_survey_v47 import Handover,collision_faces
from ravp.traffic_turn_v56 import driven_paths


def peer_rays(world,clock,state,geom,d):
    basis=geom["basis"]
    cache=OpticalCache(clock,world,basis,state,d,[1])
    facade_front=geom["walls"][0,1,0]
    seen=set()
    for x,y,velocity in product((-.45,-.15,.2,.55,.85,1.2),
                                (.8,1.35,1.85,2.2,-.5,-1.2,-2.,-3.),(2.8,2.3)):
        guide=np.zeros((len(clock),2))
        guide[cache.window]=np.c_[facade_front+x-velocity*(clock[-1]-clock[cache.window]),np.full(2,y)]@basis
        facets=cache.select([guide])
        if facets is None:
            continue
        key=repr(facets)
        if key not in seen:
            seen.add(key)
            yield (x,y,velocity),facets[0]


def cases(anchor,summary,trace_dir,meta_path,config):
    files={r["mode"]:r["release_span"] for r in summary if r["geometry"]==anchor and r["mode"] in (1,3,5)}
    records={m:episode(trace_dir,f) for m,f in files.items()}
    q0,q,*_=fresh(records[5])
    assert q["mask"]==42 and np.isclose(q["t"],1.6) and np.isclose(q["release_t"],2.)
    assert all(fresh(record)[1]["waiting_states"]==q["waiting_states"] for record in records.values())
    return q0,q,read(meta_path),config,files


def query(job):
    name,summary,data,meta_path,settings=job
    q0,q,meta,settings,records=cases(name,summary,data,meta_path,settings)
    request=inputs(meta,settings,dict(q0,waiting_states=q0["forecast_waiting_states"]))
    world,_,times,_,_,cfg,d=request
    state=np.asarray(q["release_state"])
    pending=np.asarray(q["waiting_states"])
    forecast,_=predict_wait_tracking(world,cfg,pending,q["t"],q["mask"],q["tracking"],0)
    modes=[1,3,5]
    start=round(times[0]/d.dt)
    origin=round(q["release_t"]/d.dt)
    offset=origin-start
    clock=times[offset:]
    original=q0["info"]["early_window"]["corridor"]
    geom=planning.frozen.corridor_geometry(*request)
    path=planning.frozen.LateSurvey(*request,geom)
    cut=round(original["split_release_s"]/d.dt)-start
    fork=round(original["split_request_s"]/d.dt)
    candidate=replace(path.primary(),cut=cut,handover=Handover(*original["v47_schedule"]),
                      ranks=tuple(original["terminal_support_index"]))
    optics,swept=planning.ready(path,candidate)
    nominal,(centres,halves)=swept
    wing,=np.flatnonzero(np.any(nominal[0]==0,axis=1)&(np.arange(len(halves))>=2))
    scout,stock,regions,_=survey_sectors(path,candidate,clock,state,modes,d)
    d_0,i_0=optics[0][0]
    first=next(rows for frame,rows in zip(d_0,i_0,strict=True) if frame-offset==scout)
    primary_peer=(np.r_[tuple(k-offset for k in d_0 if k-offset!=scout)],
                  [rows for frame,rows in zip(d_0,i_0,strict=True) if frame-offset!=scout])
    peer=list(peer_rays(world,clock,state,geom,d))
    print(name,"peer sectors",len(peer),[seed[0] for seed in peer],flush=True)
    peers=[("stock",primary_peer),*peer]
    # Cover scout sectors of different lateral preference, not just all northmost guides.
    scout_grid=[("stock",first,None)]
    seen=set()
    for y in (-.9,-1.8,-.25,-2.7,-3.6,-4.5,-5.8,1.,-7.):
        pose,visible,facets=min(regions,key=lambda c:(abs(c[0][1]-y),-c[0][0]))
        key=repr(facets)
        if key not in seen:
            seen.add(key)
            scout_grid.append((pose,facets,None))
        scout_grid.append((pose,facets,y+.17))
    basis=geom["basis"]
    start_state=np.r_[state[:2]@basis.T,state[2:4]@basis.T]
    rel_cut=cut-offset
    model=FixedSplitLP(clock,rel_cut,start_state,d,directions=24)
    retain=np.r_[0,np.arange(2,len(halves))]
    hull=(centres[offset:,retain],halves[retain])
    scout_y=model.rows[0,scout,1]
    tally=Counter()
    paths_found=[]
    notable=[]
    for deadline in (9.9,9.8):
        early=list(early_program(world,clock,state,basis,d,geom["walls"][1],deadline,centres[offset:],halves))
        batch=Counter()
        winner=None
        # Stage I releases the peer slightly later on its existing vehicle side.
        # Stage II allows peer paths on the earlier branch vehicle side.
        scout_limit=6
        for crossover in (3,1,0):
            clocks={3:(9.30,9.40,9.20,9.10,9.50,9.55,9.60,9.65),
                    1:(8.60,8.85,9.05,9.25,9.4),0:(11.,)}
            alts=clocks[crossover]
            for south,north,lower_wing in product(alts,(8.4,8.35,8.3,8.45,8.5),(9.10,9.25)):
                if winner:
                    break
                schedule=replace(candidate.handover,upper=south,lower=north,lower_wall=lower_wing)
                faces=collision_faces(clock,schedule,len(halves),int(wing))
                if crossover==1:
                    boundary=round((south-clock[0])*2/d.dt)
                    faces[0,0,boundary:]=1
                constraints=dict(schedules=faces[:,retain],obstacles=hull)
                for next_peer,(indices,terminal) in peers:
                    if winner:
                        break
                    for scout_hint,scout_optical,safe_y in scout_grid[:scout_limit]:
                        if winner:
                            break
                        kept=(np.r_[scout,indices],[scout_optical,*terminal])
                        for descriptor,goal in early[:3]:
                            started=perf_counter()
                            program=model.assemble((kept,goal),**constraints)
                            if safe_y is not None:
                                program.bounds[scout_y,1]=min(safe_y,program.bounds[scout_y,1])
                            solution=program.solve(method="highs-ds")
                            batch["lp_attempts"]+=1
                            if solution is None:
                                continue
                            batch["lp_feasible"]+=1
                            physical,margin=model.unpack(solution)
                            aligned,targets=driven_paths(physical,state,basis,world,clock,rel_cut,d,modes)
                            outcomes=validate(aligned,targets,clock,rel_cut,fork,meta,settings,d,modes,q,
                                              forecast,pending,batch)
                            item=dict(peer_clock_s=south,mode5_clock_s=north,wing_clock_s=lower_wing,
                                      peer_face=crossover,peer_rays=next_peer,scout_hint=scout_hint,early_rays=descriptor,
                                      solve_ms=(perf_counter()-started)*1000.,optical_margin_m=margin,outcomes=outcomes,
                                      scout_state=physical[0,scout],split_state=physical[0,rel_cut])
                            notable.append(item)
                            if outcomes and next(r["confirmation_s"] or clock[0] for r in outcomes
                                                 if r["mode"]==5)<=deadline+1.e-8:
                                winner=dict(item,commands=aligned)
                                break
            if winner:
                break
        print(name,deadline,dict(batch),"winner",winner["outcomes"] if winner else None,flush=True)
        tally.update(batch)
        paths_found.append(dict(deadline_s=deadline,winner=winner,counts=batch))
    return dict(geometry=name,records={m:record["sha256"] for m,record in records.items()},
                counts=tally,feasible=notable,winners=paths_found)


def checked(job):
    with patch.object(windows_v2,"segment_aabb_intersects",axis_slabs):
        return query(job)


def main(args):
    rows=read(args.traces/"summary.json")["rows"]
    jobs=[]
    for n,folder in enumerate(args.folders):
        geo=f"hard_{5612+n}"
        plan=read(folder/"plan.json")
        meta=folder/next(r["world_file"] for r in plan["checkpoints"] if r["geometry_id"]==geo)
        jobs.append((geo,rows,args.traces,meta,plan["config"]))
    with ProcessPoolExecutor(max_workers=2) as pool:
        data=list(pool.map(checked,jobs))
    write(args.out,clean(dict(schema="v57_observed_near_shared_prefix_development",
                             source_sha256=sha(__file__),source_summary_sha256=sha(args.traces/"summary.json"),rows=data)))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("folders",nargs=2,type=Path)
    cli.add_argument("--traces",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    main(cli.parse_args())
