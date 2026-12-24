"""Search an observed-near common approach and independent earlier continuations."""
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
from scipy.optimize import linprog

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.audit_late_replan_release_v55 import episode,fresh
from experiments.benchmark_axis_slabs_v37 import axis_slabs
from experiments.diagnose_prospective_survey_v46 import inputs
from experiments.extract_recovery_checkpoints_v19 import write
from experiments.probe_mode5_corner_v56 import early_program
from experiments.probe_same_vehicle_side_v56 import ThreeBranches
from experiments.probe_traffic_branch_v56 import validate
from experiments.verify_reposition_physics_v25 import clean,read,sha
from ravp import online_handover_v52 as planning,windows_v2
from ravp.execution_window_v14 import predict_wait_tracking
from ravp.joint_survey_v47 import Handover,collision_faces
from ravp.late_observation_v45 import SurveyRays,detection_tokens
from ravp.reachable_split_v43 import forward_box
from ravp.traffic_turn_v56 import driven_paths


def survey_sectors(search,candidate,clock,state,modes,d):
    """Rank only poses consistent with the already observed vehicle support."""
    world,basis=search.world,search.basis
    step=round((search.times[candidate.step]-clock[0])/d.dt)
    samples,traffic=world.predict(clock[step:step+1])
    targets=samples[0,modes]
    bins=np.rint(targets[:,:2]/.25).astype(int)
    body=np.r_[state[:2]@basis.T,state[2:4]@basis.T]
    lo,hi=forward_box(body,clock[step]-clock[0],d.vmax,d.amax)
    x=np.arange(max(lo[0],min(targets[:,0])-11.),hi[0]+1.e-9,.15)
    y=np.arange(max(lo[1],search.geometry["walls"][1,0,1]-.8),
                min(hi[1],search.geometry["walls"][0,0,1]-.35)+1.e-9,.13)
    places=np.stack(np.meshgrid(x,y),axis=-1).reshape(-1,2)
    xy=places@basis
    delta=np.average(targets[:,:2],axis=0,weights=world.weights[modes])-xy
    poses=np.c_[xy,np.zeros((len(xy),2)),np.arctan2(delta[:,1],delta[:,0])]
    occupied=traffic[0,modes[0]]
    valid=windows_v2.collision_free(poses,world.static,occupied,world.bus_half,
                                     altitude=world.altitude,margin=search.cfg.margin+.006)
    optical=world.camera(poses[:,None],targets,traffic[0,modes])
    options=[i for i,seen in enumerate(optical) if valid[i] and len(set(detection_tokens(seen,bins)))==len(modes)]
    cache=SurveyRays(world,clock,basis,state,d)
    stock=search.view(candidate.step,candidate.inner_view)
    preferred=stock[0][:2]@basis.T
    # The negative local axis is the side used by the late near-vehicle suffix.
    locations=[i for _,i in sorted((.10*places[i,1]-places[i,0],i) for i in options)]
    seen=set()
    proposals=[]
    for i in locations:
        labels=np.asarray(modes)[optical[i]]
        rays=cache.rows(step,labels,poses[i])
        if rays is None:
            continue
        key=repr(rays)
        if key in seen:
            continue
        seen.add(key)
        proposals.append((places[i],labels,rays))
    poses_local=[places[i] for i in options]
    return step,preferred,proposals,np.asarray(poses_local)


def local_schedule(clock,stock,wing,count,near,wing_shift,style):
    schedule=replace(stock,lower=near,lower_wall=stock.lower_wall+wing_shift)
    faces=collision_faces(clock,stock,count,wing)
    split=lambda t: int(np.clip(round((t-clock[0])/(clock[1]-clock[0])*2),0,faces.shape[-1]))
    altered=collision_faces(clock,schedule,count,wing)[1]
    if style=="complement_south_to_rear":
        t=split(4.5)
        faces[:,0,:t]=3
        altered[0,:t]=3
    if style=="hold_and_front":
        t=split(9.55)
        altered[0,t:]=2
    faces=np.concatenate((faces,altered[None]),axis=0)
    return faces, schedule


def witness(program,model,mode,scout_tick,d):
    n=model.rows[0,scout_tick,:2]
    y=mode.get("y_ceiling")
    if y is not None:
        program.bounds[n[1],1]=min(program.bounds[n[1],1],y)
    return program.solve(method="highs-ds")


def scan(job):
    name,rows,data,meta_path,settings=job
    meta=read(meta_path)
    reference={row["mode"]:episode(data,row["release_span"]) for row in rows}
    q0,q=fresh(reference[5])[:2]
    assert q["mask"]==42 and np.isclose(q["t"],1.6) and np.isclose(q["release_t"],2.0)
    fields=("t","planned_t","mask","history_key","waiting_states","release_t","release_state","state","tracking")
    for parent in reference.values():
        assert all(fresh(parent)[1][k]==q[k] for k in fields)
    modes=[1,3,5]
    request=inputs(meta,settings,dict(q0,waiting_states=q0["forecast_waiting_states"]))
    world,_,times,_,_,cfg,d=request
    pending=np.asarray(q["waiting_states"])
    state=pending[-1]
    np.testing.assert_allclose(state,q["release_state"],rtol=0.,atol=1.e-9)
    forecast,_=predict_wait_tracking(world,cfg,pending,q["t"],q["mask"],q["tracking"],0)
    start=round(times[0]/d.dt)
    origin=round(q["release_t"]/d.dt)
    offset=origin-start
    clock=times[offset:]
    surveyed=q0["info"]["early_window"]["corridor"]
    geom=planning.frozen.corridor_geometry(*request)
    search=planning.frozen.LateSurvey(*request,geom)
    cut=round(surveyed["split_release_s"]/d.dt)-start
    fork=round(surveyed["split_request_s"]/d.dt)
    candidate=replace(search.primary(),cut=cut,handover=Handover(*surveyed["v47_schedule"]),
                      ranks=tuple(surveyed["terminal_support_index"]))
    optics,swept=planning.ready(search,candidate)
    original_faces,(centres,halves)=swept
    wing,=np.flatnonzero(np.any(original_faces[0]==0,axis=1)&(np.arange(len(halves))>=2))
    scout_tick,guide,sectors,all_views=survey_sectors(search,candidate,clock,state,modes,d)
    assert scout_tick==fork-origin
    print(name,"scout",len(all_views),"ray sectors",len(sectors),"range",all_views.min(axis=0),
          all_views.max(axis=0),"stock",guide,flush=True)
    keep=np.r_[0,np.arange(2,len(halves))]
    basis=search.basis
    body=np.r_[state[:2]@basis.T,state[2:4]@basis.T]
    model=ThreeBranches(len(clock),cut-offset,body,d)
    stock=[(np.asarray(ind)-offset,r) for ind,r in optics[0]]
    cold=[]
    counts=Counter()
    sigma={name:sha(meta_path),"smoke_summary":sha(data/"summary.json")}
    schedule_candidates=list(product((8.4,8.35,8.45,8.30,8.50,8.20,8.10,7.9,7.7,7.5,7.30),
                                     (-.15,0.,-.3,-.45,.15),
                                     ("rear_then_north","complement_south_to_rear","hold_and_front")))
    for stop_by in (9.9,9.8):
        terminal=list(early_program(world,clock,state,basis,d,geom["walls"][1],stop_by,centres[offset:],halves))
        options=[dict(label="published_scout",optics=stock,y_ceiling=None)]
        for xy,supported,facets in sectors:
            first_i,first_r=stock[0]
            optical=[(first_i,[facets if k==scout_tick else row for k,row in zip(first_i,first_r,strict=True)]),stock[1]]
            options.append(dict(label="known_vehicle_scout",optics=optical,scout_hint=xy,expected_modes=supported,
                                y_ceiling=float(xy[1]+.17)))
            options.append(dict(label="known_vehicle_scout_unfixed",optics=optical,scout_hint=xy,
                                expected_modes=supported,y_ceiling=None))
        # A face-only, optics-free terminal advance is a necessary optimistic
        # screen before trying the more restrictive terminal viewing rays.
        found=[]
        for near,wall,style in schedule_candidates:
            faces,s=local_schedule(clock,candidate.handover,int(wing),len(halves),near,wall,style)
            args=dict(schedules=faces[:,keep],obstacles=(centres[offset:,keep],halves[keep]))
            for seed in options[:7]:
                scene=seed["optics"]
                for desc,late_facets in terminal[:3]:
                    start_timer=perf_counter()
                    solution=witness(model.assemble([*scene,late_facets],**args),model,seed,scout_tick,d)
                    counts["fixed_lp"]+=1
                    if solution is None:
                        continue
                    counts["lp_feasible"]+=1
                    physical,margin=model.unpack(solution)
                    paths,targets=driven_paths(physical,state,basis,world,clock,cut-offset,d,modes)
                    paths[:,:cut-offset+1]=paths[0,:cut-offset+1]
                    outcome=validate(paths,targets,clock,cut-offset,fork,meta,settings,d,modes,q,forecast,pending,counts)
                    record=dict(near_s=near,wing_s=s.lower_wall,variant=style,seed=seed["label"],
                                scout_hint=seed.get("scout_hint"),optimized_scout=physical[0,scout_tick],
                                ray=desc,lp_ms=(perf_counter()-start_timer)*1000.,optical_margin_m=margin,
                                outcome=outcome)
                    cold.append(record)
                    if outcome is None:
                        continue
                    terminal_time=next(row["confirmation_s"] for row in outcome if row["mode"]==5)
                    if terminal_time is None or terminal_time<=stop_by+1.e-8:
                        found.append(dict(record,paths=paths))
                        break
                if found:
                    break
            if found:
                break
        print(name,"deadline",stop_by,"LP",dict(counts),"samples",len(terminal),"witness",bool(found),
              found[0]["outcome"] if found else None,flush=True)
        cold.append(dict(deadline_s=stop_by,witness=found))
    return dict(geometry=name,mask=q["mask"],release_s=q["release_t"],source_records=tuple(
                row["release_span"]["sha256"] for row in rows),pins=sigma,counts=counts,
                scouts=dict(count=len(all_views),min=all_views.min(axis=0),max=all_views.max(axis=0),
                            stock=guide,sectors=[(xy,m) for xy,m,_ in sectors]),attempts=cold)


def run_one(job):
    with patch.object(windows_v2,"segment_aabb_intersects",axis_slabs):
        return scan(job)


def main(args):
    data=read(args.traces/"summary.json")
    jobs=[]
    for offset,folder in enumerate(args.folders):
        name=f"hard_{5612+offset}"
        plan=read(folder/"plan.json")
        world=folder/next(r["world_file"] for r in plan["checkpoints"] if r["geometry_id"]==name)
        rows=[r for r in data["rows"] if r["geometry"]==name and r["mode"] in (1,3,5)]
        jobs.append((name,rows,args.traces,world,plan["config"]))
    with ProcessPoolExecutor(max_workers=2) as pool:
        result=list(pool.map(run_one,jobs))
    write(args.out,clean(dict(schema="v57_observed_near_early_approach_development",source_sha256=sha(__file__),rows=result)))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("folders",nargs=2,type=Path)
    parser.add_argument("--traces",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args())
