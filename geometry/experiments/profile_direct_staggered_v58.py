"""Rebuild the shared staggered corridor with one forecast-selected program."""
from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import replace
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
from experiments.probe_staggered_contacts_v58 import StaggeredLP,hidden_rays,verify
from experiments.verify_reposition_physics_v25 import clean,read,sha
from ravp import online_handover_v52 as planning,windows_v2
from ravp.execution_window_v14 import predict_wait_tracking
from ravp.fast_witness_v44 import OpticalCache
from ravp.joint_survey_v47 import Handover,collision_faces
from ravp.late_observation_v45 import SurveyRays


def at_pose(searcher,clock,state,index,local,modes,negative=(),*,detected_only=False):
    basis,world=searcher.basis,searcher.world
    aim,traffic=world.predict(clock[index:index+1])
    coordinates=local@basis
    delta=np.average(aim[0,list(modes),:2],axis=0,weights=world.weights[list(modes)])-coordinates
    pose=np.r_[coordinates,0.,0.,np.arctan2(delta[1],delta[0])]
    rays=SurveyRays(world,clock,basis,state,searcher.d)
    positive_modes=[m for m in modes if m not in negative]
    if detected_only:
        seen=world.camera(pose,aim[0,list(modes)],traffic[0,list(modes)])
        positive_modes=[m for m,yes in zip(modes,seen,strict=True) if yes]
    if not positive_modes:
        return None
    positive=rays.rows(index,positive_modes,pose)
    if positive is None:
        return None
    for mode in negative:
        other=hidden_rays(rays,index,mode,pose)
        if other is None:
            return None
        positive+=other
    return positive


def terminal(world,clock,geom,state,d,centres,halves):
    horizon=clock[:-1]
    wing=geom["walls"][1]
    basis=geom["basis"]
    cache=OpticalCache(horizon,world,basis,state,d,[5])
    frames=cache.window
    guide=np.zeros((len(horizon),2))
    x=wing[1,0]+.25-(horizon[-1]-horizon[frames])*2.9
    y=centres[frames,0,1]-halves[0,1]-.03
    guide[frames]=np.c_[x,y]@basis
    candidates=cache.select([guide])
    return None if candidates is None else candidates[0]


def direct(searcher,candidate,optics,swept,clock,state):
    d=searcher.d
    geom=searcher.geometry
    basis=geom["basis"]
    offset=round((clock[0]-searcher.times[0])/d.dt)
    peer=candidate.cut-offset
    first=peer-1
    observation=first-searcher.wait
    pose,_=searcher.view(candidate.step,candidate.inner_view)
    local=pose[:2]@basis.T
    scouts=at_pose(searcher,clock,state,observation,local+[-.085,-.15],(1,3,5),(5,))
    peers=at_pose(searcher,clock,state,observation+1,local+[-.015,-.05],(1,3),detected_only=True)
    early_faces,(centres,halves)=swept
    b=terminal(searcher.world,clock,geom,state,d,centres[offset:],halves)
    if scouts is None or peers is None or b is None:
        raise ValueError((scouts is not None,peers is not None,b is not None))
    handover=candidate.handover
    # Choose contact offsets from the same forecast-ranked baseline.
    peer_handover=replace(handover,upper=handover.upper+.05,lower=handover.lower-.10)
    mode5_handover=replace(handover,lower=handover.lower-.15,lower_wall=handover.lower_wall-.15)
    wing,=np.flatnonzero(np.any(early_faces[0]==0,axis=1)&(np.arange(len(halves))>=2))
    unconditioned=collision_faces(clock,peer_handover,len(halves),int(wing))
    last=collision_faces(clock,mode5_handover,len(halves),int(wing))[1]
    faces=np.concatenate((unconditioned,last[None]))
    keep=np.r_[0,np.arange(2,len(halves))]
    ticks,facets=optics[0][0]
    stored=[(j-offset,r) for j,r in zip(ticks,facets,strict=True) if j-offset>peer]
    combined=([observation,observation+1,*[k for k,_ in stored]],
              [scouts,peers,*[r for _,r in stored]])
    state_body=np.r_[state[:2]@basis.T,state[2:4]@basis.T]
    planner=StaggeredLP(clock,peer,first,state_body,d)
    program=planner.assemble((combined,([],[]),b),schedules=faces[:,keep],
                             obstacles=(centres[offset:,keep],halves[keep]))
    assemble_time=perf_counter()
    solved=program.solve(method="highs-ds")
    after=perf_counter()
    if solved is None:
        raise ValueError(("infeasible",local,handover,observation,peer))
    result,slack=planner.unpack(solved)
    return dict(physical=result,times=clock,split1=first,split2=peer,slack=slack,
                solver_ms=(after-assemble_time)*1000.)


def profile(folder,traces,receipt,n):
    episode_data=episode(traces,receipt["release_span"])
    q0,q=fresh(episode_data)[:2]
    assert q["mask"]==42 and q["t"]==1.6 and q["release_t"]==2.
    plan=read(folder/"plan.json")
    meta=read(folder/next(r["world_file"] for r in plan["checkpoints"] if r["geometry_id"]==receipt["geometry"]))
    args=inputs(meta,plan["config"],dict(q0,waiting_states=q0["forecast_waiting_states"]))
    world,_,times,_,_,cfg,d=args
    geom=planning.frozen.corridor_geometry(*args)
    searcher=planning.frozen.LateSurvey(*args,geom)
    public=q0["info"]["early_window"]["corridor"]
    template=replace(searcher.primary(),cut=round((public["split_release_s"]-times[0])/d.dt),
                     handover=Handover(*public["v47_schedule"]),ranks=tuple(public["terminal_support_index"]))
    optics,swept=planning.ready(searcher,template)
    state=np.asarray(q["release_state"])
    clock=times[round((q["release_t"]-times[0])/d.dt):]
    forecasts,_=predict_wait_tracking(world,cfg,np.asarray(q["waiting_states"]),q["t"],q["mask"],q["tracking"],0)
    samples=[]
    result=None
    for k in range(n):
        begin=perf_counter()
        result=direct(searcher,template,optics,swept,clock,state)
        end=perf_counter()
        assert result is not None
        samples.append(dict(complete_compile_solve_ms=(end-begin)*1000.,lp_ms=result["solver_ms"]))
    timing=perf_counter()
    ok,report=verify(result["physical"],geom["basis"],state,clock,(1,3,5),d,meta,plan["config"],world,q,
                     forecasts,result["split1"],result["split2"])
    assert ok=="early"
    assert report is not None
    output=dict(geometry=receipt["geometry"],source_observed_near_trace=receipt["release_span"]["sha256"],
                observed_modes=(1,3,5),sampled_ms=samples,optical_reserve_m=result["slack"],
                scalar_validation_ms=(perf_counter()-timing)*1000.,result=report)
    print(receipt["geometry"],samples,report["outcomes"],flush=True)
    return output


def main(args):
    data=read(args.traces/"summary.json")
    results=[]
    with patch.object(windows_v2,"segment_aabb_intersects",axis_slabs):
        for i,folder in enumerate(args.folders):
            label=f"hard_{5612+i}"
            row=next(r for r in data["rows"] if r["geometry"]==label and r["mode"]==5)
            results.append(profile(folder,args.traces,row,args.repeats))
    write(args.out,clean(dict(schema="v58_direct_staggered_forecast_compile",source_sha256=sha(__file__),
                             lp_sha256=sha(ROOT/"experiments/probe_staggered_contacts_v58.py"),rows=results)))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("folders",nargs=2,type=Path)
    cli.add_argument("--traces",type=Path,required=True)
    cli.add_argument("--repeats",type=int,default=5)
    cli.add_argument("--out",type=Path,required=True)
    main(cli.parse_args())
