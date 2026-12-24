"""Test a shifted terminal viewing sector beside the actual mode-5 vehicle."""
from __future__ import annotations

from argparse import ArgumentParser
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
from experiments.benchmark_axis_slabs_v37 import axis_slabs
from experiments.diagnose_prospective_survey_v46 import inputs
from experiments.extract_recovery_checkpoints_v19 import write
from experiments.probe_late_release_envelope_v54 import review
from experiments.probe_same_vehicle_side_v56 import ThreeBranches,build_rows
from experiments.replay_integrated_bridge_v53 import source_cases
from experiments.verify_reposition_physics_v25 import clean,read,sha
from ravp import window_candidates_v53 as former,windows_v2
from ravp.execution_schedule_v13 import buffer_slice
from ravp.execution_window_v14 import predict_wait_tracking
from ravp.fast_witness_v44 import OpticalCache
from ravp.joint_survey_v47 import collision_faces


def early_program(world,clock,state,basis,d,wing,deadline,centres,halves):
    sample=round((deadline-clock[0])/d.dt)
    horizon=clock[:sample+1]
    cache=OpticalCache(horizon,world,basis,state,d,[5])
    indices=cache.window
    legal_y=centres[indices,0,1]-halves[0,1]
    seen=set()
    for advance,outside,speed in product((.25,.1,.45,.60,.0,-.10),(.03,.13,.3,.55,1.),(2.9,2.5,2.)):
        x=wing[1,0]+advance-(horizon[-1]-horizon[indices])*speed
        guide=np.zeros((len(horizon),2))
        guide[indices]=np.c_[x,legal_y-outside]@basis
        choose=cache.select([guide])
        if choose is None:
            continue
        rays=choose[0]
        key=repr(rays)
        if key in seen:
            continue
        seen.add(key)
        yield (advance,outside,speed),rays


def assay(job):
    entry,conf,files,digest=job
    _,meta,raw=map(read,files)
    q=raw["decisions"][raw["resume"]["inherited_requests"]]
    request=inputs(meta,conf,q)
    world,_,times,_,_,cfg,d=request
    prev=former.previous
    geom=prev.frozen.corridor_geometry(*request)
    search=prev.frozen.LateSurvey(*request,geom)
    primary=search.primary()
    template=replace(primary,cut=primary.step+search.wait)
    optical,swept=prev.ready(search,template)
    faces,(centres,halves)=swept
    wing_id,=np.flatnonzero(np.any(faces[0]==0,axis=1)&(np.arange(len(halves))>=2))
    basis=geom["basis"]
    original=round(times[0]/d.dt)
    t0=round(q["t"]/d.dt)
    issued=round(q["pending_start_t"]/d.dt)
    misses=next((i for i,item in enumerate(reversed([s for s in raw["sensors"] if s["t"]<=q["t"]+1.e-8]))
                 if item["target_detection"]),0)
    reports=[]
    for offset in (1,2,4,5):
        clock=times[offset:]
        wait=buffer_slice(np.array(q["pending_buffer"]),issued,t0,original+offset-t0,d.dt)
        state=wait[-1]
        root=np.r_[state[:2]@basis.T,state[2:4]@basis.T]
        forecast,_=predict_wait_tracking(world,cfg,wait,q["t"],q["mask"],q["tracking"],misses)
        cut=template.cut-offset
        testing=ThreeBranches(len(clock),cut,root,d)
        stock=[(np.asarray(j)-offset,regions) for j,regions in optical[0]]
        old=faces[:,:,2*offset:]
        results=[]
        wins=[]
        for deadline in (9.9,9.8):
            ray_options=list(early_program(world,clock,state,basis,d,geom["walls"][1],deadline,
                                           centres[offset:],halves))
            found=False
            for near,wing in product((-.10,-.15,-.05,0.,-.20,-.25,.05,.1,.15),(-.15,-.25,-.35,0.,-.45,.10)):
                if found:
                    break
                s=replace(template.handover,lower=template.handover.lower+near,
                          lower_wall=template.handover.lower_wall+wing)
                change=collision_faces(clock,s,len(halves),int(wing_id))[1]
                plan=np.concatenate((old,change[None]))
                for descriptor,rays in ray_options:
                    start=perf_counter()
                    program=testing.assemble([*stock,rays],schedules=plan,obstacles=(centres[offset:],halves))
                    fit=program.solve()
                    record=dict(confirmation_s=deadline,near_s=s.lower,wing_s=s.lower_wall,
                                ray=descriptor,feasible=fit is not None,ms=(perf_counter()-start)*1000.)
                    results.append(record)
                    if fit is None:
                        continue
                    physical,margin=testing.unpack(fit)
                    commands,choices=build_rows(physical,basis,clock,state,world,cut,d,deadline,meta,conf,forecast,(5,))
                    record.update(optical_margin_m=margin,task_trials=choices)
                    if commands is None:
                        continue
                    record["scalar"]=review(commands,list(range(1,7)),0,clock,meta,conf,q,wait,forecast,
                                             original+template.step)
                    if record["scalar"].get("task_pass"):
                        wins.append(record)
                        found=True
                        break
            print(entry["geometry_id"],clock[0],deadline,"ray options",len(ray_options),"feasible",
                  sum(x["confirmation_s"]==deadline and x["feasible"] for x in results),"wins",len(wins),flush=True)
        reports.append(dict(release_s=clock[0],results=results,wins=wins))
    return dict(geometry=entry["geometry_id"],record_sha256=digest,reports=reports)


def checked(job):
    with patch.object(windows_v2,"segment_aabb_intersects",axis_slabs):
        return assay(job)


def main(args):
    jobs,pins=source_cases(args.folders,("hard_5612","hard_5613"),"window_candidates_v53","development_v53")
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(checked,[j for j in jobs if j[0]["source_mode"]==0]))
    write(args.out,clean(dict(schema="v56_mode5_early_terminal_development",source_sha256=sha(__file__),
                             receipts=pins,rows=rows)))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("folders",nargs=2,type=Path)
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args())
