"""Try a third terminal route around the near vehicle without changing the split."""
from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
from itertools import product
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.sparse import vstack

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.benchmark_axis_slabs_v37 import axis_slabs
from experiments.diagnose_prospective_survey_v46 import inputs
from experiments.extract_recovery_checkpoints_v19 import write
from experiments.probe_late_release_envelope_v54 import review
from experiments.replay_integrated_bridge_v53 import source_cases
from experiments.verify_reposition_physics_v25 import chamber,clean,read,sha
from ravp import window_candidates_v53 as former,windows_v2
from ravp.execution_schedule_v13 import buffer_slice
from ravp.execution_window_v14 import predict_wait_tracking
from ravp.fast_convex_v44 import FixedSplitLP,_matrix
from ravp.fast_witness_v44 import OpticalCache
from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.joint_survey_v47 import collision_faces


class ThreeBranches(FixedSplitLP):
    def __init__(self,n,cut,initial,d):
        main=np.arange(4*n).reshape(-1,4)
        extra=np.arange(main.size,4*(3*n-2*cut-2)).reshape(2,-1,4)
        self.rows=np.stack((main,*(np.vstack((main[:cut+1],suffix)) for suffix in extra)))
        self.cut=cut
        self.conditioned=False
        self.size=4*(3*n-2*cut-2)+1
        older=np.vstack((main[:-1],self.rows[1,cut:-1],self.rows[2,cut:-1]))
        newer=np.vstack((main[1:],self.rows[1,cut+1:],self.rows[2,cut+1:]))
        col=np.stack((newer[:,:2],older[:,:2],newer[:,2:],older[:,2:]),axis=-1).reshape(-1,4)
        dynamics=_matrix(col,[1.,-1.,-.5*d.dt,-.5*d.dt],self.size)
        origin=_matrix(main[0,:,None],[1.],self.size)
        self.equal=vstack((origin,dynamics),format="csr")
        self.equal_rhs=np.r_[initial,np.zeros(len(col))]
        count=24
        angles=(np.arange(count)+.5)*2*np.pi/count
        unit=np.c_[np.cos(angles),np.sin(angles)]
        speed=np.vstack((main[:1,2:],newer[:,2:]))
        velocity=_matrix(np.broadcast_to(speed[:,None],(len(speed),count,2)).reshape(-1,2),
                         np.tile(unit,(len(speed),1)),self.size)
        columns=np.c_[newer[:,2:],older[:,2:]]
        accel=_matrix(np.broadcast_to(columns[:,None],(len(columns),count,4)).reshape(-1,4),
                      np.tile(np.c_[unit,-unit],(len(columns),1)),self.size)
        self.kinematic=vstack((velocity,accel),format="csr")
        scale=np.cos(np.pi/count)*.999
        self.kinematic_rhs=np.r_[np.full(velocity.shape[0],d.vmax*scale),
                                np.full(accel.shape[0],d.amax*d.dt*scale*.999)]

    def _compressed_faces(self,limit,bounds,schedules,centres,halves):
        if not self.conditioned:
            return super()._compressed_faces(limit,bounds,schedules,centres,halves)
        # The split has already isolated this singleton. Compile the far
        # vehicle and static obstacles on all three paths, and the near
        # vehicle on the common prefix and the two multipurpose branches.
        super()._compressed_faces(limit,bounds,schedules[:,1:],centres[:,1:],halves[1:])
        original=self.rows
        try:
            self.rows=original[:2]
            super()._compressed_faces(limit,bounds,schedules[:2,:1],centres[:,:1],halves[:1])
        finally:
            self.rows=original


def terminal_facets(world,clock,geom,initial,d,deadline,targets):
    finish=round((deadline-clock[0])/d.dt)
    horizon=clock[:finish+1]
    basis=geom["basis"]
    cache=OpticalCache(horizon,world,basis,initial,d,targets)
    facade,wing=geom["walls"]
    x=wing[1,0]
    side=facade[0,1]-.36
    last_seen=set()
    for dx,dy,speed in product((-.30,-.18,0.,.24,.48),(.0,-.12,-.27,-.43),(2.8,2.4,2.0)):
        target=np.array((x+dx,side+dy))
        guide=np.zeros((len(horizon),2))
        indices=cache.window
        guide[indices]=target-(horizon[-1]-horizon[indices,None])*np.array((speed,0.))
        guide=guide@basis
        rays=cache.select([guide]*len(targets))
        if rays is None:
            continue
        combined=tuple(tuple(face for group in rays for face in group[1][i]) for i in range(2))
        key=repr(combined)
        if key in last_seen:
            continue
        last_seen.add(key)
        yield (dx,dy,speed),(indices,combined)


def horizon_path(physical,basis,clock,initial,world,cut,d):
    p=np.empty((*physical.shape[:2],5))
    p[:,:,:2]=physical[:,:,:2]@basis
    p[:,:,2:4]=physical[:,:,2:4]@basis
    p[:,0]=initial
    target,_=world.predict(clock)
    track_yaw_batch(p,np.average(target[:,:,:2],axis=1,weights=world.weights),d)
    return p,target


def qualified(path,mode,clock,meta,config,forecast):
    try:
        trace,loss,events,status,prior=chamber(meta,config,path,clock[0],mode,
                                              task=asdict(forecast[mode]))
    except AssertionError:
        return None
    if (len(loss)+int(prior)==len(events)<=1 and trace[-1][1] and
            not any(status[k] for k in ("lost","failed","misses"))):
        return dict(first_confirmation_s=events[0]["recovered_at"] if events else None,
                    observed_intervals=len(trace))
    return None


def build_rows(physical,basis,clock,initial,world,cut,d,deadline,meta,config,forecast,targets):
    full,target=horizon_path(physical,basis,clock,initial,world,cut,d)
    commands=[full[0]]
    records=[]
    for mode in range(6):
        accepted=[]
        for branch in ((2,1,0) if mode in targets else (0,1)):
            p=full[branch].copy()
            p[:cut+1]=full[0,:cut+1]
            track_yaw_batch(p[None,cut:],target[cut:,mode,:2],d)
            result=qualified(p,mode,clock,meta,config,forecast)
            if result is not None:
                accepted.append(dict(branch=branch,**result))
                confirmed=result["first_confirmation_s"]
                if mode not in targets or confirmed is None or confirmed<=deadline+1.e-8:
                    commands.append(p)
                    break
        records.append(dict(mode=mode,early_by_required_deadline=len(commands)==mode+2,
                            alternatives=accepted))
        if len(commands)!=mode+2:
            return None,records
    return np.stack(commands),records


def search(job):
    entry,conf,files,digest=job
    _,meta,raw=map(read,files)
    q=raw["decisions"][raw["resume"]["inherited_requests"]]
    req=inputs(meta,conf,q)
    world,_,times,_,_,cfg,d=req
    past=former.previous
    geom=past.frozen.corridor_geometry(*req)
    s=past.frozen.LateSurvey(*req,geom)
    primary=s.primary()
    candidate=replace(primary,cut=primary.step+s.wait)
    optical,geometry=past.ready(s,candidate)
    faces,(centres,halves)=geometry
    wing,=np.flatnonzero(np.any(faces[0]==0,axis=1)&(np.arange(len(halves))>=2))
    original=round(times[0]/d.dt)
    start=round(q["t"]/d.dt)
    issued=round(q["pending_start_t"]/d.dt)
    basis=geom["basis"]
    scout=original+candidate.step
    misses=next((j for j,v in enumerate(reversed([f for f in raw["sensors"] if f["t"]<=q["t"]+1.e-8]))
                 if v["target_detection"]),0)
    rows=[]
    for offset in (1,2,4,5):
        clock=times[offset:]
        wait=buffer_slice(np.array(q["pending_buffer"]),issued,start,original+offset-start,d.dt)
        state=wait[-1]
        root=np.r_[state[:2]@basis.T,state[2:4]@basis.T]
        forecast,_=predict_wait_tracking(world,cfg,wait,q["t"],q["mask"],q["tracking"],misses)
        cut=candidate.cut-offset
        model=ThreeBranches(len(clock),cut,root,d)
        stock=[(np.asarray(index)-offset,regions) for index,regions in optical[0]]
        stages=[]
        for deadline,targets,conditioned in ((9.9,(4,),False),(9.9,(4,),True),
                                              (9.8,(4,),True),(9.9,(5,),False)):
            extra=list(terminal_facets(world,clock,geom,state,d,deadline,targets))
            stop=False
            model.conditioned=conditioned
            schedules=faces[:,:,2*offset:]
            contacts=(0.,) if conditioned else (-.30,-.45,-.60,-.15,0.,-.75,.15)
            for near,turn in product(contacts,(0.,-.15,-.30,-.45,.15)):
                local=candidate.handover
                settings=replace(local,upper=local.upper+near,upper_wall=local.lower_wall+turn)
                alternative=collision_faces(clock,settings,len(halves),int(wing))[0]
                plan=np.concatenate((schedules,alternative[None]))
                for descriptor,facets in extra:
                    started=perf_counter()
                    fixed=model.assemble([*stock,facets],schedules=plan,obstacles=(centres[offset:],halves))
                    solution=fixed.solve()
                    item=dict(confirmed_by=deadline,early_targets=targets,conditioned=conditioned,
                              near_s=settings.upper,wing_s=settings.upper_wall,
                              rays=descriptor,feasible=solution is not None,lp_ms=(perf_counter()-started)*1000.)
                    stages.append(item)
                    if solution is None:
                        continue
                    physical,margin=model.unpack(solution)
                    route,results=build_rows(physical,basis,clock,state,world,cut,d,deadline,meta,conf,forecast,targets)
                    item.update(optical_slack_m=margin,mode_trials=results)
                    if route is None:
                        continue
                    proof=review(route,list(range(1,7)),0,clock,meta,conf,q,wait,forecast,scout)
                    item["scalar"]=proof
                    if proof.get("task_pass"):
                        stop=True
                        break
                if stop:
                    break
            print(entry["geometry_id"],clock[0],deadline,targets,conditioned,len(extra),
                  [(j["near_s"],j["wing_s"],j.get("scalar",{}).get("task_pass"),j.get("mode_trials",[])[-1])
                   for j in stages if j["confirmed_by"]==deadline and tuple(j["early_targets"])==targets
                   and j["conditioned"]==conditioned and j["feasible"]][:8],flush=True)
        rows.append(dict(release_s=clock[0],stages=stages))
    return dict(geometry=entry["geometry_id"],archive_sha256=digest,scans=rows)


def checked(job):
    with patch.object(windows_v2,"segment_aabb_intersects",axis_slabs):
        return search(job)


def main(args):
    jobs,pins=source_cases(args.folders,("hard_5612","hard_5613"),"window_candidates_v53","development_v53")
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(checked,[j for j in jobs if j[0]["source_mode"]==0]))
    write(args.out,clean(dict(schema="v56_alternate_vehicle_side_development",script_sha256=sha(__file__),
                             source_receipts=pins,rows=rows)))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("folders",nargs=2,type=Path)
    cli.add_argument("--out",type=Path,required=True)
    main(cli.parse_args())
