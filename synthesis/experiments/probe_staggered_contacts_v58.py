"""Search a two-stage measurable split with optimized state-continuous corridors."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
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
from experiments.audit_late_replan_release_v55 import episode,fresh
from experiments.benchmark_axis_slabs_v37 import axis_slabs
from experiments.diagnose_prospective_survey_v46 import inputs
from experiments.extract_recovery_checkpoints_v19 import write
from experiments.probe_joint_near_compromise_v57 import peer_rays
from experiments.probe_mode5_corner_v56 import early_program
from experiments.verify_reposition_physics_v25 import chamber,clean,read,sha
from experiments.verify_windows_v2 import observation_tokens_scalar
from ravp import online_handover_v52 as planning,windows_v2
from ravp.execution_window_v14 import predict_wait_tracking
from ravp.fast_convex_v44 import FixedSplitLP,_matrix
from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.joint_survey_v47 import Handover,collision_faces
from ravp.late_observation_v45 import SurveyRays
from ravp.reachable_split_v43 import forward_box
from ravp.timed_traffic_v42 import NORMALS


class StaggeredLP(FixedSplitLP):
    """Physical rows ordered as mode 1, mode 3, and early-separated mode 5."""

    def __init__(self,times,peer,early,body,d):
        count=len(times)
        root=np.arange(4*count).reshape(-1,4)
        suffixes=[]
        index=root.size
        self.cuts=(0,peer,early)
        for cut in self.cuts[1:]:
            end=index+4*(count-cut-1)
            suffixes.append(np.vstack((root[:cut+1],np.arange(index,end).reshape(-1,4))))
            index=end
        self.rows=np.stack((root,*suffixes))
        self.cut=peer
        self.size=index+1
        older=np.vstack([row[cut:-1] for row,cut in zip(self.rows,self.cuts,strict=True)])
        newer=np.vstack([row[cut+1:] for row,cut in zip(self.rows,self.cuts,strict=True)])
        coordinate=np.stack((newer[:,:2],older[:,:2],newer[:,2:],older[:,2:]),axis=-1).reshape(-1,4)
        dynamics=_matrix(coordinate,[1.,-1.,-.5*d.dt,-.5*d.dt],self.size)
        initial=_matrix(root[0,:,None],[1.],self.size)
        self.equal=vstack((initial,dynamics),format="csr")
        self.equal_rhs=np.r_[body,np.zeros(len(coordinate))]
        angles=(np.arange(24)+.5)*2*np.pi/24
        normals=np.c_[np.cos(angles),np.sin(angles)]
        speed=np.vstack((root[:1,2:],newer[:,2:]))
        velocity=_matrix(np.broadcast_to(speed[:,None],(len(speed),24,2)).reshape(-1,2),
                         np.tile(normals,(len(speed),1)),self.size)
        accel=np.c_[newer[:,2:],older[:,2:]]
        acceleration=_matrix(np.broadcast_to(accel[:,None],(len(accel),24,4)).reshape(-1,4),
                             np.tile(np.c_[normals,-normals],(len(accel),1)),self.size)
        self.kinematic=vstack((velocity,acceleration),format="csr")
        scale=.999*np.cos(np.pi/24)
        self.kinematic_rhs=np.r_[np.full(velocity.shape[0],d.vmax*scale),
                                np.full(acceleration.shape[0],d.amax*d.dt*scale*.999)]

    def _compressed_faces(self,limit,bounds,schedules,centres,halves):
        for branch,(row,cut) in enumerate(zip(self.rows,self.cuts,strict=True)):
            divisions=schedules.shape[-1]//(len(row)-1)
            faces=schedules[branch].reshape(len(halves),len(row)-1,divisions)
            for obstacle,segments in enumerate(faces):
                segment=segments[cut:]
                entering=np.ones(segment.shape,dtype=bool)
                leaving=entering.copy()
                entering[:,1:]=segment[:,1:]!=segment[:,:-1]
                leaving[:,:-1]=segment[:,:-1]!=segment[:,1:]
                for endpoint,active in enumerate((entering,leaving)):
                    step,half_frame=np.nonzero(active)
                    side=segment[step,half_frame]
                    step+=cut
                    fraction=(half_frame+endpoint)/divisions
                    axis=side%2
                    sign=NORMALS[side,axis]
                    a,b=row[step,axis],row[step+1,axis]
                    centre=((1.-fraction)*centres[step,obstacle,axis]+
                            fraction*centres[step+1,obstacle,axis])
                    rhs=-halves[obstacle,axis]-sign*centre
                    node=np.where(fraction==0.,a,b)
                    at_node=(fraction==0.)|(fraction==1.)
                    lower=at_node&(sign>0.)
                    upper=at_node&(sign<0.)
                    np.maximum.at(bounds[:,0],node[lower],-rhs[lower])
                    np.minimum.at(bounds[:,1],node[upper],rhs[upper])
                    for j in np.flatnonzero(~at_node):
                        limit.add([a[j],b[j]],[-sign[j]*(1.-fraction[j]),-sign[j]*fraction[j]],rhs[j])


def hidden_rays(cache,step,mode,pose):
    blockers=[]
    for rays in cache.faces(step,mode):
        blocked=[]
        for box in rays:
            if box is None:
                continue
            if len(box)==0:
                blocked.append((1.,[]))
                continue
            edges=box[:,:2]@pose[:2]+box[:,2]
            if edges.max() < -1.e-7:
                blocked.append((-float(edges.max()),
                                [(-row[:2]@cache.basis.T,row[2]) for row in box]))
        if blocked:
            blockers.append(max(blocked,key=lambda s:s[0]))
    best=sorted(blockers,key=lambda s:-s[0])[:3]
    if len(best)!=3:
        return None
    return [facet for _,facets in best for facet in facets]


def observation_cells(world,clock,geom,initial,body,cfg,d,modes,step,preferred,early):
    basis=geom["basis"]
    cache=SurveyRays(world,clock,basis,initial,d)
    targets,traffic=world.predict(clock[step:step+1])
    targets,traffic=targets[0,list(modes)],traffic[0,list(modes)]
    low,high=forward_box(body,clock[step]-clock[0],d.vmax,d.amax)
    x=np.arange(max(low[0],preferred[0]-1.1),min(high[0],preferred[0]+1.0)+1.e-9,.035)
    y=np.arange(max(low[1],preferred[1]-1.40),min(high[1],preferred[1]+1.20)+1.e-9,.025)
    grid=np.stack(np.meshgrid(x,y),axis=-1).reshape(-1,2)
    pose=grid@basis
    aim=np.average(targets[:,:2],axis=0,weights=world.weights[list(modes)])-pose
    samples=np.c_[pose,np.zeros_like(pose),np.arctan2(aim[:,1],aim[:,0])]
    clear=windows_v2.collision_free(samples,world.static,traffic[0],world.bus_half,
                                    altitude=world.altitude,margin=cfg.margin+.006)
    detected=world.camera(samples[:,None],targets,traffic)
    if early:
        eligible=(detected[:,0]==detected[:,1])&(detected[:,0]!=detected[:,2])
    else:
        eligible=detected.any(axis=1)
    rank=np.flatnonzero(clear&eligible)
    distances=np.linalg.norm(grid-preferred,axis=1)
    found=[]
    seen=set()
    for index in sorted(rank,key=lambda i:distances[i]):
        caught=detected[index]
        visible=np.array(modes)[caught]
        positive=cache.rows(step,visible,samples[index])
        if positive is None:
            continue
        negative=[]
        if early:
            for m in np.array(modes)[~caught]:
                facets=hidden_rays(cache,step,m,samples[index])
                if facets is None:
                    break
                negative.extend(facets)
            else:
                facets=[]
            if facets is None:
                continue
        constraints=positive+negative
        key=repr(constraints)
        if key not in seen:
            seen.add(key)
            found.append(dict(facets=constraints,guide=grid[index],detect=caught,dist=distances[index]))
    return found,len(rank)


def verify(physical,basis,state,times,modes,d,meta,settings,world,q,forecast,fork,peer):
    paths=np.c_[physical[0,:,:2]@basis,physical[0,:,2:4]@basis,np.zeros(len(times))][None].repeat(3,axis=0)
    paths[:,:,:2],paths[:,:,2:4]=physical[:,:,:2]@basis,physical[:,:,2:4]@basis
    paths[:,0]=state
    targets,_=world.predict(times)
    common=np.average(targets[:,list(modes),:2],axis=1,weights=world.weights[list(modes)])
    peer_goal=np.average(targets[:,[1,3],:2],axis=1,weights=world.weights[[1,3]])
    track_yaw_batch(paths[:,:fork+1],common[:fork+1],d)
    paths[:,:fork+1]=paths[0,:fork+1]
    track_yaw_batch(paths[:2,fork:peer+1],peer_goal[fork:peer+1],d)
    paths[1,:peer+1]=paths[0,:peer+1]
    for index,mode in enumerate(modes):
        where=fork if mode==5 else peer
        track_yaw_batch(paths[index:index+1,where:],targets[where:,mode,:2],d)
    assert np.array_equal(paths[0,:fork+1],paths[2,:fork+1])
    assert np.array_equal(paths[0,:peer+1],paths[1,:peer+1])
    assert np.allclose(paths[0,fork,:][:4],paths[2,fork,:][:4],rtol=0.,atol=1.e-9)
    pending=np.asarray(q["waiting_states"])
    early=fork-3
    view=np.vstack((pending,paths[0,1:early+2]))
    t=(round(q["t"]/d.dt)+np.arange(len(view)))*d.dt
    marks,_,_=observation_tokens_scalar(meta,view,t)
    first={m:marks[m][:-1] for m in modes}
    if first[1]!=first[3] or first[1]==first[5] or marks[1]==marks[3]:
        return "observation_partition",None
    outcomes=[]
    for index,mode in enumerate(modes):
        try:
            pose=paths[index]
            data,loss,events,end,prior=chamber(meta,settings,pose,times[0],mode,task=asdict(forecast[mode]))
        except AssertionError:
            return "physics",None
        complete=(len(loss)+int(prior)==len(events)<=1 and data[-1][1]
                  and not any(end[k] for k in ("failed","lost","misses")))
        outcomes.append(dict(mode=mode,complete=bool(complete),loss_s=[e["trigger"] for e in loss],
                             confirmations_s=[e["recovered_at"] for e in events],checked_intervals=len(data)))
    if not all(c["complete"] for c in outcomes):
        return "task",outcomes
    confirmations=outcomes[-1]["confirmations_s"]
    return ("early" if not confirmations or confirmations[0]<=9.9+1.e-8 else "late"),dict(outcomes=outcomes,paths=paths)


def search(job):
    name,data,row,meta_path,settings,breadth=job
    meta=read(meta_path)
    trace=episode(data,row["release_span"])
    q0,q=fresh(trace)[:2]
    assert q["mask"]==42 and q["t"]==1.6 and q["release_t"]==2.
    original=inputs(meta,settings,dict(q0,waiting_states=q0["forecast_waiting_states"]))
    world,_,full,_,_,cfg,d=original
    state=np.asarray(q["release_state"])
    geom=planning.frozen.corridor_geometry(*original)
    guide=planning.frozen.LateSurvey(*original,geom)
    base=q0["info"]["early_window"]["corridor"]
    candidate=replace(guide.primary(),cut=round((base["split_release_s"]-full[0])/d.dt),
                      handover=Handover(*base["v47_schedule"]),ranks=tuple(base["terminal_support_index"]))
    optic,(old_faces,(centres,halves))=planning.ready(guide,candidate)
    wing,=np.flatnonzero(np.any(old_faces[0]==0,axis=1)&(np.arange(len(halves))>=2))
    offset=round((q["release_t"]-full[0])/d.dt)
    times=full[offset:]
    fork,peer=round((7.-times[0])/d.dt),round((7.1-times[0])/d.dt)
    scout=fork-3
    basis=geom["basis"]
    body=np.r_[state[:2]@basis.T,state[2:4]@basis.T]
    prefer=guide.view(candidate.step,candidate.inner_view)[0][:2]@basis.T
    early_cells,early_grid=observation_cells(world,times,geom,state,body,cfg,d,(1,3,5),scout,prefer,True)
    peer_cells,peer_grid=observation_cells(world,times,geom,state,body,cfg,d,(1,3),scout+1,prefer,False)
    print(name,"camera cells",early_grid,len(early_cells),peer_grid,len(peer_cells),
          [(c["guide"],c["detect"]) for c in early_cells[:5]],flush=True)
    model=StaggeredLP(times,peer,fork,body,d)
    mode5=list(early_program(world,times,state,basis,d,geom["walls"][1],9.9,centres[offset:],halves))
    frames,rows=optic[0][0]
    other_ticks=np.asarray(frames)-offset
    late_idx=[j for j,k in enumerate(other_ticks) if k>peer]
    choices=[("stock",(other_ticks[late_idx],[rows[j] for j in late_idx])),*peer_rays(world,times,state,geom,d)]
    keep=np.r_[0,np.arange(2,len(halves))]
    forecast,_=predict_wait_tracking(world,cfg,np.asarray(q["waiting_states"]),q["t"],q["mask"],q["tracking"],0)
    stock=candidate.handover
    near_contacts={0:(9.15,9.3,9.45),1:(8.3,8.4,8.5,8.55),2:(8.35,8.4,8.45,8.25),
                   3:(9.10,9.25)}
    if breadth=="wide":
        near_contacts={0:(9.1,9.2,9.3,9.4,9.5,9.6),1:(8.25,8.35,8.45,8.55),
                       2:(8.15,8.25,8.30,8.35,8.4,8.45,8.5),3:(8.95,9.1,9.25)}
    tally=Counter()
    winning=None
    screened=[]
    until=[3,4,2,2] if breadth=="pilot" else [9,6,5,4]
    for peer1,peer3,goal5,wing5 in product(*near_contacts.values()):
        schedule=replace(stock,upper=peer1,lower=peer3)
        fork_plan=replace(stock,lower=goal5,lower_wall=wing5)
        old=collision_faces(times,schedule,len(halves),int(wing))
        target=collision_faces(times,fork_plan,len(halves),int(wing))[1]
        faces=np.concatenate((old,target[None]))[:,keep]
        sweeps=(centres[offset:,keep],halves[keep])
        for early,seen_peer,(label,(existing,terminal)),(ray,finish) in product(
                early_cells[:until[0]],peer_cells[:until[1]],choices[:until[2]],mode5[:until[3]]):
            combined=([scout,scout+1,*existing],[early["facets"],seen_peer["facets"],*terminal])
            timer=perf_counter()
            prog=model.assemble([combined,([],[]),finish],schedules=faces,obstacles=sweeps)
            candidate_path=prog.solve(method="highs-ds")
            tally["lp"]+=1
            if candidate_path is None:
                continue
            tally["lp_feasible"]+=1
            physical,margin=model.unpack(candidate_path)
            outcome,result=verify(physical,basis,state,times,(1,3,5),d,meta,settings,world,q,forecast,fork,peer)
            tally[outcome]+=1
            record=dict(scout_hint=early["guide"],scout_pv=physical[0,scout],early_split_pv=physical[0,fork],
                        peer_split_pv=physical[0,peer],peer_bridge_hint=seen_peer["guide"],case=outcome,
                        near_contacts_s=(peer1,peer3,goal5),wing_s=wing5,peer_terminal=label,
                        early_terminal=ray,slack_m=margin,ms=(perf_counter()-timer)*1000.)
            if outcome=="early":
                winning=dict(record,**result)
                break
            screened.append(dict(record,details=result if outcome=="task" else None))
        if winning is not None:
            break
    print(name,"phase",breadth,dict(tally),"result",
          winning["outcomes"] if winning else None,flush=True)
    return dict(geometry=name,receipt=row["release_span"]["sha256"],scope=breadth,counts=tally,
                scout=dict(poses=early_grid,cells=len(early_cells),peer_poses=peer_grid,peer_cells=len(peer_cells)),
                feasible=screened,winner=winning)


def checked(job):
    with patch.object(windows_v2,"segment_aabb_intersects",axis_slabs):
        return search(job)


def main(args):
    receipt=read(args.traces/"summary.json")
    jobs=[]
    for i,project in enumerate(args.folders):
        name=f"hard_{5612+i}"
        plan=read(project/"plan.json")
        meta=project/next(row["world_file"] for row in plan["checkpoints"] if row["geometry_id"]==name)
        mapping=next(r for r in receipt["rows"] if r["geometry"]==name and r["mode"]==5)
        jobs.append((name,args.traces,mapping,meta,plan["config"],args.breadth))
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(checked,jobs))
    write(args.out,clean(dict(schema="v58_staggered_contact_search_development",source_sha256=sha(__file__),
                             trace_sha256=sha(args.traces/"summary.json"),rows=rows)))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("folders",nargs=2,type=Path)
    cli.add_argument("--traces",type=Path,required=True)
    cli.add_argument("--breadth",choices=("pilot","wide"),default="pilot")
    cli.add_argument("--out",type=Path,required=True)
    main(cli.parse_args())
