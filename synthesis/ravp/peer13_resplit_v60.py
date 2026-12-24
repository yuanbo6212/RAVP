"""Compile an observation-guided peer fallback without shipping offline poses."""
from __future__ import annotations

from time import perf_counter

import numpy as np

from ravp.fast_convex_v44 import FixedSplitLP
from ravp.fast_witness_v44 import OpticalCache
from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.late_observation_v45 import SurveyRays, add_survey


PEERS=(1,3)


def prepare(planner,t,state,prior):
    """Use the locked rear/upper contact order and re-evaluate forecast rays."""
    world,cfg,d=planner.w,planner.c,planner.d
    origin=round(t/d.dt)
    stop=round(cfg.episode_s/d.dt)
    clock=np.arange(origin,stop+1)*d.dt
    sensor_tick=round(.7/d.dt)
    split=sensor_tick+round(.3/d.dt)
    if split+2>=len(clock):
        return None
    goal,buses=world.predict(clock)
    if not np.allclose(buses[:,1],buses[:,3],atol=1.e-8,rtol=0.):
        return None
    early,_=world.predict(np.array([0.,.8]))
    direction=(early[1,1,:2]-early[0,1,:2])
    if np.linalg.norm(direction)<1.e-8:
        return None
    road=direction/np.linalg.norm(direction)
    if np.max(np.abs(road))<1.-1.e-8:
        return None
    lateral=road[::-1]*np.array([-1.,1.])
    shift=(buses[-1,1,0,:2]-buses[0,1,0,:2])@lateral
    if abs(shift)<1.e-8:
        return None
    basis=np.stack((road,lateral*np.sign(shift)))

    body=np.r_[state[:2]@basis.T,state[2:4]@basis.T]
    box=world.static[(world.static[:,0,2]<=world.altitude)&(world.altitude<=world.static[:,1,2])]
    vertices=box[...,:2]@basis.T
    lo,hi=vertices.min(axis=1),vertices.max(axis=1)
    centres=np.concatenate((buses[:,1,0,:2][:,None]@basis.T,np.broadcast_to(.5*(lo+hi),(len(clock),len(lo),2))),axis=1)
    half=np.vstack((world.bus_half[0,:2]@np.abs(basis.T),.5*(hi-lo)))
    half+=cfg.margin+(d.amax+world.bus_amax)*d.dt**2/8+.0002
    # Both rows start behind the vehicle. The probe branch passes on the
    # side opposite the vehicle's original offset, the other stays behind.
    faces=np.zeros((2,len(half),2*(len(clock)-1)),dtype=int)
    lateral_faces=np.where(body[1]<centres[0,1:,1],1,3)
    faces[:,1:,:]=lateral_faces[None,:,None]
    change=round((clock[-1]-.85-t)*2/d.dt)
    if not 2*split<=change<faces.shape[-1]:
        return None
    faces[0,0,change:]=3

    offset=origin-prior['origin']
    stock=prior['bank'][prior['rows'][1],offset:]
    if len(stock)!=len(clock) or not np.allclose(stock[0],state,atol=1.e-8,rtol=0.):
        return None
    probe=SurveyRays(world,clock,basis,state,d).rows(sensor_tick,(1,),stock[sensor_tick])
    if probe is None:
        return None
    cache=OpticalCache(clock,world,basis,state,d,PEERS)
    second=stock.copy()
    terminal=None
    for distance in (1.35,1.5,1.2):
        frames=cache.window
        second[frames,:2]=np.c_[centres[frames,0,0]-half[0,0]-.003,
                                centres[frames,0,1]-distance]@basis
        selected=cache.select((stock,second))
        if selected is not None:
            terminal=selected
            break
    if terminal is None:
        return None
    optics=add_survey(terminal,sensor_tick,probe)
    model=FixedSplitLP(clock,split,body,d,directions=24)
    program=model.assemble(optics,schedules=faces,obstacles=(centres,half))
    begin=perf_counter()
    solution=program.solve(method='highs-ds')
    kernel=1000*(perf_counter()-begin)
    if solution is None:
        return None
    raw,margin=model.unpack(solution)
    paths=np.zeros((*raw.shape[:2],5))
    paths[:,:,:2],paths[:,:,2:4]=raw[:,:,:2]@basis,raw[:,:,2:4]@basis
    paths[:,0]=state
    track_yaw_batch(paths[:,:split+1],goal[:split+1,1,:2],d)
    paths[:, :split+1] = paths[0,:split+1]
    for i,m in enumerate(PEERS):
        track_yaw_batch(paths[i:i+1,split:],goal[split:,m,:2],d)
    return paths,origin+sensor_tick,origin+split,dict(offline_candidate=False,source_kernel_ms=kernel,
                                                    optical_reserve_m=margin)
