"""Seed a moving continuation from the geometry of a two-frame window."""
from __future__ import annotations

import numpy as np

from ravp.bridged_windows_v27 import staged_paths
from ravp.windows_v2 import collision_free


MAX_SEEDS = 6


def windows(world, state, times, targets, buses, modes, config, dynamics, deadline):
    """Cheap pose windows inside a positional reach outer set and yaw interval."""
    dt = dynamics.dt
    stop = np.searchsorted(times, deadline+1e-8, side='right')-1
    steps = sorted({stop,stop-2,stop-4,stop-7},reverse=True)
    steps = [step for step in steps if step>=round(.9/dt)]
    if not steps:
        return []
    index = np.array(steps)
    elapsed = times[index]-times[0]
    radius = .5*dynamics.amax*elapsed**2
    u,v = np.meshgrid(np.linspace(-1.,1.,13),np.linspace(-1.,1.,13))
    lattice = np.column_stack((u.ravel(),v.ravel()))
    lattice = lattice[np.linalg.norm(lattice,axis=1)<=1.+1e-8]
    ballistic = state[:2]+elapsed[:,None]*state[2:4]
    points = ballistic[:,None]+radius[:,None,None]*lattice
    reach = np.linalg.norm(points-state[:2],axis=-1)<=dynamics.vmax*elapsed[:,None]
    idx,point = np.nonzero(reach)
    if not len(idx):
        return []
    steps_by_point = index[idx]
    sampled = points[idx,point]
    valid = np.stack((steps_by_point-1,steps_by_point),axis=1)
    target = targets[valid][:,:,modes]
    bus = buses[valid][:,:,modes]
    aim = np.average(target[..., :2],axis=2,weights=world.weights[modes])
    to_target = aim-sampled[:,None,:]
    direction = np.arctan2(to_target[...,1],to_target[...,0])
    error = np.arctan2(np.sin(direction-state[4]),np.cos(direction-state[4]))
    bound=(times[valid]-times[0])*dynamics.yaw_rate
    yaw=state[4]+np.clip(error,-bound,bound)
    poses=np.zeros((len(idx),2,5))
    poses[:,:,:2]=sampled[:,None,:]
    poses[:,:,4]=yaw
    admitted = collision_free(poses[:,:,None],world.static,bus,world.bus_half,
                             altitude=world.altitude,margin=config.margin)
    seen=world.camera(poses[:,:,None],target,bus)
    accessible=(admitted & seen).all(axis=(1,2))
    output=[]
    for k in index:
        choices=np.flatnonzero(accessible & (steps_by_point==k))
        if not len(choices):
            continue
        center=state[:2]+(times[k]-times[0])*state[2:4]
        best=min(choices,key=lambda i:(float(np.linalg.norm(sampled[i]-center)),int(i)))
        output.append(dict(confirm_step=int(k),point=sampled[best],pose_count=int(len(choices))))
    return output


def build(world,state,times,targets,buses,modes,config,dynamics,deadline,budget):
    hints=windows(world,state,times,targets,buses,modes,config,dynamics,deadline)
    if not hints:
        return np.empty((0,len(times),5)),dict(windows=[],switch_steps=[],velocity_intents=[])
    approach,_=world.predict(np.array([0.,.8]))
    road=approach[1,modes[0],:2]-approach[0,modes[0],:2]
    road=road/max(np.linalg.norm(road),1e-12)
    normal=np.array([-road[1],road[0]])
    clock=times[0]
    dt=dynamics.dt
    vmax=dynamics.vmax
    outer=hints[0]
    observed=targets[outer['confirm_step'],modes[0],:2]-targets[0,modes[0],:2]
    lateral=float(observed@normal)
    if abs(lateral)<.1:
        lateral=float((outer['point']-state[:2])@normal)
    sign=float(np.sign(lateral)) or 1.
    across=sign*normal
    # Turn lateral momentum first, then cross the observation aperture
    # with nonzero longitudinal velocity. Each pair is a full candidate.
    count=outer['confirm_step']
    schedule=((.52,.42,.60,1.,.20),(.56,.42,.60,1.,.0),(.48,.30,.60,.90,.30),
              (.55,.50,.48,.90,.30),(.48,.62,.60,.95,.20),(.54,.42,.72,.90,.30))
    specs=schedule[:min(budget,MAX_SEEDS)]
    switches=np.array([min(count-2,max(2,round(frac*count))) for frac,*_ in specs])
    velocities=np.array([vmax*np.array([a*road+b*across,c*road+d*across])
                         for _,a,b,c,d in specs])
    aim=np.average(targets[:,modes,:2],axis=1,weights=world.weights[modes])
    end=round((config.episode_s-clock)/dt)
    paths=staged_paths(state,aim,dynamics,switches[:,None],velocities,brake_after=end,
                       brake_axis=int(np.argmax(abs(road))))
    return paths,dict(windows=hints,switch_steps=switches,velocity_intents=velocities,
                      preview_scope='Native camera pose pairs within an optimistic motion envelope')
