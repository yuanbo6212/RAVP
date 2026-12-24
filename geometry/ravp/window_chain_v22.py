"""Velocity-continuous approach and transfer to a second observation window."""
from __future__ import annotations

import numpy as np

from ravp.flow_candidates_v6 import track_yaw_batch


def _limit(vectors, maximum):
    norms = np.linalg.norm(vectors,axis=-1,keepdims=True)
    return vectors/np.maximum(1.,norms/maximum)


def connect_view_chain(state,mean,dynamics,first_guides,second_guides,switch_steps,cruise):
    """Flow through a first guide, then settle toward a second viewpoint.

    Each row defines one sequence. The first guide is transient. Velocity
    carries through the phase change, and each sensing step integrates one
    constant acceleration before the camera yaw is applied.
    """
    first_guides = np.asarray(first_guides,float)
    second_guides = np.asarray(second_guides,float)
    switch_steps = np.asarray(switch_steps,int)
    cruise = np.asarray(cruise,float)
    paths = np.empty((len(first_guides),len(mean),5))
    paths[:,0] = state
    dt = dynamics.dt
    for j in range(1,len(mean)):
        in_transfer = j>switch_steps
        goal = np.where(in_transfer[:,None],second_guides,first_guides)
        p = paths[:,j-1,:2]
        v = paths[:,j-1,2:4]
        direction = goal-p
        distance = np.linalg.norm(direction,axis=1)
        brake_speed = np.sqrt(1.5*dynamics.amax*distance)
        speed = np.where(in_transfer,np.minimum(cruise,brake_speed),cruise)
        wanted = direction*speed[:,None]/np.maximum(distance[:,None],1e-9)
        advanced = v+_limit(wanted-v,.98*dynamics.amax*dt)
        paths[:,j,:2] = p+.5*dt*(v+advanced)
        paths[:,j,2:4] = advanced
    track_yaw_batch(paths,mean,dynamics)
    return paths


def corner_coordinates(box,state,look_target):
    """Return a travel axis toward the target-side end of a building."""
    travel_axis = int(np.argmax(box[1,:2]-box[0,:2]))
    side_axis = 1-travel_axis
    centre = box[:,:2].mean(axis=0)
    travel_sign = 1 if look_target[travel_axis]>=centre[travel_axis] else -1
    side_sign = 1 if state[side_axis]>=centre[side_axis] else -1
    edge = box[int(travel_sign>0),travel_axis]
    side = box[int(side_sign>0),side_axis]
    return travel_axis,side_axis,travel_sign,side_sign,float(edge),float(side)


def corner_goals(frame,travel_offsets,side_offsets):
    axis,side_axis,sign,side_sign,edge,side = frame
    out = np.empty((len(travel_offsets),2))
    out[:,axis] = edge+sign*np.asarray(travel_offsets)
    out[:,side_axis] = side+side_sign*np.asarray(side_offsets)
    return out


def observable_yaw_branches(world,path,times,modes,dynamics,cycle_steps,wait_steps,preferred):
    """Forecast retargeting only after a distinguishing observation can arrive.

    Translation stays shared. Heading follows the preferred forecast while it
    agrees with prior observations, or the supported mean after it is excluded.
    A simulated release can use observations only through its request snapshot.
    """
    targets,buses = world.predict(times)
    targets,buses = targets[:,modes],buses[:,modes]
    detected = world.camera(path[:,None],targets,buses)
    if preferred not in modes or np.all(targets==targets[:,:1]):
        return detected,[]
    forecast = modes.index(preferred)
    n = len(modes)
    truth = np.arange(n)
    target_tokens = np.round(targets[:,:,:2]/.25).astype(int)
    bus_velocity = world.bus_velocity(times)[:,modes,0,:2]
    bus_tokens = np.round(np.concatenate((buses[:,:,0,:2],bus_velocity),axis=-1)/.25).astype(int)
    support = np.ones((n,n),dtype=bool)
    request_support = support.copy()
    yaw = np.full(n,path[0,4])
    branches = []
    mode_bits = np.asarray([1<<mode for mode in modes])
    prior = world.weights[modes]
    for start in range(0,len(path)-1,cycle_steps):
        finish = min(start+cycle_steps,len(path)-1)
        sl = slice(start+1,finish+1)
        take_preferred = request_support[:,forecast]
        weights = request_support*prior
        weights /= weights.sum(axis=1,keepdims=True)
        aim = np.einsum('ij,tjd->itd',weights,targets[sl,:,:2])
        aim[take_preferred] = targets[None,sl,forecast,:2]
        if start and not take_preferred.all():
            branches.append(dict(release_step=start,observation_step=start-wait_steps,
                                 masks=(request_support@mode_bits).tolist()))
        poses = np.repeat(path[None,sl],n,axis=0)
        limit = .95*dynamics.yaw_rate*dynamics.dt
        if start==0:
            yaw = poses[:,-1,4].copy()
        else:
            for j in range(finish-start):
                delta = aim[:,j]-poses[:,j,:2]
                bearing = np.arctan2(delta[:,1],delta[:,0])
                error = np.arctan2(np.sin(bearing-yaw),np.cos(bearing-yaw))
                yaw = yaw+np.where(np.linalg.norm(delta,axis=1)>1e-12,np.clip(error,-limit,limit),0.)
                poses[:,j,4] = yaw
        sees_target = world.camera(poses[:,:,None],targets[None,sl],buses[None,sl])
        sees_bus = world.camera(poses[:,:,None],buses[None,sl,:,0,:])
        detected[sl] = sees_target[truth,:,truth].T
        for j in range(finish-start):
            tick = start+j+1
            td,bd = sees_target[:,j],sees_bus[:,j]
            target_match = (target_tokens[tick,:,None]==target_tokens[tick,None]).all(axis=-1)
            bus_match = (bus_tokens[tick,:,None]==bus_tokens[tick,None]).all(axis=-1)
            same_target = (td==td[truth,truth,None]) & (~td | target_match)
            same_bus = (bd==bd[truth,truth,None]) & (~bd | bus_match)
            support &= same_target & same_bus
            if tick==start+cycle_steps-wait_steps:
                request_support = support.copy()
    return detected,branches
