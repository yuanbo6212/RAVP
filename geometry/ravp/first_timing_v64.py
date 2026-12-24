"""Small exact motion updates and loose reach bounds for a first request."""
from __future__ import annotations

import numpy as np

from ravp import bridged_windows_v27, flow_candidates_v6
from ravp.timed_traffic_v42 import NORMALS


def optical_reach_deficit(times, cut, optical, faces, obstacles, initial, vmax):
    """Positive gap excludes an optical facet under relaxed axis reachability.

    The full position chord has speed at most vmax because both endpoint
    velocities lie inside the inscribed speed polygon. Keep each chosen side
    at each obstacle half-frame and propagate only the chord speed bound.
    Ignoring acceleration, common-split restrictions and slack relaxes the LP.
    """
    centres, halves = obstacles
    steps = np.arange(2*len(times)-1)
    knots = steps//2
    weights = (steps % 2)[:,None,None] * .5
    middle = (1-weights)*centres[knots] + weights*centres[np.minimum(knots+1,len(times)-1)]
    frame = np.arange(len(steps)-1)[:,None]
    obstacle = np.arange(len(halves))[None]
    elapsed = steps*(times[1]-times[0])*.5
    travel = (vmax*elapsed)[:,None]
    largest = -np.inf
    for branch, (indices, groups) in enumerate(optical):
        lane = np.concatenate((faces[0,:,:2*cut], faces[branch,:,2*cut:]), axis=1).T
        axis = lane%2
        sign = NORMALS[lane,axis]
        low = np.full((len(steps),2), -np.inf)
        high = np.full_like(low, np.inf)
        low[0] = high[0] = initial[:2]
        for endpoint in (0,1):
            column = frame+endpoint
            edge = middle[column,obstacle,axis] + sign*halves[obstacle,axis]
            positive = sign>0
            index = np.broadcast_to(column,axis.shape)
            np.maximum.at(low,(index[positive],axis[positive]),edge[positive])
            np.minimum.at(high,(index[~positive],axis[~positive]),edge[~positive])
        lower = np.maximum(np.maximum.accumulate(low+travel,axis=0)-travel,
                           np.maximum.accumulate((low-travel)[::-1],axis=0)[::-1]+travel)
        upper = np.minimum(np.minimum.accumulate(high-travel,axis=0)+travel,
                           np.minimum.accumulate((high+travel)[::-1],axis=0)[::-1]-travel)
        largest = max(largest, float(np.max(lower-upper)))
        for step, group in zip(indices, groups, strict=True):
            if not len(group):
                continue
            normals = np.asarray([normal for normal,_ in group])
            offsets = np.asarray([offset for _,offset in group])
            limit = np.where(normals>=0.,upper[2*step],lower[2*step])
            largest = max(largest, float(np.max(offsets-np.sum(normals*limit,axis=1))))
    return largest


def track_yaw_batch(states, mean_targets, dynamics, first_new=1):
    """Compute the original bearings and zero-displacement checks in one batch."""
    batch = np.asarray(states)
    if batch.ndim == 2:
        batch = batch[None]
    mean = np.asarray(mean_targets, dtype=np.float64)
    if (batch.ndim != 3 or batch.shape[2] != 5 or mean.shape != (batch.shape[1], 2)
            or not np.issubdtype(batch.dtype,np.floating) or not 1 <= first_new <= batch.shape[1]):
        return flow_candidates_v6.track_yaw_batch(states,mean_targets,dynamics,first_new)
    limit = .95*float(dynamics.yaw_rate)*float(dynamics.dt)
    delta = mean[None,first_new:] - batch[:,first_new:,:2]
    bearings = np.arctan2(delta[:,:,1],delta[:,:,0]).T
    coincident = (np.linalg.norm(delta,axis=2) < 1.e-12).T
    for index in range(len(bearings)):
        j = first_new+index
        previous = batch[:,j-1,4]
        error = bearings[index]-previous
        change = np.arctan2(np.sin(error),np.cos(error))
        yaw = previous+np.minimum(np.maximum(change,-limit),limit)
        batch[:,j,4] = np.where(coincident[index],previous,yaw)
    return states


def staged_paths(state, target, dynamics, switches, desired, *, brake_after=None, brake_axis=0):
    """Precompute phase indices while preserving per-knot velocity arithmetic."""
    if brake_after is not None:
        return bridged_windows_v27.staged_paths(state,target,dynamics,switches,desired,
                                               brake_after=brake_after,brake_axis=brake_axis)
    desired = np.asarray(desired,float)
    switches = np.asarray(switches,int)
    if switches.ndim == 1:
        switches = np.broadcast_to(switches,(len(desired),len(switches)))
    desired = desired/np.maximum(1.,np.linalg.norm(desired,axis=-1,keepdims=True)/dynamics.vmax)
    phases = np.sum(np.arange(1,len(target))[:,None,None]>=switches[None],axis=-1)
    commands = desired[np.arange(len(desired))[None],phases]
    paths = np.empty((len(desired),len(target),5))
    paths[:,0] = state
    dt = dynamics.dt
    accel = .98*dynamics.amax*dt
    for index,command in enumerate(commands):
        old = paths[:,index]
        velocity = old[:,2:4]
        change = command-velocity
        size = np.sqrt(np.add.reduce(change*change,axis=1,keepdims=True))
        new = velocity + change/np.maximum(1.,size/accel)
        paths[:,index+1,:2] = old[:,:2]+.5*dt*(velocity+new)
        paths[:,index+1,2:4] = new
    return track_yaw_batch(paths,target,dynamics)
