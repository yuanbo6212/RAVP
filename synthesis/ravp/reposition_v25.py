"""Velocity-continuous candidates for consecutive static occlusions."""

from __future__ import annotations

import numpy as np

from ravp.flow_candidates_v6 import track_yaw_batch


VELOCITY_PROFILES = ((25.,-5.),(15.,5.),(35.,0.))


def consecutive_gap(state,forecast,boxes,altitude,margin,dt):
    """Find facing static edges between the camera and a moving target."""
    relative = forecast[-1]-forecast[0]
    axis = int(np.argmax(abs(relative)))
    crossing_axis = 1-axis
    sign = np.sign(relative[axis])
    cross_sign = np.sign(forecast[-1,crossing_axis]-state[crossing_axis])
    if not sign or not cross_sign or abs(relative[axis])<3.:
        return None
    along = sign*forecast[:,axis]
    cross = cross_sign*forecast[-1,crossing_axis]
    pitch = cross_sign*state[crossing_axis]
    edges = []
    for index,box in enumerate(boxes):
        near,far = sorted(cross_sign*box[:,crossing_axis])
        if not box[0,2]<=altitude<=box[1,2] or near<=pitch+margin or far>=cross:
            continue
        entry,exit_ = sorted(sign*box[:,axis])
        if abs(box[1,crossing_axis]-box[0,crossing_axis])<.5:
            continue
        edges.append((index,entry,exit_,near,far))
    proposals = []
    for first,_,edge,near,far in edges:
        crossings = np.flatnonzero(along>=edge)
        if not len(crossings):
            continue
        step = int(crossings[0])
        if not .75<=step*dt<=2.6:
            continue
        for second,entry,_,near2,far2 in edges:
            gap = entry-edge
            if not 2*margin<gap<=2.5 or far2<near-margin or near2>far+margin:
                continue
            if along[-1]<=entry or far-near<1.5*(far2-near2):
                continue
            proposals.append((step,first,second,float(gap)))
    if not proposals:
        return None
    step,first,second,gap = min(proposals)
    axes = np.eye(2)
    return step,first,second,gap,sign*axes[axis],cross_sign*axes[crossing_axis]


def braking_velocity(velocity,axis,limit):
    """Slow motion across the narrow dimension of the gap before the other axis."""
    change = np.empty_like(velocity)
    change[...,axis] = np.clip(velocity[...,axis],-limit,limit)
    rest = np.sqrt(np.maximum(0.,limit**2-change[...,axis]**2))
    change[...,1-axis] = np.clip(velocity[...,1-axis],-rest,rest)
    return velocity-change


def velocity_switch_paths(state,forecast,dynamics,advance,across,specs,*,terminal_step=None):
    """Accelerate toward one velocity, then turn and limit forward drift."""
    data = np.asarray(specs,float)
    switch = data[:,0]
    tilt, counter = np.deg2rad(data[:,1:]).T
    first = .98*dynamics.vmax*(np.cos(tilt[:,None])*advance+np.sin(tilt[:,None])*across)
    second = .80*dynamics.vmax*(np.cos(counter[:,None])*across+np.sin(counter[:,None])*advance)
    series = np.empty((len(data),len(forecast),5))
    series[:,0] = state
    dt = dynamics.dt
    limit = .98*dynamics.amax*dt
    axis = int(np.argmax(abs(advance)))
    for j in range(1,len(forecast)):
        previous = series[:,j-1]
        old_velocity = previous[:,2:4]
        if terminal_step is not None and j>terminal_step:
            velocity = braking_velocity(old_velocity,axis,limit)
        else:
            want = np.where((j<switch)[:,None],first,second)
            dv = want-old_velocity
            dv /= np.maximum(1.,np.linalg.norm(dv,axis=1,keepdims=True)/limit)
            velocity = old_velocity+dv
        series[:,j,:2] = previous[:,:2]+.5*dt*(previous[:,2:4]+velocity)
        series[:,j,2:4] = velocity
    track_yaw_batch(series,forecast,dynamics)
    return series


def corridor_paths(state,forecast,dynamics,entry_box,exit_box,axis,direction,specs):
    """Move toward the gap while scheduling lateral progress and braking.

    The gap-normal and crossing directions each provide a desired velocity.
    Their joint target is bounded by the same flight acceleration and speed
    constraints as a regular candidate. No instantaneous turn is issued.
    """
    specs = np.asarray(specs,float)
    cross_axis = 1-axis
    cross_direction = 1. if forecast[-1,cross_axis]>state[cross_axis] else -1.
    face_entry = entry_box[int(direction>0),axis]
    face_exit = exit_box[int(direction<0),axis]
    far_side = exit_box[int(cross_direction>0),cross_axis]
    depth,offset,cruise,brake_fraction,approach = specs.T
    cross_goal = far_side+cross_direction*depth
    gap_goal = .5*(face_entry+face_exit)+direction*offset
    paths = np.empty((len(specs),len(forecast),5))
    paths[:,0] = state
    dt = dynamics.dt
    for j in range(1,len(forecast)):
        previous = paths[:,j-1]
        gap_delta = gap_goal-previous[:,axis]
        cross_delta = cross_goal-previous[:,cross_axis]
        cross_limit = cruise*(1.-approach*np.minimum(1.,abs(gap_delta)/3.))
        cross_v = np.sign(cross_delta)*np.minimum(cross_limit,np.sqrt(1.5*dynamics.amax*abs(cross_delta)))
        gap_magnitude = np.minimum(3.*abs(gap_delta),np.sqrt(2.*brake_fraction*dynamics.amax*abs(gap_delta)))
        want = np.empty_like(previous[:,2:4])
        want[:,cross_axis] = cross_v
        want[:,axis] = np.sign(gap_delta)*gap_magnitude
        want /= np.maximum(1.,np.linalg.norm(want,axis=1,keepdims=True)/dynamics.vmax)
        dv = want-previous[:,2:4]
        dv /= np.maximum(1.,np.linalg.norm(dv,axis=1,keepdims=True)/(.98*dynamics.amax*dt))
        velocity = previous[:,2:4]+dv
        paths[:,j,:2] = previous[:,:2]+.5*dt*(previous[:,2:4]+velocity)
        paths[:,j,2:4] = velocity
    track_yaw_batch(paths,forecast,dynamics)
    return paths
