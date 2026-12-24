"""Delayed observation splits and bounded translational continuation profiles."""
from __future__ import annotations

from dataclasses import asdict

import numpy as np

from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.planner_recovery_resume_v21 import tracking_profile
from ravp.planner_v2 import Tracking
from ravp.window_chain_task_fast_v22 import evaluate_small_batch
from ravp.windows_v2 import safe_segments


# Angle from the incoming motion, acceleration fraction, phase length, braking.
PROFILES = ((15,.98,1.8,False),(15,.66,1.8,False),(30,.34,1.5,False),
            (150,.98,2.1,True),(135,.98,2.0,True),(0,.0,1.0,False))


def motion_group(targets,mode,modes):
    """Modes with the same predicted target motion may differ in occluders."""
    return tuple(k for k in modes if np.array_equal(targets[:,k],targets[:,mode]))


def continuations(state,target,dynamics,side_axis,side_sign,count):
    """A turn/coast and an outward-braking family at the same release state."""
    profiles = PROFILES[:count]
    lead = state[2:4].copy()
    if np.linalg.norm(lead)<1e-8:
        lead = np.array([np.cos(state[4]),np.sin(state[4])])
    lead /= np.linalg.norm(lead)
    outward = np.array([-lead[1],lead[0]])
    if outward[side_axis]*side_sign<0:
        outward *= -1
    spec = np.asarray(profiles)
    angles = np.deg2rad(spec[:,0,None])
    accelerations = dynamics.amax*spec[:,1,None]*(np.cos(angles)*lead+np.sin(angles)*outward)
    duration = np.rint(spec[:,2]/dynamics.dt).astype(int)
    brake = spec[:,3].astype(bool)
    dt = dynamics.dt
    result = np.empty((len(profiles),len(target),5))
    result[:,0] = state
    for step in range(1,len(target)):
        old = result[:,step-1]
        v = old[:,2:4]
        speed = np.linalg.norm(v,axis=1,keepdims=True)
        stop = -v*np.minimum(1.,(.98*dynamics.amax*dt)/np.maximum(speed,1e-12))
        delta = np.where((step<=duration)[:,None],dt*accelerations,np.where(brake[:,None],stop,0.))
        new = v+delta
        new /= np.maximum(1.,np.linalg.norm(new,axis=1,keepdims=True)/dynamics.vmax)
        result[:,step,:2] = old[:,:2]+.5*(v+new)*dt
        result[:,step,2:4] = new
    track_yaw_batch(result,target,dynamics)
    return result


def delayed_splits(world,path,times,modes,preferred,cycle,wait):
    """Compare complete token histories at request snapshots, prior to release."""
    tokens,detected,_ = world.observation_tokens(path,times)
    targets,_ = world.predict(times)
    preferred_group = motion_group(targets,preferred,modes)
    first = {}
    for step in range(cycle,len(path)-1,cycle):
        request = step-wait
        histories = {}
        for mode in modes:
            history = tokens[mode][:request+1]
            histories.setdefault(history,[]).append(mode)
        for group in histories.values():
            if set(group).intersection(preferred_group):
                continue
            if any(k in first for k in group):
                continue
            # Bus evidence alone cannot partition the preferred target direction.
            for k in group:
                first[k] = (step,tuple(group))
    return detected,sorted(set(first.values()))


def tracking_at(initial,observations,times,config):
    task = Tracking(**asdict(initial))
    for seen,t in zip(observations[1:],times[1:]):
        task.update(bool(seen),float(t),config)
        if task.recovered:
            task = Tracking()
    return task


def motion_cost(path,dt):
    return float(.01*np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1).sum()+
                 .002*(np.diff(path[:,2:4],axis=0)**2).sum()/dt)


def choose_continuation(world,state,times,modes,initial,config,dynamics,side_axis,side_sign,count):
    targets,buses = world.predict(times)
    prior = world.weights[list(modes)]
    prior = prior/prior.sum()
    mean = np.average(targets[:,modes,:2],axis=1,weights=prior)
    bank = continuations(state,mean,dynamics,side_axis,side_sign,count)
    margin = config.margin+(dynamics.amax+world.bus_amax)*dynamics.dt**2/8
    safe = safe_segments(bank[:,None],buses[:,modes].transpose(1,0,2,3)[None],
                         world.static,world.bus_half,altitude=world.altitude,margin=margin).all(axis=1)
    ids = np.flatnonzero(safe)
    if not len(ids):
        return None
    detection = world.camera(bank[ids,:,None],targets[None,:,modes],buses[None,:,modes])
    events = evaluate_small_batch(detection,times,list(initial),config)
    end = int(np.searchsorted(times,config.episode_s+1e-8,side='right'))
    ranked = []
    for j,index in enumerate(ids):
        profiles = [tracking_profile(detection[j,:end,k],times[:end],task,config)
                    for k,task in enumerate(initial)]
        failed = float(events['failure'][j]@prior)
        renewed_loss = sum(w*(p['second'] is not None) for w,p in zip(prior,profiles))
        loss = float(events['loss_seconds'][j]@prior)
        rank = (failed,renewed_loss,loss+motion_cost(bank[index,:end],config.dt),int(index))
        ranked.append((rank,bank[index],detection[j]))
    rank,path,det = min(ranked,key=lambda row:row[0])
    return dict(states=path,detections=det,profile=rank[-1],failure=rank[0],loss_motion=rank[2])
