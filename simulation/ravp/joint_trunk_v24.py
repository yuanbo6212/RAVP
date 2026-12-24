"""State-continuous common approach and observation-gated continuation scores."""
from __future__ import annotations

from dataclasses import asdict

import numpy as np

from ravp.branch_translation_v23 import PROFILES
from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.planner_v2 import Tracking
from ravp.window_chain_v22 import corner_goals


def shaped_trunks(state,forecast,dynamics,corner,specs):
    """Generate common trajectories that approach a first-view gate, then turn.

    Columns of specs are gate offsets from the corner, gate/turn step indices,
    corner offsets, exit offsets, and speed fraction. The split state is an
    output of integrating the same acceleration sequence across all hypotheses.
    """
    specs = np.asarray(specs,float)
    gate = corner_goals(corner,specs[:,0],specs[:,1])
    turn = corner_goals(corner,specs[:,4],specs[:,5])
    exit_view = corner_goals(corner,specs[:,6],specs[:,7])
    paths = np.empty((len(specs),len(forecast),5))
    paths[:,0] = state
    dt = dynamics.dt
    cruise = dynamics.vmax*specs[:,8]
    for step in range(1,len(forecast)):
        previous = paths[:,step-1]
        beyond_turn = step>specs[:,3]
        goal = np.where(beyond_turn[:,None],exit_view,
                        np.where((step>specs[:,2])[:,None],turn,gate))
        delta = goal-previous[:,:2]
        distance = np.linalg.norm(delta,axis=1)
        speed = np.where(beyond_turn,np.minimum(cruise,np.sqrt(1.5*dynamics.amax*distance)),cruise)
        desired = delta*(speed/np.maximum(distance,1e-9))[:,None]
        dv = desired-previous[:,2:4]
        dv /= np.maximum(1.,np.linalg.norm(dv,axis=1,keepdims=True)/(.98*dynamics.amax*dt))
        velocity = previous[:,2:4]+dv
        paths[:,step,:2] = previous[:,:2]+.5*dt*(previous[:,2:4]+velocity)
        paths[:,step,2:4] = velocity
    track_yaw_batch(paths,forecast,dynamics)
    return paths


def first_informative_request(targets,modes,preferred,cycle,waiting):
    """First request grid point at which position tokens could distinguish a route."""
    tokens = np.rint(targets[:,:,:2]/.25).astype(int)
    differing = [k for k in modes if not np.array_equal(targets[:,preferred],targets[:,k])]
    if not differing:
        return None
    detectable = np.flatnonzero(np.any(tokens[:,preferred,None]!=tokens[:,differing],axis=(1,2)))
    if not len(detectable):
        return None
    first = int(detectable[0])
    return max(cycle,((first+waiting+cycle-1)//cycle)*cycle)-waiting


def shaped_children(state,forecast,dynamics,axis,sign,profiles):
    """Integrate only the selected V23 primitives at a particular split."""
    lead = state[2:4].copy()
    if np.linalg.norm(lead)<1e-8:
        lead = np.array([np.cos(state[4]),np.sin(state[4])])
    lead /= np.linalg.norm(lead)
    away = np.array([-lead[1],lead[0]])
    if away[axis]*sign<0:
        away *= -1
    specs = np.array([PROFILES[i] for i in profiles])
    phi = np.deg2rad(specs[:,0,None])
    acc = dynamics.amax*specs[:,1,None]*(np.cos(phi)*lead+np.sin(phi)*away)
    stop_at = np.rint(specs[:,2]/dynamics.dt).astype(int)
    braking = specs[:,3].astype(bool)
    dt = dynamics.dt
    result = np.empty((len(profiles),len(forecast),5))
    result[:,0] = state
    for j in range(1,len(forecast)):
        before = result[:,j-1]
        v = before[:,2:4]
        brake = -v*np.minimum(1.,.98*dynamics.amax*dt/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12))
        dv = np.where((j<=stop_at)[:,None],dt*acc,np.where(braking[:,None],brake,0.))
        next_v = v+dv
        next_v /= np.maximum(1.,np.linalg.norm(next_v,axis=1,keepdims=True)/dynamics.vmax)
        result[:,j,:2] = before[:,:2]+.5*dt*(v+next_v)
        result[:,j,2:4] = next_v
    track_yaw_batch(result,forecast,dynamics)
    return result


def first_status(detected,times,initial,config):
    """Return the first confirmation and the delay measured from the first miss."""
    task = Tracking(**asdict(initial))
    episodes = int(task.lost)
    first = None
    lag = 0.
    for hit,now in zip(detected[1:],times[1:]):
        before = task.lost
        task.update(bool(hit),float(now),config)
        if task.lost and not before:
            episodes += 1
        if task.recovered:
            if first is None:
                first,lag = float(now),float(now)-task.first_miss
            task = Tracking()
        if task.failed:
            break
    if first is None and task.lost:
        lag = max(0.,float(times[-1])-task.first_miss)
    return dict(first=first,first_delay=lag,episodes=episodes,failed=task.failed,
                terminal_unconfirmed=task.misses>0 or task.lost)
