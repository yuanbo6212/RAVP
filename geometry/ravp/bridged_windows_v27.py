"""Continuous flight with several observation-guided velocity phases."""
from __future__ import annotations

import numpy as np

from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.reposition_v25 import braking_velocity


def staged_paths(state, target, dynamics, switches, desired, *, brake_after=None, brake_axis=0):
    """Integrate bounded velocity intents from the identical release state."""
    desired = np.asarray(desired, float)
    switches = np.asarray(switches, int)
    if switches.ndim==1:
        switches = np.broadcast_to(switches,(len(desired),len(switches)))
    desired = desired/np.maximum(1.,np.linalg.norm(desired,axis=-1,keepdims=True)/dynamics.vmax)
    paths = np.empty((len(desired),len(target),5))
    paths[:,0] = state
    step = dynamics.dt
    accel = .98*dynamics.amax*step
    rows = np.arange(len(paths))
    for j in range(1,len(target)):
        old = paths[:,j-1]
        v = old[:,2:4]
        phase = (j>=switches).sum(axis=1)
        if brake_after is not None and j>brake_after:
            new = braking_velocity(v,brake_axis,accel)
        else:
            change = desired[rows,phase]-v
            new = v+change/np.maximum(1.,np.linalg.norm(change,axis=-1,keepdims=True)/accel)
        paths[:,j,:2] = old[:,:2]+.5*step*(v+new)
        paths[:,j,2:4] = new
    track_yaw_batch(paths,target,dynamics)
    return paths
