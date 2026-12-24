"""Two-window motion primitives with state-continuous velocity changes."""
from __future__ import annotations

import numpy as np
from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.reposition_v25 import braking_velocity


def velocity_paths(state, aim, dynamics, specs, *, end=None):
    """Specs contain switch tick and two xy velocity vectors in metres/second."""
    specs = np.asarray(specs, float)
    output = np.empty((len(specs), len(aim), 5))
    output[:, 0] = state
    dt = dynamics.dt
    limit = .98*dynamics.amax*dt
    axis = int(np.argmax(abs(specs[0, 1:3])))
    for j in range(1, len(aim)):
        previous = output[:, j-1]
        velocity = previous[:, 2:4]
        if end is not None and j > end:
            new = braking_velocity(velocity, axis, limit)
        else:
            desired = np.where((j < specs[:, :1]), specs[:, 1:3], specs[:, 3:5])
            dv = desired-velocity
            new = velocity+dv/np.maximum(1., np.linalg.norm(dv,axis=1,keepdims=True)/limit)
        output[:,j,:2] = previous[:,:2]+.5*dt*(velocity+new)
        output[:,j,2:4] = new
    track_yaw_batch(output,aim,dynamics)
    return output


def intent_bank(turns, directions=24, fractions=(.65,.98), vmax=3.):
    angles = 2*np.pi*np.arange(directions)/directions
    heading = np.column_stack((np.cos(angles),np.sin(angles)))
    velocities = (heading[:,None]*np.asarray(fractions)[None,:,None]*vmax).reshape(-1,2)
    velocities = np.vstack((velocities,[0.,0.]))
    n = len(velocities)
    return np.column_stack((np.repeat(turns,n*n),
        np.tile(np.repeat(velocities,n,axis=0),(len(turns),1)),
        np.tile(velocities,(len(turns)*n,1))))
