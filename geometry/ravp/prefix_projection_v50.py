"""A necessary single-continuation certificate from the first delayed state."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from ravp.near_handover_screen_v48 import AXIS_FACETS, _SparseTail


_EPS = 1.e-6


def lower_path_status(times, cut, optics, schedules, obstacles, dynamics, initial, *, directions=AXIS_FACETS):
    """Drop the upper suffix and the static boxes while retaining the incoming state."""
    if len(times)<2 or not 0<cut<len(times)-1:
        return None
    frames,preview = optics[0]
    terminal,lower_view = optics[1]
    frames = np.asarray(frames,dtype=int)
    keep = frames<=cut
    combined_steps = np.r_[frames[keep],np.asarray(terminal,dtype=int)]
    combined_view = [p for flag,p in zip(keep,preview,strict=True) if flag]+list(lower_view)
    model = _SparseTail(len(times),len(times)-1,dynamics,directions)
    centres,half = obstacles
    # The lower physical suffix has the upper face choices only before the split.
    faces = np.concatenate((schedules[0,:2,:2*cut],schedules[1,:2,2*cut:]),axis=-1)
    two = np.broadcast_to(faces,(2,*faces.shape))
    program = model.assemble([(combined_steps,combined_view),([],[])],schedules=two,
                             obstacles=(centres[:,:2],half[:2]))
    bounds = program.bounds.copy()
    bounds[:-1] += (-_EPS,_EPS)
    bounds[-1] = 0.
    bounds[:4,0] = np.maximum(bounds[:4,0],initial)
    bounds[:4,1] = np.minimum(bounds[:4,1],initial)
    if np.any(bounds[:,0]>bounds[:,1]):
        return 2
    result = linprog(np.zeros(model.size),A_ub=program.limit,b_ub=program.limit_rhs+_EPS,
                     A_eq=program.equal,b_eq=program.equal_rhs,bounds=bounds,method='highs-ds')
    return int(result.status)
