"""Sufficient occlusion bounds on an outer acceleration-reachable camera box."""
from __future__ import annotations

import numpy as np

from ravp.windows_v2 import _TARGET_POINTS


def blocked_surface_bounds(state,elapsed,altitude,amax,target,boxes):
    """Return surface points blocked from the entire outer reachable box.

    Every reachable camera lies within q0+v0*t plus an XY box with half-width
    .5*amax*t^2. A ray at any fixed lambda is affine in that camera origin.
    When the whole box of ray points at one lambda lies in an obstacle,
    every admissible origin is blocked by that obstacle for the target point.
    """
    centre = np.asarray(state[:2])+elapsed*np.asarray(state[2:4])
    radius = .5*amax*elapsed**2+1e-10
    origin_lo,origin_hi = np.r_[centre-radius,altitude],np.r_[centre+radius,altitude]
    points = np.asarray(target)+_TARGET_POINTS
    # Signed linear inequalities lower <= ray_min and ray_max <= upper.
    offsets = np.r_[origin_lo,-origin_hi]
    slopes = np.concatenate((points-origin_lo,origin_hi-points),axis=1)
    rhs = np.concatenate((boxes[:,0],-boxes[:,1]),axis=1)+1e-9-offsets
    positive,negative = slopes>0,slopes<0
    values = np.zeros((len(points),len(boxes),6))
    np.divide(rhs[None],slopes[:,None],out=values,where=slopes[:,None]!=0)
    lower = np.maximum(0.,np.max(np.where(positive[:,None],values,-np.inf),axis=-1))
    upper = np.minimum(1.,np.min(np.where(negative[:,None],values,np.inf),axis=-1))
    parallel_ok = np.all((slopes[:,None]!=0)|(rhs[None]<=0.),axis=-1)
    result = []
    for point_id,valid in enumerate(parallel_ok & (lower+1e-10<upper)):
        ids = np.flatnonzero(valid)
        if len(ids):
            box_id = int(ids[0])
            result.append(dict(point_id=point_id,box_id=box_id,
                               lambda_bounds=[float(lower[point_id,box_id]),float(upper[point_id,box_id])]))
    return result


def unavoidable_blind_run(state,times,target,buses,world,amax,required):
    """Return the first certified run of `required` blind sensor frames."""
    run = []
    for j in range(1,len(times)):
        boxes = np.concatenate((world.static,np.stack((buses[j]-world.bus_half,buses[j]+world.bus_half),axis=1)))
        proof = blocked_surface_bounds(state,times[j]-times[0],world.altitude,amax,target[j],boxes)
        if len(proof)<3:
            run.clear()
            continue
        run.append(dict(index=j,time=float(times[j]),blocked_points=proof))
        if len(run)==required:
            return run
    return []
