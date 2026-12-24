"""Subdivision-refined, conservative Hermite arrival bounds.

This module preserves the frozen V2 curve family, acceleration/yaw checks,
duration grid and roundoff guard. Only the speed sufficient condition changes.
The quadratic Bezier velocity controls are (v0, 3*(pf-p0)/T-v0, 0).
Each de Casteljau bisection replaces a control polygon by two child polygons
with the same union of curve segments. Every child control lies in its parent
convex hull, so the maximum child control norm is a nonincreasing upper bound
on continuous speed. Two bisections give four subsegments.

The bound can still reject feasible curves. The reference is V2 connect's
continuous analytic-extrema check, and every selected curve must still pass
that check and geometry admission. No root solving or trajectory generation
occurs in batch_arrival_times_refined.
"""
from __future__ import annotations

import math
from numbers import Integral
import time

import numpy as np

from ravp.dynamics_v2 import DynamicsConfig


def _subdivisions(value):
    if not isinstance(value, Integral) or isinstance(value, bool) or not 0 <= value <= 8:
        raise ValueError('subdivisions must be an integer between 0 and 8')
    return int(value)


def quadratic_bezier_speed_bound(control_points, subdivisions=2):
    """Return the max subdivided control norm for shape (..., 3, 2).

    ``subdivisions`` is the number of binary subdivision levels, not the final
    number of pieces. The output has the input's leading batch shape.
    """
    levels = _subdivisions(subdivisions)
    controls = np.asarray(control_points, dtype=float)
    if controls.ndim < 2 or controls.shape[-2:] != (3, 2) or not np.all(np.isfinite(controls)):
        raise ValueError('control_points must have shape (...,3,2) and finite entries')
    # The new axis indexes curve segments; the last two index controls and xy.
    controls = controls[..., None, :, :]
    for _ in range(levels):
        p0, p1, p2 = controls[..., 0, :], controls[..., 1, :], controls[..., 2, :]
        m0, m1 = .5*(p0+p1), .5*(p1+p2)
        middle = .5*(m0+m1)
        left = np.stack((p0, m0, middle), axis=-2)
        right = np.stack((middle, m1, p2), axis=-2)
        controls = np.stack((left, right), axis=-3).reshape(
            controls.shape[:-3]+(controls.shape[-3]*2, 3, 2))
    return np.max(np.linalg.norm(controls, axis=-1), axis=(-2, -1))


def batch_arrival_times_refined(state, goals_xy, goal_yaws, cfg: DynamicsConfig,
                                max_duration=6.0, min_duration=.5, subdivisions=2):
    """Return first conservative feasible grid durations, or NaN per goal.

    The signature matches V2 batch_arrival_times, with an additional optional
    subdivision count. Level zero reproduces the coarse speed convex bound.
    """
    levels = _subdivisions(subdivisions)
    state = np.asarray(state, dtype=float)
    goals = np.asarray(goals_xy, dtype=float)
    yaws = np.asarray(goal_yaws, dtype=float)
    if state.shape != (5,) or not np.all(np.isfinite(state)):
        raise ValueError('state must have shape (5,) and finite entries')
    if goals.ndim != 2 or goals.shape[1] != 2 or not np.all(np.isfinite(goals)):
        raise ValueError('goals_xy must have shape (N,2) and finite entries')
    if yaws.shape != (len(goals),) or not np.all(np.isfinite(yaws)):
        raise ValueError('goal_yaws must have shape (N,) and finite entries')
    minimum, maximum = float(min_duration), float(max_duration)
    if not math.isfinite(minimum) or not math.isfinite(maximum) or minimum <= 0 or maximum < minimum:
        raise ValueError('Require finite 0 < min_duration <= max_duration')
    first = max(1, int(math.ceil(minimum/cfg.dt-1e-10)))
    last = int(math.floor(maximum/cfg.dt+1e-10))
    result = np.full(len(goals), np.nan, dtype=float)
    if first > last or not len(goals):
        return result
    T = np.arange(first, last+1, dtype=float)*cfg.dt
    displacement = goals[:, None, :]-state[None, None, :2]
    v0 = state[None, None, 2:4]
    middle = 3.*displacement/T[None, :, None]-v0
    controls = np.stack((np.broadcast_to(v0, middle.shape), middle,
                         np.zeros_like(middle)), axis=-2)
    speed_bound = quadratic_bezier_speed_bound(controls, levels)
    a0 = 6.*displacement/T[None, :, None]**2-4.*v0/T[None, :, None]
    af = -6.*displacement/T[None, :, None]**2+2.*v0/T[None, :, None]
    acceleration_bound = np.maximum(np.linalg.norm(a0, axis=-1), np.linalg.norm(af, axis=-1))
    yaw_delta = np.arctan2(np.sin(yaws-state[4]), np.cos(yaws-state[4]))
    yaw_bound = np.abs(yaw_delta[:, None])/T[None, :]
    feasible = ((speed_bound+2e-12*np.maximum(1., speed_bound) <= cfg.vmax)
                & (acceleration_bound+2e-12*np.maximum(1., acceleration_bound) <= cfg.amax)
                & (yaw_bound+2e-12*np.maximum(1., yaw_bound) <= cfg.yaw_rate))
    exists, selected = np.any(feasible, axis=1), np.argmax(feasible, axis=1)
    result[exists] = T[selected[exists]]
    return result


def reachability_diagnostic(cfg=None, subdivisions=2):
    """Compare 48 fixed conditions; returns data without writing files.

    Eight initial velocities times six goals. Timings are descriptive local
    wall times; the exact reference constructs curves on every checked grid
    duration, so they are not timings of equivalent implementations.
    """
    from ravp.dynamics_v2 import batch_arrival_times, earliest_connection
    cfg = DynamicsConfig() if cfg is None else cfg
    velocities = np.array([[0.,0.],[1.,0.],[-1.,0.],[0.,1.],
                           [0.,-1.],[1.,1.],[-1.,1.],[1.,-1.]])
    goals = np.array([[2.,0.],[4.,0.],[8.,0.],[0.,4.],[-4.,0.],[4.,4.]])
    yaws = np.arctan2(goals[:,1], goals[:,0])
    coarse_all, refined_all, exact_all, rows = [], [], [], []
    timing = dict(coarse_ms=0., refined_ms=0., exact_reference_ms=0.)
    for velocity in velocities:
        state = np.r_[0.,0.,velocity,0.]
        start = time.perf_counter()
        coarse = batch_arrival_times(state, goals, yaws, cfg)
        timing['coarse_ms'] += (time.perf_counter()-start)*1000
        start = time.perf_counter()
        refined = batch_arrival_times_refined(state, goals, yaws, cfg, subdivisions=subdivisions)
        timing['refined_ms'] += (time.perf_counter()-start)*1000
        start = time.perf_counter()
        exact = np.array([np.nan if (r := earliest_connection(state, goal, yaw, cfg)) is None
                          else r['duration'] for goal, yaw in zip(goals, yaws)])
        timing['exact_reference_ms'] += (time.perf_counter()-start)*1000
        for goal, yaw, a, b, c in zip(goals, yaws, coarse, refined, exact):
            rows.append(dict(initial_velocity=velocity.tolist(), goal=goal.tolist(), goal_yaw=float(yaw),
                coarse_s=float(a) if np.isfinite(a) else None,
                refined_s=float(b) if np.isfinite(b) else None,
                exact_grid_s=float(c) if np.isfinite(c) else None))
        coarse_all.extend(coarse);refined_all.extend(refined);exact_all.extend(exact)
    coarse, refined, exact = map(np.asarray,(coarse_all,refined_all,exact_all))
    ef = np.isfinite(exact)
    def statistics(estimate):
        both = np.isfinite(estimate)&ef
        delay = estimate[both]-exact[both]
        return dict(feasible=int(np.isfinite(estimate).sum()),
            missed_feasible=int(np.count_nonzero(ef&(~np.isfinite(estimate)))),
            false_admissions=int(np.count_nonzero((~ef)&np.isfinite(estimate))),
            delayed_conditions=int(np.count_nonzero(delay>1e-8)),
            mean_delay_s=float(np.mean(delay)) if len(delay) else None,
            max_delay_s=float(np.max(delay)) if len(delay) else None)
    common = np.isfinite(coarse)&np.isfinite(refined)
    return dict(conditions=len(rows),subdivisions=int(subdivisions),exact_grid_feasible=int(ef.sum()),
        coarse=statistics(coarse),refined=statistics(refined),
        recovered_coarse_misses=int(np.count_nonzero((~np.isfinite(coarse))&np.isfinite(refined)&ef)),
        max_refined_minus_coarse_s=float(np.max(refined[common]-coarse[common])) if np.any(common) else None,
        timing=timing,rows=rows)


if __name__ == '__main__':
    import json
    print(json.dumps(reachability_diagnostic(), indent=2))
