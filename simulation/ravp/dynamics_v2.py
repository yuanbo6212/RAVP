"""Continuous double-integrator translation and rate-bounded body yaw.

State is ``[x, y, vx, vy, yaw]``.  Height belongs to the geometry model.
For duration T, the cubic Hermite connection has final velocity zero:

    p(u) = p0 + T*v0*u + b2*u**2 + b3*u**3,  0 <= u <= 1,
    b2 = 3*(pf-p0) - 2*T*v0,
    b3 = -2*(pf-p0) + T*v0.

Writing v(u)=A+B*u+C*u**2, continuous speed extrema occur at the endpoints
or real roots in [0,1] of
``A.B + (B.B + 2*A.C)*u + 3*B.C*u**2 + 2*C.C*u**3``.
Acceleration is affine in u, so its Euclidean norm is maximized at one of
the endpoints.  These analytic critical points, rather than just sampled
states, determine feasibility.  All arithmetic is floating point; a tiny
outward guard conservatively rejects numerically ambiguous boundaries.
No velocity, acceleration or yaw-rate clipping is performed.

Yaw follows the shortest angular displacement with constant rate.  It stays
unwrapped relative to the supplied initial yaw, preserving state continuity.
``accel[i]`` is the mean continuous acceleration over sampling interval i
(also its midpoint value).  It exactly integrates to the velocity change;
the position samples are from the cubic, not a constant-acceleration Euler
approximation.  Jerk continuity between successive connections is not imposed.

``energy`` is the exact translational integral integral_0^T ||a(t)||**2 dt,
in m^2/s^3.  ``path_m`` numerically integrates ||v(t)|| using 48-point
Gauss-Legendre quadrature; it is a motion cost, not a feasibility certificate.
The connector checks dynamics only.  Geometry must check the whole curve.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class DynamicsConfig:
    dt: float = .1
    vmax: float = 3.
    amax: float = 1.5
    yaw_rate: float = math.pi / 3

    def __post_init__(self):
        for name in ("dt", "vmax", "amax", "yaw_rate"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)


@lru_cache(maxsize=128)
def _sample_basis(steps: int):
    u = np.arange(steps + 1, dtype=float) / steps
    mid = (np.arange(steps, dtype=float) + .5) / steps
    for array in (u, mid):
        array.flags.writeable = False
    return u, mid


@lru_cache(maxsize=1)
def _quadrature():
    u, weights = np.polynomial.legendre.leggauss(48)
    u, weights = (u + 1.) / 2., weights / 2.
    u.flags.writeable = False
    weights.flags.writeable = False
    return u, weights


def _vector(value, length: int, name: str):
    array = np.asarray(value, dtype=float)
    if array.shape != (length,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must have shape ({length},) and finite entries")
    return array


def _speed_extrema(A, B, C):
    polynomial = np.array([2.*np.dot(C, C), 3.*np.dot(B, C),
                           np.dot(B, B) + 2.*np.dot(A, C), np.dot(A, B)])
    # Exact leading zeros only: removing a small genuine coefficient could
    # omit an extremum.  np.roots accepts the remaining degree <= 3.
    nonzero = np.flatnonzero(polynomial)
    candidates = [0., 1.]
    if len(nonzero):
        coefficients = polynomial[nonzero[0]:]
        if len(coefficients) > 1:
            for root in np.roots(coefficients):
                if abs(root.imag) <= 1e-8 and -1e-10 <= root.real <= 1.+1e-10:
                    candidates.append(min(1., max(0., float(root.real))))
    u = np.asarray(candidates)
    speeds = np.linalg.norm(A[None] + u[:, None]*B + u[:, None]**2*C, axis=1)
    return float(np.max(speeds))


def _within_limit(peak: float, limit: float):
    # Conservative roundoff guard, rather than clipping an infeasible curve.
    return peak + 2e-12*max(1., peak) <= limit


def connect(state, goal_xy, goal_yaw, duration, cfg: DynamicsConfig):
    """Build a rest-at-goal cubic, retaining infeasible records for inspection.

    ``duration`` must be a positive integer multiple of ``cfg.dt``.  Invalid
    numeric/shape inputs raise ValueError; dynamic limit violations return a
    record with ``valid=False`` and the original, unclipped curve.
    """
    state = _vector(state, 5, "state")
    goal = _vector(goal_xy, 2, "goal_xy")
    duration, goal_yaw = float(duration), float(goal_yaw)
    if not math.isfinite(duration) or duration <= 0 or not math.isfinite(goal_yaw):
        raise ValueError("duration must be positive and goal_yaw must be finite")
    steps = int(round(duration / cfg.dt))
    if steps < 1 or not math.isclose(duration / cfg.dt, steps, rel_tol=0., abs_tol=1e-8):
        raise ValueError("duration must be an integer multiple of cfg.dt")
    T = steps * cfg.dt
    p0, v0 = state[:2], state[2:4]
    delta = goal - p0
    b2, b3 = 3.*delta - 2.*T*v0, -2.*delta + T*v0
    A, B, C = v0, 2.*b2/T, 3.*b3/T
    peak_speed = _speed_extrema(A, B, C)
    peak_accel = float(max(np.linalg.norm(B/T), np.linalg.norm((B+2.*C)/T)))
    yaw_delta = math.atan2(math.sin(goal_yaw-state[4]), math.cos(goal_yaw-state[4]))
    yaw_rate = abs(yaw_delta) / T
    valid = (_within_limit(peak_speed, cfg.vmax)
             and _within_limit(peak_accel, cfg.amax)
             and _within_limit(yaw_rate, cfg.yaw_rate))
    u, mid = _sample_basis(steps)
    states = np.empty((steps+1, 5), dtype=float)
    states[:, :2] = p0 + (T*v0)[None]*u[:, None] + b2*u[:, None]**2 + b3*u[:, None]**3
    states[:, 2:4] = A + B*u[:, None] + C*u[:, None]**2
    states[:, 4] = state[4] + yaw_delta*u
    # Exact boundary values avoid cancellation drift in downstream replanning.
    states[0] = state
    states[-1, :2] = goal
    states[-1, 2:4] = 0.
    accel = (B[None] + 2.*C*mid[:, None]) / T
    quad_u, quad_weights = _quadrature()
    quad_speed = np.linalg.norm(A + B*quad_u[:, None] + C*quad_u[:, None]**2, axis=1)
    path = float(T * np.dot(quad_weights, quad_speed))
    energy = float((np.dot(B, B) + 2.*np.dot(B, C) + (4./3.)*np.dot(C, C))/T)
    # Analytic integral is nonnegative; tolerate roundoff cancellation only.
    if energy < -1e-10:
        raise ArithmeticError("Negative acceleration energy from numeric cancellation")
    return dict(states=states, accel=accel, valid=bool(valid), duration=float(T),
                path_m=path, energy=max(0., energy), max_speed=peak_speed,
                max_accel=peak_accel, max_yaw_rate=float(yaw_rate), dt=float(cfg.dt))


def earliest_connection(state, goal_xy, goal_yaw, cfg: DynamicsConfig,
                        max_duration=6.0, min_duration=.5):
    """Return the first feasible sampled-duration cubic, or None.

    Durations are tested in cfg.dt increments within the supplied interval.
    This is optimal only in that ordered cubic family, not continuous-time
    minimum-time control and not minimum-time obstacle avoidance.
    """
    _vector(state, 5, "state")
    _vector(goal_xy, 2, "goal_xy")
    minimum, maximum = float(min_duration), float(max_duration)
    if not math.isfinite(minimum) or not math.isfinite(maximum) or minimum <= 0 or maximum < minimum:
        raise ValueError("Require finite 0 < min_duration <= max_duration")
    first = max(1, int(math.ceil(minimum/cfg.dt - 1e-10)))
    last = int(math.floor(maximum/cfg.dt + 1e-10))
    for steps in range(first, last+1):
        record = connect(state, goal_xy, goal_yaw, steps*cfg.dt, cfg)
        if record['valid']:
            return record
    return None


def batch_arrival_times(state, goals_xy, goal_yaws, cfg: DynamicsConfig,
                        max_duration=6.0, min_duration=.5):
    """Return conservative grid durations, NaN when none passes the bounds.

    A cubic position curve has quadratic Bezier velocity control points
    ``(v0, 3*(pf-p0)/T-v0, 0)``.  Their maximum norm bounds continuous speed.
    This sufficient condition can reject feasible curves; consequently these
    durations are not claimed to be the earliest even in the cubic family.
    This function does not generate trajectories, solve polynomial roots or
    call connect. Use it before ranking candidates, then construct and check
    only selected trajectories. Use earliest_connection for a less
    conservative reference audit of this cubic family.
    """
    state = _vector(state, 5, "state")
    goals = np.asarray(goals_xy, dtype=float)
    yaws = np.asarray(goal_yaws, dtype=float)
    if goals.ndim != 2 or goals.shape[1] != 2 or not np.all(np.isfinite(goals)):
        raise ValueError("goals_xy must have shape (N,2) and finite entries")
    if yaws.shape != (len(goals),) or not np.all(np.isfinite(yaws)):
        raise ValueError("goal_yaws must have shape (N,) and finite entries")
    minimum, maximum = float(min_duration), float(max_duration)
    if not math.isfinite(minimum) or not math.isfinite(maximum) or minimum <= 0 or maximum < minimum:
        raise ValueError("Require finite 0 < min_duration <= max_duration")
    first = max(1, int(math.ceil(minimum/cfg.dt - 1e-10)))
    last = int(math.floor(maximum/cfg.dt + 1e-10))
    result = np.full(len(goals), np.nan, dtype=float)
    if first > last or not len(goals):
        return result
    T = np.arange(first, last+1, dtype=float)*cfg.dt
    displacement = goals[:, None, :]-state[None, None, :2]
    v0 = state[None, None, 2:4]
    velocity_control = 3.*displacement/T[None, :, None]-v0
    speed_bound = np.maximum(np.linalg.norm(velocity_control, axis=-1),
                             float(np.linalg.norm(state[2:4])))
    a0 = 6.*displacement/T[None, :, None]**2 - 4.*v0/T[None, :, None]
    af = -6.*displacement/T[None, :, None]**2 + 2.*v0/T[None, :, None]
    acceleration_bound = np.maximum(np.linalg.norm(a0, axis=-1), np.linalg.norm(af, axis=-1))
    yaw_delta = np.arctan2(np.sin(yaws-state[4]), np.cos(yaws-state[4]))
    yaw_bound = np.abs(yaw_delta[:, None])/T[None, :]
    feasible = ((speed_bound+2e-12*np.maximum(1., speed_bound) <= cfg.vmax)
                & (acceleration_bound+2e-12*np.maximum(1., acceleration_bound) <= cfg.amax)
                & (yaw_bound+2e-12*np.maximum(1., yaw_bound) <= cfg.yaw_rate))
    exists, selected = np.any(feasible, axis=1), np.argmax(feasible, axis=1)
    result[exists] = T[selected[exists]]
    return result


def batch_connections(state, goals_xy, goal_yaws, cfg: DynamicsConfig,
                      max_duration=6.0, min_duration=.5):
    """Conservative batch arrivals followed by one exact connect per goal.

    Returned durations and candidate selection match batch_arrival_times.
    Use batch_arrival_times directly if ranking should precede the expense of
    constructing trajectories and checking their analytic extrema.
    """
    arrivals = batch_arrival_times(state, goals_xy, goal_yaws, cfg,
                                   max_duration=max_duration, min_duration=min_duration)
    goals, yaws = np.asarray(goals_xy, dtype=float), np.asarray(goal_yaws, dtype=float)
    result = []
    for i in range(len(goals)):
        if not np.isfinite(arrivals[i]):
            result.append(None)
            continue
        record = connect(state, goals[i], yaws[i], arrivals[i], cfg)
        # The convex bound is sufficient. Keep an explicit final check so
        # arithmetic changes cannot silently admit an invalid trajectory.
        if record['valid']:
            record['duration_search'] = 'conservative_bezier_grid'
            result.append(record)
        else:
            result.append(None)
    return result


def make_prefix(state, accel, yaw_rate, duration, cfg: DynamicsConfig):
    """Build a constant-acceleration prefix with its true terminal velocity.

    The return schema matches connect, but terminal velocity is not forced to
    zero.  This is appropriate for executing the first part of a plan and
    replanning from the resulting moving state.
    """
    state, acceleration = _vector(state, 5, 'state'), _vector(accel, 2, 'accel')
    duration, omega = float(duration), float(yaw_rate)
    if not math.isfinite(duration) or duration <= 0 or not math.isfinite(omega):
        raise ValueError('duration must be positive and yaw_rate must be finite')
    steps = int(round(duration/cfg.dt))
    if steps < 1 or not math.isclose(duration/cfg.dt, steps, rel_tol=0., abs_tol=1e-8):
        raise ValueError('duration must be an integer multiple of cfg.dt')
    T = steps*cfg.dt
    times = np.arange(steps+1)*cfg.dt
    states = np.empty((steps+1, 5), dtype=float)
    states[:, :2] = state[:2]+state[2:4]*times[:, None]+.5*acceleration*times[:, None]**2
    states[:, 2:4] = state[2:4]+acceleration*times[:, None]
    states[:, 4] = state[4]+omega*times
    speed_peak = float(max(np.linalg.norm(states[0, 2:4]), np.linalg.norm(states[-1, 2:4])))
    acceleration_peak = float(np.linalg.norm(acceleration))
    valid = (_within_limit(speed_peak, cfg.vmax) and _within_limit(acceleration_peak, cfg.amax)
             and _within_limit(abs(omega), cfg.yaw_rate))
    u, weights = _quadrature()
    speed = np.linalg.norm(state[2:4]+acceleration*(T*u[:, None]), axis=1)
    return dict(states=states, accel=np.broadcast_to(acceleration, (steps,2)).copy(),
                valid=bool(valid), duration=float(T), path_m=float(T*np.dot(weights,speed)),
                energy=float(np.dot(acceleration,acceleration)*T), max_speed=speed_peak,
                max_accel=acceleration_peak, max_yaw_rate=abs(omega), dt=cfg.dt)


def advance(record, nsteps):
    """Return a copy of the exact state after nsteps of a feasible connection."""
    if not record['valid']:
        raise ValueError("Cannot advance an infeasible connection")
    if not isinstance(nsteps, Integral):
        raise TypeError("nsteps must be an integer")
    if nsteps < 0 or nsteps >= len(record['states']):
        raise IndexError("nsteps lies outside the connection")
    return np.asarray(record['states'][nsteps], dtype=float).copy()


def position_lower_bound(distance, vmax):
    """Necessary time lower bound distance/vmax; ignores acceleration and yaw."""
    distance, vmax = float(distance), float(vmax)
    if not math.isfinite(distance) or distance < 0 or not math.isfinite(vmax) or vmax <= 0:
        raise ValueError("Require finite distance >= 0 and vmax > 0")
    return distance/vmax
