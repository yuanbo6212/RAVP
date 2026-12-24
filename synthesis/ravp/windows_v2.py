"""Vectorized geometric observation windows and swept collision checks.

Camera state layout is [x, y, vx, vy, yaw]; the camera has a fixed altitude
and installation pitch. Visibility is a deterministic geometric measurement,
not a calibrated detection or correct-identity probability.

Swept checks assume linear interpolation between the supplied position and
obstacle samples. Acceleration/attitude feasibility is the caller's task.
"""
from __future__ import annotations

import math
import numpy as np

_TARGET_POINTS = np.array([[0., 0., 0.], [.25, 0., 0.], [-.25, 0., 0.],
                           [0., 0., .5], [0., 0., -.5]])


def _array(value, last, name):
    value = np.asarray(value, dtype=float)
    if value.ndim == 0 or value.shape[-1] != last or not np.all(np.isfinite(value)):
        raise ValueError(f'{name} must have final dimension {last} and finite values')
    return value


def _static_boxes(value):
    value = np.asarray(value, dtype=float)
    if value.size == 0:
        return np.empty((0, 2, 3), dtype=float)
    if value.ndim != 3 or value.shape[1:] != (2, 3):
        raise ValueError('static_boxes must have shape (obstacles, 2, 3)')
    if not np.all(np.isfinite(value)) or np.any(value[:, 0] > value[:, 1]):
        raise ValueError('static boxes require finite lower <= upper corners')
    return value


def _dynamic(centres, half):
    if centres is None:
        if half is not None and np.asarray(half).size:
            raise ValueError('dynamic_half supplied without dynamic_centres')
        return None, np.empty((0, 3), dtype=float)
    centres = _array(centres, 3, 'dynamic_centres')
    if centres.ndim < 2:
        raise ValueError('dynamic_centres must contain an obstacle axis')
    if centres.shape[-2] == 0 and half is None:
        half = np.empty((0, 3), dtype=float)
    if half is None:
        raise ValueError('dynamic_half is required for nonempty dynamic_centres')
    half = _array(half, 3, 'dynamic_half')
    if half.ndim != 2 or half.shape[-2] != centres.shape[-2] or np.any(half < 0):
        raise ValueError('dynamic_half must be nonnegative shape (obstacles, 3)')
    return centres, half


def _positions(states, altitude):
    altitude = float(altitude)
    if not math.isfinite(altitude):
        raise ValueError('altitude must be finite')
    return np.concatenate((states[..., :2], np.full(states.shape[:-1] + (1,), altitude)), axis=-1)


def segment_aabb_intersects(a, b, lower, upper):
    """Closed 3D segment against closed AABB, with ordinary NumPy broadcasting.

    Parallel axes and zero-length segments are handled without infinities from
    division by zero. Touching a box boundary is conservatively an intersection.
    """
    a, b, lower, upper = np.broadcast_arrays(np.asarray(a, dtype=float),
                                             np.asarray(b, dtype=float),
                                             np.asarray(lower, dtype=float),
                                             np.asarray(upper, dtype=float))
    delta = b - a
    parallel = np.abs(delta) <= 1e-12
    outside_parallel = np.any(parallel & ((a < lower) | (a > upper)), axis=-1)
    divisor = np.where(parallel, 1., delta)
    u, v = (lower - a) / divisor, (upper - a) / divisor
    entry = np.max(np.where(parallel, -np.inf, np.minimum(u, v)), axis=-1)
    leave = np.min(np.where(parallel, np.inf, np.maximum(u, v)), axis=-1)
    return ~outside_parallel & (np.maximum(entry, 0.) <= np.minimum(leave, 1.))


def visible(camera_states, targets, static_boxes, dynamic_centres=None,
            dynamic_half=None, *, altitude=3., pitch=-math.pi / 6,
            hfov=math.radians(100), vfov=math.radians(80), max_range=25.):
    """Return broadcast-shaped bool observations from five target surface points.

    At least three points must lie inside the camera's angular field of view and
    range, with no intervening static or dynamic AABB. A rectangular pinhole
    frustum is evaluated in camera forward/right/up coordinates. ``pitch`` is
    an elevation angle (negative points down); no gimbal freedom is introduced.
    Positive visibility here is geometrical; identity ambiguity is not modeled.
    """
    states = _array(camera_states, 5, 'camera_states')
    targets = _array(targets, 3, 'targets')
    static = _static_boxes(static_boxes)
    centres, half = _dynamic(dynamic_centres, dynamic_half)
    if not (0 < hfov < math.pi and 0 < vfov < math.pi and
            max_range > 0 and math.isfinite(max_range) and math.isfinite(pitch)):
        raise ValueError('finite valid field of view, pitch and range required')
    shape = np.broadcast_shapes(states.shape[:-1], targets.shape[:-1],
                                () if centres is None else centres.shape[:-2])
    states = np.broadcast_to(states, shape + (5,))
    targets = np.broadcast_to(targets, shape + (3,))
    origins = _positions(states, altitude)[..., None, :]
    endpoints = targets[..., None, :] + _TARGET_POINTS
    rays = endpoints - origins
    cos_yaw, sin_yaw = np.cos(states[..., None, 4]), np.sin(states[..., None, 4])
    horizontal_forward = cos_yaw * rays[..., 0] + sin_yaw * rays[..., 1]
    forward = math.cos(pitch) * horizontal_forward + math.sin(pitch) * rays[..., 2]
    right = -sin_yaw * rays[..., 0] + cos_yaw * rays[..., 1]
    up = -math.sin(pitch) * horizontal_forward + math.cos(pitch) * rays[..., 2]
    in_view = ((forward > 1e-10) &
               (np.abs(right) <= forward * math.tan(hfov / 2) + 1e-12) &
               (np.abs(up) <= forward * math.tan(vfov / 2) + 1e-12) &
               (np.linalg.norm(rays, axis=-1) <= max_range + 1e-12) &
               (np.linalg.norm(rays, axis=-1) > 1e-10))
    if len(static):
        blocked = segment_aabb_intersects(origins[..., None, :], endpoints[..., None, :],
                                          static[:, 0], static[:, 1]).any(axis=-1)
        in_view &= ~blocked
    if centres is not None and centres.shape[-2]:
        centres = np.broadcast_to(centres, shape + centres.shape[-2:])
        lower, upper = centres - half, centres + half
        blocked = segment_aabb_intersects(origins[..., None, :], endpoints[..., None, :],
                                          lower[..., None, :, :], upper[..., None, :, :]).any(axis=-1)
        in_view &= ~blocked
    return np.count_nonzero(in_view, axis=-1) >= 3


def collision_free(camera_states, static_boxes, dynamic_centres=None,
                   dynamic_half=None, *, altitude=3., margin=.35):
    """Point-sample safety after conservative AABB inflation by ``margin``."""
    states = _array(camera_states, 5, 'camera_states')
    static = _static_boxes(static_boxes)
    centres, half = _dynamic(dynamic_centres, dynamic_half)
    if not math.isfinite(margin) or margin < 0:
        raise ValueError('margin must be finite and nonnegative')
    shape = np.broadcast_shapes(states.shape[:-1],
                                () if centres is None else centres.shape[:-2])
    states = np.broadcast_to(states, shape + (5,))
    point = _positions(states, altitude)[..., None, :]
    safe = np.ones(shape, dtype=bool)
    if len(static):
        inside = np.all((point >= static[:, 0] - margin) &
                        (point <= static[:, 1] + margin), axis=-1)
        safe &= ~inside.any(axis=-1)
    if centres is not None and centres.shape[-2]:
        centres = np.broadcast_to(centres, shape + centres.shape[-2:])
        inside = np.all((point >= centres - half - margin) &
                        (point <= centres + half + margin), axis=-1)
        safe &= ~inside.any(axis=-1)
    return safe


def safe_segments(camera_states, centres_at_samples=None, static_boxes=(),
                  dynamic_half=None, *, altitude=3., margin=.35):
    """Return one bool per trajectory, checking every swept segment exactly.

    State shape is ``(..., T, 5)``; dynamic centres are ``(..., T, O, 3)``.
    Batch axes can broadcast. A time axis of length one for obstacles means
    constant position. Dynamic collision is checked in relative coordinates,
    so an obstacle crossing a stationary camera between samples is detected.
    A single-state trajectory is checked at that state; empty trajectories fail.
    """
    states = _array(camera_states, 5, 'camera_states')
    if states.ndim < 2 or states.shape[-2] == 0:
        raise ValueError('camera_states must contain a nonempty trajectory axis')
    static = _static_boxes(static_boxes)
    centres, half = _dynamic(centres_at_samples, dynamic_half)
    if centres is not None and centres.ndim < 3:
        raise ValueError('trajectory dynamic centres require time and obstacle axes')
    T = states.shape[-2]
    if centres is not None and centres.shape[-3] not in (1, T):
        raise ValueError('dynamic centre time axis must match states or have length one')
    batch = np.broadcast_shapes(states.shape[:-2],
                                () if centres is None else centres.shape[:-3])
    states = np.broadcast_to(states, batch + (T, 5))
    if centres is not None:
        centres = np.broadcast_to(centres, batch + (T,) + centres.shape[-2:])
    safe = np.all(collision_free(states, static, centres, half if centres is not None else None,
                                 altitude=altitude, margin=margin), axis=-1)
    if T == 1:
        return safe
    positions = _positions(states, altitude)
    a, b = positions[..., :-1, None, :], positions[..., 1:, None, :]
    if len(static):
        hits = segment_aabb_intersects(a, b, static[:, 0] - margin, static[:, 1] + margin)
        safe &= ~np.any(hits, axis=(-2, -1))
    if centres is not None and centres.shape[-2]:
        relative_a = a - centres[..., :-1, :, :]
        relative_b = b - centres[..., 1:, :, :]
        hits = segment_aabb_intersects(relative_a, relative_b, -half - margin, half + margin)
        safe &= ~np.any(hits, axis=(-2, -1))
    return safe


def swept_safe(camera_states, times, static_boxes, dynamic_prediction=None,
               dynamic_half=None, *, altitude=3., margin=.35):
    """Time-aware convenience wrapper; prediction callable returns centre samples."""
    states = _array(camera_states, 5, 'camera_states')
    times = np.asarray(times, dtype=float)
    if (states.ndim < 2 or times.ndim != 1 or times.size != states.shape[-2] or
            times.size == 0 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0)):
        raise ValueError('times must be finite, strictly increasing and match trajectory length')
    centres = dynamic_prediction(times) if callable(dynamic_prediction) else dynamic_prediction
    return safe_segments(states, centres, static_boxes, dynamic_half,
                         altitude=altitude, margin=margin)


def extract_windows(visibility, dt=.1, min_dwell=.2, start_time=0.):
    """Extract maximal [open, close) runs, with each bool lasting ``dt`` seconds.

    A false sample always separates windows. Runs shorter than min_dwell are
    removed, rather than bridged across an occlusion. This function makes no
    claim about visibility between the input samples.
    """
    values = np.asarray(visibility, dtype=bool)
    if values.ndim != 1:
        raise ValueError('visibility must be one-dimensional')
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(min_dwell) or min_dwell < 0:
        raise ValueError('dt must be positive; min_dwell must be nonnegative')
    if not math.isfinite(start_time):
        raise ValueError('start_time must be finite')
    changes = np.diff(np.r_[False, values, False].astype(np.int8))
    starts, stops = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    return [(float(start_time + lo * dt), float(start_time + hi * dt))
            for lo, hi in zip(starts, stops) if (hi - lo) * dt + 1e-12 >= min_dwell]
