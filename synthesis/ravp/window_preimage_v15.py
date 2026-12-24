"""Analytic five-point line-of-sight preimages for fixed camera x and z.

A ray is ``q + lambda * (target_point-q)``, lambda in [0,1]. The x/z
box slabs first restrict lambda to [l,r]. For lambda < 1, its y slab
blocks camera ordinates in
``[(box_y_lo-lambda*point_y)/(1-lambda),
   (box_y_hi-lambda*point_y)/(1-lambda)]``.
Each endpoint is monotone in lambda, so their endpoint extrema give the
whole blocked y projection. The lambda=1 endpoint is handled separately.

Intervals describe open interiors; finite endpoints are retained as closure
coordinates for subsequent five-point camera admission. Isolated visible
points are omitted. A blocked isolated point keeps adjacent intervals split.
The preimage includes LOS only; camera frustum, range, trajectory dynamics and
path collision constraints are applied by the caller.
"""
from __future__ import annotations

import math
import numpy as np

from ravp.windows_v2 import _TARGET_POINTS


def _bounds(value, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (2,) or np.isnan(result).any() or result[0] > result[1]:
        raise ValueError(f'{name} must be an ordered pair without NaN')
    return float(result[0]), float(result[1])


def _boxes(value):
    value = np.asarray(value, dtype=float)
    if value.size == 0:
        return np.empty((0, 2, 3))
    if (value.ndim != 3 or value.shape[1:] != (2, 3) or np.isnan(value).any()
            or np.any(value[:, 0] > value[:, 1])):
        raise ValueError('boxes must have ordered shape (N,2,3) without NaN')
    return value


def _union(intervals, *, merge_touching):
    output = []
    for lo, hi in sorted(intervals):
        if output and (lo <= output[-1][1] if merge_touching else lo < output[-1][1]):
            output[-1] = (output[-1][0], max(output[-1][1], hi))
        else:
            output.append((lo, hi))
    return output


def _box_shadow(x, altitude, point, box):
    """Closed camera-y shadow of one box for one target surface point."""
    left, right = 0., 1.
    for origin, end, lo, hi in ((x, point[0], box[0, 0], box[1, 0]),
                                (altitude, point[2], box[0, 2], box[1, 2])):
        delta = end-origin
        if delta == 0.:
            if origin < lo or origin > hi:
                return None
        else:
            a, b = (lo-origin)/delta, (hi-origin)/delta
            left, right = max(left, min(a, b)), min(right, max(a, b))
            if left > right:
                return None
    y_lo, y_hi, point_y = box[0, 1], box[1, 1], point[1]
    if right == 1.:
        # Touching a target point at lambda=1 blocks its ray from every q.
        if y_lo <= point_y <= y_hi:
            return -math.inf, math.inf
        if left == 1.:
            return None
        if point_y < y_lo:
            return float((y_lo-left*point_y)/(1-left)), math.inf
        return -math.inf, float((y_hi-left*point_y)/(1-left))
    lower = [(y_lo-value*point_y)/(1-value) for value in (left, right)]
    upper = [(y_hi-value*point_y)/(1-value) for value in (left, right)]
    return float(min(lower)), float(max(upper))


def _surface_shadows(x, altitude, target, boxes):
    shadows = []
    for point in target + _TARGET_POINTS:
        intervals = [_box_shadow(x, altitude, point, box) for box in boxes]
        shadows.append(_union([row for row in intervals if row is not None], merge_touching=True))
    return shadows


def _clear_at(shadows, value):
    return sum(not any(lo <= value <= hi for lo, hi in blocked) for blocked in shadows) >= 3


def los_intervals_xy(x, altitude, target, boxes, y_bounds):
    """Ordered y intervals with at least three of five unobstructed LOS rays.

    ``target`` is the XYZ centre. ``boxes`` contains snapshot static and
    dynamic closed AABBs. Infinite y bounds (and AABB slab bounds) are allowed;
    camera x/z and target coordinates must be finite. No spatial grid is used.
    Returned intervals have positive width, and every open interior is clear.
    A camera inside/on an obstacle and target endpoint contact are included in
    ray intersection, consistently with the closed-segment visibility model.
    """
    x, altitude = float(x), float(altitude)
    target = np.asarray(target, dtype=float)
    if not math.isfinite(x) or not math.isfinite(altitude) or target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError('camera x/altitude and target XYZ must be finite')
    lower, upper = _bounds(y_bounds, 'y_bounds')
    if lower == upper:
        return []
    shadows = _surface_shadows(x, altitude, target, _boxes(boxes))
    endpoints = {lower, upper}
    for blocked in shadows:
        for lo, hi in blocked:
            if hi >= lower and lo <= upper:
                endpoints.update((max(lower, lo), min(upper, hi)))
    cuts = sorted(endpoints)
    output = []
    for lo, hi in zip(cuts, cuts[1:]):
        # Endpoints partition every shadow, so positive overlap is equivalent
        # to blocking the whole open cell; no midpoint or epsilon is needed.
        clear = sum(not any(a < hi and b > lo for a, b in blocked) for blocked in shadows)
        if lo < hi and clear >= 3:
            if output and output[-1][1] == lo and _clear_at(shadows, lo):
                output[-1] = (output[-1][0], hi)
            else:
                output.append((lo, hi))
    return output


def intersect_intervals(left, right):
    """Intersect unions of open intervals; discard isolated intersections.

    Input order is arbitrary. Positive overlaps are merged, while touching
    intervals retain their cut because the shared endpoint may be blocked.
    """
    def prepare(values):
        parsed = [_bounds(row, 'interval') for row in values]
        return _union([row for row in parsed if row[0] < row[1]], merge_touching=False)
    left, right = prepare(left), prepare(right)
    output, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        lo, hi = max(left[i][0], right[j][0]), min(left[i][1], right[j][1])
        if lo < hi:
            output.append((lo, hi))
        if left[i][1] < right[j][1]:
            i += 1
        elif right[j][1] < left[i][1]:
            j += 1
        else:
            i += 1
            j += 1
    return output


def window_accel_intervals(state, ax, times, world, ay_bounds, *, prediction=None):
    """Two-frame LOS preimage of constant ay with prescribed constant ax.

    State is [x,y,vx,vy,yaw] at V11 time zero. ``times`` contains two
    nonnegative increasing times, used both as elapsed dynamics time and as
    world forecast timestamps. ``prediction=(target, centres)`` optionally
    supplies an already cached ``world.predict(times)`` result with shapes
    (2,1,3) and (2,1,N,3). A frame at time zero imposes an ay-independent LOS
    constraint. Yaw, frustum and all trajectory constraints remain for camera
    and motion admission after sampling the returned ay interval interiors.
    """
    state = np.asarray(state, dtype=float)
    times = np.asarray(times, dtype=float)
    ax = float(ax)
    if state.shape != (5,) or not np.isfinite(state).all() or not math.isfinite(ax):
        raise ValueError('state must be finite shape (5,) and ax finite')
    if times.shape != (2,) or not np.isfinite(times).all() or times[0] < 0 or times[0] >= times[1]:
        raise ValueError('times must contain two increasing nonnegative values')
    lo, hi = _bounds(ay_bounds, 'ay_bounds')
    intervals = [(lo, hi)] if lo < hi else []
    target, centres = world.predict(times) if prediction is None else prediction
    target, centres = np.asarray(target, float), np.asarray(centres, float)
    if target.shape != (2, 1, 3) or centres.ndim != 4 or centres.shape[:2] != (2, 1) or centres.shape[-1] != 3:
        raise ValueError('prediction must have shapes (2,1,3) and (2,1,N,3)')
    if not np.isfinite(target).all() or not np.isfinite(centres).all():
        raise ValueError('prediction must be finite')
    static = _boxes(world.static)
    altitude = float(world.altitude)
    if not math.isfinite(altitude):
        raise ValueError('world altitude must be finite')
    count = centres.shape[2]
    half = np.asarray(world.bus_half, dtype=float)
    if half.size == 0 and count == 0:
        half = np.empty((0, 3))
    if half.shape == (3,) and count == 1:
        half = half[None]
    if half.shape != (count, 3) or not np.isfinite(half).all() or np.any(half < 0):
        raise ValueError('bus_half must be finite nonnegative shape (N,3)')
    for j, elapsed in enumerate(times):
        if not intervals:
            break
        dynamic = np.stack((centres[j, 0]-half, centres[j, 0]+half), axis=1)
        boxes = np.concatenate((static, dynamic), axis=0)
        x = state[0]+state[2]*elapsed+.5*ax*elapsed**2
        base_y = state[1]+state[3]*elapsed
        if elapsed == 0.:
            if not _clear_at(_surface_shadows(x, altitude, target[j, 0], boxes), base_y):
                return []
            continue
        coefficient = .5*elapsed**2
        y_bounds = (base_y+coefficient*lo, base_y+coefficient*hi)
        visible = los_intervals_xy(x, altitude, target[j, 0], boxes, y_bounds)
        preimage = [((a-base_y)/coefficient, (b-base_y)/coefficient) for a, b in visible]
        intervals = intersect_intervals(intervals, preimage)
    return intervals
