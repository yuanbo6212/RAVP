"""Five-point pinhole-view intervals and proven common rate-limited yaw.

For fixed camera x/z/yaw, each surface point's camera forward/right/up
coordinates are affine in camera y. Frustum half-planes clip a single y
interval and the range ball clips a quadratic interval. Closed obstacle
shadows from V15 are then removed point by point before the 3-of-5 sweep.
Returned intervals describe open interiors; their closure endpoints receive
the caller's exact five-point camera check.
"""
from __future__ import annotations

import math
import numpy as np

from ravp.windows_v2 import _TARGET_POINTS
from ravp.window_preimage_v15 import _bounds, _boxes, _surface_shadows


_PITCH = -math.pi/6
_HFOV_TAN = math.tan(math.radians(50.))
_VFOV_TAN = math.tan(math.radians(40.))
_RANGE = 25.+1e-12
_FORWARD_MIN = 1e-10
_FRUSTUM_TOL = 1e-12


def _clip_linear(bounds, coefficient, constant, *, strict=False):
    """Intersect with coefficient*y+constant >= 0 (or >0) in closure."""
    if coefficient == 0.:
        valid = constant > 0. if strict else constant >= 0.
        return bounds if valid else None
    crossing = -constant/coefficient
    lo, hi = bounds
    if coefficient > 0.:
        lo = max(lo, crossing)
    else:
        hi = min(hi, crossing)
    return (lo, hi) if lo < hi else None


def _camera_affine(x, altitude, point, yaw):
    dx, dz = float(point[0]-x), float(point[2]-altitude)
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(_PITCH), math.sin(_PITCH)
    horizontal = cy*dx+sy*point[1]
    # Rows contain coefficient of origin_y, followed by the constant term.
    forward = (-cp*sy, cp*horizontal+sp*dz)
    right = (-cy, -sy*dx+cy*point[1])
    up = (sp*sy, -sp*horizontal+cp*dz)
    return dx, dz, forward, right, up


def _camera_interval(x, altitude, point, yaw, bounds):
    dx, dz, forward, right, up = _camera_affine(x, altitude, point, yaw)
    if math.hypot(dx, dz) > _RANGE:
        return None
    half_width = math.sqrt(max(0., _RANGE**2-dx*dx-dz*dz))
    bounds = max(bounds[0], point[1]-half_width), min(bounds[1], point[1]+half_width)
    if bounds[0] >= bounds[1]:
        return None
    bounds = _clip_linear(bounds, forward[0], forward[1]-_FORWARD_MIN, strict=True)
    for coordinate, tangent in ((right, _HFOV_TAN), (up, _VFOV_TAN)):
        for sign in (-1., 1.):
            if bounds is None:
                return None
            bounds = _clip_linear(bounds, tangent*forward[0]+sign*coordinate[0],
                                  tangent*forward[1]+sign*coordinate[1]+_FRUSTUM_TOL)
    return bounds


def _subtract_closed(bounds, shadows):
    if bounds is None:
        return []
    intervals = [bounds]
    for a, b in shadows:
        output = []
        for lo, hi in intervals:
            if b <= lo or a >= hi:
                output.append((lo, hi))
            else:
                if lo < a:
                    output.append((lo, min(a, hi)))
                if b < hi:
                    output.append((max(b, lo), hi))
        intervals = output
    return intervals


def view_intervals_xy(x, altitude, target, boxes, y_bounds, yaw):
    """Ordered y intervals passing the frozen 3D five-point pinhole camera.

    Geometry is the V2 camera: pitch -30deg, horizontal FoV 100deg, vertical
    FoV 80deg and 25m range, with its original numerical boundary tolerances.
    Boxes are closed snapshot AABBs, including static and dynamic obstacles.
    Every interval has positive width and guarantees visibility in its open
    interior. Y bounds may be infinite; x, altitude, yaw and target are finite.
    """
    x, altitude, yaw = float(x), float(altitude), float(yaw)
    target = np.asarray(target, dtype=float)
    if not all(math.isfinite(v) for v in (x, altitude, yaw)) or target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError('camera x/altitude/yaw and target XYZ must be finite')
    bounds = _bounds(y_bounds, 'y_bounds')
    if bounds[0] == bounds[1]:
        return []
    shadows = _surface_shadows(x, altitude, target, _boxes(boxes))
    points = target+_TARGET_POINTS
    views = [_subtract_closed(_camera_interval(x, altitude, point, yaw, bounds), blocked)
             for point, blocked in zip(points, shadows)]
    endpoints = sorted({value for intervals in views for row in intervals for value in row})
    output = []

    def boundary_visible(value):
        passed = 0
        for point, blocked in zip(points, shadows):
            if any(lo <= value <= hi for lo, hi in blocked):
                continue
            dx, dz, forward, right, up = _camera_affine(x, altitude, point, yaw)
            f, r, u = (coefficient*value+constant for coefficient, constant in (forward, right, up))
            distance = math.sqrt(dx*dx+dz*dz+(point[1]-value)**2)
            passed += (f > _FORWARD_MIN and abs(r) <= f*_HFOV_TAN+_FRUSTUM_TOL
                       and abs(u) <= f*_VFOV_TAN+_FRUSTUM_TOL
                       and 1e-10 < distance <= _RANGE)
        return passed >= 3

    for lo, hi in zip(endpoints, endpoints[1:]):
        count = sum(any(a < hi and b > lo for a, b in intervals) for intervals in views)
        if lo < hi and count >= 3:
            if output and output[-1][1] == lo and boundary_visible(lo):
                output[-1] = output[-1][0], hi
            else:
                output.append((lo, hi))
    return output


def _get(value, key):
    return value[key] if isinstance(value, dict) else getattr(value, key)


def constant_yaw_at_frames(state, ax, ay_bounds, times, target, dynamics):
    """Prove a common V6 body yaw on a closed constant-ay interval.

    ``times`` is the complete grid [0,dt,...], not a pair of sparse future
    frames. ``target`` is a constant XY/XYZ point or a grid-aligned (T,2),
    (T,3), or (T,1,3) forecast. Translation uses constant ax and ay throughout
    this grid. The returned array has shape (T,), with the initial yaw at zero.

    A subsequent yaw is returned only when every ay has the same bearing
    structurally, every target displacement is below V6's 1e-12 hold radius,
    or the entire bearing-error range clips to one common turn-rate limit.
    Wrapped-error branch cuts and mixed hold/turn states remain unproved.
    The first unproved frame and all later frames are NaN. Thus finite values
    apply also to both closed acceleration endpoints, not just sample centres.
    """
    state, times = np.asarray(state, dtype=float), np.asarray(times, dtype=float)
    ax = float(ax)
    lo, hi = _bounds(ay_bounds, 'ay_bounds')
    dt, rate = float(_get(dynamics, 'dt')), float(_get(dynamics, 'yaw_rate'))
    if state.shape != (5,) or not np.isfinite(state).all() or not math.isfinite(ax):
        raise ValueError('state must be finite shape (5,) and ax finite')
    if not math.isfinite(lo) or not math.isfinite(hi):
        raise ValueError('yaw proof requires finite closed ay bounds')
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(rate) or rate < 0:
        raise ValueError('dynamics require positive finite dt and nonnegative yaw_rate')
    if (times.ndim != 1 or len(times) == 0 or not np.isfinite(times).all()
            or not np.allclose(times, np.arange(len(times))*dt, rtol=0., atol=1e-9)):
        raise ValueError('times must be the complete sensor grid [0,dt,...]')
    target = np.asarray(target, dtype=float)
    if target.ndim == 1 and target.shape in ((2,), (3,)):
        target = np.broadcast_to(target[:2], (len(times), 2))
    elif target.ndim == 3 and target.shape[1] == 1:
        target = target[:, 0]
    if target.shape not in ((len(times), 2), (len(times), 3)) or not np.isfinite(target).all():
        raise ValueError('target must be a finite constant point or time-aligned XY/XYZ forecast')
    output = np.full(len(times), np.nan)
    output[0] = state[4]
    limit = .95*rate*dt
    if limit == 0.:
        output[:] = state[4]
        return output
    for j in range(1, len(times)):
        elapsed, previous = float(times[j]), output[j-1]
        dx = float(target[j, 0]-(state[0]+state[2]*elapsed+.5*ax*elapsed**2))
        base = float(target[j, 1]-(state[1]+state[3]*elapsed))
        dy_a, dy_b = base-.5*lo*elapsed**2, base-.5*hi*elapsed**2
        dy_lo, dy_hi = min(dy_a, dy_b), max(dy_a, dy_b)
        nearest = 0. if dy_lo <= 0. <= dy_hi else min(abs(dy_lo), abs(dy_hi))
        min_norm = math.hypot(dx, nearest)
        max_norm = max(math.hypot(dx, dy_lo), math.hypot(dx, dy_hi))
        if max_norm < 1e-12:
            output[j] = previous
            continue
        if min_norm < 1e-12:
            break
        desired = np.arctan2([dy_lo, dy_hi], dx)
        error = np.arctan2(np.sin(desired-previous), np.cos(desired-previous))
        structural_constant = lo == hi or (dx == 0. and dy_lo*dy_hi > 0.)
        if structural_constant:
            output[j] = previous+float(np.clip(error[0], -limit, limit))
            continue
        # For a vertical displacement segment not containing zero, bearing
        # traverses less than pi. A wrapped-error jump therefore separates its
        # endpoints by more than pi. Touching the +/-pi cut is also unproved.
        if (np.max(np.abs(error)) >= math.pi-1e-12
                or abs(float(error[1]-error[0])) >= math.pi-1e-12):
            break
        low_error, high_error = float(np.min(error)), float(np.max(error))
        if low_error >= limit:
            output[j] = previous+limit
        elif high_error <= -limit:
            output[j] = previous-limit
        else:
            break
    return output
