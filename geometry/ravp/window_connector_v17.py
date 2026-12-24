"""Two-frame connector using a bounded, varying camera yaw on acceleration cells."""
from __future__ import annotations

import math
import time

import numpy as np

from ravp.dynamics_v2 import DynamicsConfig
from ravp.window_connector_v15 import ConnectorConfig, _ay_bounds
from ravp.window_connector_v16 import EPS, _admit, _expired, _margin, solve_connection as solve_v16
from ravp.window_preimage_v15 import intersect_intervals, los_intervals_xy
from ravp.window_view_v16 import _FORWARD_MIN, _FRUSTUM_TOL, _HFOV_TAN, _PITCH, _RANGE, _VFOV_TAN
from ravp.windows_v2 import _TARGET_POINTS


METHODS = ('dense', 'view_window', 'interval_view')
AY_CELLS = 8
BOUND_PAD = 1e-10
HOLD_RADIUS = 1e-12
TAU = 2*math.pi


def yaw_enclosures(state, x, y_bounds, target, turn_limit):
    """Enclose the unwrapped V6 yaw for each cell at every sensor frame.

    With a fixed lift of the target bearing, the turn-rate update is
    median(yaw-limit, bearing, yaw+limit), monotone in both arguments.
    Branch-cut ambiguities use the full one-step turn envelope.
    """
    lower_dy = target[None, None, :, 1]-y_bounds[..., 1]
    upper_dy = target[None, None, :, 1]-y_bounds[..., 0]
    dx = target[None, None, :, 0]-x
    angle = np.arctan2(.5*(lower_dy+upper_dy), dx)
    endpoints = np.arctan2(np.stack((lower_dy, upper_dy), axis=-1), dx[..., None])
    difference = (endpoints-angle[..., None]+math.pi) % TAU-math.pi
    bearing_lo = angle+np.min(difference, axis=-1)
    bearing_hi = angle+np.max(difference, axis=-1)
    nearest_dy = np.maximum(0., np.maximum(lower_dy, -upper_dy))
    farthest_dy = np.maximum(np.abs(lower_dy), np.abs(upper_dy))
    away = np.hypot(dx, nearest_dy) > HOLD_RADIUS+BOUND_PAD
    hold = np.hypot(dx, farthest_dy) < HOLD_RADIUS
    yaw = np.empty(y_bounds.shape)
    yaw[..., 0, :] = state[4]
    if turn_limit == 0.:
        yaw[...] = state[4]
        return yaw
    for step in range(1, yaw.shape[-2]):
        old_lo, old_hi = yaw[..., step-1, 0], yaw[..., step-1, 1]
        shift = TAU*np.rint((.5*(old_lo+old_hi)-angle[..., step])/TAU)
        lo, hi = bearing_lo[..., step]+shift, bearing_hi[..., step]+shift
        consistent = (away[..., step] & (lo-old_hi > -math.pi+BOUND_PAD)
                      & (hi-old_lo < math.pi-BOUND_PAD))
        next_lo = np.where(consistent, np.clip(lo, old_lo-turn_limit, old_lo+turn_limit), old_lo-turn_limit)
        next_hi = np.where(consistent, np.clip(hi, old_hi-turn_limit, old_hi+turn_limit), old_hi+turn_limit)
        yaw[..., step, 0] = np.where(hold[..., step], old_lo, next_lo-BOUND_PAD)
        yaw[..., step, 1] = np.where(hold[..., step], old_hi, next_hi+BOUND_PAD)
    return yaw


def possible_camera_cells(x, y_bounds, yaw, target, altitude):
    """Outer five-point frustum test over a position/yaw enclosure.

    A rotation through angle d moves a horizontal vector of norm r by
    2*r*abs(sin(d/2)). Add the possible position displacement, then bound
    each frustum half-space by the projection of this error ball.
    Occlusion and physical admission occur separately.
    """
    points = (target[:, None, :]+_TARGET_POINTS)[None, None]
    dx = points[..., 0]-x[..., None]
    dy = points[..., 1]-np.mean(y_bounds, axis=-1)[..., None]
    dz = points[..., 2]-altitude
    yaw_mid = np.mean(yaw, axis=-1)[..., None]
    yaw_radius = .5*(yaw[..., 1]-yaw[..., 0])[..., None]
    y_radius = .5*(y_bounds[..., 1]-y_bounds[..., 0])[..., None]
    cy, sy = np.cos(yaw_mid), np.sin(yaw_mid)
    cp, sp = math.cos(_PITCH), math.sin(_PITCH)
    h = cy*dx+sy*dy
    forward, right, up = cp*h+sp*dz, -sy*dx+cy*dy, -sp*h+cp*dz
    err = y_radius+2.*np.hypot(dx, dy)*np.sin(.5*np.minimum(math.pi, yaw_radius))+BOUND_PAD
    range_min2 = dx**2+dz**2+np.maximum(0., np.abs(dy)-y_radius)**2
    possible = (
        (forward+err >= _FORWARD_MIN) & (range_min2 <= _RANGE**2+BOUND_PAD)
        & (np.abs(right) <= _HFOV_TAN*forward+_FRUSTUM_TOL+math.hypot(1., _HFOV_TAN)*err)
        & (np.abs(up) <= _VFOV_TAN*forward+_FRUSTUM_TOL+math.hypot(1., _VFOV_TAN)*err)
    )
    return np.count_nonzero(possible, axis=-1) >= 3


def _camera_cells(state, ax_grid, cuts, times, target, world, dynamics, work):
    half_t2 = .5*times**2
    x = (state[0]+state[2]*times+ax_grid[:, None]*half_t2)[:, None, :]
    y_base = state[1]+state[3]*times
    cells = np.stack((cuts[:, :-1], cuts[:, 1:]), axis=-1)
    y_bounds = y_base[None, None, :, None]+cells[:, :, None, :]*half_t2[None, None, :, None]
    yaw = yaw_enclosures(state, x, y_bounds, target, .95*dynamics.yaw_rate*dynamics.dt)
    possible = possible_camera_cells(x, y_bounds, yaw, target, world.altitude)
    work['yaw_cell_frames'] = int(possible.size)
    work['varying_yaw_cell_frames'] = int(np.count_nonzero(yaw[..., 1]-yaw[..., 0] > 1e-8))
    work['frustum_rejected_cell_frames'] = int(possible.size-np.count_nonzero(possible))
    return possible


def _contiguous_cells(cuts, mask):
    changes = np.diff(np.r_[False, mask, False].astype(np.int8))
    return [(float(cuts[a]), float(cuts[b])) for a, b in
            zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))]


def _admit_stage(state, candidates, world, config, dynamics, times, target, buses, work, stop_at, clock):
    if not candidates:
        return None
    return _admit(state, list(candidates), list(candidates.values()), world, config, dynamics,
                  times, target, buses, work, stop_at, clock)


def _interval_search(state, world, config, dynamics, times, target, buses, work, stop_at, clock):
    ax_grid = np.asarray(config.ax_grid, float)
    radial = np.sqrt(config.amax**2-ax_grid**2)
    cuts = radial[:, None]*np.linspace(-1., 1., AY_CELLS+1)
    lattice = np.array([np.linspace(-r, r, config.dense_samples) for r in radial])
    camera = _camera_cells(state, ax_grid, cuts, times, target, world, dynamics, work)
    boxes = [np.concatenate((world.static, np.stack((b-world.bus_half, b+world.bus_half), axis=1))) for b in buses]
    los_cache = {}

    def los(index, step):
        key = index, step
        if key in los_cache:
            return los_cache[key]
        t, ax = times[step], ax_grid[index]
        bounds = _ay_bounds(state, ax, t, config)
        result = []
        if bounds is not None:
            lo, hi = bounds
            scale = .5*t*t
            x, base = state[0]+state[2]*t+scale*ax, state[1]+state[3]*t
            work['los_slice_queries'] += 1
            visible = los_intervals_xy(x, world.altitude, target[step], boxes[step], (base+scale*lo, base+scale*hi))
            result = [(max(lo, (a-base)/scale), min(hi, (b-base)/scale)) for a, b in visible]
        los_cache[key] = result
        return result

    for step in range(2, len(times)):
        if _expired(stop_at, clock):
            break
        primary, extra = {}, []
        for index in np.flatnonzero(np.any(camera[:, :, step-1] & camera[:, :, step], axis=1)):
            if _expired(stop_at, clock):
                break
            keep = camera[index, :, step-1] & camera[index, :, step]
            ranges = _contiguous_cells(cuts[index], keep)
            ranges = intersect_intervals(ranges, intersect_intervals(los(index, step-1), los(index, step)))
            ax = float(ax_grid[index])
            for lo, hi in ranges:
                work['paired_candidate_intervals'] += 1
                source = dict(kind='varying_yaw_frustum_enclosure', ay_bounds=[lo, hi], pair_steps=[step-1, step])
                guard = (hi-lo)*1e-7
                coast = min(hi-guard, max(lo+guard, 0.))
                for ay in (coast, .5*(lo+hi)):
                    primary.setdefault((ax, ay), source)
                extra.append((index, lo, hi, source))
        frame_args = world, config, dynamics, times[:step+1], target[:step+1], buses[:step+1], work, stop_at, clock
        witness = _admit_stage(state, primary, *frame_args)
        if witness is not None:
            return witness
        if not extra or _expired(stop_at, clock):
            continue
        secondary = {}
        for index, lo, hi, source in extra:
            grid = lattice[index]
            ax = float(ax_grid[index])
            candidates = [lo, hi, .75*lo+.25*hi, .25*lo+.75*hi]
            candidates.extend(grid[(grid >= lo) & (grid <= hi)])
            for ay in sorted(set(candidates), key=lambda value: (abs(value), value)):
                key = (ax, float(ay))
                if key not in primary:
                    secondary.setdefault(key, source)
        witness = _admit_stage(state, secondary, *frame_args)
        if witness is not None:
            return witness
    return None


def solve_connection(world, state, method, config=ConnectorConfig(), *, stop_at=None, clock=time.perf_counter):
    """Solve using V17 inter-frame frustum bounds or either frozen V16 arm."""
    if method != 'interval_view':
        return solve_v16(world, state, method, config, stop_at=stop_at, clock=clock)
    started = clock()
    state = np.asarray(state, float)
    if state.shape != (5,) or not np.isfinite(state).all() or np.linalg.norm(state[2:4]) > config.vmax+EPS:
        raise ValueError('Require a finite state inside the speed bound')
    work = dict(camera_pose_queries=0, swept_intervals=0, proposed_profiles=0, los_slice_queries=0,
                yaw_cell_frames=0, varying_yaw_cell_frames=0, frustum_rejected_cell_frames=0,
                paired_candidate_intervals=0)
    witness = None
    if not _expired(stop_at, clock):
        ticks = max(0, math.floor(config.deadline_s/config.dt+1e-9))
        times = np.arange(ticks+1)*config.dt
        targets, centres = world.predict(times)
        dynamics = DynamicsConfig(config.dt, config.vmax, config.amax, config.yaw_rate)
        witness = _interval_search(state, world, config, dynamics, times, np.asarray(targets)[:, 0],
                                   np.asarray(centres)[:, 0], work, stop_at, clock)
    ended = clock()
    arrival = None if witness is None else witness['confirm_step']*config.dt
    exhausted = stop_at is not None and ended >= stop_at
    return dict(method=method, hit_by_deadline=arrival is not None and arrival <= config.deadline_s+EPS,
                first_confirmation_s=arrival, elapsed_ms=(ended-started)*1000, work=work, witness=witness,
                safety_margin_m=_margin(world, config),
                stop_reason='verified_witness' if witness is not None else ('budget_exhausted' if exhausted else 'finite_search_exhausted'),
                budget_overrun_ms=0. if stop_at is None else max(0., (ended-stop_at)*1000),
                proof_scope='Varying yaw and pinhole-frustum outer bounds; finite prefix proposals followed by exact admission.')
