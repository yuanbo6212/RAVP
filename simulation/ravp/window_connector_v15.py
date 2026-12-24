"""Synthesize constant-acceleration connections to two visible frames."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np

from ravp.dynamics_v2 import DynamicsConfig
from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.window_preimage_v15 import intersect_intervals, los_intervals_xy
from ravp.windows_v2 import safe_segments


@dataclass(frozen=True)
class ConnectorConfig:
    dt: float = .1
    vmax: float = 3.
    amax: float = 1.5
    yaw_rate: float = math.pi/3
    margin: float = .35
    deadline_s: float = 2.
    long_s: float = 3.
    ax_grid: tuple = (-1.2, -.6, 0., .6, 1.2)
    dense_samples: int = 65
    reference_samples: int = 257
    dense_frame_block: int = 4


METHODS = ('window', 'dense', 'dense_long', 'dense_fine')
EPS = 1e-9


def _profiles(state, controls, times, target, dynamics):
    tau = times[None, :, None]
    acceleration = controls[:, None, :]
    states = np.empty((len(controls), len(times), 5))
    states[:, :, :2] = state[:2]+state[2:4]*tau+.5*acceleration*tau**2
    states[:, :, 2:4] = state[2:4]+acceleration*tau
    states[:, 0, 4] = state[4]
    track_yaw_batch(states, target[:, :2], dynamics)
    return states


def _witness(controls, states, detected, possible_pairs, config, intervals=None):
    if not np.any(possible_pairs):
        return None
    rows, columns = np.nonzero(possible_pairs)
    first = min(columns)
    ids = rows[columns == first]
    index = min(ids, key=lambda i: (float(controls[i] @ controls[i]), *controls[i]))
    step = int(first)+2
    acceleration = controls[index]
    return dict(acceleration=acceleration, states=states[index, :step+1],
        confirm_step=step, detected=detected[index, :step+1],
        effort=float(acceleration @ acceleration)*step*config.dt,
        source_intervals=None if intervals is None else intervals[index])


def _dense(state, world, config, dynamics, times, target, buses, count, work):
    # Batch chronological camera calls, then sweep only the prefixes whose
    # first two-frame observation is dynamically possible. Early exit retains
    # all candidates at the first feasible confirmation frame for effort ties.
    controls = np.asarray([(ax, ay) for ax in config.ax_grid
        for ay in np.linspace(-math.sqrt(config.amax**2-ax**2),
                              math.sqrt(config.amax**2-ax**2), count)])
    states = _profiles(state, controls, times, target, dynamics)
    speed = np.linalg.norm(states[:, :, 2:4], axis=2)
    admissible_dynamics = np.logical_and.accumulate(speed <= config.vmax+EPS, axis=1)
    work['proposed_profiles'] += len(controls)
    detection = np.zeros((len(controls), len(times)), dtype=bool)
    disabled = np.zeros(len(controls), dtype=bool)
    for start in range(1, len(times), config.dense_frame_block):
        end = min(start+config.dense_frame_block, len(times))
        active = np.flatnonzero(~disabled & admissible_dynamics[:, start])
        if not len(active):
            break
        block = world.camera(states[active, start:end], target[None, start:end], buses[None, start:end])
        detection[active, start:end] = block
        work['camera_pose_queries'] += block.size
        for step in range(max(2, start), end):
            ids = np.flatnonzero(detection[:, step-1] & detection[:, step]
                                 & admissible_dynamics[:, step] & ~disabled)
            if not len(ids):
                continue
            safe = safe_segments(states[ids, :step+1], buses[None, :step+1], world.static,
                world.bus_half, altitude=world.altitude,
                margin=config.margin+config.amax*config.dt**2/8)
            work['swept_intervals'] += len(ids)*step
            disabled[ids[~safe]] = True
            ids = ids[safe]
            if len(ids):
                initial_seen = world.camera(state[None], target[:1], buses[:1])[0]
                work['camera_pose_queries'] += 1
                detection[ids, 0] = initial_seen
                confirm = detection[ids, 1:step] & detection[ids, 2:step+1]
                return _witness(controls[ids], states[ids, :step+1], detection[ids, :step+1],
                                confirm, config)
    return None


def _ay_bounds(state, ax, t, config):
    radial = math.sqrt(config.amax**2-ax**2)
    vx = state[2]+ax*t
    speed_square = config.vmax**2-vx**2
    if speed_square < 0.:
        return None
    vy_limit = math.sqrt(speed_square)
    lo = max(-radial, (-vy_limit-state[3])/t)
    hi = min(radial, (vy_limit-state[3])/t)
    return (lo, hi) if lo < hi else None


def _proposals(lo, hi):
    margin = (hi-lo)*1e-7
    coast = min(hi-margin, max(lo+margin, 0.))
    return sorted({coast, *(lo+(hi-lo)*r for r in (.125, .375, .5, .625, .875))})


def _window(state, world, config, dynamics, times, target, buses, work):
    boxes = [np.concatenate((world.static, np.stack((b-world.bus_half, b+world.bus_half), axis=1)))
             for b in buses]
    previous = {}
    for step, t in enumerate(times[1:], start=1):
        controls, sources, current = [], [], {}
        scale = .5*t*t
        centre = state[1]+state[3]*t
        for ax in config.ax_grid:
            bounds = _ay_bounds(state, ax, t, config)
            if bounds is None:
                current[ax] = []
                continue
            x = state[0]+state[2]*t+scale*ax
            lo, hi = bounds
            work['los_slice_queries'] += 1
            visible_y = los_intervals_xy(x, world.altitude, target[step], boxes[step],
                                        (centre+scale*lo, centre+scale*hi))
            ay_intervals = [(max(lo, (a-centre)/scale), min(hi, (b-centre)/scale)) for a, b in visible_y]
            current[ax] = [(a, b) for a, b in ay_intervals if a < b]
            if step < 2:
                continue
            for a, b in intersect_intervals(previous[ax], current[ax]):
                for ay in _proposals(a, b):
                    controls.append((ax, ay))
                    sources.append(dict(ay_bounds=[a, b], pair_steps=[step-1, step]))
        previous = current
        if not controls:
            continue
        controls = np.asarray(controls)
        work['proposed_profiles'] += len(controls)
        states = _profiles(state, controls, times[:step+1], target[:step+1], dynamics)
        # One decisive two-frame check before sweeping the complete connection.
        pair = world.camera(states[:, -2:], target[None, step-1:step+1], buses[None, step-1:step+1])
        work['camera_pose_queries'] += pair.size
        ids = np.flatnonzero(pair.all(axis=1))
        if not len(ids):
            continue
        safe = safe_segments(states[ids], buses[None, :step+1], world.static, world.bus_half,
            altitude=world.altitude, margin=config.margin+config.amax*config.dt**2/8)
        work['swept_intervals'] += len(ids)*step
        ids = ids[safe]
        if not len(ids):
            continue
        # Store a complete exact observation history for the selected curve.
        # Earlier confirmation is possible on a continuous control proposed
        # at a later frame, so report the earliest witness on that curve.
        chosen = min(ids, key=lambda i: (float(controls[i] @ controls[i]), *controls[i]))
        detected = world.camera(states[chosen:chosen+1], target[None, :step+1], buses[None, :step+1])
        work['camera_pose_queries'] += detected.size
        confirm = detected[:, 1:-1] & detected[:, 2:]
        return _witness(controls[chosen:chosen+1], states[chosen:chosen+1], detected, confirm, config,
                        [sources[chosen]])
    return None


def solve_connection(world, state, method, config=ConnectorConfig()):
    """Return a verified prefix ending at the first confirmation on its path."""
    if method not in METHODS:
        raise ValueError(f'Unsupported connector {method}')
    started = time.perf_counter()
    dynamics = DynamicsConfig(config.dt, config.vmax, config.amax, config.yaw_rate)
    state = np.asarray(state, dtype=float)
    if state.shape != (5,) or not np.all(np.isfinite(state)) or np.linalg.norm(state[2:4]) > config.vmax:
        raise ValueError('Require a finite state inside the speed bound')
    horizon = config.long_s if method == 'dense_long' else config.deadline_s
    times = np.arange(round(horizon/config.dt)+1)*config.dt
    targets, centres = world.predict(times)
    target, buses = targets[:, 0], centres[:, 0]
    work = dict(camera_pose_queries=0, swept_intervals=0, proposed_profiles=0, los_slice_queries=0)
    if method == 'window':
        witness = _window(state, world, config, dynamics, times, target, buses, work)
    else:
        count = config.reference_samples if method == 'dense_fine' else config.dense_samples
        witness = _dense(state, world, config, dynamics, times, target, buses, count, work)
    arrival = None if witness is None else witness['confirm_step']*config.dt
    return dict(method=method, hit_by_deadline=arrival is not None and arrival <= config.deadline_s+EPS,
                first_confirmation_s=arrival, elapsed_ms=(time.perf_counter()-started)*1000,
                work=work, witness=witness)
