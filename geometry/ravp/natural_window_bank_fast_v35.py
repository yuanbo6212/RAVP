"""Batch the frozen V35 motion and observation bank without changing its rows."""
from __future__ import annotations

import numpy as np

from ravp.bridged_windows_v27 import staged_paths
from ravp.natural_window_bank_v35 import _root_specs, _speed_to, _split, _unit
from ravp.scenes_v2 import World


def _program_matrices(programs, steps):
    phase_count = max(len(switches) for switches, _ in programs)
    switches = np.full((len(programs), phase_count), steps, dtype=int)
    desired = np.empty((len(programs), phase_count + 1, 2))
    for i, (when, velocity) in enumerate(programs):
        switches[i, :len(when)] = when
        desired[i, :] = velocity[-1]
        desired[i, :len(velocity)] = velocity
    return switches, desired


def _roots(specs, state, aim, dyn):
    switches, desired = _program_matrices([(s, v) for _, s, v in specs], len(aim))
    return staged_paths(state, aim, dyn, switches, desired)


def _token_compatibility(seen, points):
    # Invisible targets and vehicles do not expose their predicted values.
    same_points = (points[:, :, None] == points[:, None, :]).all(axis=-1)
    left, right = seen[:, :, :, None], seen[:, :, None, :]
    return (left == right) & (~left | same_points[None])


def _native_splits(world, paths, times, pending, modes, cfg, dyn):
    """Batch native camera observations, then partition exact request histories."""
    wait = len(pending) - 1
    cycle = wait + round(cfg.prefix_s / dyn.dt)
    end = np.searchsorted(times, cfg.episode_s + 1e-8, side='right')
    releases = range(cycle, end - cfg.reid_frames, cycle)
    if len(modes) < 2 or not releases:
        return [(None, [], []) for _ in paths]
    if getattr(world.observation_tokens, '__func__', None) is not World.observation_tokens:
        return [_split(world, root, times, pending, modes, cfg, dyn) for root in paths]

    last_request = releases[-1] - wait
    known = np.broadcast_to(pending, (len(paths), *pending.shape))
    observed = np.concatenate((known, paths[:, 1:last_request + 1]), axis=1)
    clock = times[0] + (np.arange(observed.shape[1]) - wait) * dyn.dt
    targets, buses = world.predict(clock)
    target, bus = targets[:, modes], buses[:, modes]
    target_seen = world.camera(observed[:, :, None], target[None], bus[None])
    bus_seen = world.camera(observed[:, :, None], bus[None, :, :, 0], None)
    velocity = world.bus_velocity(clock)[:, modes, 0, :2]
    target_centres = np.round(target[..., :2] / .25).astype(int)
    bus_state = np.round(np.concatenate((bus[:, :, 0, :2], velocity), axis=-1) / .25).astype(int)
    equal = (_token_compatibility(target_seen, target_centres)
             & _token_compatibility(bus_seen, bus_state))
    equal = np.logical_and.accumulate(equal, axis=1)

    result = []
    for i, state_seen in enumerate(target_seen):
        for release in releases:
            same = equal[i, release]
            if same.all():
                continue
            groups = []
            unused = np.ones(len(modes), dtype=bool)
            for j in range(len(modes)):
                if not unused[j]:
                    continue
                members = np.flatnonzero(same[j])
                unused[members] = False
                group = [modes[k] for k in members]
                missed = (~state_seen[wait:, members]).sum(axis=0)
                risk = float((missed + (~state_seen[-1, members]) * 4) @ world.weights[group])
                groups.append((risk, group))
            result.append((release, [group for _, group in groups],
                           [group for _, group in sorted(groups, key=lambda row: (-row[0], row[1][0]))]))
            break
        else:
            result.append((None, [], []))
    return result


def _varying_motion(initial, forecasts, programs, dyn):
    """Use the same discrete integrator with different starts and yaw aims."""
    count = max(map(len, forecasts))
    aim = np.zeros((len(forecasts), count, 2))
    for i, forecast in enumerate(forecasts):
        aim[i, :len(forecast)] = forecast
    switches, desired = _program_matrices(programs, count)
    desired = desired / np.maximum(1., np.linalg.norm(desired, axis=-1, keepdims=True) / dyn.vmax)
    paths = np.empty((len(forecasts), count, 5))
    paths[:, 0] = initial
    dt = dyn.dt
    accel = .98 * dyn.amax * dt
    row = np.arange(len(paths))
    for j in range(1, count):
        before = paths[:, j - 1]
        velocity = before[:, 2:4]
        phase = (j >= switches).sum(axis=1)
        change = desired[row, phase] - velocity
        updated = velocity + change / np.maximum(1., np.linalg.norm(change, axis=1, keepdims=True) / accel)
        paths[:, j, :2] = before[:, :2] + .5 * dt * (velocity + updated)
        paths[:, j, 2:4] = updated
    limit = .95 * float(dyn.yaw_rate) * float(dt)
    for j in range(1, count):
        delta = aim[:, j] - paths[:, j, :2]
        desired_yaw = np.arctan2(delta[:, 1], delta[:, 0])
        previous_yaw = paths[:, j - 1, 4]
        error = desired_yaw - previous_yaw
        change = np.arctan2(np.sin(error), np.cos(error))
        yaw = previous_yaw + np.clip(change, -limit, limit)
        paths[:, j, 4] = np.where(np.linalg.norm(delta, axis=1) < 1e-12, previous_yaw, yaw)
    return paths


def _suffixes(roots, blocks, variants, dyn, targets, world, road):
    initial, forecasts, programs = [], [], []
    for toward, _, root_i, group in variants:
        release = blocks[root_i]['release_step']
        forecast = np.average(targets[release:, group, :2], axis=1, weights=world.weights[group])
        start = roots[root_i, release]
        if toward:
            j = min(round(1.5 / dyn.dt), len(forecast) - 1)
            normal = np.array([-road[1], road[0]])
            side = float(np.sign((start[:2] - forecast[0]) @ normal)) or 1.
            view = forecast[j] - 2.8 * road + side * 1.3 * normal
            drive = _speed_to(view, start[:2], j * dyn.dt, dyn.vmax)
            programs.append(([j], [drive, np.zeros(2)]))
        else:
            programs.append(([], [np.zeros(2)]))
        forecasts.append(forecast)
        initial.append(start)
    paths = _varying_motion(initial, forecasts, programs, dyn)
    out = []
    for path, (_, _, root_i, _) in zip(paths, variants):
        release = blocks[root_i]['release_step']
        out.append(np.vstack((roots[root_i, :release], path[:len(targets) - release])))
    return out


def build_bank(world, state, times, pending, modes, cfg, dyn, max_paths):
    """Keep V35's row order and cut states while sharing fixed-time operations."""
    t = np.asarray(times)
    if max_paths < 0 or max_paths > 24:
        raise ValueError('Require a physical candidate budget between 0 and 24')
    if max_paths == 0:
        return np.empty((0, len(t), 5)), [], {'candidate_labels': [], 'roots': []}
    state, pending = np.asarray(state), np.asarray(pending)
    modes = list(modes)
    if len(pending) < 2 or not np.allclose(state, pending[-1], rtol=0., atol=1e-8):
        raise ValueError('The pending controls must end at the candidate release state')
    targets, buses = world.predict(t)
    aim = np.average(targets[:, modes, :2], axis=1, weights=world.weights[modes])
    approach, _ = world.predict(np.array([0., .8]))
    road = _unit(np.average(approach[1, modes, :2] - approach[0, modes, :2], axis=0,
                            weights=world.weights[modes]))
    specs, reversals = _root_specs(world, state, t, modes, cfg, dyn, targets, buses, aim, road)
    root_count = min(max_paths, max(reversals + 1, 2, (max_paths + 1) // 2))
    root_specs = specs[:root_count]
    roots = _roots(root_specs, state, aim, dyn)
    blocks, candidates = [], []
    for i, (release, groups, priority) in enumerate(_native_splits(world, roots, t, pending, modes, cfg, dyn)):
        blocks.append(dict(rows=[i], groups=groups, release_step=release))
        for variant in (False, True):
            for rank, group in enumerate(priority):
                candidates.append((variant, rank, i, group))
    variants = sorted(candidates)[:max_paths - len(roots)]
    pieces, labels = [roots], [label for label, _, _ in root_specs]
    if variants:
        pieces.append(_suffixes(roots, blocks, variants, dyn, targets, world, road))
        for j, (toward, _, i, _) in enumerate(variants, start=len(roots)):
            blocks[i]['rows'].append(j)
            labels.append('view_suffix' if toward else 'brake_suffix')
    rest = specs[root_count:root_count + max_paths - len(labels)]
    if rest:
        pieces.append(_roots(rest, state, aim, dyn))
        labels.extend(label for label, _, _ in rest)
    return np.concatenate(pieces), blocks, {'candidate_labels': labels, 'roots': list(range(root_count))}
