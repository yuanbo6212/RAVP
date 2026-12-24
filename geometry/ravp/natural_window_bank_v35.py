"""Geometry-relative common prefixes and observation-consistent continuations."""
from __future__ import annotations

import numpy as np

from ravp.bridged_windows_v27 import staged_paths
from ravp.planner_far_side_v30_pilot import facade_switch, far_side_geometry


def _unit(value):
    length = np.linalg.norm(value)
    return value / length if length > 1e-9 else np.array([1., 0.])


def _speed_to(point, origin, duration, vmax):
    intended = (point - origin) / max(duration, .1)
    return intended / max(1., np.linalg.norm(intended) / vmax)


def _root_specs(world, state, times, modes, cfg, dyn, targets, buses, aim, road):
    """Use traffic drift, a bordering facade, and reachable viewing offsets."""
    normal = np.array([-road[1], road[0]])
    dt = dyn.dt
    end = np.searchsorted(times, cfg.episode_s + 1e-8, side='right')
    specs = []
    change = round((cfg.episode_s - 1.1 - times[0]) / dt)
    bus_step = min(round(.8 / dt), len(times) - 1)
    if (change > 0 and buses.shape[-2]
            and np.allclose(buses[:, modes], buses[:, modes[:1]], atol=1e-10, rtol=0.)):
        shift = (buses[bus_step, modes[0], :, :2] - buses[0, modes[0], :, :2]) @ normal
        lateral = float(shift[np.argmax(abs(shift))])
        if abs(lateral) >= .1:
            away = -np.sign(lateral) * normal
            for fraction in (.65, .85, 1.):
                initial = dyn.vmax * (road / 3. + fraction * away)
                specs.append((f'bus_reversal_{fraction:g}', (change,), [initial, dyn.vmax * road / 6.]))
    reversal_count = len(specs)

    corner = far_side_geometry(world, state, modes, targets[:end], buses[:end], cfg, dyn)
    if corner is not None:
        _, _, route, advance, velocities = corner
        switch = facade_switch(state, route, advance, velocities[0], dyn, end - 1)
        if switch is not None:
            specs.append(('far_facade', (switch,), velocities))

    j = min(round(1.7 / dt), end - 1)
    k = min(round(3.1 / dt), end - 1)
    side = float(np.sign((state[:2] - aim[0]) @ normal)) or 1.
    view_poses = (('view_same_side', -3.2, 2.0 * side), ('view_centre', -3.0, 0.),
                  ('view_opposite_side', -2.3, -2.0 * side), ('view_forward', -1.8, 1.2 * side))
    if j > 0:
        for name, behind, lateral in view_poses:
            first = aim[j] + behind * road + lateral * normal
            second = aim[k] + behind * road + lateral * normal
            one = _speed_to(first, state[:2], j * dt, dyn.vmax)
            two = _speed_to(second, first, (k - j) * dt, dyn.vmax) if k > j else np.zeros(2)
            specs.append((name, (j,), [one, two]))

    for fraction in (.5, .82, .99):
        specs.append((f'road_{fraction:g}', (), [fraction * dyn.vmax * road]))
    specs.append(('hold', (), [np.zeros(2)]))
    specs.append(('keep_velocity', (), [state[2:4]]))
    for f in (.4, .7, .95):
        for direction in (normal, -normal, -road):
            specs.append(('view_offset', (), [f * dyn.vmax * direction]))
    return specs, reversal_count


def _split(world, path, times, pending, modes, cfg, dyn):
    """Group hypotheses by predicted observations through a request tick."""
    wait = len(pending) - 1
    cycle = wait + round(cfg.prefix_s / dyn.dt)
    end = np.searchsorted(times, cfg.episode_s + 1e-8, side='right')
    releases = range(cycle, end - cfg.reid_frames, cycle)
    if len(modes) < 2 or not releases:
        return None, [], []
    last_request = releases[-1] - wait
    # After the last actionable request no extra tokens can affect this bank.
    observed = np.vstack((pending, path[1:last_request + 1]))
    clock = times[0] + (np.arange(len(observed)) - wait) * dyn.dt
    histories, seen, _ = world.observation_tokens(observed, clock)
    for release in releases:
        groups = {}
        for mode in modes:
            groups.setdefault(histories[mode][:release + 1], []).append(mode)
        if len(groups) > 1:
            # Generate dedicated alternatives for poorly observed groups first.
            def risk(group):
                missed = (~seen[wait:, group]).sum(axis=0)
                return float((missed + (~seen[-1, group]) * 4) @ world.weights[group])
            priorities = sorted(groups.values(), key=lambda group: (-risk(group), group[0]))
            return release, list(groups.values()), priorities
    return None, [], []


def _suffix(root, release, group, dyn, targets, world, road, reposition):
    forecast = np.average(targets[release:, group, :2], axis=1, weights=world.weights[group])
    state = root[release]
    if reposition:
        normal = np.array([-road[1], road[0]])
        j = min(round(1.5 / dyn.dt), len(forecast) - 1)
        side = float(np.sign((state[:2] - forecast[0]) @ normal)) or 1.
        view = forecast[j] - 2.8 * road + side * 1.3 * normal
        drive = _speed_to(view, state[:2], j * dyn.dt, dyn.vmax)
        moves, switching = [[drive, np.zeros(2)]], [j]
    else:
        moves, switching = [[np.zeros(2)]], []
    piece = staged_paths(state, forecast, dyn, switching, moves)[0]
    return np.vstack((root[:release], piece))


def build_bank(world, state, times, pending, modes, cfg, dyn, max_paths):
    """Return physical rows, common-prefix blocks, and generation metadata.

    The first time is the compensated release. The pending trajectory includes
    the current request and each already-issued state through that release.
    Each block partitions all supported modes at its future request. Physical
    feasibility and task scores are evaluated by the caller.
    """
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
    paths, blocks, labels, pending_suffixes = [], [], [], []
    for i, (label, switches, controls) in enumerate(specs[:root_count]):
        root = staged_paths(state, aim, dyn, switches, [controls])[0]
        release, groups, priority = _split(world, root, t, pending, modes, cfg, dyn)
        blocks.append(dict(rows=[i], groups=groups, release_step=release))
        paths.append(root)
        labels.append(label)
        if release is not None:
            for variant in (False, True):
                for rank, group in enumerate(priority):
                    pending_suffixes.append((variant, rank, i, group))

    for toward, _, i, group in sorted(pending_suffixes):
        if len(paths) >= max_paths:
            break
        block = blocks[i]
        release = block['release_step']
        branch = _suffix(paths[i], release, group, dyn, targets, world, road, toward)
        block['rows'].append(len(paths))
        paths.append(branch)
        labels.append('view_suffix' if toward else 'brake_suffix')
    for name, switches, controls in specs[root_count:]:
        if len(paths) >= max_paths:
            break
        paths.append(staged_paths(state, aim, dyn, switches, [controls])[0])
        labels.append(name)
    return np.asarray(paths), blocks, {'candidate_labels': labels, 'roots': list(range(root_count))}
