"""Early movement primitives for an observation-conditioned two-window plan."""
from __future__ import annotations

import numpy as np

from ravp.bridged_windows_v27 import staged_paths
from ravp.natural_window_bank_v35 import _unit
from ravp.two_window_bank_v38 import _facade


ROOT_COUNT = 2
# Steer into the road-side observation band, level off before a possible
# target turn, and retain a small side velocity for the subsequent connection.
PHASE_FRACTIONS = np.array([3., 7., 11., 13.]) / 13.
HEADING_DEGREES = np.array([[-36., -26.5, -23.5, 3., -5.],
                            [-41., -31., -26., 0., -8.]])


def target_partition(world, path, times, pending, modes, fork, end, routes, cfg, dyn):
    """Find a release using only tokens available at its request tick."""
    wait = len(pending) - 1
    cycle = wait + round(cfg.prefix_s / dyn.dt)
    first = ((fork + wait + cycle - 1) // cycle) * cycle
    last = min(first + cycle, end - 1 - cfg.reid_frames)
    releases = range(first, last + 1, cycle)
    if not releases:
        return None, [], []
    last_request = releases[-1] - wait
    common = np.vstack((pending, path[1:last_request+1]))
    ticks = round(times[0] / dyn.dt) - wait + np.arange(len(common))
    tokens, _, _ = world.observation_tokens(common, ticks * dyn.dt)
    best = None
    for step in releases:
        groups = {}
        for mode in modes:
            groups.setdefault(tokens[mode][:step+1], []).append(mode)
        observed = list(groups.values())
        ambiguous = sum(len(group) for group in observed if len({routes[i] for i in group}) > 1)
        score = (ambiguous, -len(observed), step)
        if best is None or score < best[0]:
            best = score, step, observed
        if ambiguous == 0 and len(observed) == len(modes):
            break
    if best is None or len(best[2])<2:
        return None, [], []
    return best[1], best[2], [best[0][0], -best[0][1]]


def build_roots(world, state, times, pending, modes, cfg, dyn):
    """Generate at most two road-relative roots, without accessing a realized mode."""
    if len(modes) < 2 or len(pending)<2 or not len(world.static):
        return []
    state, times, pending = np.asarray(state), np.asarray(times), np.asarray(pending)
    modes = list(modes)
    end = np.searchsorted(times, cfg.episode_s+1e-8, side='right')
    target, _ = world.predict(times)
    forecast = target[:, modes, :2]
    quantized = np.round(forecast[:end] / .25).astype(int)
    fork_steps = np.flatnonzero(np.any(quantized!=quantized[:, :1], axis=(1, 2)))
    if not len(fork_steps):
        return []
    fork = int(fork_steps[0])
    cycle = len(pending)-1+round(cfg.prefix_s/dyn.dt)
    if fork < 3*cycle or end-fork < 2*cycle:
        return []
    approach, _ = world.predict(np.array([0., .8]))
    road = _unit(np.average(approach[1,modes,:2]-approach[0,modes,:2],
                            axis=0, weights=world.weights[modes]))
    facade = _facade(world, state, forecast[:end], road, cfg.margin)
    if facade is None:
        return []
    lateral, edge, exit_, _ = facade
    duration = (end-1)*dyn.dt
    along = float(state[2:4] @ road)
    ramp = min(duration, max(0., (dyn.vmax-along)/dyn.amax))
    outer = state[:2] @ road + along*ramp + .5*dyn.amax*ramp**2 + dyn.vmax*(duration-ramp)
    if outer < exit_-2.6:
        return []

    aim = np.average(forecast, axis=1, weights=world.weights[modes])
    steps = np.rint(PHASE_FRACTIONS*fork).astype(int)
    headings = np.deg2rad(HEADING_DEGREES)
    intents = dyn.vmax*(np.cos(headings)[...,None]*road + np.sin(headings)[...,None]*lateral)
    paths = staged_paths(state,aim,dyn,steps,intents)
    routes = {mode:tuple(quantized[:,i].ravel()) for i,mode in enumerate(modes)}
    roots = []
    for index, path in enumerate(paths):
        release, groups, ambiguity = target_partition(world,path,times,pending,modes,fork,end,routes,cfg,dyn)
        roots.append(dict(path=path,release_step=release,groups=groups,road=road,lateral=lateral,
                          facade_edge=edge,facade_exit=exit_,fork_step=fork,root_index=index,
                          switches=steps,velocity_intents=intents[index],partition_quality=ambiguity))
    return roots
