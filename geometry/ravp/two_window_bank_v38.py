"""Early road-aligned approaches with observation-conditioned window links."""
from __future__ import annotations

import numpy as np

from ravp.bridged_windows_v27 import staged_paths
from ravp.evidence_bank_v37 import build_bank as v37_bank
from ravp.natural_window_bank_fast_v35 import _native_splits
from ravp.natural_window_bank_v35 import _unit


REFERENCE_PATHS = 8
MAX_PATHS = 16


def _facade(world, state, target, road, margin):
    """Locate an ahead border whose far side is required by a possible turn."""
    normal = np.array([-road[1], road[0]])
    boxes = world.static
    present = (boxes[:, 0, 2] <= world.altitude) & (world.altitude <= boxes[:, 1, 2])
    centres = boxes.mean(axis=1)[:, :2]
    widths = (boxes[:, 1, :2] - boxes[:, 0, :2]) / 2
    road_min = centres @ road - widths @ abs(road)
    road_max = centres @ road + widths @ abs(road)
    side_min = centres @ normal - widths @ abs(normal)
    side_max = centres @ normal + widths @ abs(normal)
    lane = float(target[0, 0] @ normal)
    flank = np.where(lane >= centres @ normal, 1., -1.)
    edge = np.where(flank > 0, side_max, side_min)
    terminal_long = target[-1] @ road
    terminal_lat = target[-1] @ normal
    beyond = (terminal_long[None] > road_max[:, None]) & (terminal_long[None] < road_max[:, None]+3.)
    across = flank[:, None] * (terminal_lat[None] - edge[:, None]) < -margin
    ahead = (road_max > state[:2]@road + 2.) & (road_min < terminal_long.max())
    bordering = (flank*(lane-edge) > margin) & (flank*(lane-edge) < 7.)
    valid = np.flatnonzero(present & ahead & bordering & np.any(beyond & across, axis=1))
    if not len(valid):
        return None
    index = max(valid, key=lambda k: road_max[k]-road_min[k])
    return normal*flank[index], float(edge[index]*flank[index]), float(road_max[index]), beyond[index] & across[index]


def _velocity_to_lane(state, lateral, goal, duration, dyn):
    initial = state[2:4] @ lateral
    coast = (goal - state[:2]@lateral) / duration
    # Account for the constrained initial velocity while entering the lane.
    settle = min(.8, .25*duration)
    reference = (goal - state[:2]@lateral - .5*settle*initial) / (duration-.5*settle)
    return float(np.clip(reference, coast-.6, coast+.6).clip(-.65*dyn.vmax,.5*dyn.vmax))


def _proposals(world, state, times, pending, modes, cfg, dyn, limit):
    if limit < 1 or len(modes) < 2 or not len(world.static):
        return [], [], [], {}
    target, _ = world.predict(times)
    end = np.searchsorted(times, cfg.episode_s+1e-8, side='right')
    forecast = target[:, modes, :2]
    before = np.all(np.round(forecast/.25) == np.round(forecast[:, :1]/.25), axis=(1,2))
    distinct = np.flatnonzero(~before)
    if not len(distinct):
        return [], [], [], {}
    fork = int(distinct[0])
    cycle = len(pending)-1+round(cfg.prefix_s/dyn.dt)
    if fork < 2*cycle or end-fork < 2*cycle:
        return [], [], [], {}
    early, _ = world.predict(np.array([0., .8]))
    road = _unit(np.average(early[1,modes,:2]-early[0,modes,:2],axis=0,weights=world.weights[modes]))
    facade = _facade(world,state,forecast[:end],road,cfg.margin)
    if facade is None:
        return [], [], [], {}
    lateral, edge, wall_exit, turns_behind = facade
    duration = (end-1)*dyn.dt
    along = float(state[2:4] @ road)
    ramp = min(duration,max(0.,(dyn.vmax-along)/dyn.amax))
    furthest = state[:2]@road + along*ramp+.5*dyn.amax*ramp**2+dyn.vmax*(duration-ramp)
    if furthest < wall_exit-2.6:
        return [], [], [], {}

    aim = np.average(forecast,axis=1,weights=world.weights[modes])
    # Keep some outward offset in the first window and carry velocity into the
    # second window. The two roots exchange transverse clearance for progress.
    program = [(fork, .62, .38), (max(cycle, fork-cycle), 1.05, .52)]
    roots, intents, switches = [], [], []
    for k, offset, outward in program[:limit]:
        vy = _velocity_to_lane(state,lateral,edge+cfg.margin+offset,k*dyn.dt,dyn)
        controls = [dyn.vmax*road+vy*lateral, dyn.vmax*(road+outward*lateral)]
        roots.append(staged_paths(state,aim,dyn,[k],[[*controls]])[0])
        intents.append(controls)
        switches.append(k)
    groups_per_root = _native_splits(world,np.asarray(roots),times,pending,modes,cfg,dyn)
    paths, labels, blocks = list(roots), ['two_window_approach']*len(roots), []
    for i,(cut,groups,priority) in enumerate(groups_per_root):
        rows = [i]
        if cut is not None:
            for group in priority:
                if len(paths) >= limit:
                    break
                ids = [modes.index(mode) for mode in group]
                mean = np.average(forecast[cut:,ids],axis=1,weights=world.weights[group])
                enters_shadow = bool(np.any(turns_behind[ids]))
                drift = (mean[min(end-cut-1,cycle)]-mean[0]) @ lateral
                veer = .36 if enters_shadow else float(np.clip(drift*.34,-.1,.59))
                velocity = dyn.vmax*(road+veer*lateral)
                suffix = staged_paths(roots[i][cut],mean,dyn,[],[[velocity]])[0]
                rows.append(len(paths))
                paths.append(np.vstack((roots[i][:cut],suffix)))
                labels.append('two_window_suffix')
        blocks.append(dict(rows=rows,groups=groups,release_step=cut))
    metadata = dict(road=road, lateral=lateral, facade_edge=edge, facade_exit=wall_exit,
                    model_separation_step=fork, root_switches=switches, root_velocity_intents=intents)
    return paths, labels, blocks, metadata


def build_bank(world, state, times, pending, modes, cfg, dyn, max_paths):
    """Retain V37's proposals and reserve up to eight Q24 units for window links."""
    keep = min(max_paths,REFERENCE_PATHS)
    original, blocks, metadata = v37_bank(world,state,times,pending,modes,cfg,dyn,keep)
    extra, labels, suffix_blocks, geometry = _proposals(
        world,np.asarray(state),np.asarray(times),np.asarray(pending),list(modes),cfg,dyn,max_paths-keep)
    if not extra:
        return original,blocks,metadata
    offset = len(original)
    for block in suffix_blocks:
        block['rows'] = [row+offset for row in block['rows']]
    metadata['roots'].extend(block['rows'][0] for block in suffix_blocks)
    metadata['candidate_labels'].extend(labels)
    metadata['two_windows'] = geometry
    return np.concatenate((original,extra)),blocks+suffix_blocks,metadata
