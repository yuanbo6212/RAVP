"""Optimize observation separation and terminal visibility on the same approach."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from ravp.corridor_forward_v40 import build_corridor as fallback_bank
from ravp.corridor_margin_v41 import EPS, corridor_geometry, materialize
from ravp.moving_corridor_v40 import LinearRows, wing_row


SPLIT_FLOOR_M = 0.03


def upper_bus_ray(limits, node, point, center, half, reserve, padding):
    """Require the camera ray to pass above both ends of the traffic box."""
    tx, ty = point[:2]
    top = center[1] + half[1] + padding
    far = center[0] + half[0]
    if far >= tx - EPS:
        return False
    for edge in (center[0] - half[0], far):
        a, b = ty - top, edge - tx
        limits.add([*node[:2], reserve], [a, b, np.hypot(a, b)], edge*ty - top*tx)
    return True


def solve_joint(state, clock, geometry, cfg, d, bus_amax, crossings, *,
                split_floor_m=0.002, split_weight=0., traffic_padding_m=0.,
                early_continuity=False, late_continuity=False):
    """Optimize two signed reserves over a common trajectory and two continuations."""
    cut, wait = geometry['cut'], geometry['wait']
    target, buses, half = (geometry[k] for k in ('branch_targets', 'buses', 'half'))
    size, dt = len(clock), d.dt
    first = np.arange(size*4).reshape(size,4)
    alternate = np.arange(size*4,(2*size-cut-1)*4).reshape(-1,4)
    second = np.vstack((first[:cut+1], alternate))
    split_slack = (2*size-cut-1)*4
    terminal_slack = split_slack + 1
    equal, limits = LinearRows(terminal_slack+1), LinearRows(terminal_slack+1)
    angles = (np.arange(24)+.5)*2*np.pi/24
    unit = tuple(zip(np.cos(angles), np.sin(angles)))
    scale = np.cos(np.pi/24)*.999
    for column, value in zip(first[0], state):
        equal.add([column], [1.], value)
    wall, wing = geometry['walls']
    clearance = cfg.margin+(d.amax+bus_amax)*dt**2/8+.012
    bus_envelope = half + clearance + [0., traffic_padding_m]
    split_frames = (cut-wait-1, cut-wait)
    if split_frames[0] < 0:
        return None
    for tick in split_frames:
        if not upper_bus_ray(limits, first[tick], target[tick,0], buses[tick,0],
                             half, split_slack, .002+traffic_padding_m):
            return None
        limits.add([first[tick,1]], [-1.], -wing[1,1]-clearance)
    if early_continuity:
        for tick in range(split_frames[-1] - 2*cfg.loss_frames,
                          split_frames[-1], cfg.loss_frames):
            if tick >= 0 and not upper_bus_ray(limits, first[tick], target[tick,0],
                                               buses[tick,0], half, split_slack,
                                               .002+traffic_padding_m):
                return None
    late_frames = (size - cfg.reid_frames - cfg.loss_frames, size - cfg.reid_frames - 1)
    for side_index, row in enumerate((first, second)):
        crossing = crossings[side_index]
        side = -1. if side_index==0 else 1.
        segment = int(np.searchsorted(clock, crossing-EPS, side='right')-1)
        if 0 <= segment < size-1:
            f = (crossing-clock[segment])/dt
            if EPS < f < 1.-EPS:
                center = (1.-f)*buses[segment,0]+f*buses[segment+1,0]
                a, b = row[segment:segment+2,:2]
                limits.add([a[0], b[0]], [1.-f, f], center[0]-bus_envelope[0])
                limits.add([a[1], b[1]], [side*(1.-f), side*f],
                           side*center[1]-bus_envelope[1])
        for j, node in enumerate(row):
            x, y, vx, vy = node
            if j and (side_index==0 or j>cut):
                before = row[j-1]
                for axis in (0,1):
                    equal.add([node[axis], before[axis], node[axis+2], before[axis+2]],
                              [1., -1., -dt/2, -dt/2], 0.)
                for u, v in unit:
                    limits.add([vx, vy], [u, v], d.vmax*scale)
                    limits.add([vx, vy, *before[2:]], [u, v, -u, -v], d.amax*dt*scale*.999)
            limits.add([y], [1.], wall[0,1]-clearance)
            if clock[j] >= geometry['wing_start']:
                limits.add([y], [-1.], -wing[1,1]-clearance)
            center = buses[j,0]
            terminal = j >= size-cfg.reid_frames
            if clock[j] <= crossing+EPS:
                limits.add([x], [1.], center[0]-bus_envelope[0])
            if clock[j] >= crossing-EPS:
                cols, coef = ([y, terminal_slack], [side, 1.]) if terminal else ([y], [side])
                limits.add(cols, coef, side*center[1]-bus_envelope[1])
            if j <= cut and side_index==0:
                opposite = buses[j,1]
                if clock[j] <= crossings[2]+EPS:
                    limits.add([y], [-1.], -opposite[1]-bus_envelope[1])
                if clock[j] >= crossings[2]-EPS:
                    limits.add([x], [-1.], -opposite[0]-bus_envelope[0])
            if terminal:
                current = target[j,side_index]
                cols, coef, upper = wing_row(node, current, geometry['walls'][side_index],
                                             1 if side_index==0 else -1)
                span = (current[1]-wing[1,1]-clearance if side_index==0
                        else wall[0,1]-clearance-current[1])
                if span <= 0.:
                    return None
                limits.add([*cols, terminal_slack], [*coef, span], upper-.025)
            elif (late_continuity and side_index==0 and j in late_frames
                  and target[j,0,1] > wall[0,1]+EPS):
                cols, coef, upper = wing_row(node, target[j,0], wall, 1)
                limits.add(cols, coef, upper-.025)
    objective = np.zeros(terminal_slack+1)
    objective[split_slack] = -split_weight
    objective[terminal_slack] = -1.
    bounds = [(None,None)]*split_slack+[(split_floor_m,.5), (0.,.5)]
    ae, be = equal.arrays()
    au, bu = limits.arrays()
    result = linprog(objective, A_ub=au, b_ub=bu, A_eq=ae, b_eq=be,
                     bounds=bounds, method='highs')
    if not result.success:
        return None
    return (np.asarray([result.x[first], result.x[second]]),
            float(result.x[terminal_slack]), float(result.x[split_slack]))


def joint_bank(world, state, times, pending, modes, cfg, d, *, split_floor_m=.002,
               split_weight=0., traffic_padding_m=0., lower_fraction=.2,
               upper_shift_s=0., early_continuity=False, late_continuity=False):
    """Produce a single bank and confirm the separating frames with the native camera."""
    geom = corridor_geometry(world,state,times,pending,modes,cfg,d)
    if geom is None:
        return None
    upper, lower, other = geom['crossings']
    crossings = (upper+upper_shift_s, lower+lower_fraction*d.dt, other)
    solved = solve_joint(geom['body'], times, geom, cfg, d, world.bus_amax, crossings,
                         split_floor_m=split_floor_m, split_weight=split_weight,
                         traffic_padding_m=traffic_padding_m, early_continuity=early_continuity,
                         late_continuity=late_continuity)
    if solved is None or solved[1] <= 1e-6:
        return None
    paths_and_groups = materialize(world, state, times, pending, modes, cfg, d, geom,
                                   solved[:2], crossings, cfg.reid_frames)
    if paths_and_groups is None:
        return None
    paths, block, diag = paths_and_groups
    cut_request = geom['cut'] - geom['wait']
    ticks = np.array([cut_request-1, cut_request])
    target, buses = world.predict(times[ticks])
    native_target = geom['branch_targets'][ticks[0],0,:2]
    projected = target[0,modes,:2] @ geom['basis'].T
    matched = np.flatnonzero(np.all(np.isclose(projected,native_target,rtol=0.,atol=EPS),axis=1)
                             & geom['near'])
    if len(matched) != 1:
        return None
    focus = modes[int(matched[0])]
    if not world.camera(paths[0,ticks],target[:,focus],buses[:,focus]).all():
        return None
    diag.update(split_frames_s=times[ticks], split_mode=focus, split_margin_m=solved[2],
                traffic_padding_m=traffic_padding_m, early_continuity=early_continuity,
                late_continuity=late_continuity)
    return paths, block, diag


def build_corridor(world, state, times, pending, modes, cfg, d):
    """Use a causal two-window bank or the corrected reference corridor."""
    candidate = joint_bank(world,state,times,pending,modes,cfg,d,split_floor_m=SPLIT_FLOOR_M,
                           early_continuity=True,late_continuity=True)
    return candidate if candidate is not None else fallback_bank(world,state,times,pending,modes,cfg,d)
