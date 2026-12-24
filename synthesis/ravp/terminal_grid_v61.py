"""Compile the same two-frame terminal nodes with one final pose audit per XY."""
from __future__ import annotations

import numpy as np

from ravp.reachable_split_v43 import forward_box
from ravp.windows_v2 import collision_free


def usable(world, camera, target, traffic):
    delta = target[:2] - camera
    yaw = np.arctan2(delta[:, 1], delta[:, 0])
    pose = np.c_[camera, np.zeros_like(camera), yaw]
    seen = world.camera(pose, target, traffic)
    safe = collision_free(pose, world.static, traffic, world.bus_half,
                          altitude=world.altitude, margin=.354)
    return seen & safe


def terminal_nodes(world, timestamps, geom, mode, side, d, width, compact=False):
    """Remove duplicate last-frame ray casts without changing grid order or ranking."""
    basis = geom['basis']
    lo, hi = forward_box(geom['body'], timestamps[-1]-timestamps[0], d.vmax, d.amax)
    views, cars = world.predict(timestamps[-2:])
    centre = cars[-1, mode, 0, :2] @ basis.T
    wall, wing = geom['walls']
    xmin = min(wall[1, 0], wing[1, 0])-1.4
    x = np.arange(max(xmin, lo[0]), hi[0]+1e-9, .16)
    choose_y = centre[1]+(1-2*side)*(geom['half'][1]+.37)
    low, high = (choose_y, choose_y+1.3) if side == 0 else (wing[1, 1]+.38, choose_y)
    if low > high or not len(x):
        return np.empty((0, 4))
    y = np.unique(np.r_[np.linspace(low, high, int(np.ceil((high-low)/.13))+1), choose_y])
    desired_y = choose_y if side == 0 else .55*(low+high)
    if compact:
        y = y[abs(y-desired_y) < .56]

    points = np.column_stack((np.repeat(x, len(y)), np.tile(y, len(x))))
    points = points[usable(world, points @ basis.T, views[-1, mode], cars[-1, mode])]
    velocities = ((2.35,1.24),(2.65,1.18),(2.86,.80),(2.65,1.43)) if side == 0 else (
        (2.81,-.60),(2.9,0.),(2.81,.55),(2.62,-.20))
    terminal = np.column_stack((np.repeat(points, len(velocities), axis=0),
                                np.tile(velocities, (len(points), 1))))
    camera = (terminal[:, :2]-(timestamps[-1]-timestamps[-2])*terminal[:, 2:]) @ basis.T
    terminal = terminal[usable(world, camera, views[-2, mode], cars[-2, mode])]
    if not len(terminal):
        return terminal

    desired_x = wall[1, 0]+.05 if side == 0 else wing[1, 0]+.06
    merit = .75*abs(terminal[:,0]-desired_x)+.30*abs(terminal[:,1]-desired_y)+.03*(d.vmax-terminal[:,2])
    picked = []
    for i in np.argsort(merit, kind='stable'):
        row = terminal[i]
        if all(np.linalg.norm(row[:2]-previous[:2]) > .17 for previous in picked):
            picked.append(row)
        if len(picked) >= width:
            break
    return np.asarray(picked)
