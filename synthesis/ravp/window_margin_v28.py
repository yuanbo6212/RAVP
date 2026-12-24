"""Geometry-relative common approaches before a three-way observation split."""

from __future__ import annotations

import numpy as np

def _velocities(route, normal, angles, fractions, vmax):
    radians = np.deg2rad(angles)
    directions = np.cos(radians[:, None])*route + np.sin(radians[:, None])*normal
    return vmax*np.asarray(fractions)[:, None]*directions


def gate_spec(world, state, times, modes, targets, buses, *, margin, vmax):
    """Return a shared velocity program when a route forks by a long wall.

    Axis and polarity follow the target's predicted approach and lateral turn.
    The first heading aims between its original lane and the near facade at a
    usable distance from the far end. The intermediate slower phase leaves
    time for the delayed observation group to choose its own continuation.
    """
    if len(modes) < 3 or len(times) < 11:
        return None
    dt = float(times[1]-times[0])
    positions = targets[:, modes, :2]
    if len({positions[:, i].tobytes() for i in range(len(modes))}) != 3:
        return None
    leading = int(np.argmax(world.weights[list(modes)]))
    approach = positions[min(5, len(times)-1), leading]-positions[0, leading]
    axis = int(np.argmax(abs(approach)))
    across = 1-axis
    sign = float(np.sign(approach[axis]))
    if not sign or abs(approach[axis]) < .5:
        return None
    route = np.eye(2)[axis]*sign
    ranking = []
    for mode in modes:
        path = targets[:, mode, :2]
        side_motion = path[-1, across]-path[0, across]
        if abs(side_motion) < 3.:
            continue
        normal_sign = float(np.sign(side_motion))
        normal = np.eye(2)[across]*normal_sign
        lateral_motion = (targets[-1, modes, :2]-targets[0, modes, :2])@normal
        if set(np.sign(np.where(abs(lateral_motion) > 1., lateral_motion, 0.))) != {-1., 0., 1.}:
            continue
        turns = np.flatnonzero(abs(np.diff(path[:, across])) > .03)
        if not len(turns):
            continue
        turn = int(turns[0])+1
        first_switch = turn-round(.2/dt)
        second_switch = turn+round(.9/dt)
        if not 1 <= first_switch < second_switch < len(times):
            continue
        turn_distance = float(path[turn]@route)
        lane = float(path[0]@normal)
        location = np.asarray(state[:2])
        for box in world.static:
            if not box[0, 2] <= world.altitude <= box[1, 2]:
                continue
            wall_near, wall_far = sorted(box[:, :2]@route)
            face_start = float(np.min(box[:, :2]@normal))
            if (wall_far-wall_near < 5. or not 0. <= turn_distance-wall_far <= 3.
                    or lane >= face_start-margin or location@normal >= face_start-margin
                    or path[-1]@normal <= face_start+margin):
                continue
            remaining = wall_far-float(location@route)-2*margin
            if remaining <= 0.:
                continue
            aim = .5*(lane+face_start)
            tilt = float(np.rad2deg(np.arctan2(aim-location@normal,remaining)))
            if not 6. <= tilt <= 32.:
                continue
            wall_relative = float(turn_distance-wall_far)
            bus_progress = float(np.mean((buses[turn, mode, :, :2]-buses[0, mode, :, :2])@route))
            if bus_progress <= 0.:
                continue
            corner = (axis,across,int(sign),int(-normal_sign),float(wall_far*sign),face_start*normal_sign)
            score = (-float(world.weights[mode]),wall_relative,-bus_progress,mode)
            ranking.append((score,corner,int(mode),normal,(first_switch,second_switch),tilt))
    if not ranking:
        return None
    _,corner,preferred,normal,switches,tilt = min(ranking,key=lambda item:item[0])
    drive = _velocities(route,normal,[tilt,tilt-1.,tilt+9.],[.99,.5,1.],vmax)
    return corner,preferred,route,normal,switches,drive


def child_spec(targets, times, group, preferred, release, route, normal, *, vmax):
    """Return physical velocity programs for a delayed observed group.

    ``release`` is the tick index into ``times`` and ``targets``. Unresolved
    directions share each supplied candidate and must be jointly evaluated.
    """
    if len(times)-release < 2 or not group:
        return []
    dt = float(times[1]-times[0])
    path = targets[release:, group, :2]
    distinct = len({path[:, i].tobytes() for i in range(len(group))})
    if distinct==3:
        return [((round(.8/dt),),_velocities(route,normal,[22.5,-45.],[.82,.98],vmax))]
    displacement = path[-1]-path[0]
    side = displacement@normal
    forward = displacement@route
    programs = []
    if np.any((abs(side) <= 1.) & (forward > .5)):
        programs.append(((round(1.3/dt),round(2.3/dt)),_velocities(route,normal,[26.,55.,160.],[1.,1.,.46],vmax)))
    if np.any(side < -1.):
        programs.append(((round(1.3/dt),),_velocities(route,normal,[135.,0.],[1.,0.],vmax)))
    if not programs and preferred not in group:
        programs.append(((round(.8/dt),),_velocities(route,normal,[22.5,-45.],[.82,.98],vmax)))
    return programs
