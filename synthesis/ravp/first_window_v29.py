"""Generate an observation-window stop or a turn after a resolved target fork."""
from __future__ import annotations

import numpy as np


def slot_approach(world, state, target, direction, dynamics, margin):
    """Brake at the near edge of a gap between two occluding walls."""
    speed = float(state[2:4] @ direction)
    if speed < .8*dynamics.vmax:
        return None
    cross = np.array([-direction[1], direction[0]])
    start = float(state[:2] @ direction)
    ahead = float(target[-1] @ direction)
    span = sorted([float(state[:2] @ cross), float(target[-1] @ cross)])
    blocks = []
    for box in world.static:
        if not box[0,2] <= world.altitude <= box[1,2]:
            continue
        near, far = sorted(box[:,:2] @ direction)
        left, right = sorted(box[:,:2] @ cross)
        if min(right,span[1])-max(left,span[0]) > margin:
            blocks.append((near,far,left,right))
    slots = []
    for near,far,left,right in blocks:
        if not near <= start < far or right-left < 5.:
            continue
        for second,_,second_left,second_right in blocks:
            width = second-far
            if (2*margin < width <= 2.5 and ahead >= second+margin and
                    min(right,second_right)-max(left,second_left) > margin):
                slots.append((far,width))
    if not slots:
        return None
    edge,width = min(slots)
    goal = edge+.1*width
    deceleration = .98*dynamics.amax
    cruise = .8*dynamics.vmax
    settling = (speed-cruise)/deceleration
    approach = speed*settling-.5*deceleration*settling**2
    coast = (goal-start-approach-cruise**2/(2*deceleration))/cruise
    if coast < 0.:
        return None
    switch = round((settling+coast)/dynamics.dt)+1
    return ('wall_slot', (switch,), np.array([cruise*direction, -.25*dynamics.vmax*direction]))


def fork_brake(state, target, direction, dynamics, elapsed):
    """Decelerate a cross-track overrun while the camera turns to a resolved route."""
    along = float(state[2:4] @ direction)
    cross = np.array([-direction[1],direction[0]])
    cross_speed = float(state[2:4] @ cross)
    offset = target[0]-state[:2]
    if (elapsed > .8 or not -.45*dynamics.vmax < along < 0. or
            abs(cross_speed) < .8*dynamics.vmax or abs(offset @ cross) < 2. or
            cross_speed*(offset @ cross) <= 0. or offset @ direction < 2.):
        return None
    settle = .93*abs(cross_speed)/(.98*dynamics.amax)
    switch = round(settle/dynamics.dt)
    return ('fork_brake', (switch,), np.array([-.25*dynamics.vmax*direction, [0.,0.]]))
