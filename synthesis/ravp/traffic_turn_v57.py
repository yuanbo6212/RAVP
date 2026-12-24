"""Use a conservative eight-direction motion model for the observed vehicle turn."""
from __future__ import annotations

from inspect import getsource

import numpy as np

from ravp import traffic_turn_v56 as reference
from ravp.execution_schedule_v13 import interval_dynamics
from ravp.execution_window_v14 import predict_wait_tracking
from ravp.release_span_v56 import ReleaseSpan
from ravp.windows_v2 import safe_segments


def _reduced_turn():
    # FixedSplitLP tightens facet bounds by cos(pi/n), so the octagon is
    # inscribed in the same Euclidean speed and acceleration limits.
    source = getsource(reference.earlier_turn)
    assert source.count('directions=24')==1
    bindings = dict(vars(reference))
    exec(compile(source.replace('directions=24','directions=8'),__file__,'exec'),bindings)
    return bindings['earlier_turn']


_solve_turn = _reduced_turn()


def prepare_turn(planner, first, pending, t, mask, status, misses, room, reserved):
    """Solve at the later frame and admit the earlier frame through the issued hold."""
    assert len(pending)==reserved+2
    world,cfg,d = planner.w,planner.c,planner.d
    first_tick = round(t/d.dt)+reserved
    hold = pending[-2:]
    clock = (first_tick+np.arange(len(hold)))*d.dt
    previous = first.get('retained_common')
    if previous is None or previous['certified_extra_tick']<first_tick+1:
        return None,dict(reason='no_certified_pending_hold',row_charge=0)
    if not interval_dynamics(hold,d.dt,d)['valid']:
        return None,dict(reason='invalid_pending_hold_dynamics',row_charge=0)
    modes = planner._worlds(mask)
    _,traffic = world.predict(clock)
    guard = cfg.margin+(d.amax+world.bus_amax)*d.dt**2/8
    if not safe_segments(hold[None,None],traffic[:,modes].transpose(1,0,2,3)[None],
                         world.static,world.bus_half,altitude=world.altitude,margin=guard).all():
        return None,dict(reason='blocked_pending_hold',row_charge=0)

    result,note = _solve_turn(planner,first,pending,t,mask,status,misses,room,reserved,early_optics=True)
    if result is None:
        return None,note
    command,contract = result
    assert contract['origin']==first_tick+1
    bank = contract['bank']
    assert np.allclose(bank[:,0],hold[-1],atol=1.e-9,rtol=0.)
    shared = np.broadcast_to(hold[:1],(len(bank),1,hold.shape[1]))
    contract = dict(contract,origin=first_tick,cut=contract['cut']+1,bank=np.concatenate((shared,bank),axis=1))
    _,early_log = predict_wait_tracking(world,cfg,pending[:-1],t,mask,status,misses)
    command = np.concatenate((hold[:1],command))
    return ReleaseSpan(first_tick,clock,command,contract,None,note,early_log['planned_mode_tracking']),note
