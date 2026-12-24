"""Cover two release frames with one solved corridor and an issued hold."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ravp.execution_schedule_v13 import interval_dynamics
from ravp.execution_window_v14 import predict_wait_tracking
from ravp.late_replan_v55 import LateSurveyReplan
from ravp.retained_common_v54 import stage_common
from ravp.windows_v2 import safe_segments


@dataclass
class ReleaseSpan:
    first_tick: int
    clock: np.ndarray
    command: np.ndarray
    contract: dict
    stamp: dict | None
    attempt: dict
    early_tracking: list

    def select(self,tick):
        offset = tick-self.first_tick
        if offset not in (0,1):
            return None
        contract = dict(self.contract,origin=tick,cut=self.contract['cut']-offset,
                        bank=self.contract['bank'][:,offset:])
        stamp = self.stamp
        if stamp is not None and offset:
            stamp = dict(stamp,base_tick=tick,original_commit=stamp['original_commit']-offset,
                         original_rows=stamp['original_rows']-offset,prepared_rows=stamp['prepared_rows']-offset)
        attempt = dict(self.attempt,solver_release_s=self.attempt['assumed_release_s'],
                       assumed_release_s=self.clock[offset],paths=contract['bank'],
                       mode_tracking=self.attempt['mode_tracking'] if offset else self.early_tracking,
                       common_commit_steps=self.attempt['common_commit_steps']+1-offset)
        return self.command[offset:],contract,stamp,attempt


def prepare_span(planner, info, nominal_pending, pending, t, mask, tracking, raw_misses, reserved):
    """Use the same known pending motion in every still-supported mode."""
    assert len(pending)==reserved+3
    ledger = info['candidate_work']
    note = dict(attempts=[],used=False,reason='recipe_unavailable')
    modes = planner._worlds(mask)
    recipe = LateSurveyReplan.prepare(planner,info['early_window'],nominal_pending,t,modes)
    if recipe is None:
        return None,note
    world,cfg,d = planner.w,planner.c,planner.d
    steps = len(pending)-1
    first_tick = round(t/d.dt)+steps-1
    hold = pending[-2:]
    stamps = (first_tick+np.arange(2))*d.dt
    _, traffic = world.predict(stamps)
    guard = cfg.margin+(d.amax+world.bus_amax)*d.dt**2/8
    hold_is_safe = interval_dynamics(hold,d.dt,d)['valid'] and safe_segments(
        hold[None,None],traffic[:,modes].transpose(1,0,2,3)[None],world.static,world.bus_half,
        altitude=world.altitude,margin=guard).all()
    if not hold_is_safe:
        note['reason'] = 'issued_hold_rejected'
        return None,note
    candidate,attempt = recipe.solve(planner,pending,mask,tracking,raw_misses,ledger['cap']-ledger['total'])
    ledger['late_replan_charge'] = attempt['row_charge']
    ledger['total'] += attempt['row_charge']
    note.update(attempts=[attempt],reason=attempt['reason'],certified_release_frames_s=stamps)
    if candidate is None:
        return None,note
    late_command,late_contract = candidate
    assert late_contract['origin']==first_tick+1
    bank = late_contract['bank']
    assert np.allclose(bank[:,0],hold[-1],atol=1.e-9,rtol=0.)
    shared = np.broadcast_to(hold[:1],(len(bank),1,hold.shape[1]))
    contract = dict(late_contract,origin=first_tick,cut=late_contract['cut']+1,bank=np.concatenate((shared,bank),axis=1))
    command = np.concatenate((hold[:1],late_command))
    command,stamp = stage_common(planner,info,command,contract,first_tick,reserved,mask)
    _,early_log = predict_wait_tracking(world,cfg,pending[:-1],t,mask,tracking,raw_misses)
    note.update(reason='awaiting_release_state',issued_hold_states=hold)
    return ReleaseSpan(first_tick,stamps,command,contract,stamp,attempt,early_log['planned_mode_tracking']),note
