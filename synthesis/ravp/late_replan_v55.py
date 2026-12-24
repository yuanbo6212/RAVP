"""Rebuild an admitted survey corridor from a delayed public release forecast."""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import numpy as np

from ravp import online_handover_v52 as survey
from ravp.execution_window_v14 import predict_wait_tracking
from ravp.fast_convex_v44 import FixedSplitLP
from ravp.fast_witness_v44 import compact_bank
from ravp.joint_survey_v47 import Handover
from ravp.planner_early_window_v39 import EPS
from ravp.planner_natural_window_v35 import task_risk


class LateSurveyReplan:
    """Keep the observation and split clocks fixed while changing the trunk."""

    @classmethod
    def prepare(cls, planner, trace, nominal_pending, request_s, modes):
        proof = trace.get('corridor',{})
        if not trace.get('issued') or trace.get('stage')!='initial' or modes!=list(range(6)):
            return None
        if [n['status'] for n in proof.get('v48_considered',())]!=[
                'all_boxes_tail_excluded','materialized']:
            return None
        cfg,d,world = planner.c,planner.d,planner.w
        dt = d.dt
        start_tick = round(request_s/dt)+len(nominal_pending)-1
        times = np.arange(start_tick,round(cfg.episode_s/dt)+1)*dt
        state = nominal_pending[-1]
        args = world,state,times,nominal_pending,modes,cfg,d
        geometry = survey.frozen.corridor_geometry(*args)
        if geometry is None:
            return None
        search = survey.frozen.LateSurvey(*args,geometry)
        primary = search.primary()
        if primary is None or abs(times[primary.step]-proof['survey_clock_s'])>EPS:
            return None
        cut = round(proof['split_release_s']/dt)-start_tick
        if cut!=primary.step+search.wait:
            return None
        candidate = replace(primary,cut=cut,handover=Handover(*proof['v47_schedule']),
                            ranks=tuple(proof['terminal_support_index']))
        recipe = survey.ready(search,candidate)
        return None if recipe is None else cls(search,candidate,recipe,request_s)

    def __init__(self, search, candidate, recipe, request_s):
        self.search = search
        self.candidate = candidate
        self.optical,self.swept = recipe
        self.request_s = request_s

    def solve(self, planner, pending, mask, tracking, raw_misses, room):
        """Evaluate every new row using the wait forecast from this release."""
        search,candidate = self.search,self.candidate
        dt,wait = search.d.dt,search.wait
        delay = len(pending)-1
        offset = delay-wait
        clock = search.times[offset:]
        shift = round(clock[0]/dt)
        cut = candidate.cut-offset
        note = dict(assumed_release_s=clock[0], surveyed_s=search.times[candidate.step],
                    request_split_s=search.times[candidate.cut-wait], split_s=clock[cut],
                    row_charge=0, solved=False, reason='outside_replan_room')
        if not 0<offset<=2 or room<7 or cut<=wait or candidate.step<=offset:
            return None,note
        common_cap = round(search.cfg.prefix_s/dt)-offset
        state,basis = pending[-1],search.basis
        body = np.r_[state[:2]@basis.T,state[2:4]@basis.T]
        ray_rows = [(np.asarray(ticks)-offset,rows) for ticks,rows in self.optical[0]]
        faces,(centres,half) = self.swept
        model = FixedSplitLP(clock,cut,body,search.d,directions=24)
        program = model.assemble(ray_rows,schedules=faces[:,:,2*offset:],obstacles=(centres[offset:],half))
        started = perf_counter()
        result = program.solve()
        note.update(lp_ms=(perf_counter()-started)*1000.,solved=result is not None,reason='infeasible')
        if result is None:
            return None,note
        physical,reserve = model.unpack(result)
        paths,block = compact_bank(physical,basis,search.world,state,clock,pending[-wait-1:],cut,search.d)
        assert len(paths)<=7
        note.update(row_charge=len(paths),optical_slack_m=reserve)

        request_tick = shift+cut-wait
        past = np.vstack((pending,paths[0,1:request_tick-shift+1]))
        stamps = (round(self.request_s/dt)+np.arange(len(past)))*dt
        observations,_,_ = search.world.observation_tokens(past,stamps)
        groups_by_token = {}
        for mode in search.modes:
            groups_by_token.setdefault(observations[mode],[]).append(mode)
        groups = list(groups_by_token.values())
        forecast,wait_log = predict_wait_tracking(search.world,search.cfg,pending,self.request_s,
                                                   mask,tracking,raw_misses)
        old_forecast = planner.wait_tracking
        planner.wait_tracking = forecast
        try:
            safe,visible,profiles = planner._check_early(paths,clock,search.modes)
        finally:
            planner.wait_tracking = old_forecast
        valid = safe & ~np.array([[task_risk(p) for p in row] for row in profiles])
        note.update(reason='native_task_rejected', groups=groups, compact_groups=block['groups'])
        assignments = {}
        for group in groups:
            eligible = np.flatnonzero(valid[:,group].all(axis=1))
            if not len(eligible):
                return None,note
            chosen = min(eligible,key=lambda i:(planner._score(paths,visible,profiles,group,
                                                                 [i]*len(group),search.modes),i))
            assignments.update(dict.fromkeys(group,int(chosen)))
        assert all(np.array_equal(paths[0,:cut+1],paths[row,:cut+1]) for row in assignments.values())
        contract = dict(origin=shift,cut=cut,bank=paths,root=0,rows=assignments)
        common = paths[0,:common_cap+wait+1]
        note.update(reason='certified',assignments=assignments,mode_tracking=wait_log['planned_mode_tracking'],
                    common_commit_steps=common_cap, paths=paths)
        return (common,contract),note
