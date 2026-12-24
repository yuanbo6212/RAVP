"""Solve one six-mode bank against the latest compatible first release."""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import numpy as np

from ravp import late_rebuild_v58 as cached
from ravp.execution_schedule_v13 import buffer_slice
from ravp.execution_window_v14 import predict_wait_tracking
from ravp.fast_convex_v44 import FixedSplitLP
from ravp.fast_witness_v44 import compact_bank
from ravp.release_span_v56 import ReleaseSpan, prepare_span as stock_prepare
from ravp.retained_common_v54 import stage_common


class SingleSpanPlanner(cached.RecipePlanner):
    def decide(self,*args,**kwargs):
        record,info = super().decide(*args,**kwargs)
        first = info['early_window']
        if first.get('issued') and first.get('corridor',{}).get('single_span'):
            self._vehicle_turn_recipe = self._admitted_public_recipe
        return record,info


def build_corridor(world,state,times,pending,modes,cfg,d):
    request = world,state,times,pending,modes,cfg,d
    alternative = _build_span(request)
    return cached.build_corridor(*request) if alternative is None else alternative


def _build_span(request):
    planner = cached._caller.get()
    world,state,times,pending,modes,cfg,d = request
    if planner is None or planner._static_tail is None or modes!=list(range(6)):
        return None
    inherited_t,inherited = planner._static_tail
    wait = len(pending)-1
    base = round(times[0]/d.dt)
    request_tick = base-wait
    full = buffer_slice(inherited,round(inherited_t/d.dt),request_tick,wait+2,d.dt)
    if not np.array_equal(full[:len(pending)],pending):
        return None
    geometry = cached.nominal.online.frozen.corridor_geometry(*request)
    if geometry is None:
        return None
    facade,wing = geometry['walls']
    if wing[1,0]-facade[1,0]<=.33 or facade[0,1]-geometry['buses'][-1,0,1]<1.90:
        return None
    search = cached.nominal.PreparedSurvey(request,geometry)
    primary = search.primary()
    if primary is None or not 3.15<times[-1]-times[primary.step]<=3.2+1.e-7:
        return None
    cut = cached.nominal.earlier_cut(search,primary)
    if cut != primary.cut-1 or cut<=wait+2:
        return None
    candidate = replace(primary,cut=cut)
    recipe = cached.nominal.online.ready(search,candidate)
    if recipe is None:
        return None
    optical,(faces,(centres,halves)) = recipe
    basis = search.basis
    release = full[-1]
    body = np.r_[release[:2]@basis.T,release[2:4]@basis.T]
    model = FixedSplitLP(times[2:],cut-2,body,d,directions=16)
    rays = [(np.asarray(indices)-2,facets) for indices,facets in optical[0]]
    program = model.assemble(rays,schedules=faces[:,:,4:],obstacles=(centres[2:],halves))
    began = perf_counter()
    solution = program.solve()
    solver_ms = (perf_counter()-began)*1000.
    if solution is None:
        return None
    physical,margin = model.unpack(solution)
    paths,block = compact_bank(physical,basis,world,release,times[2:],full[-wait-1:],cut-2,d)
    hold = np.broadcast_to(full[-3:-1],(len(paths),2,full.shape[1]))
    bank = np.concatenate((hold,paths),axis=1)
    shared = np.vstack((full,paths[0,1:cut-2-wait+1]))
    stamps = (request_tick+np.arange(len(shared)))*d.dt
    observation,_,_ = world.observation_tokens(shared,stamps)
    groups = {}
    for mode in modes:
        groups.setdefault(observation[mode],[]).append(mode)
    groups = list(groups.values())
    if block['groups']!=groups or sorted(groups)!=[[m] for m in modes]:
        return None
    planner._admitted_public_recipe = cached.previous.LateSurveyReplan(search,candidate,recipe,request_tick*d.dt)
    return bank,dict(block,release_step=cut),dict(single_span=True,online_survey=True,solver_ms=solver_ms,
        latest_release_s=times[2],survey_clock_s=times[candidate.step],split_request_s=times[cut-wait],
        split_release_s=times[cut],optical_slack_m=margin,terminal_support_index=optical[1])


def prepare_existing(planner,info,nominal_pending,pending,t,mask,tracking,raw_misses,reserved):
    """Trim the already billed bank after matching every inherited release pose."""
    trace = info['early_window']
    proof = trace.get('corridor',{})
    if not proof.get('single_span'):
        return stock_prepare(planner,info,nominal_pending,pending,t,mask,tracking,raw_misses,reserved)
    contract = planner._early_contract
    note = dict(attempts=[],used=False,reason='pending_release_states_mismatch')
    if contract is None or not np.array_equal(contract['bank'][contract['root'],:3],pending[-3:]):
        return None,note
    began = perf_counter()
    dt = planner.d.dt
    tick = contract['origin']+1
    path = contract['bank'][contract['root']]
    cut = contract['cut']
    common_cap = round(planner.c.prefix_s/dt)-2
    hold = pending[-2:]
    frame = (tick+np.arange(2))*dt
    _,later = predict_wait_tracking(planner.w,planner.c,pending,t,mask,tracking,raw_misses)
    _,early = predict_wait_tracking(planner.w,planner.c,pending[:-1],t,mask,tracking,raw_misses)
    shortened = dict(contract,origin=tick,cut=cut-1,bank=contract['bank'][:,1:])
    command = path[1:common_cap+reserved+3]
    command,stamp = stage_common(planner,info,command,shortened,tick,reserved,mask)
    attempt = dict(reason='previously_admitted_span',assumed_release_s=frame[-1],row_charge=0,
        request_split_s=proof['split_request_s'],split_s=proof['split_release_s'],
        mode_tracking=later['planned_mode_tracking'],common_commit_steps=common_cap,groups=trace['blocks'][0]['groups'],
        assignments=contract['rows'])
    note.update(attempts=[attempt],reason='awaiting_release_state',certified_release_frames_s=frame,issued_hold_states=hold,
                recipe_hit=True,recipe_wall_ms=0.,build_wall_ms=(perf_counter()-began)*1000.)
    return ReleaseSpan(tick,frame,command,shortened,stamp,attempt,early['planned_mode_tracking']),note
