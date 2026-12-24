"""Compile a replacement common approach after observing the vehicle direction."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ravp.execution_window_v14 import predict_wait_tracking
from ravp.fast_convex_v44 import FixedSplitLP
from ravp.fast_witness_v44 import OpticalCache
from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.joint_survey_v47 import collision_faces
from ravp.late_replan_v55 import LateSurveyReplan
from ravp.planner_natural_window_v35 import task_risk


def driven_paths(physical, state, basis, world, times, cut, d, modes):
    target, _ = world.predict(times)
    paths = np.zeros((*physical.shape[:2], 5))
    paths[:, :, :2] = physical[:, :, :2] @ basis
    paths[:, :, 2:4] = physical[:, :, 2:4] @ basis
    paths[:, 0] = state
    goal = np.average(target[:, modes, :2], axis=1, weights=world.weights[modes])
    track_yaw_batch(paths, goal, d)
    paths[1, :cut+1] = paths[0, :cut+1]
    return paths, target


def observed_far_vehicle(search, modes):
    """Both future vehicle directions must be predicted before using the actual support."""
    _, traffic = search.world.predict(search.times[-1:])
    progress = traffic[0, :, 0, :2] @ search.basis[0]
    return progress.max() - progress.min() > 1.e-8 and np.allclose(
        progress[modes], progress.min(), rtol=0., atol=1.e-8)


def terminal_facets(search, clock, state, modes):
    facade, wing = search.geometry['walls']
    horizon = clock[:-2]
    target, _ = search.world.predict(horizon[-1:])
    lateral = target[0,modes,:2] @ search.basis[1]
    mode = modes[int(lateral.argmin())]
    cache = OpticalCache(horizon,search.world,search.basis,state,search.d,[mode])
    x = wing[1,0] - .30
    y = facade[0,1] - .36
    guide = np.zeros((len(horizon),2))
    guide[cache.window] = np.c_[x-2.8*(horizon[-1]-horizon[cache.window]),np.full(2,y)] @ search.basis
    return cache.select([guide])


def earlier_turn(planner, first, pending, t, mask, tracking, misses, room, reserved, *, early_optics=False):
    """Replan all still-possible target turns using the observed vehicle support."""
    modes = planner._worlds(mask)
    note = dict(reason='unresolved_or_near_vehicle', row_charge=0)
    if len(modes) != 3 or room < 8:
        return None, note
    recipe = getattr(planner,'_vehicle_turn_recipe',None)
    if recipe is None or recipe.request_s != first['t']:
        previous = first['info']['early_window']
        recipe = LateSurveyReplan.prepare(planner,previous,np.asarray(first['forecast_waiting_states']),
                                          first['t'],planner._worlds(first['mask']))
    if recipe is None or not observed_far_vehicle(recipe.search, modes):
        return None, note
    search, candidate = recipe.search, recipe.candidate
    d = search.d
    origin = round(t/d.dt) + len(pending)-1
    offset = origin - round(search.times[0]/d.dt)
    cut = candidate.cut-offset
    if not 0 < offset < candidate.step or cut <= search.wait:
        note['reason'] = 'outside_survey_approach'
        return None, note
    state, basis = pending[-1], search.basis
    clock = search.times[offset:]
    body = np.r_[state[:2] @ basis.T, state[2:4] @ basis.T]
    layout, (centres, half) = recipe.swept
    wing, = np.flatnonzero(np.any(layout[0] == 0, axis=1) & (np.arange(len(half)) >= 2))
    schedule = replace(candidate.handover, lower_wall=candidate.handover.lower_wall-.15)
    faces = collision_faces(clock, schedule, len(half), wing)
    keep = np.r_[1, np.arange(2,len(half))]
    model = FixedSplitLP(clock, cut, body, d, directions=24)
    optics = [(np.asarray(frames)-offset, facets) for frames, facets in recipe.optical[0]]
    if early_optics:
        additional = terminal_facets(search,clock,state,modes)
        if additional is None:
            note['reason'] = 'no_early_sightline'
            return None,note
        frames, facets = optics[1]
        early_frames, early_facets = additional[0]
        optics[1] = (np.r_[frames,early_frames],[*facets,*early_facets])
    program = model.assemble(optics, schedules=faces[:,keep], obstacles=(centres[offset:,keep],half[keep]))
    solution = program.solve(method='highs-ds')
    if solution is None:
        note['reason'] = 'observed_vehicle_turn_infeasible'
        return None, note
    physical, slack = model.unpack(solution)
    paths, target = driven_paths(physical, state, basis, search.world, clock, cut, d, modes)
    request_tick = origin+cut-reserved
    past = np.vstack((pending,paths[0,1:request_tick-origin+1]))
    stamps = (round(t/d.dt)+np.arange(len(past)))*d.dt
    tokens, _, _ = search.world.observation_tokens(past, stamps)
    note.update(row_charge=1, reason='target_groups_unresolved')
    if len({tokens[m] for m in modes}) != len(modes):
        return None, note
    rows = [paths[0]]
    for mode in modes:
        for path in paths:
            row = path.copy()
            track_yaw_batch(row[None,cut:],target[cut:,mode,:2],d)
            rows.append(row)
    bank = np.array(rows)
    note.update(row_charge=len(bank), reason='admission_failed')
    predicted, log = predict_wait_tracking(search.world,search.cfg,pending,t,mask,tracking,misses)
    reference = planner.wait_tracking
    planner.wait_tracking = predicted
    try:
        safe, visible, profiles = planner._check_early(bank,clock,modes)
    finally:
        planner.wait_tracking = reference
    selected = {}
    for col, mode in enumerate(modes):
        possible = [1+2*col,2+2*col]
        options = [row for row in possible if safe[row,col] and not task_risk(profiles[row][col])]
        if not options:
            return None, note
        selected[mode] = min(options,key=lambda row:planner._score(bank,visible,profiles,[col],[row],modes))
    commit = round(search.cfg.prefix_s/d.dt) - (len(pending)-1-reserved)
    if commit < 1:
        note['reason'] = 'missed_next_request_clock'
        return None, note
    template = bank[0,:commit+reserved+1]
    contract = dict(origin=origin,cut=cut,bank=bank,root=0,rows=selected)
    note.update(reason='ready', paths=bank, assignments=selected, split_s=clock[cut],
                request_split_s=request_tick*d.dt, assumed_release_s=clock[0], optical_slack_m=slack,
                mode_tracking=log['planned_mode_tracking'], common_commit_steps=commit)
    return (template,contract),note
