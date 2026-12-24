"""Plan a first-release common prefix and six reachable observation suffixes."""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import numpy as np

from ravp import late_rebuild_v58 as cached
from ravp.execution_schedule_v13 import buffer_slice
from ravp.fast_convex_v44 import FixedSplitLP
from ravp.fast_witness_v44 import compact_bank


def build_corridor(world, state, times, pending, modes, cfg, d):
    planner = cached._caller.get()
    if planner is None or planner._static_tail is None or modes != list(range(6)):
        return None
    request = world, state, times, pending, modes, cfg, d
    inherited_t, inherited = planner._static_tail
    wait = len(pending)-1
    request_tick = round(times[0]/d.dt)-wait
    release_extra = 2
    full = buffer_slice(inherited, round(inherited_t/d.dt), request_tick, wait+release_extra, d.dt)
    if not np.array_equal(full[:len(pending)], pending):
        return None
    geometry = cached.nominal.online.frozen.corridor_geometry(*request)
    if geometry is None:
        return None
    facade, wing = geometry['walls']
    width = wing[1,0]-facade[1,0]
    road_gap = facade[0,1]-geometry['buses'][-1,0,1]
    if road_gap < 1.90:
        return None
    search = cached.nominal.PreparedSurvey(request, geometry)
    primary = search.primary()
    if primary is None:
        return None
    remaining = times[-1]-times[primary.step]
    early = 3.2+1.e-7 < remaining <= 3.2+d.dt+1.e-7
    if early:
        cut = primary.cut
        sensing_delay = cut-primary.step
        cycle = wait+round(cfg.prefix_s/d.dt)
        if primary.inner_view or not wait <= sensing_delay <= wait+1 or 0 < cut % cycle <= wait:
            return None
        handover = primary.handover
        if primary.ranks[0] > 0:
            shift = .5*d.dt
            handover = replace(handover, upper=handover.upper-shift, lower=handover.lower+shift)
        candidate = replace(primary, handover=handover)
    else:
        if width <= .33 or not 3.15 < remaining <= 3.2+1.e-7:
            return None
        cut = cached.nominal.earlier_cut(search, primary)
        if cut != primary.cut-1:
            return None
        candidate = replace(primary, cut=cut)
    if cut <= wait+release_extra:
        return None
    recipe = cached.nominal.online.ready(search, candidate)
    if recipe is None:
        return None
    optical, (faces, (centres, halves)) = recipe
    basis = search.basis
    release = full[-1]
    body = np.r_[release[:2]@basis.T, release[2:4]@basis.T]
    model = FixedSplitLP(times[release_extra:], cut-release_extra, body, d, directions=16)
    rays = [(np.asarray(indices)-release_extra, facets) for indices, facets in optical[0]]
    program = model.assemble(rays, schedules=faces[:,:,2*release_extra:], obstacles=(centres[release_extra:], halves))
    began = perf_counter()
    solution = program.solve()
    solver_ms = (perf_counter()-began)*1000.
    if solution is None:
        return None
    physical, margin = model.unpack(solution)
    paths, block = compact_bank(physical, basis, world, release, times[release_extra:], full[-wait-1:], cut-release_extra, d)
    hold = np.broadcast_to(full[-release_extra-1:-1], (len(paths), release_extra, full.shape[1]))
    bank = np.concatenate((hold, paths), axis=1)
    shared = np.vstack((pending, bank[0,1:cut-wait+1]))
    stamps = (request_tick+np.arange(len(shared)))*d.dt
    observation, _, _ = world.observation_tokens(shared, stamps)
    groups = {}
    for mode in modes:
        groups.setdefault(observation[mode], []).append(mode)
    groups = list(groups.values())
    if block['groups'] != groups or sorted(groups) != [[mode] for mode in modes]:
        return None
    planner._admitted_public_recipe = cached.previous.LateSurveyReplan(search, candidate, recipe, request_tick*d.dt)
    return bank, dict(block, release_step=cut), dict(
        single_span=True, online_survey=True, solver_ms=solver_ms, latest_release_s=times[release_extra],
        survey_clock_s=times[candidate.step], split_request_s=times[cut-wait], split_release_s=times[cut],
        optical_slack_m=margin, terminal_support_index=optical[1], v63_joint_completion=early,
    )
