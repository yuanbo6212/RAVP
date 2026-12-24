"""Share one public corridor forecast across release screening and window search."""
from __future__ import annotations

from dataclasses import replace

from ravp import online_handover_v52 as online, window_candidates_v53 as windows
from ravp.near_handover_screen_v48 import AXIS_FACETS, tail_status
from ravp.prescreen_candidates_v54 import TAIL_FACETS


class PreparedSurvey(online.frozen.LateSurvey):
    """Cache optical rows and collision faces for this request only."""

    def __init__(self, request, geometry):
        super().__init__(*request, geometry)
        self.optical_programs = {}
        self.collision_programs = {}
        self.blocked = set()

    def optical_key(self, candidate):
        view = candidate.step, candidate.inner_view
        shifted = self.shifted_view is not None and self.shifted_view[0] == view
        return view, candidate.ranks, shifted

    def optics(self, candidate):
        key = self.optical_key(candidate)
        if key not in self.optical_programs:
            self.optical_programs[key] = super().optics(candidate)
        return self.optical_programs[key]

    def obstacle_program(self, candidate):
        key = candidate.handover
        if key not in self.collision_programs:
            self.collision_programs[key] = super().obstacle_program(candidate)
        return self.collision_programs[key]

    def block(self, candidate):
        self.blocked.add((candidate, self.optical_key(candidate)))

    def blocked_candidate(self, candidate):
        return (candidate, self.optical_key(candidate)) in self.blocked


def earlier_cut(search, primary):
    cut = primary.step + search.wait
    cadence = round(search.cfg.prefix_s / search.d.dt) + search.wait
    return cut if cut < primary.cut and (cut % cadence == 0 or cut % cadence > search.wait) else None


def early_bank(search, candidate, optics, swept):
    remaining = search.times[-1] - search.times[candidate.step]
    cut = earlier_cut(search, candidate)
    if not 3.15 < remaining <= 3.2 + 1.e-7 or cut != candidate.cut - 1:
        return None
    args = optics[0], *swept, search.d
    if tail_status(search.times, candidate.cut, *args, directions=TAIL_FACETS, near_only=False) != 2:
        return None

    # Both checks operate on a relaxation of one fixed optical and face program.
    search.block(candidate)
    immediate = replace(candidate, cut=cut)
    if tail_status(search.times, cut, *args, directions=AXIS_FACETS, near_only=False) == 2:
        search.block(immediate)
        return None

    bank = search.solve(immediate, optics, swept)
    if bank is None:
        search.block(immediate)
        return None
    rows, block, proof = bank
    checks = (dict(candidate='retained', status='all_boxes_tail_excluded'),
              dict(candidate='immediate_release', status='materialized'))
    return rows, block, dict(proof, v48_dispatch='window_search', v48_considered=checks)


def survey_bank(search, primary, checks):
    joint = online.previous
    for index, (label, candidate) in enumerate(online.frozen.budgeted_candidates(search, primary)):
        program = online.ready(search, candidate)
        if program is None:
            checks.append(dict(candidate=label, status='missing_geometry'))
            continue
        optics, swept = program
        if online.projection_excludes(search, candidate, optics, swept):
            checks.append(dict(candidate=label, status='excluded'))
            continue
        if index == 0 and label == 'retained':
            bank = early_bank(search, candidate, optics, swept)
            if bank is not None:
                return bank

        remaining = search.times[-1] - search.times[candidate.step]
        if 3.2 + 1.e-7 < remaining <= 3.2 + search.d.dt + 1.e-7:
            if joint.preview_infeasible(search, candidate, optics, swept):
                checks.append(dict(candidate=label, status='prefix_excluded'))
                candidate = online.timing_shift(candidate, far=.5 * search.d.dt)
                swept = search.obstacle_program(candidate)
                if swept is None or joint.preview_infeasible(search, candidate, optics, swept):
                    checks.append(dict(candidate='far_handover', status='prefix_excluded'))
                    return None
                label = 'far_handover'
        elif remaining <= 3.2 + 1.e-7:
            early = remaining > 3.15
            if early and joint.preview_infeasible(search, candidate, optics, swept):
                return None
            if online.tail_excludes(search, candidate, optics, swept):
                checks.append(dict(candidate=label, status='late_reach_excluded'))
                if early:
                    shift = .5 * search.d.dt
                    repair = online.timing_shift(candidate, upper=-shift, lower=shift)
                    swept = search.obstacle_program(repair)
                    if swept is None:
                        return None
                    label = 'handover_repair'
                    if online.projection_excludes(search, repair, optics, swept):
                        checks.append(dict(candidate=label, status='excluded'))
                        repair = online.timing_shift(replace(candidate, handover=primary.handover),
                                                     upper=-search.d.dt, lower=-search.d.dt)
                        swept = search.obstacle_program(repair)
                        label = 'near_handover'
                        if swept is None or online.projection_excludes(search, repair, optics, swept):
                            checks.append(dict(candidate=label, status='excluded'))
                            return None
                        if online.tail_excludes(search, repair, optics, swept):
                            checks.append(dict(candidate=label, status='late_reach_excluded'))
                            return None
                    candidate = repair
                else:
                    candidate = search.repair(primary)
                    if candidate is None:
                        return None
                    program = online.ready(search, candidate)
                    if program is None:
                        return None
                    optics, swept = program
                    label = 'view_repair'
                if online.projection_excludes(search, candidate, optics, swept):
                    checks.append(dict(candidate=label, status='excluded'))
                    return None

        bank = None if search.blocked_candidate(candidate) else search.solve(candidate, optics, swept)
        if bank is None:
            search.block(candidate)
        checks.append(dict(candidate=label, status='materialized' if bank is not None else 'failed'))
        if bank is None:
            return None
        rows, block, proof = bank
        return rows, block, dict(proof, v48_dispatch=label, v48_considered=tuple(checks))
    return None


def window_bank(search, primary, observed):
    search.shifted_view = None
    screened, models, checks = [], {}, []
    full_room = windows.FULL_LIMIT - int(any(note['status'] == 'failed' for note in observed))
    cut = earlier_cut(search, primary)
    immediate = None
    if cut is not None:
        immediate = replace(primary, cut=cut)
        program = online.ready(search, immediate)
        if program is not None:
            optical, swept = program
            if search.blocked_candidate(immediate):
                checks.append(dict(candidate='immediate_release', status='cached_rejection'))
            elif not online.projection_excludes(search, immediate, optical, swept):
                reserve = windows.coarse_reserve(search, immediate, optical, swept, models)
                checks.append(dict(candidate='immediate_release', status='coarse_excluded' if reserve is None
                                   else 'coarse_admission', optical_bound_m=reserve))
                if reserve is not None:
                    bank = search.solve(immediate, optical, swept)
                    full_room -= 1
                    checks.append(dict(candidate='immediate_release', status='materialized' if bank is not None
                                       else 'failed'))
                    if bank is not None:
                        rows, block, proof = bank
                        return rows, block, dict(proof, v48_dispatch='window_search',
                                                 v48_considered=tuple((*observed, *checks)))
                    if full_room == 0:
                        return None

    ordered = sorted((entry for entry in windows.proposals(search, primary) if entry[1] != immediate),
                     key=lambda row: -row[0])
    screen_room = windows.SCREEN_LIMIT - int(bool(checks))
    for preference, candidate, optical, swept in ordered[:screen_room]:
        if search.blocked_candidate(candidate):
            continue
        reserve = windows.coarse_reserve(search, candidate, optical, swept, models)
        checks.append(dict(candidate='window_search', status='coarse_excluded' if reserve is None
                           else 'coarse_admission', optical_bound_m=reserve, preference=preference))
        if reserve is not None:
            screened.append((reserve, preference, candidate, optical, swept))
    for _, _, candidate, optical, swept in sorted(screened, key=lambda row: (-row[0], -row[1]))[:full_room]:
        bank = search.solve(candidate, optical, swept)
        checks.append(dict(candidate='window_search', status='materialized' if bank is not None else 'failed'))
        if bank is not None:
            rows, block, proof = bank
            return rows, block, dict(proof, v48_dispatch='window_search', v48_considered=tuple((*observed, *checks)))
    return None


def build_corridor(world, state, times, pending, modes, cfg, dynamics):
    request = world, state, times, pending, modes, cfg, dynamics
    baseline = online.frozen
    if list(modes) != list(range(6)):
        return baseline.dispatch(*request)
    geometry = baseline.corridor_geometry(*request)
    if geometry is None:
        return baseline.dispatch(*request)
    facade, wing = geometry['walls']
    if wing[1, 0] - facade[1, 0] <= .33:
        return None if baseline.reject_legacy_tail(*request) else baseline.dispatch(*request)
    if facade[0, 1] - geometry['buses'][-1, 0, 1] < 1.90:
        return baseline.dispatch(*request)

    search = PreparedSurvey(request, geometry)
    primary = search.primary()
    if primary is None:
        return None
    observed = []
    bank = survey_bank(search, primary, observed)
    return bank if bank is not None else window_bank(search, primary, observed)
