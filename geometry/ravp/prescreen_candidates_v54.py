"""Use a tail infeasibility certificate before trying an earlier branch release."""
from __future__ import annotations

from dataclasses import replace

from ravp import window_candidates_v53 as previous
from ravp.near_handover_screen_v48 import AXIS_FACETS, tail_status


TAIL_FACETS = tuple(sorted((*AXIS_FACETS, 1, 4, 19, 22)))


def earlier_release(request, geometry):
    survey = previous.previous
    search = survey.frozen.LateSurvey(*request, geometry)
    primary = search.primary()
    if primary is None:
        return None

    remaining = search.times[-1] - search.times[primary.step]
    if not 3.15 < remaining <= 3.2 + 1.e-7:
        return None

    immediate = primary.step + search.wait
    cadence = round(search.cfg.prefix_s / search.d.dt) + search.wait
    if primary.cut - immediate != 1 or 0 < immediate % cadence <= search.wait:
        return None

    label, _ = next(survey.frozen.budgeted_candidates(search, primary))
    if label != 'retained':
        return None

    program = survey.ready(search, primary)
    if program is None:
        return None
    optics, swept = program
    if survey.projection_excludes(search, primary, optics, swept):
        return None

    # Cropping discards the initial-state constraint and pruning facets relaxes
    # the physical bounds. Status 2 certifies this unchanged release is infeasible.
    status = tail_status(search.times, primary.cut, optics[0], *swept, search.d,
                         directions=TAIL_FACETS, near_only=False)
    if status != 2:
        return None

    before = replace(primary, cut=immediate)
    bank = search.solve(before, optics, swept)
    if bank is None:
        return None
    rows, block, proof = bank
    checks = (dict(candidate='retained', status='all_boxes_tail_excluded'),
              dict(candidate='immediate_release', status='materialized'))
    return rows, block, dict(proof, v48_dispatch='window_search', v48_considered=checks)


def build_corridor(world, state, times, pending, modes, cfg, dynamics):
    request = world, state, times, pending, modes, cfg, dynamics
    survey = previous.previous
    baseline = survey.frozen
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

    bank = earlier_release(request, geometry)
    if bank is not None:
        return bank
    observed = []
    bank = survey.survey(request, geometry, trace=observed)
    return bank if bank is not None else previous.search_windows(request, geometry, observed)
