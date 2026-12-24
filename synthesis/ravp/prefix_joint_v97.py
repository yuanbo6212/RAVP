"""First-call ablation of the shared observation constraint in V69 synthesis."""
from __future__ import annotations

from dataclasses import replace
from functools import partial
from inspect import getsource
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ravp import prefix_window_v96 as native


ARMS = ("incidental_observation", "joint_observation")
CAP_MS = 100
thresholds = native.thresholds
capped_scorer = native.capped_scorer
staged = native.staged


def select_optics(optics, step, release_extra, note, arm):
    """Keep the terminal faces and only toggle the first shared survey row."""
    (survey_ticks, survey_and_terminal), right = optics
    if survey_ticks[0] != step or len(survey_ticks) != len(survey_and_terminal):
        raise ValueError("The first optical row must be the shared survey window")
    if np.any(np.asarray(survey_ticks[1:]) <= step) or np.any(np.asarray(right[0]) <= step):
        raise ValueError("All remaining optical rows must be after the survey")
    use_survey = arm == "joint_observation"
    note.setdefault("survey_programs", []).append(
        dict(step=int(step), retained=use_survey, survey_faces=len(survey_and_terminal[0]),
             terminal_ticks=[list(map(int, survey_ticks[1:])), list(map(int, right[0]))]))
    offset = 0 if use_survey else 1
    return [(np.asarray(survey_ticks[offset:])-release_extra, survey_and_terminal[offset:]),
            (np.asarray(right[0])-release_extra, right[1])]


def instrumented_search():
    """Reuse the frozen generator, replacing only the optical program fed to its LP."""
    reference = native.REFERENCE_SEARCH
    source = getsource(reference)
    source = staged.replace(source,
        "            rays = [(np.asarray(ticks)-release_extra, facets) for ticks,facets in optical[0]]\n",
        "            rays = select_optics(optical[0], candidate.step, release_extra, note, arm)\n")
    source = staged.replace(source,
        "            note['lp'] += 1\n",
        "            note['lp'] += 1\n"
        "            attempt = dict(note['survey_programs'][-1], cut=int(candidate.cut), solved=solution is not None)\n"
        "            note.setdefault('survey_lp_attempts', []).append(attempt)\n")
    source = staged.replace(source,
        "            if not exact_partition(physical,basis,world,release,clock,inherited,request_tick,cut,wait,d):\n",
        "            attempt['partition_passed'] = exact_partition(\n"
        "                physical,basis,world,release,clock,inherited,request_tick,cut,wait,d)\n"
        "            if not attempt['partition_passed']:\n")
    scope = dict(reference.__globals__, select_optics=select_optics)
    source = staged.replace(source, "*, limits=Limits(),", "*, arm, ranked_candidates, limits=Limits(),")
    exec(compile(source, __file__, "exec"), scope)
    return scope["solve_request"]


SEARCH = instrumented_search()


def prepare_prefix(arm, cap_ms, request, inherited, started, core):
    """Keep V96's common candidate pool, original order and measured admission gates."""
    if arm not in ARMS or cap_ms != CAP_MS:
        raise ValueError(f"Unregistered experiment arm or cap: {arm}, {cap_ms}")
    gates = thresholds(cap_ms)
    began = perf_counter()
    remaining = gates["receipt_ms"] - 1000.*(began-started)
    limits = replace(native.handover.Limits(), wall_ms=min(gates["worker_ms"], max(0., remaining)))
    if remaining <= 0.:
        _, receipt = native.prepare_ordered("window", cap_ms, request, inherited, started, core)
        receipt.update(prefix_order=arm)
        return None, receipt

    ranking = {}
    ranker = partial(native.ordered_recipes, order="window", ranking=ranking, inherited=inherited)
    solve = partial(SEARCH, arm=arm, limits=limits, ranked_candidates=ranker)
    with patch.object(native.handover, "solve_request", solve):
        recipe, receipt = native.REFERENCE_PREPARE(request, inherited, started, core)
    receipt.update(wall_limit_ms=limits.wall_ms, prefix_order=arm, ranking=ranking)
    return recipe, receipt


def cap_coordinator(arm, cap_ms):
    """Use the same scored fallback, actual clock and policy execution on each arm."""
    with patch.object(native, "prepare_ordered", prepare_prefix):
        return native.cap_coordinator(arm, cap_ms)
