"""Compare two observation gates on V97's archived first-request candidate work."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from inspect import getsource
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import audit_native_late_split_v87 as late
from experiments import run_prefix_joint_v97 as v97
from experiments.run_first_timing_v64 import optimized_motion
from experiments.run_recovery_resume_v21 import load_world
from ravp.dynamics_v2 import DynamicsConfig
from ravp.execution_schedule_v13 import buffer_slice
from ravp.fallback_process_v67 import TransferableForecast
from ravp.planner_natural_window_v35 import task_risk
from ravp.planner_v2 import Config


IO = v97.IO
PANEL = v97.panel
AUDIT = late.audit
NATIVE = v97.method.native
MODES = tuple(range(6))


def archive_search():
    """Preserve V97's search and record each feasible LP before either gate."""
    reference = NATIVE.REFERENCE_SEARCH
    substitute = NATIVE.staged.replace
    source = getsource(reference)
    source = substitute(source,
        "            rays = [(np.asarray(ticks)-release_extra, facets) for ticks,facets in optical[0]]\n",
        "            rays = select_optics(optical[0], candidate.step, release_extra, note, arm)\n")
    source = substitute(source,
        "            note['lp'] += 1\n",
        "            note['lp'] += 1\n"
        "            attempt = dict(note['survey_programs'][-1], cut=int(candidate.cut), solved=solution is not None)\n"
        "            note.setdefault('survey_lp_attempts', []).append(attempt)\n")
    source = substitute(source,
        "            if not exact_partition(physical,basis,world,release,clock,inherited,request_tick,cut,wait,d):\n",
        "            attempt['partition_passed'] = exact_partition(\n"
        "                physical,basis,world,release,clock,inherited,request_tick,cut,wait,d)\n"
        "            capture.append((physical.copy(), basis, cut, candidate, margin))\n"
        "            if not attempt['partition_passed']:\n")
    source = substitute(source, "*, limits=Limits(),", "*, arm, capture, ranked_candidates, limits=Limits(),")
    scope = dict(reference.__globals__, select_optics=v97.method.select_optics)
    exec(compile(source, __file__, "exec"), scope)
    return scope["solve_request"]


SEARCH = archive_search()


def predicted_bank(physical, basis, world, release, clock, waiting, cut, dynamics):
    """Use all six stock yaw templates as the common library for both gates."""
    def singleton_templates(states, times):
        return MODES, None, None

    template_world = SimpleNamespace(predict=world.predict, weights=world.weights,
                                     observation_tokens=singleton_templates)
    bank, block = NATIVE.handover.compact_bank(physical, basis, template_world, release, clock, waiting,
                                               cut, dynamics)
    assert block['groups'] == [[mode] for mode in MODES] and len(bank) == 7
    return bank


def prepend_held_states(bank, inherited, release_extra):
    extension = inherited[-release_extra-1:-1]
    hold = np.broadcast_to(extension, (len(bank), *extension.shape))
    return np.concatenate((hold, bank), axis=1)


def group_rows(groups, eligible):
    return [sorted(set.intersection(*(set(eligible[mode]) for mode in group))) for group in groups]


def audit_candidate(raw_bank, cut, req, metadata, config):
    """Audit every action in every scenario, then screen the same table twice."""
    cfg = Config(**config)
    waiting = np.asarray(req['forecast_waiting_states'])
    times = AUDIT.horizon(req['planned_t'], raw_bank.shape[1], cfg.dt)
    hold = AUDIT.horizon(req['t'], len(waiting), cfg.dt)
    request_index = cut - (len(waiting) - 1)
    assert request_index >= 0 and np.all(times[cut] - times[request_index] >= .3 - 1e-8)
    assert np.all(raw_bank[:, :cut+1] == raw_bank[0, :cut+1])
    np.testing.assert_array_equal(raw_bank[0, 0], waiting[-1])
    groups, six, _ = AUDIT.native_partition(raw_bank, waiting, metadata, hold, times, 0, request_index,
                                             dict.fromkeys(MODES, 0))

    prefix = AUDIT.continuous_verification(raw_bank[:, :cut+1], metadata, config,
                                           times[:cut+1], 0, cut, {})
    eligible = {mode: [] for mode in MODES}
    task_eligible = {mode: [] for mode in MODES}
    stats = Counter()
    if not prefix:
        for row in range(len(raw_bank)):
            profiles = AUDIT.profiles_of(metadata, cfg, req['tracking'], waiting, hold,
                                         raw_bank, times, dict.fromkeys(MODES, row))
            for mode, (seen, profile) in profiles.items():
                if profile['failed'] or profile['terminal_unconfirmed']:
                    stats['geometric_task_failure'] += 1
                    continue
                suffix = AUDIT.continuous_verification(raw_bank[:, cut:], metadata, config,
                                                       times[cut:], 0, 0, {mode: row})
                if suffix:
                    stats['unsafe_or_dynamically_invalid_suffix'] += 1
                    continue
                task_eligible[mode].append(row)
                if task_risk(profile) or not all(seen[-cfg.reid_frames:]):
                    stats['additional_native_bank_criteria_failure'] += 1
                    continue
                eligible[mode].append(row)

    available = group_rows(groups, eligible)
    covered = all(available)
    chosen = [rows[0] if rows else None for rows in available]
    task_available = group_rows(groups, task_eligible)
    task_covered = all(task_available)
    return dict(observation_groups=groups, strict_partition=six, strict_admissible=six and covered,
                coverage_admissible=covered, legal_rows_by_mode=eligible,
                legal_rows_by_group=available, chosen_rows_by_group=chosen,
                geometric_task=dict(strict_admissible=six and task_covered, coverage_admissible=task_covered,
                                   legal_rows_by_mode=task_eligible, legal_rows_by_group=task_available),
                common_prefix_failures=prefix, row_mode_failures=stats,
                submission_s=float(times[request_index]), activation_s=float(times[cut]),
                path_count=len(raw_bank),
                deadline_check='native first-status task risk plus the final two detections',
                bank_sha256=AUDIT.native.fingerprint(raw_bank))


def replay_request(req, arm, record, metadata, config, memory):
    old = record['worker_completed']
    archived = old['search']
    if not archived['lp']:
        return []
    cfg = Config(**config)
    d = DynamicsConfig(dt=cfg.dt)
    waiting = np.asarray(req['forecast_waiting_states'])
    request_tick = round(req['t']/d.dt)
    planned_tick = round(req['planned_t']/d.dt)
    pending_tick = round(req['pending_start_t']/d.dt)
    inherited = buffer_slice(req['pending_buffer'], pending_tick, request_tick, len(waiting)+1, d.dt)
    np.testing.assert_array_equal(inherited[:len(waiting)], waiting)
    clock = np.arange(planned_tick, round(cfg.episode_s/d.dt)+1)*d.dt
    world = TransferableForecast(load_world(metadata))
    request = world, waiting[-1], clock, waiting, list(MODES), cfg, d

    ranking, captured = {}, []
    limits = replace(NATIVE.handover.Limits(), max_recipes=archived['recipes'], max_lp=archived['lp'],
                     wall_ms=np.inf)
    ranker = partial(NATIVE.ordered_recipes, order='window', ranking=ranking, inherited=inherited)
    with optimized_motion():
        _, recreated = SEARCH(request, inherited, arm=arm, capture=captured,
                              ranked_candidates=ranker, limits=limits)
    assert ranking['pool_sha256'] == old['ranking']['pool_sha256'], (arm, ranking, old['ranking'])
    keys = ('recipes', 'lp', 'lp_feasible', 'screens', 'survey_programs', 'survey_lp_attempts')
    assert all(IO.clean(recreated[key]) == archived[key] for key in keys), (arm, recreated, archived)
    assert len(captured) == archived['lp_feasible']

    release_extra = archived['release_extra']
    full_attempts = [entry for entry in archived['survey_lp_attempts'] if entry['solved']]
    results = []
    for (physical, basis, cut, candidate, margin), archived_attempt in zip(captured, full_attempts, strict=True):
        bank_args = (physical, basis, world, inherited[-1], clock[release_extra:],
                     inherited[-len(waiting):], cut, d)
        bank = predicted_bank(*bank_args)
        evaluation = cached_audit(bank, inherited, release_extra, candidate, req, metadata, config, memory)
        assert evaluation['strict_partition'] == archived_attempt['partition_passed'], (arm, evaluation)
        group_bank, block = NATIVE.handover.compact_bank(*bank_args)
        assert sorted(block['groups']) == evaluation['observation_groups'] and len(group_bank) <= 7
        group_evaluation = cached_audit(group_bank, inherited, release_extra, candidate, req, metadata, config, memory)
        results.append(dict(evaluation, group_aim_library=group_evaluation, optical_slack_m=margin,
                            candidate=IO.clean(vars(candidate) | {'handover': vars(candidate.handover)})))
    return results


def cached_audit(bank, inherited, release_extra, candidate, req, metadata, config, memory):
    bank = prepend_held_states(bank, inherited, release_extra)
    digest = AUDIT.native.fingerprint(bank)
    key = digest, candidate.cut, tuple(req['tracking'].items())
    if key not in memory:
        memory[key] = audit_candidate(bank, candidate.cut, req, metadata, config)
    return memory[key]


def evaluate_layout(spec):
    case, config, rows, archive = spec
    results = []
    memory = {}
    for row in rows:
        sample = dict(geometry=case['geometry'], mode=row['mode'])
        for arm in v97.ARMS:
            record = row[arm]
            raw = PANEL.audit.read_replay(archive, record)
            req = IO.boundary.fresh(raw)[0]
            assert PANEL.TRIAL.protocol.controls.input_digest(req) == record['first_input_sha256']
            assert raw['v67_completed_worker'] == record['worker_completed']
            assert req['modeled_compute_ms'] == 100 and req['transport_ms'] == 200
            assert req['info']['candidate_work']['total'] <= 24 and req['mask'] == 63
            replayed = replay_request(req, arm, record, case['world'], config, memory)
            actual = PANEL.TRIAL.branch_ledger(raw, case['world'], config['dt'])
            sample[arm] = dict(candidates=replayed, archived_generated=actual['generated'],
                    archived_received=record['portfolio']['structured'] is not None and actual['generated'],
                    archived_admitted=actual['first_selection'] == 'structured',
                    archived_executed=any(entry['kind'] != 'common' and entry['physically_followed']
                                          for entry in actual['commands']),
                    archived_complete=record['success'])
        results.append(sample)
    print(case['geometry'], {arm: (sum(len(row[arm]['candidates']) for row in results),
                                   sum(any(c['coverage_admissible'] for c in row[arm]['candidates'])
                                       for row in results)) for arm in v97.ARMS}, flush=True)
    return results


def counts_for_library(by_start):
    candidates = [candidate for bank in by_start for candidate in bank]

    def hits(data, key):
        return sum(bool(row[key]) for row in data)

    coverage_only = [candidate for candidate in candidates if candidate['coverage_admissible']
                     and not candidate['strict_admissible']]
    unresolved_groups = [(tuple(group), candidate['legal_rows_by_mode']) for candidate in candidates
                         for group, legal in zip(candidate['observation_groups'],
                                                 candidate['legal_rows_by_group'], strict=True) if not legal]
    return dict(starts=len(by_start), feasible_attempts=len(candidates),
                feasible_distinct_banks=len({candidate['bank_sha256'] for candidate in candidates}),
                starts_with_feasible_attempt=sum(bool(bank) for bank in by_start),
                strict_partition=hits(candidates, 'strict_partition'),
                strict_admissible=hits(candidates, 'strict_admissible'),
                coverage_admissible=hits(candidates, 'coverage_admissible'),
                coverage_only=len(coverage_only),
                coverage_only_distinct_banks=len({candidate['bank_sha256'] for candidate in coverage_only}),
                starts_strict=sum(any(c['strict_admissible'] for c in bank) for bank in by_start),
                starts_coverage=sum(any(c['coverage_admissible'] for c in bank) for bank in by_start),
                history_groups=Counter(len(c['observation_groups']) for c in candidates),
                uncovered_groups=Counter('/'.join(map(str, group)) for group, _ in unresolved_groups),
                uncovered_groups_with_individually_feasible_rows=Counter('/'.join(map(str, group))
                    for group, eligible in unresolved_groups if all(eligible[mode] for mode in group)),
                path_count=Counter(c['path_count'] for c in candidates))


def count_rows(rows, arm):
    samples = [row[arm] for row in rows]
    by_start = [sample['candidates'] for sample in samples]
    result = counts_for_library(by_start)
    result['group_aim_library'] = counts_for_library([[c['group_aim_library'] for c in bank] for bank in by_start])
    for library, library_by_start in ((result, by_start), (result['group_aim_library'],
            [[c['group_aim_library'] for c in bank] for bank in by_start])):
        task_by_start = [[dict(c, **c['geometric_task']) for c in bank] for bank in library_by_start]
        library['geometric_task'] = counts_for_library(task_by_start)
    for key in ('archived_generated', 'archived_received', 'archived_admitted', 'archived_executed', 'archived_complete'):
        result[key] = sum(bool(sample[key]) for sample in samples)
    return result


def run(args):
    lock = IO.read(args.lock)
    registration_path = args.archive/'registration.json'
    registry = IO.read(registration_path)
    raw_path = args.archive/'raw_summary.json'
    raw = IO.read(raw_path)
    assert registry['lock_sha256'] == IO.sha(args.lock)
    assert raw['registration_sha256'] == IO.sha(registration_path)
    assert v97.ARMS == tuple(registry['arms']) and len(lock['cases']) == 16 and len(raw['rows']) == 96
    summary = IO.read(args.archive/'summary.json')
    assert summary['raw_summary_sha256'] == IO.sha(raw_path)
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = [(case, lock['config'], [row for row in raw['rows'] if row['geometry'] == case['geometry']], args.archive)
            for case in lock['cases']]
    if args.smoke:
        jobs = jobs[:1]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for group in pool.map(evaluate_layout, jobs) for row in group]
    if not args.smoke:
        assert len(rows) == 96 and len({(r['geometry'], r['mode']) for r in rows}) == 96
    metrics = {arm: count_rows(rows, arm) for arm in v97.ARMS}
    for arm, counts in metrics.items():
        if not args.smoke:
            assert counts['feasible_attempts'] == summary['metrics'][arm]['lp_feasible']
            assert counts['strict_partition'] == summary['metrics'][arm]['partition_passed']
            assert counts['archived_executed'] == summary['metrics'][arm]['branch_followed']
    meta = dict(schema='v99_archived_group_coverage', smoke=args.smoke,
                lock_sha256=IO.sha(args.lock), archive_registration_sha256=IO.sha(registration_path),
                archive_ledger_sha256=IO.sha(raw_path), runner_sha256=IO.sha(Path(__file__)),
                archive_arms=v97.ARMS, group_comparison=('strict_six_and_coverage', 'coverage_only_gate'),
                candidate_budget=dict(request_q=24, max_recipes=72, max_lp=2, max_action_paths=7),
                libraries=('nominal and six stock per-mode yaw continuations',
                           'nominal and stock observation-group mean-bearing continuations'),
                archived_clock=dict(transport_ms=200, compute_reservation_ms=100),
                scores='Matched deterministic offline certification with the native bank criterion and the declared '
                       'geometric task endpoint. Archived execution counts apply to V97 only.')
    IO.write(args.out/'candidates.json', IO.clean(dict(meta, rows=rows)))
    IO.write(args.out/'summary.json', IO.clean(dict(meta, metrics=metrics)))
    print(IO.clean(metrics), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('lock', 'archive', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    run(parser.parse_args())
