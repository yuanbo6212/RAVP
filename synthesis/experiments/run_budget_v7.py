"""Serial fixed-budget closed-loop experiment with frozen V6 task semantics."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
import time
import traceback

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from experiments.run_shift_v6 import episode as frozen_episode, save, serial
from ravp.planner_v2 import Config
from ravp.scenes_v2 import FAMILIES, make_world

METHODS_V7 = tuple(f'{search}_{budget}' for search in ('uniform', 'window')
                   for budget in (25, 50, 100, 200))
METHODS = METHODS_V7 + ('full_nominal',)


def balanced_method_orders(geometry_count, methods=METHODS, seed=20261117):
    """Randomized Latin rotations, balanced within each full method block."""
    methods = tuple(methods)
    if geometry_count < 0 or not methods or len(set(methods)) != len(methods):
        raise ValueError('Require nonnegative count and distinct nonempty methods')
    rng = random.Random(seed)
    result = []
    while len(result) < geometry_count:
        base = list(methods)
        rng.shuffle(base)
        rotations = list(range(len(base)))
        rng.shuffle(rotations)
        for offset in rotations:
            result.append(base[offset:]+base[:offset])
            if len(result) == geometry_count:
                return result
    return result


class ExternalClockPlanner:
    """Time only decide; preserve the frozen sensor and task loop verbatim."""
    def __init__(self, planner):
        self.planner = planner

    def __getattr__(self, name):
        return getattr(self.planner, name)

    def decide(self, method, t, state, mask, status):
        started = time.perf_counter()
        record, info = self.planner.decide(method, t, state, mask, status)
        elapsed = (time.perf_counter()-started)*1000
        return record, dict(info, external_total_ms=elapsed)


def episode(planner, method, mode):
    if method not in METHODS:
        raise ValueError(method)
    return frozen_episode(ExternalClockPlanner(planner), method, mode)


def numbers(values):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(values):
        return None
    return dict(n=len(values), mean=float(values.mean()),
        p50=float(np.percentile(values, 50)), p95=float(np.percentile(values, 95)),
        p99=float(np.percentile(values, 99)), maximum=float(values.max()))


def budget_summary(decisions):
    infos = [row.get('info', row) for row in decisions]
    budgeted = [i for i in infos if i.get('budget_ms') is not None]
    external_overrun = [max(0., i['external_total_ms']-i['budget_ms']) for i in budgeted]
    return dict(calls=len(infos), budgeted_calls=len(budgeted),
        external_total_ms=numbers([i.get('external_total_ms') for i in infos]),
        wall_ms=numbers([i.get('wall_ms') for i in infos]),
        search_elapsed_ms=numbers([i.get('search_elapsed_ms') for i in infos]),
        phase_timing_ms={key: numbers([i.get(key) for i in infos]) for key in (
            'ranking_ms', 'seed_validation_ms', 'candidate_generation_ms',
            'exact_evaluation_ms', 'finalization_ms')},
        reported_budget_overrun_ms=numbers([i.get('budget_overrun_ms') for i in budgeted]),
        external_budget_overrun_ms=numbers(external_overrun),
        external_budget_exceeded_calls=sum(value > 1e-9 for value in external_overrun),
        evaluated_trajectories=numbers([i.get('evaluated_trajectories') for i in infos]),
        completed_candidates=numbers([i.get('search_completed_candidates',
            i.get('search_completed_count')) for i in infos
            if isinstance(i.get('search_completed_candidates', i.get('search_completed_count')), (int, float))]),
        stop_reasons=dict(Counter(str(i.get('stop_reason', 'unspecified')) for i in infos)))


def source_hashes():
    return {str(path.relative_to(PROJECT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for folder in ('ravp', 'experiments', 'tests') for path in (PROJECT/folder).glob('*.py')
        if any(f'v{version}' in path.stem for version in range(2, 8))}


def run_geometry(out, family, seed, methods, config, planner_factory=None):
    if planner_factory is None:
        from ravp.planner_budget_v7 import Planner
        planner_factory = Planner
    world = make_world(family, seed)
    case = Path(out)/f'{family}_{seed:03d}'
    case.mkdir()
    save(case/'world.json', world.metadata())
    rows, decisions_by_method = [], defaultdict(list)
    counts = Counter()
    started = time.perf_counter()
    for method in methods:
        for mode in range(6):
            # Every episode starts with fresh numerical caches and no policy.
            planner = planner_factory(world, Config(**config))
            result = episode(planner, method, mode)
            save(case/f'{method}_mode{mode}.json', result)
            rows.append(dict(family=family, seed=seed, weight=float(world.weights[mode]),
                             **result['metrics']))
            decisions_by_method[method].extend(result['decisions'])
            counts.update(planner.counts)
        print(json.dumps(dict(case=case.name, method=method, completed=6,
            elapsed_s=time.perf_counter()-started)), flush=True)
    return rows, dict(family=family, seed=seed, elapsed_s=time.perf_counter()-started,
        actual_method_order=list(methods), **counts), decisions_by_method


def summarize(out, rows, timing, decisions, methods):
    table = []
    for family in list(FAMILIES)+['all']:
        for method in methods:
            selected = [r for r in rows if r['method'] == method and
                        (family == 'all' or r['family'] == family)]
            if not selected:
                continue
            norm = sum(row['weight'] for row in selected)
            avg = lambda key: sum(float(row[key])*row['weight'] for row in selected)/norm
            dd = [row for (fam, met), values in decisions.items() if met == method and
                  (family == 'all' or fam == family) for row in values]
            budget = budget_summary(dd)
            internal = budget['wall_ms']
            external = budget['external_total_ms']
            table.append(dict(family=family, method=method, episodes=len(selected),
                mission_success=avg('mission_success'), path_m=avg('path_m'),
                visible_fraction=avg('visible_fraction'),
                mean_max_no_detection_s=avg('max_no_detection_s'),
                deadline_failures=sum(row['deadline_failed'] for row in selected),
                execution_failures=sum(row['execution_failure'] is not None for row in selected),
                lost_episodes=sum(row['lost'] for row in selected),
                recovered_episodes=sum(row['recovered'] for row in selected),
                nonterminal_feedback_decisions=sum(row['nonterminal_feedback_decisions'] for row in selected),
                planning_uncached_ms_p95=internal['p95'] if internal else None,
                planning_uncached_ms_mean=internal['mean'] if internal else None,
                planning_external_ms_p95=external['p95'] if external else None,
                planning_external_ms_mean=external['mean'] if external else None,
                budget_timing=budget))
    save(Path(out)/'summary.json', dict(status='completed', stage='development', table=table,
        geometry_count=len(timing), episode_count=len(rows), timing=timing,
        all_prespecified_conditions_reported=True,
        timing_semantics='External decide timing recorded; solver latency does not advance physical task clock.'))
    with (Path(out)/'episodes.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--families', nargs='+', default=list(FAMILIES))
    parser.add_argument('--seeds', type=int, default=2)
    parser.add_argument('--methods', nargs='+', default=list(METHODS))
    parser.add_argument('--order-seed', type=int, default=20261117)
    parser.add_argument('--workers', type=int, choices=(1,), default=1)
    parser.add_argument('--technical', action='store_true')
    args = parser.parse_args()
    if args.seeds < 1 or len(set(args.methods)) != len(args.methods) or any(m not in METHODS for m in args.methods):
        parser.error('Require positive seeds and distinct recognized methods')
    if len(set(args.families)) != len(args.families) or any(f not in FAMILIES for f in args.families):
        parser.error('Require distinct recognized families')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    config = asdict(Config())
    geometries = [(family, seed) for family in args.families for seed in range(args.seeds)]
    orders = balanced_method_orders(len(geometries), args.methods, args.order_seed)
    save(out/'plan.json', dict(algorithm_revision='fixed_budget_window_search_v7',
        stage='technical' if args.technical else 'fixed_development', date='2026-11-17',
        families=args.families, seeds=list(range(args.seeds)), modes=list(range(6)), methods=args.methods,
        config=config, source_sha256=source_hashes(), workers=1,
        python=sys.version, numpy=np.__version__, host=platform.node(),
        order_seed=args.order_seed, method_order_policy='seeded balanced Latin rotations by geometry',
        geometry_method_orders=[dict(family=f, seed=s, methods=o) for (f, s), o in zip(geometries, orders)],
        episode_initialization='new planner and reset per episode; fixed mode order 0..5',
        objective='loss_seconds + .01*path_m + .002*integral(acceleration_squared)',
        library='closed V6 flow candidates with .5/1/1.5/2s acceleration phases plus rest Hermite',
        memory='nominal trajectory checkpoint rechecked under current belief',
        reference='full_nominal delegates V6 closed_nominal full enumeration',
        time_budgets_ms=[25, 50, 100, 200],
        budget_accounting='planner reports search/overrun; external perf_counter encloses complete decide',
        timing_semantics='serial CPU jobs; solver latency measured separately from physical task clock',
        update_rate='0.1s sensor; 0.5s committed control prefix',
        world_information='known local map and finite joint predictions; actual mode only in environment'))
    started = time.perf_counter()
    rows, timing, decisions = [], [], defaultdict(list)
    try:
        for (family, seed), order in zip(geometries, orders):
            rr, tt, dd = run_geometry(out, family, seed, order, config)
            rows.extend(rr)
            timing.append(tt)
            for method, values in dd.items():
                decisions[(family, method)].extend(values)
            (out/'progress.json').write_text(json.dumps(dict(completed_episodes=len(rows),
                total_episodes=len(geometries)*len(args.methods)*6,
                elapsed_s=time.perf_counter()-started)), encoding='utf-8')
        sort_key = {(family, seed, method, mode): i for i, (family, seed, method, mode) in enumerate(
            (f, s, m, k) for f, s in geometries for m in args.methods for k in range(6))}
        rows.sort(key=lambda r: sort_key[(r['family'], r['seed'], r['method'], r['mode'])])
        summarize(out, rows, timing, decisions, args.methods)
        save(out/'complete.json', dict(status='completed', episodes=len(rows),
            elapsed_s=time.perf_counter()-started))
    except Exception as exc:
        save(out/'failure.json', dict(error=repr(exc), traceback=traceback.format_exc(), episodes=len(rows)))
        raise


if __name__ == '__main__':
    main()
