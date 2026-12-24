"""Replay identical V37 conditions with per-axis AABB intersection."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.check_frozen_v32_replay_v35 import EVIDENCE
from experiments.reachability_reloss_v20 import world_from
from experiments.run_window_seed_v37 import READ, SHA
from experiments.verify_reposition_physics_v25 import clean
from ravp import execution_recovery_resume_v21 as engine
from ravp import planner_budget_v7, planner_search_v8, window_chain_fast_v22, windows_v2
from ravp import planner_natural_window_v35 as earlier
from ravp.evidence_bank_v37 import build_bank
from ravp.planner_v2 import Config
from ravp.planner_window_seed_v37 import Planner


def axis_slabs(a, b, lower, upper):
    """Intersect closed slabs while broadcasting one axis at a time."""
    a, b, lower, upper = (np.asarray(value, dtype=float) for value in (a, b, lower, upper))
    entry, leave = 0., 1.
    for axis in range(3):
        start = a[..., axis]
        delta = b[..., axis] - start
        parallel = np.abs(delta) <= 1e-12
        divisor = np.where(parallel, 1., delta)
        lo, hi = lower[..., axis], upper[..., axis]
        u, v = (lo-start)/divisor, (hi-start)/divisor
        blocked = (start < lo) | (start > hi)
        first = np.where(parallel, np.where(blocked, np.inf, -np.inf), np.minimum(u,v))
        last = np.where(parallel, np.inf, np.maximum(u,v))
        entry, leave = np.maximum(entry, first), np.minimum(leave, last)
    return entry <= leave


def replay(folder, plan, entry, optimized):
    with ExitStack() as context:
        context.enter_context(patch.object(engine, 'V21Planner', Planner))
        context.enter_context(patch.object(earlier, 'build_bank', build_bank))
        if optimized:
            for module in (windows_v2, planner_budget_v7, planner_search_v8, window_chain_fast_v22):
                context.enter_context(patch.object(module, 'segment_aabb_intersects', axis_slabs))
        meta = READ(folder/entry['world_file'])
        checkpoint = READ(folder/entry['input_checkpoint_file'])
        return engine.resume_episode(world_from(meta), Config(**plan['config']), engine.METHOD,
                                     checkpoint, work_quota=plan['work_quota'])


def check_behavior(before, after):
    def untimed(value):
        if isinstance(value, dict):
            return {key: untimed(item) for key, item in value.items() if key not in ('wall_ms', 'elapsed_ms')}
        if isinstance(value, list):
            return [untimed(item) for item in value]
        return value

    before, after = clean(before), clean(after)
    for key in ('sensors', 'recovery_events', 'final_tracking', 'resume'):
        assert before[key] == after[key], key
    for key in ('mission_success', 'execution_failure', 'path_m', 'dynamics_violations', 'clearance_violations'):
        assert before['metrics'][key] == after['metrics'][key], key
    for old, new in zip(before['decisions'], after['decisions'], strict=True):
        assert all(old.get(key) == new.get(key) for key in EVIDENCE), old['request_id']
        assert untimed(old['info']) == untimed(new['info']), old['request_id']


def benchmark(folder, cases=None):
    plan = READ(folder/'plan.json')
    by_id = {entry['checkpoint_id'].split('heldout/dense/')[1]: entry for entry in plan['checkpoints']}
    cases = list(by_id) if cases is None else cases
    rows = []
    for i, case in enumerate(cases):
        entry = by_id[case]
        order = (False, True) if i%2 == 0 else (True, False)
        arms = {optimized: replay(folder, plan, entry, optimized) for optimized in order}
        check_behavior(arms[False], arms[True])
        print(case, 'identical decisions', flush=True)
        for is_fast, raw in arms.items():
            for q in raw['decisions'][raw['resume']['inherited_requests']:]:
                rows.append(dict(case=case,optimized=is_fast,release=q['release_t'],mask=q['mask'],
                                 ms=q['external_total_ms']))
    def summarize(filter_):
        return {arm: float(np.percentile([r['ms'] for r in rows if r['optimized']==enabled and filter_(r)], 95))
                for enabled, arm in ((False,'reference'),(True,'axis_slabs'))}
    return dict(schema='axis_slabs_paired_microbenchmark_v37',plan_sha256=SHA(folder/'plan.json'),
                benchmark_sha256=SHA(Path(__file__)),
                cases=cases,exact_rollout_pairs=len(cases),exact_paired_requests=len(rows)//2,
                full_request_p95_ms=summarize(lambda row: True),
                six_mode_early_p95_ms=summarize(lambda row: row['mask']==63 and row['release']<2),
                timings=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--cases',nargs='+')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    value = benchmark(args.folder, args.cases)
    with args.out.open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2)
    print({key: item for key, item in value.items() if key!='timings'})
