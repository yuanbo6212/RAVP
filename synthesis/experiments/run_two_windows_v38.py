"""Run paired V37 and early two-window generation on sealed checkpoints."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.benchmark_axis_slabs_v37 import axis_slabs
from experiments.run_window_seed_v37 import READ, SHA, inventory, register, v36
from ravp import planner_budget_v7, planner_natural_window_v35, planner_search_v8
from ravp import window_chain_fast_v22, windows_v2
from ravp.evidence_bank_v37 import build_bank as evidence_bank
from ravp.planner_window_seed_v37 import Planner


BASELINE_SHA = 'a964d3806b6a2a28a2866fc0ecfdf4ad686eaaf92bec51dc9fe410a2a550f561'
SCHEMA = 'matched_two_windows_v38'
ARMS = {
    'evidence_v37': dict(module='ravp.planner_window_seed_v37', planner_class='Planner',
                         role='frozen_v37_window_seed_and_evidence'),
    'two_windows_v38': dict(module='ravp.planner_window_seed_v37', planner_class='Planner',
                            role='v38_early_trunk_and_two_window_bank'),
}
PILOT = ('hard_3212','hard_3213','hard_3216','hard_3217','hard_3221',
         'hard_3220','hard_3214','hard_3215','mixed_gate_3200','mixed_gate_3201')
PROTOCOL = '''V38 two-window planning, paired with frozen V37. Both arms use
the same physical checkpoints, modeled 100 ms compute slot, 200 ms transport,
10 s endpoint and Q24 total candidate evaluations. The same verified per-axis
geometry acceleration is enabled in both arms. The V38 arm changes the early
unresolved-direction bank. Only actual observations can select a continuation.
'''


def roster(args):
    root = args.checkpoint_root
    manifest, coverage = root/'manifest.json', root/'coverage.json'
    if args.cohort == 'original':
        entries, geometries, seeds = inventory(manifest, coverage, args.receipt, args.map_lock)
        registration = register(entries, geometries)
        if registration != READ(args.registration):
            raise ValueError('Original input registration does not match')
        if args.selection.startswith('pilot'):
            geo = sorted(PILOT)
            selected = v36.v35.selection_rows(entries, geo)
        else:
            selected = registration['roster_by_selection'][args.selection]
    else:
        if args.selection.startswith('pilot'):
            raise ValueError('The prospective roster is evaluated in full')
        lock, metadata, receipt = map(READ, (args.map_lock, manifest, args.receipt))
        manifest_sha = SHA(manifest)
        assert lock['config'] == metadata['config']
        assert receipt['status'] == 'passed' and receipt['manifest_sha256'] == manifest_sha
        assert receipt['eligible_sources'] == 144 and receipt['excluded_sources'] == 0
        assert metadata['coverage_sha256'] == receipt['coverage_sha256'] == SHA(coverage)
        assert metadata['holdout_lock_sha256'] == SHA(args.map_lock)
        assert not metadata['enrollment_uses_dense_future_outcomes']
        assert not metadata['new_treatment_outcomes_used_for_selection']
        assert (metadata['transport_ms'], metadata['compute_slot_ms'],
                metadata['registered_comparison_budget_units'], metadata['config']['episode_s']) == (200,100,24,10)
        entries = {(r['geometry_id'],r['source_mode']):r for r in metadata['checkpoints']}
        geometries = sorted({r['geometry_id'] for r in lock['geometry_inventory']})
        seeds = {r['seed'] for r in lock['geometry_inventory']}
        assert set(seeds).isdisjoint(range(3200,3224)) and len(seeds) == len(geometries) == 24
        assert set(entries) == {(geo,mode) for geo in geometries for mode in range(6)}
        if args.selection != 'full':
            geometries = geometries[0 if args.selection == 'full-even' else 1::2]
        selected = v36.v35.selection_rows(entries, geometries)
    return selected, seeds, SHA(manifest)


def run(args):
    from ravp.two_window_bank_v38 import MAX_PATHS, build_bank as two_window_bank

    selected, seeds, manifest_sha = roster(args)
    if SHA(args.reference) != BASELINE_SHA:
        raise ValueError('Expected the frozen complete V37 comparison plan')
    hashes = READ(args.reference)['source_sha256']
    assert len(hashes) == 92
    differences = [name for name, digest in hashes.items() if SHA(ROOT/name) != digest]
    if differences:
        raise ValueError(f'Frozen evidence runtime differs: {differences}')
    names = ('experiments/benchmark_axis_slabs_v37.py', 'experiments/run_two_windows_v38.py',
             'ravp/two_window_bank_v38.py')
    hashes = dict(hashes, **{name: SHA(ROOT/name) for name in names})
    engine = v36.v35.ENGINE
    base_episode = engine.execute_episode

    def execute(runtime, _default, method, world, config, checkpoint):
        bank = evidence_bank if method == 'evidence_v37' else two_window_bank
        capacity = 8 if method == 'evidence_v37' else MAX_PATHS
        with patch.multiple(planner_natural_window_v35, build_bank=bank, MAX_PATHS=capacity):
            return base_episode(runtime, Planner, method, world, config, checkpoint)

    overrides = dict(METHODS=tuple(ARMS), ARM_BINDINGS=ARMS, SCHEMA=SCHEMA,
                     FRESH_MANIFEST_SHA256=manifest_sha, FRESH_SEEDS=seeds, PROTOCOL=PROTOCOL,
                     execute_episode=execute)
    ids = [r['checkpoint_id'] for r in selected]
    with ExitStack() as stack:
        stack.enter_context(patch.multiple(engine, **overrides))
        stack.enter_context(patch.object(engine.shared, 'source_hashes', lambda: dict(hashes)))
        for module in (windows_v2, planner_budget_v7, planner_search_v8, window_chain_fast_v22):
            stack.enter_context(patch.object(module, 'segment_aabb_intersects', axis_slabs))
        result = engine.run(args.checkpoint_root, args.out, cohort='fresh', checkpoint_ids=ids,
                            cpu=args.cpu, dry_run=args.dry_run)
    (args.out/'map_lock_v38.json').write_bytes(args.map_lock.read_bytes())
    record = dict(schema='v38_case_registration', cohort=args.cohort, selection=args.selection,
                  public_contract=dict(anchor_s=.8, compute_ms=100, transport_ms=200,
                                       work_quota=24, episode_s=10),
                  input_manifest_sha256=manifest_sha, map_lock_sha256=SHA(args.map_lock),
                  all_mode_validation_sha256=SHA(args.receipt), selected=selected,
                  plan_sha256=SHA(args.out/'plan.json'))
    v36.json_new(args.out/'roster_v38.json', record)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('checkpoint-root','receipt','reference','map-lock','out'):
        parser.add_argument('--'+option,type=Path,required=True)
    parser.add_argument('--registration',type=Path)
    parser.add_argument('--cohort',choices=('original','independent'),required=True)
    parser.add_argument('--selection',choices=('pilot','full','full-even','full-odd'),required=True)
    parser.add_argument('--cpu',type=int,required=True)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    print(json.dumps(run(args)),flush=True)
