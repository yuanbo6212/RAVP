"""Use the frozen dense-source protocol on the new V27 seeds 1041–1044."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import prepare_fresh_checkpoints_v25 as dense
from experiments import verify_fresh_checkpoints_v25 as independent


INDICES = (41, 42, 43, 44)
REVISION = 'unseen_uniform_dense_source_v27'
PRIOR_ROOTS = tuple(ROOT / 'results' / name for name in (
    'recovery_checkpoints_uniform_early_v22', 'recovery_checkpoints_fresh_v25'))


def lock_inventory(prior_roots, lock_path):
    inventories = [dense.v19.read(root / 'manifest.json') for root in prior_roots]
    maps = dense.geometry_inventory(dense.FAMILIES, INDICES)
    old_ids = {row['geometry_id'] for value in inventories for row in value['geometries']}
    assert not old_ids & {row['geometry_id'] for row in maps}
    rows = [dict(geometry_id=world['geometry_id'], mode=mode) for world in maps for mode in dense.MODES]
    config = inventories[0]['config']
    assert all(value['config'] == config for value in inventories)
    value = dict(revision=REVISION, indices=INDICES, geometry_inventory=maps,
        source_inventory=rows, config=config, compute_slot_ms=dense.SLOT_MS, transport_ms=dense.TRANSPORT_MS,
        prior_manifest_sha256={root.name:dense.v19.sha(root / 'manifest.json') for root in prior_roots},
        source_protocol_sha256=dense.v19.sha(Path(dense.__file__)),
        eligibility='Every dense-source first actual confirmation. No outcome from a comparison method is used.',
        lock_generator_sha256=dense.v19.sha(Path(__file__)))
    dense.v19.write(lock_path, value)
    return value


def verify(source, checkpoints, prior_roots, inventory):
    plan = independent.read(source / 'plan.json')
    manifest_file = checkpoints / 'manifest.json'
    manifest = independent.read(manifest_file)
    source_summary = source / 'summary.json'
    report = independent.read(source / 'complete.json')
    assert independent.sha(source / 'plan.json') == report['plan_sha256'] == manifest['source_plan_sha256']
    assert independent.sha(source_summary) == report['summary_sha256']
    assert tuple(plan['indices']) == tuple(inventory['indices']) == INDICES
    assert plan['config'] == manifest['config'] == inventory['config']
    intended_pairs = {(row['geometry_id'], row['mode']) for row in inventory['source_inventory']}
    coverage_path = checkpoints / 'coverage.json'
    assert independent.sha(coverage_path) == manifest['coverage_sha256']
    coverage = independent.read(coverage_path)['rows']
    source_rows = independent.read(source_summary)['rows']
    lookup = {(row['geometry_id'], row['mode']):row for row in source_rows}
    assert len(intended_pairs) == len(coverage) == len(lookup) == len(source_rows) == 144
    assert set(lookup) == intended_pairs == {(row['geometry_id'],row['source_mode']) for row in coverage}
    worlds = {row['geometry_id']:independent.read(source / row['geometry_id'] / 'world.json')
              for row in plan['geometries']}
    cfg = inventory['config']
    prior_signatures = set()
    for p in prior_roots:
        prior_path = p / 'manifest.json'
        assert independent.sha(prior_path) == inventory['prior_manifest_sha256'][p.name]
        for row in independent.read(prior_path)['geometries']:
            world = independent.read(p / row['world_file'])
            prior_signatures.add(independent.physical_signature(independent.load_world(world), cfg))
    signatures = {independent.physical_signature(independent.load_world(world), cfg) for world in worlds.values()}
    assert len(signatures) == len(worlds) == 24 and not (signatures & prior_signatures)
    roster = {row['checkpoint_id']:row for row in manifest['checkpoints']}
    assert set(roster) == {row['checkpoint_id'] for row in coverage if row['eligible']}
    assert len(roster) == report['eligible']
    for row in coverage:
        geometry, mode = row['geometry_id'], row['source_mode']
        receipt = lookup[geometry, mode]
        data_path = source / receipt['file']
        assert independent.sha(data_path) == row['source_episode_sha256'] == receipt['sha256']
        data = independent.read(data_path)
        first = next((s['t'] for s in data['sensors'] if s['reset_after_recovery']), None)
        assert first == receipt['first_actual_confirmation_t'] and (first is not None) == row['eligible']
        if first is None:
            continue
        independent.verify_prefix(data, worlds[geometry], cfg, mode)
        entry = roster[row['checkpoint_id']]
        cp_path = checkpoints / entry['checkpoint_file']
        cp = independent.read(cp_path)
        assert independent.sha(cp_path) == entry['checkpoint_sha256']
        assert cp['prefix_sensors'] == data['sensors'][:8] and cp['prefix_decisions'] == data['decisions'][:1]
        assert cp['source_recovery_event'] == data['recovery_events'][0] and cp['source_first_confirmation_t'] == first
        assert cp['input_sha256'] == entry['input_sha256'] == independent.canonical_digest(
            {key:cp[key] for key in manifest['engine_input_fields']})
        source_world = source / geometry / 'world.json'
        held_world = checkpoints / entry['world_file']
        assert independent.sha(source_world) == independent.sha(held_world) == entry['world_sha256']
    return dict(status='passed', revision=REVISION, maps=len(worlds), distinct_prior_maps=len(prior_signatures),
        source_tasks=len(coverage), eligible_tasks=len(roster), eligible_maps=len({r['geometry_id'] for r in roster.values()}),
        checked_inherited_frames=8*len(roster), checked_inherited_commands=len(roster),
        eligible_by_family={f:sum(r['family']==f for r in roster.values()) for f in dense.FAMILIES},
        excluded_without_dense_loss=sum(not r['eligible'] and not r['source_had_loss'] for r in coverage),
        excluded_dense_loss_without_confirmation=sum(not r['eligible'] and r['source_had_loss'] for r in coverage),
        manifest_sha256=independent.sha(manifest_file), coverage_sha256=independent.sha(coverage_path),
        independent_prefix_verifier_sha256=independent.sha(Path(independent.__file__)),
        receipt_verifier_sha256=independent.sha(Path(__file__)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir', type=Path, required=True)
    p.add_argument('--checkpoint-dir', type=Path, required=True)
    p.add_argument('--lock', type=Path, required=True)
    p.add_argument('--input-zip', type=Path, required=True)
    p.add_argument('--source-zip', type=Path, required=True)
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--extract-only', action='store_true')
    a = p.parse_args()
    inventory = dense.v19.read(a.lock) if a.extract_only else lock_inventory(PRIOR_ROOTS, a.lock)
    with patch.object(dense, 'INDICES', INDICES), patch.object(dense, 'REVISION', REVISION):
        if not a.extract_only:
            dense.make_source(a.source_dir, PRIOR_ROOTS[0], a.workers)
        dense.extract(a.source_dir, a.checkpoint_dir)
    manifest_path = a.checkpoint_dir / 'manifest.json'
    manifest = dense.v19.read(manifest_path)
    manifest.update(cohort='fresh_v27', prior_manifest_sha256=inventory['prior_manifest_sha256'],
                    holdout_lock_sha256=dense.v19.sha(a.lock), holdout_wrapper_sha256=dense.v19.sha(Path(__file__)))
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    receipt = verify(a.source_dir, a.checkpoint_dir, PRIOR_ROOTS, inventory)
    dense.v19.write(a.receipt, receipt)
    dense.pack(a.checkpoint_dir, a.input_zip)
    dense.pack(a.source_dir, a.source_zip)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
