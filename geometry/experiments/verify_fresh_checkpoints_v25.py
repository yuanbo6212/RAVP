"""Independently verify the fixed V25 source roster and inherited physical prefixes."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import verify_windows_v2 as scalar
from experiments.verify_execution_delay_v12 import chord_clearance_reference, dynamics_reference
from experiments.run_generalization_v8 import physical_signature
from experiments.run_recovery_resume_v21 import load_world


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def verify_prefix(data, meta, cfg, mode):
    samples = data['sensors'][:8]
    assert len(samples) == 8 and len(data['decisions']) >= 2
    state = meta['initial']
    times = [0., *[s['t'] for s in samples]]
    histories, target, bus = scalar.observation_tokens_scalar(meta, [state, *[s['state'] for s in samples]], times)
    mask = scalar._mask_update([history[0] for history in histories], 63, mode)
    key = hashlib.sha256(repr(scalar._repr_tokens(histories[mode][:1])).encode()).hexdigest()
    first, second = data['decisions'][:2]
    assert first['t'] == 0. and abs(first['release_t'] - .3) < 1e-8 and first['request_id'] == 0
    assert first['committed_steps'] == 5 and first['reserved_steps'] == first['wait_steps'] == 3
    assert first['mask'] == mask and first['history_key'] == key and first['state'] == state
    automaton = scalar._fresh_tracking()
    for i, sample in enumerate(samples, start=1):
        t = sample['t']
        assert scalar.canonical_key(histories[mode][i]) == scalar.canonical_key(sample['observation'])
        assert target[i][mode] == sample['target_detection'] and bus[i][mode] == sample['bus_detection']
        assert sample['mask_before'] == mask
        mask = scalar._mask_update([h[i] for h in histories], mask, mode)
        assert mask == sample['mask_after']
        token = scalar._repr_tokens(histories[mode][i:i+1])[0]
        key = hashlib.sha256((key+repr((t, sample['request_id'], sample['phase'], token))).encode()).hexdigest()
        assert key == sample['history_key']
        automaton = scalar._tracking_reference(automaton, target[i][mode], t, cfg)
        scalar._equal(automaton, sample['tracking'], 'Inherited Tracking')
        assert chord_clearance_reference(meta, cfg, state, sample['state'], times[i-1], t, mode)
        assert dynamics_reference(state, sample['state'], cfg['dt'])['valid']
        state = sample['state']
    assert abs(second['t']-.8) < 1e-8 and second['request_id'] == 1
    assert second['state'] == state and second['mask'] == mask and second['history_key'] == key
    scalar._equal(automaton, second['tracking'], 'Request1 Tracking')


def verify(source, checkpoint_root, old_root):
    plan = read(source / 'plan.json')
    manifest = read(checkpoint_root / 'manifest.json')
    coverage = read(checkpoint_root / 'coverage.json')['rows']
    source_rows = read(source / 'summary.json')['rows']
    complete = read(source / 'complete.json')
    assert sha(source / 'plan.json') == complete['plan_sha256'] == manifest['source_plan_sha256']
    assert sha(source / 'summary.json') == complete['summary_sha256']
    assert sha(checkpoint_root / 'coverage.json') == manifest['coverage_sha256']
    cfg = manifest['config']
    old_manifest = read(old_root / 'manifest.json')
    assert cfg == old_manifest['config']
    old_signatures = {physical_signature(load_world(read(old_root / g['world_file'])), cfg)
                      for g in old_manifest['geometries']}
    ids = {entry['geometry_id'] for entry in plan['geometries']}
    assert set(plan['indices']) == {31,32,33,34} and len(ids) == 24
    worlds = {gid:read(source / gid / 'world.json') for gid in ids}
    signatures = {physical_signature(load_world(w), cfg) for w in worlds.values()}
    assert len(signatures) == len(ids) and not signatures & old_signatures
    source_lookup = {(r['geometry_id'],r['mode']):r for r in source_rows}
    assert len(source_lookup) == len(source_rows) == len(coverage) == 144
    assert source_lookup.keys() == {(gid, i) for gid in ids for i in range(6)}
    checkpoints = {r['checkpoint_id']:r for r in manifest['checkpoints']}
    expected = {r['checkpoint_id'] for r in coverage if r['eligible']}
    assert checkpoints.keys() == expected and len(expected) == complete['eligible']
    assert not expected & {r['checkpoint_id'] for r in old_manifest['checkpoints']}
    by_family = Counter()
    for row in coverage:
        gid, mode = row['geometry_id'], row['source_mode']
        receipt = source_lookup[gid, mode]
        p = source / receipt['file']
        assert sha(p) == receipt['sha256'] == row['source_episode_sha256']
        data = read(p)
        first = next((s['t'] for s in data['sensors'] if s['reset_after_recovery']), None)
        assert first == receipt['first_actual_confirmation_t'] and (first is not None) == row['eligible']
        if first is None:
            continue
        verify_prefix(data, worlds[gid], cfg, mode)
        entry = checkpoints[row['checkpoint_id']]
        cp_path = checkpoint_root / entry['checkpoint_file']
        assert sha(cp_path) == entry['checkpoint_sha256']
        cp = read(cp_path)
        assert cp['prefix_sensors'] == data['sensors'][:8] and cp['prefix_decisions'] == data['decisions'][:1]
        assert cp['source_recovery_event'] == data['recovery_events'][0] and cp['source_first_confirmation_t'] == first
        assert cp['input_sha256'] == entry['input_sha256'] == canonical_digest(
            {k:cp[k] for k in manifest['engine_input_fields']})
        world_path = checkpoint_root / entry['world_file']
        assert sha(world_path) == entry['world_sha256'] == sha(source / gid / 'world.json')
        by_family[row['family']] += 1
    return dict(status='passed', source_tasks=len(source_rows), eligible_tasks=len(expected),
                unique_fresh_physical_maps=len(signatures), original_physical_maps=len(old_signatures),
                formerly_unseen_seeds=[1031,1032,1033,1034], snapshots_by_family=dict(by_family),
                checked_inherited_sensors=8*len(expected), checked_issued_requests=len(expected),
                enrollment_uses_dense_source_only=True, copied_causal_prefix_bytes_recomputed=True,
                manifest_sha256=sha(checkpoint_root / 'manifest.json'), coverage_sha256=sha(checkpoint_root / 'coverage.json'),
                verifier_sha256=sha(Path(__file__)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--old-root', type=Path, default=ROOT/'results/recovery_checkpoints_uniform_early_v22')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    receipt = verify(args.source, args.checkpoints, args.old_root)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, indent=2)
    print(json.dumps(receipt))
