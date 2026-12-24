"""Preregister four unseen seed indices and reproduce dense-source eligibility."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import prepare_holdout_v27 as protocol
from experiments.prepare_holdout_v30 import PRIOR_ROOTS as V30_PRIOR_ROOTS

INDICES = (61, 62, 63, 64)
REVISION = 'unseen_uniform_dense_source_v32'
COHORT = 'fresh_v32'
PRIOR_ROOTS = (*V30_PRIOR_ROOTS, ROOT/'results/holdout_v30_source_recheck/recovery_checkpoints_fresh_v30')
ANCHOR = dict(anchor_t=.8, first_fresh_request_t=.8, first_fresh_release_t=1.1, retained_requests=[0],
              revision='uniform_first_committed_boundary_v22')
Q24 = 24
dense = protocol.dense
independent = protocol.independent


def registration():
    prior_manifests = {root:dense.v19.read(root/'manifest.json') for root in PRIOR_ROOTS}
    config = next(iter(prior_manifests.values()))['config']
    prior_maps = {}
    for root, manifest in prior_manifests.items():
        assert manifest['config'] == config and manifest['transport_ms'] == dense.TRANSPORT_MS
        assert all(manifest['anchor_rule_v22'][key] == value for key,value in ANCHOR.items())
        for row in manifest['geometries']:
            identity = row['geometry_id']
            assert identity not in prior_maps
            prior_maps[identity] = independent.physical_signature(
                independent.load_world(independent.read(root/row['world_file'])), config)
    assert len(prior_maps) == len(set(prior_maps.values())) == 96
    maps = dense.geometry_inventory(dense.FAMILIES, INDICES)
    new_maps = {row['geometry_id']:independent.physical_signature(
        dense.make_generalization_world(row['family'],row['index']),config) for row in maps}
    assert len(new_maps) == len(set(new_maps.values())) == 24
    assert not set(new_maps) & set(prior_maps)
    assert not set(new_maps.values()) & set(prior_maps.values())
    return dict(revision=REVISION, cohort=COHORT, indices=list(INDICES), geometry_inventory=maps,
        source_inventory=[dict(geometry_id=row['geometry_id'],mode=mode) for row in maps for mode in dense.MODES],
        config=config, compute_slot_ms=dense.SLOT_MS, transport_ms=dense.TRANSPORT_MS,
        comparison_budget_units=Q24, anchor=ANCHOR, prior_map_count=len(prior_maps),
        prior_manifest_sha256={root.name:dense.v19.sha(root/'manifest.json') for root in PRIOR_ROOTS},
        prior_physical_signatures=prior_maps, registered_physical_signatures=new_maps,
        source_protocol_sha256=dense.v19.sha(Path(dense.__file__)),
        lock_generator_sha256=dense.v19.sha(Path(__file__)),
        eligibility='Every dense-source first actual confirmation. No comparison arm or final outcome selects tasks.',
        repeats=1, include_all_families=True, treatment_outcomes_used=False)


def verify_lock(path):
    locked = dense.v19.read(path)
    if locked != registration():
        raise ValueError('Source, prior map inventory, or locked seed roster differs')
    return locked


def source_matches_lock(source, locked):
    plan = independent.read(source/'plan.json')
    if plan['geometries'] != locked['geometry_inventory'] or plan['config'] != locked['config']:
        raise ValueError('Dense source ran a different preregistered condition')
    assert plan['expected_episodes'] == len(locked['source_inventory']) == 144
    assert plan['modes'] == list(dense.MODES) and plan['methods'] == ['dense']
    assert plan['transport_ms'] == [locked['transport_ms']] and plan['modeled_compute_ms'] == locked['compute_slot_ms']
    signatures = {row['geometry_id']: independent.physical_signature(
        independent.load_world(independent.read(source/row['geometry_id']/'world.json')),plan['config'])
        for row in plan['geometries']}
    if signatures != locked['registered_physical_signatures']:
        raise ValueError('Dense-source scene fingerprint differs from the frozen inventory')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock',type=Path,required=True)
    parser.add_argument('--register-only',action='store_true')
    parser.add_argument('--source-dir',type=Path)
    parser.add_argument('--checkpoint-dir',type=Path)
    parser.add_argument('--input-zip',type=Path)
    parser.add_argument('--source-zip',type=Path)
    parser.add_argument('--receipt',type=Path)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--extract-only',action='store_true')
    args = parser.parse_args()
    if args.register_only:
        lock = registration()
        dense.v19.write(args.lock,lock)
        print(f"Preregistered {len(lock['geometry_inventory'])} maps and {len(lock['source_inventory'])} tasks: "
              f'{dense.v19.sha(args.lock)}',flush=True)
        return
    if None in (args.source_dir,args.checkpoint_dir,args.input_zip,args.source_zip,args.receipt):
        parser.error('Supply the source, checkpoints, both archives and the independent receipt destinations')
    locked = verify_lock(args.lock)
    with patch.object(dense,'INDICES',INDICES), patch.object(dense,'REVISION',REVISION):
        if not args.extract_only:
            dense.make_source(args.source_dir,PRIOR_ROOTS[0],args.workers)
        source_matches_lock(args.source_dir,locked)
        dense.extract(args.source_dir,args.checkpoint_dir)
    manifest = args.checkpoint_dir/'manifest.json'
    contents = dense.v19.read(manifest)
    assert all(contents['anchor_rule_v22'][key] == value for key,value in ANCHOR.items())
    contents.update(cohort=COHORT, prior_manifest_sha256=locked['prior_manifest_sha256'],
        holdout_lock_sha256=dense.v19.sha(args.lock),holdout_wrapper_sha256=locked['lock_generator_sha256'],
        registered_comparison_budget_units=Q24)
    import json
    manifest.write_text(json.dumps(contents,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    with patch.object(protocol,'INDICES',INDICES), patch.object(protocol,'REVISION',REVISION):
        receipt = protocol.verify(args.source_dir,args.checkpoint_dir,PRIOR_ROOTS,locked)
    receipt.update(holdout_lock_sha256=dense.v19.sha(args.lock), comparison_budget_units=Q24,
        source_plan_sha256=dense.v19.sha(args.source_dir/'plan.json'),wrapper_sha256=locked['lock_generator_sha256'])
    dense.v19.write(args.receipt,receipt)
    dense.pack(args.checkpoint_dir,args.input_zip)
    dense.pack(args.source_dir,args.source_zip)
    print(json.dumps(receipt),flush=True)


if __name__ == '__main__':
    main()
