"""Run the matched V25 reposition experiment from immutable real .8 s checkpoints."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import run_recovery_resume_v21 as shared
from experiments.run_recovery_window_chain_v22 import input_scheme, validate_setup


METHODS = ('joint_trunk', 'early_reposition')
PILOT_HARD = 'development/dense/hard_1023/mode0'
WORK_QUOTA = 24
SCHEMA = 'matched_reposition_v25'
LEGACY_MANIFEST_SHA256 = '721820f878c533614cf32ed0fa0bc9500ab5575ce4492ff685eac8eb00858eeb'
FRESH_MANIFEST_SHA256 = '619d89992add4c60293149241bf2613480162a4e1bf574474ca0ff011b78d2ce'
V24_PLANNER_SHA256 = 'abad6882ba0a78b8c6bbc7ac0f9bbaec8b9a5ec4e4a3704da42c6c7c0ac474cb'
LEGACY_SEEDS = set(range(1022, 1026))
FRESH_SEEDS = set(range(1031, 1035))
ENGINE_MODULE = 'ravp.execution_recovery_resume_v21'
ARM_BINDINGS = {
    'joint_trunk': dict(module='ravp.planner_joint_trunk_v24', planner_class='Planner',
                        role='frozen_v24_joint_trunk'),
    'early_reposition': dict(module='ravp.planner_reposition_v25', planner_class='Planner',
                             role='v25_early_reposition'),
}

PROTOCOL = '''V25 early reposition versus frozen V24 on two separate matched cohorts.
The legacy cohort retains exactly the original40 uniform-.8s tasks and all144 dense
source eligibility records. The fresh cohort uses disjoint map seeds and its full
preregistered dense-source inventory. Every eligible checkpoint receives both arms;
the pilot contains only development/dense/hard_1023/mode0 and is recorded separately.
Both methods start from the same real .8s sensor/control/Tracking checkpoint and
use the identical V21 before_recovery executor. Each arm has24 candidate work units,
100ms modeled compute, 200ms transport, and a fixed10s task horizon. External wall
timing is measured on every fresh request and does not alter the modeled release.
Source first-miss and confirmation times serve only as retrospective endpoints.
Preserve losses, actual confirmations, avoided losses, censoring and failures.
One serial worker, one repetition and balanced method order for every cohort.
'''


def checked_copy(source, target, expected=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    if expected is not None and shared.sha(target) != expected:
        raise ValueError(f'Input receipt differs: {source}')


def validate_fresh(root, manifest):
    """Validate source-defined eligibility before importing either treatment."""
    if input_scheme(manifest) != 'uniform_08' or manifest['schema'] != 'before_first_recovery_checkpoints_v21':
        raise ValueError('Fresh input must use the real V22 .8s boundary')
    coverage_path = root / 'coverage.json'
    if shared.sha(coverage_path) != manifest['coverage_sha256']:
        raise ValueError('Fresh coverage bytes differ')
    coverage = shared.read(coverage_path)
    entries = manifest['checkpoints']
    rows = [r for r in coverage['rows'] if r['source_arm'] == 'dense']
    ids = {r['checkpoint_id'] for r in entries}
    seeds = {r['seed'] for r in manifest['geometries']}
    geo_ids = {r['geometry_id'] for r in manifest['geometries']}
    if not entries or len(ids) != len(entries) or ids != set(manifest['parent_checkpoint_ids']):
        raise ValueError('Fresh eligible checkpoint roster differs')
    coverage_ids = {r['checkpoint_id'] for r in rows}
    if len(rows) != len(coverage_ids) or ids != {r['checkpoint_id'] for r in rows if r['eligible']}:
        raise ValueError('Fresh checkpoints do not cover every predeclared eligible task')
    if seeds != FRESH_SEEDS or seeds & LEGACY_SEEDS or len(geo_ids) != 24 or geo_ids != {r['geometry_id'] for r in rows}:
        raise ValueError('Fresh inventory must use the 24 prespecified maps with seeds 1031–1034')
    modes = {(r['geometry_id'], r['source_mode']) for r in rows}
    if len(modes) != len(rows) or modes != {(geo, mode) for geo in geo_ids for mode in range(6)}:
        raise ValueError('Fresh inventory must record all six modes per map')
    if any(r['source_arm'] != 'dense' or r['seed'] not in seeds or r['geometry_id'] not in geo_ids for r in entries):
        raise ValueError('Fresh checkpoint is outside the declared dense inventory')
    receipts = []
    for entry in entries:
        path = root / entry['checkpoint_file']
        world_path = root / entry['world_file']
        if shared.sha(path) != entry['checkpoint_sha256'] or shared.sha(world_path) != entry['world_sha256']:
            raise ValueError('Fresh checkpoint or world bytes differ')
        cp = shared.read(path)
        world = shared.read(world_path)
        sensors = cp['prefix_sensors']
        decisions = cp['prefix_decisions']
        final = sensors[-1]
        if (len(sensors) != cp['anchor_sensor_index'] + 1 or len(decisions) != 1 or cp['request_id'] != 0
                or abs(cp['anchor_t'] - .8) > 1e-8 or abs(entry['anchor_t'] - .8) > 1e-8
                or abs(cp['first_fresh_request_t'] - .8) > 1e-8 or abs(cp['first_fresh_release_t'] - 1.1) > 1e-8
                or abs(final['t'] - .8) > 1e-8 or decisions[0]['t'] >= .8
                or cp['input_sha256'] != entry['input_sha256'] or cp['checkpoint_id'] != entry['checkpoint_id']
                or cp['source_mode'] != entry['source_mode'] or abs(world['weights'][entry['source_mode']] - entry['mode_prior']) > 1e-12
                or final['state'] != cp['state'] or final['mask_after'] != cp['mask']
                or final['tracking'] != cp['tracking'] or final['history_key'] != cp['history_key']
                or any(s['reset_after_recovery'] for s in sensors) or cp['tracking']['recovered'] or cp['tracking']['failed']):
            raise ValueError(f'Fresh checkpoint does not preserve real causal input: {entry["checkpoint_id"]}')
        receipts.append(dict(checkpoint_id=entry['checkpoint_id'],checkpoint_sha256=entry['checkpoint_sha256'],
                             world_sha256=entry['world_sha256'],input_sha256=entry['input_sha256'],anchor_t=.8,
                             inherited_sensors=len(sensors),inherited_requests=len(decisions),tracking_preserved=True))
    return dict(status='passed',input_scheme='uniform_08',source_tasks=len(rows),eligible_sources=len(entries),
                excluded_sources=len(rows)-len(entries),manifest_sha256=shared.sha(root/'manifest.json'),
                coverage_sha256=manifest['coverage_sha256'],seed_inventory=sorted(seeds),checkpoints=receipts)


def execute_episode(engine, planner, method, world, config, checkpoint):
    with patch.object(engine, 'V21Planner', planner):
        result = engine.resume_episode(world, config, 'before_recovery', checkpoint, work_quota=WORK_QUOTA)
    module = ARM_BINDINGS[method]['module']
    result['metrics'].update(method=method+'_d200',arm=method,connector=method,raw_alias=method,
                             actual_planner_module=module,actual_planner_class='Planner',
                             planner_display_name=method,execution_method='before_recovery')
    result['resume'].update(raw_alias=method,actual_planner_module=module,execution_method='before_recovery')
    for d in result['decisions'][result['resume']['inherited_requests']:]:
        trace = (d.get('info') or {}).get('connector')
        if trace is not None:
            trace.update(internal_method=trace.get('method'),method=method,actual_planner_module=module)
    return result


def run(checkpoint_root, out, *, cohort, pilot_hard=False, checkpoint_ids=None, cpu=None, dry_run=False):
    checkpoint_root, out = Path(checkpoint_root), Path(out)
    if cohort not in ('legacy', 'fresh') or pilot_hard and (cohort != 'legacy' or checkpoint_ids is not None):
        raise ValueError('The predefined hard pilot uses only its fixed legacy checkpoint')
    manifest_path = checkpoint_root / 'manifest.json'
    manifest = shared.read(manifest_path)
    declared_manifest = LEGACY_MANIFEST_SHA256 if cohort == 'legacy' else FRESH_MANIFEST_SHA256
    if shared.sha(manifest_path) != declared_manifest:
        raise ValueError(f'{cohort} input must use the exact locked source manifest')
    if cohort == 'legacy':
        setup = validate_setup(checkpoint_root, 'uniform_08')
    else:
        setup = validate_fresh(checkpoint_root, manifest)
    if manifest['transport_ms'] != 200 or abs(manifest['config']['episode_s'] - 10.) > 1e-8:
        raise ValueError('Source clock or absolute task horizon differs')
    ids = {PILOT_HARD} if pilot_hard else set(checkpoint_ids) if checkpoint_ids is not None else None
    rows = [r for r in manifest['checkpoints'] if ids is None or r['checkpoint_id'] in ids]
    if not rows or (ids is not None and {r['checkpoint_id'] for r in rows} != ids):
        raise ValueError('Selected checkpoint is absent from source inventory')
    source_hashes = shared.source_hashes()
    for name in ('experiments/run_reposition_v25.py','experiments/run_recovery_window_chain_v22.py','experiments/run_budget_v7.py'):
        source_hashes[name] = shared.sha(ROOT/name)
    if source_hashes['ravp/planner_joint_trunk_v24.py'] != V24_PLANNER_SHA256:
        raise ValueError('Frozen V24 planner digest differs')
    modules = {method:importlib.import_module(ARM_BINDINGS[method]['module']) for method in METHODS}
    engine = importlib.import_module(ENGINE_MODULE)
    if (engine.COMPUTE_SLOT_MS, engine.TRANSPORT_MS) != (100, 200):
        raise ValueError('Frozen executor release schedule differs')
    if any(getattr(module,'WORK_QUOTA',24) != 24 for module in modules.values()):
        raise ValueError('Planner candidate budget differs')
    affinity = shared.set_affinity(cpu)
    stage = 'pilot_hard' if pilot_hard else 'technical' if ids is not None else 'formal'
    out.mkdir(parents=True, exist_ok=False)
    (out/'protocol.md').write_text(PROTOCOL,encoding='utf-8')
    checked_copy(manifest_path, out/'inputs/checkpoint_manifest.json', setup['manifest_sha256'])
    checked_copy(checkpoint_root/'coverage.json', out/'inputs/coverage.json', manifest['coverage_sha256'])
    input_contract_receipts = {}
    for key in ('anchor_rule_v22','request0_feasibility','parent_manifest','parent_coverage'):
        if key+'_file' in manifest:
            name = manifest[key+'_file']
            receipt = manifest.get(key+'_sha256')
            checked_copy(checkpoint_root/name,out/'inputs'/name,receipt)
            input_contract_receipts[key] = dict(file=(Path('inputs')/name).as_posix(),sha256=shared.sha(out/'inputs'/name))
    roster = []
    worlds = set()
    for row in rows:
        checkpoint_path = (Path('inputs')/row['checkpoint_file']).as_posix()
        checked_copy(checkpoint_root/row['checkpoint_file'],out/checkpoint_path,row['checkpoint_sha256'])
        if row['world_file'] not in worlds:
            checked_copy(checkpoint_root/row['world_file'],out/row['world_file'],row['world_sha256'])
            worlds.add(row['world_file'])
        roster.append(dict(row,input_checkpoint_file=checkpoint_path))
    orders = shared.balanced_method_orders(len(roster),list(METHODS),shared.ORDER_SEED)
    files = [dict(checkpoint_id=r['checkpoint_id'],method=m,repeat=0,
                  file=(Path('cases')/r['split']/r['geometry_id']/f'mode{r["source_mode"]}'/f'{m}_repeat0.json').as_posix())
             for r,order in zip(roster,orders) for m in order]
    config = shared.Config(**manifest['config'])
    plan = dict(schema=SCHEMA,revision=SCHEMA,stage=stage,cohort=cohort,technical=stage!='formal',
                input_scheme='uniform_08',arm_bindings=ARM_BINDINGS,methods=list(METHODS),repeats=1,
                work_quota=WORK_QUOTA,compute_slot_ms=100,transport_ms=200,executor_module=ENGINE_MODULE,
                experiment_contract={m:deepcopy(module.EXPERIMENT_CONTRACT) for m,module in modules.items()},
                source_batches=manifest.get('source_batches',{}),config=manifest['config'],
                checkpoints=roster,geometries=manifest['geometries'],episode_files=files,
                expected_episodes=len(files),matched_checkpoints=len(roster),setup_validation=setup,
                checkpoint_manifest_file='inputs/checkpoint_manifest.json',coverage_file='inputs/coverage.json',
                checkpoint_manifest_sha256=setup['manifest_sha256'],coverage_sha256=manifest['coverage_sha256'],
                source_sha256=source_hashes,input_contract_receipts=input_contract_receipts,workers=1,
                process_affinity=affinity,order_seed=shared.ORDER_SEED,
                case_method_orders=[dict(checkpoint_id=r['checkpoint_id'],methods=order) for r,order in zip(roster,orders)],
                thread_environment={key:os.environ.get(key) for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},
                host=platform.node(),python=sys.version,numpy=np.__version__,protocol_sha256=shared.sha(out/'protocol.md'))
    shared.save(out/'plan.json',plan)
    progress_path = out/'progress.json'
    progress = dict(status='prepared',cohort=cohort,stage=stage,completed_episodes=0,expected_episodes=len(files))
    progress_path.write_text(json.dumps(progress),encoding='utf-8')
    print(json.dumps(progress),flush=True)
    if dry_run:
        return progress
    begun = time.perf_counter()
    done = 0
    hashes = []
    inputs = {r['checkpoint_id']:r for r in roster}
    try:
        with (out/'metrics.jsonl').open('x',encoding='utf-8') as journal:
            for job in files:
                row = inputs[job['checkpoint_id']]
                method = job['method']
                path = out/job['file']
                path.parent.mkdir(parents=True,exist_ok=True)
                world = shared.load_world(shared.read(out/row['world_file']))
                result = execute_episode(engine,modules[method].Planner,method,world,config,shared.read(out/row['input_checkpoint_file']))
                shared.save(path,result)
                proof = dict(job,sha256=shared.sha(path))
                hashes.append(proof)
                journal.write(json.dumps(dict(proof,metrics=result['metrics']))+'\n')
                journal.flush()
                done += 1
                progress = dict(progress,status='running',completed_episodes=done,last_checkpoint=job['checkpoint_id'],
                                last_method=method,elapsed_s=time.perf_counter()-begun)
                progress_path.write_text(json.dumps(progress),encoding='utf-8')
                if done % 2 == 0:
                    print(json.dumps(progress),flush=True)
        if any(shared.sha(ROOT/name) != value for name,value in source_hashes.items()):
            raise RuntimeError('A source file changed during formal execution')
        complete = dict(status='completed',cohort=cohort,stage=stage,episodes=done,
                        elapsed_s=time.perf_counter()-begun,frozen_sources_unchanged=True,completed_files=hashes)
        shared.save(out/'complete.json',complete)
        progress_path.write_text(json.dumps(dict(progress,status='completed')),encoding='utf-8')
    except Exception as exc:
        shared.save(out/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),episodes=done))
        raise
    return dict(root=str(out.resolve()),cohort=cohort,stage=stage,episodes=done,checkpoints=len(roster))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-root',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--cohort',choices=('legacy','fresh'),required=True)
    parser.add_argument('--pilot-hard',action='store_true')
    parser.add_argument('--checkpoint-ids',nargs='+')
    parser.add_argument('--cpu',type=int)
    parser.add_argument('--dry-run',action='store_true')
    args = parser.parse_args()
    print(json.dumps(run(**vars(args)),ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
