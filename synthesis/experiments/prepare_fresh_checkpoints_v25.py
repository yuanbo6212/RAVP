"""Freeze new 0.8s checkpoints with dense-source eligibility and release clocks."""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import shutil
import sys
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import extract_recovery_checkpoints_v19 as v19
from experiments.extract_recovery_checkpoints_v21 import ENGINE_FIELDS, SCHEMA
from experiments.extract_uniform_early_checkpoints_v22 import ANCHOR_RULE, _cut, _request0_facts
from experiments.run_generalization_v8 import geometry_inventory, physical_signature, prepare_worlds
from experiments.run_recovery_resume_v21 import load_world
from experiments.run_shift_v6 import save
from ravp.execution_window_v14 import episode
from ravp.planner_connector_v18 import Planner
from ravp.planner_v2 import Config
from ravp.scenes_generalization_v8 import make_generalization_world
from ravp.scenes_v2 import FAMILIES


INDICES = (31, 32, 33, 34)
MODES = tuple(range(6))
SPLIT = 'heldout'
SLOT_MS = 100
TRANSPORT_MS = 200
REVISION = 'fresh_uniform_dense_source_v25'


class SourceClock:
    """Expose the fixed solver slot to physics and keep measured wall times."""

    def __init__(self):
        self.started = None
        self.measured_ms = []

    def __call__(self):
        now = time.perf_counter()
        if self.started is None:
            self.started = now
            return 0.
        self.measured_ms.append((now - self.started) * 1000.)
        self.started = None
        return SLOT_MS / 1000.


def run_source(job):
    folder, mode, cfg = job
    world = load_world(v19.read(folder / 'world.json'))
    timer = SourceClock()
    data = episode(Planner(world, Config(**cfg), connector='dense'), 'visibility_100',
                   TRANSPORT_MS, mode, clock=timer)
    for decision, wall in zip(data['decisions'], timer.measured_ms, strict=True):
        decision['source_measured_external_ms'] = wall
        decision['source_modeled_compute_ms'] = SLOT_MS
        if decision['reserved_steps'] != decision['wait_steps']:
            raise ValueError('Dense-source fixed release grid differs')
    data['metrics'].update(method='dense_d200', source_arm='dense',
        source_measured_external_p95_ms=float(np.percentile(timer.measured_ms, 95)))
    path = folder / f'dense_d200_mode{mode}.json'
    save(path, data)
    first = next((s['t'] for s in data['sensors'] if s['reset_after_recovery']), None)
    return dict(file=path.relative_to(folder.parent).as_posix(), sha256=v19.sha(path),
                geometry_id=folder.name, mode=mode, first_actual_confirmation_t=first,
                mission_success=data['metrics']['mission_success'])


def make_source(root, old_root, workers):
    cfg = asdict(Config())
    geometries = geometry_inventory(FAMILIES, INDICES)
    old = v19.read(old_root / 'manifest.json')
    old_ids = {g['geometry_id'] for g in old['geometries']}
    old_physics = {physical_signature(load_world(v19.read(old_root / g['world_file'])), cfg)
                   for g in old['geometries']}
    if old_ids.intersection(g['geometry_id'] for g in geometries) or old['config'] != cfg:
        raise ValueError('Original IDs or configuration conflict with the fresh cohort')
    fresh_ids = {g['geometry_id'] for g in geometries}
    existing_ids = {p.parent.name for p in old_root.parent.rglob('world.json')}
    if fresh_ids & existing_ids:
        raise ValueError(f'Existing project maps already use these fresh IDs: {sorted(fresh_ids & existing_ids)}')
    root.mkdir(parents=True, exist_ok=False)
    _, manifest = prepare_worlds(root, geometries, cfg, make_generalization_world)
    physics = {row['physical_sha256'] for row in manifest['geometries']}
    if len(physics) != len(geometries) or physics.intersection(old_physics):
        raise ValueError('Fresh maps overlap old physical worlds or each other')
    sources = ['ravp/scenes_generalization_v8.py', 'ravp/execution_window_v14.py',
               'ravp/planner_connector_v18.py', 'ravp/planner_connector_v16.py',
               'ravp/planner_window_v14.py', 'experiments/prepare_fresh_checkpoints_v25.py']
    plan = dict(revision=REVISION, split=SPLIT, indices=INDICES, geometries=geometries,
        transport_ms=[TRANSPORT_MS], modeled_compute_ms=SLOT_MS, methods=['dense'], modes=MODES,
        config=cfg, workers=workers, expected_episodes=len(geometries) * len(MODES),
        disjoint_original_manifest_sha256=v19.sha(old_root / 'manifest.json'),
        scene_manifest_sha256=v19.sha(root / 'scene_manifest.json'),
        source_sha256={name:v19.sha(ROOT / name) for name in sources},
        eligibility='Every dense-source first actual confirmation, regardless of final task status.',
        world_admission='The unchanged V8 physical generator admits by geometry only.',
        clock='Fixed 100 ms modeled solver slot plus 200 ms transport; dense internal search uses its original wall budget.',
        measured_wall_field='source_measured_external_ms; never controls physical release.')
    v19.write(root / 'plan.json', plan)
    print(f"Frozen {len(geometries)} fresh maps and {plan['expected_episodes']} source tasks", flush=True)
    jobs = [(root / spec['geometry_id'], mode, cfg) for spec in geometries for mode in MODES]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(run_source, jobs):
            rows.append(row)
            if len(rows) % 12 == 0:
                print(f'Dense source {len(rows)}/{len(jobs)}', flush=True)
    v19.write(root / 'summary.json', dict(status='completed', episodes=len(rows), rows=rows))
    v19.write(root / 'complete.json', dict(status='completed', episodes=len(rows),
        eligible=sum(row['first_actual_confirmation_t'] is not None for row in rows),
        plan_sha256=v19.sha(root / 'plan.json'), summary_sha256=v19.sha(root / 'summary.json')))


def extract(source, out):
    plan = v19.read(source / 'plan.json')
    complete = v19.read(source / 'complete.json')
    rows = v19.read(source / 'summary.json')['rows']
    if complete['plan_sha256'] != v19.sha(source / 'plan.json') or complete['summary_sha256'] != v19.sha(source / 'summary.json'):
        raise ValueError('Source completion receipt differs')
    if len(rows) != plan['expected_episodes'] or len({row['file'] for row in rows}) != len(rows):
        raise ValueError('Dense-source roster differs')
    source_receipts = {row['file']:row for row in rows}
    out.mkdir(parents=True, exist_ok=False)
    cfg = plan['config']
    source_plan = source / 'plan.json'
    geometries, roster, snapshots, source_coverage, request0 = [], [], [], [], []
    for geometry in plan['geometries']:
        gid = geometry['geometry_id']
        world_dir = Path('worlds') / SPLIT / gid
        (out / world_dir).mkdir(parents=True)
        for name in ('world.json', 'scene_manifest.json'):
            shutil.copyfile(source / gid / name, out / world_dir / name)
        world_file = (world_dir / 'world.json').as_posix()
        world_sha = v19.sha(out / world_file)
        metadata = v19.read(out / world_file)
        geometries.append(dict(geometry, split=SPLIT, world_file=world_file, world_sha256=world_sha))
        for mode in MODES:
            path = source / gid / f'dense_d200_mode{mode}.json'
            rel = path.relative_to(source).as_posix()
            provenance = source_receipts[rel]
            data = v19.read(path)
            if v19.sha(path) != provenance['sha256']:
                raise ValueError('Dense-source episode bytes differ')
            identity = f'{SPLIT}/dense/{gid}/mode{mode}'
            row = dict(checkpoint_id=identity, split=SPLIT, source_arm='dense', primary=True,
                geometry_id=gid, family=geometry['family'], index=geometry['index'], seed=geometry['seed'],
                source_mode=mode, mode_prior=float(metadata['weights'][mode]), source_episode_path=str(path.resolve()),
                source_episode_sha256=provenance['sha256'], source_task_success=data['metrics']['mission_success'])
            prior = v19.extract_checkpoint(data, checkpoint_id=identity, source_mode=mode, source_arm='dense',
                source_path=path, source_plan=source_plan, world_file=world_file, cfg=cfg)
            if prior is None:
                source_coverage.append(dict(row, eligible=False, exclusion='no_actual_first_confirmation',
                    source_had_loss=bool(data['metrics']['lost']), source_deadline_failed=data['metrics']['deadline_failed']))
                if provenance['first_actual_confirmation_t'] is not None:
                    raise ValueError('Previously observed actual dense confirmation is absent')
                continue
            if prior['confirmation_t'] != provenance['first_actual_confirmation_t']:
                raise ValueError('Previously observed actual dense confirmation differs')
            prior_file = Path('parent_checkpoints') / SPLIT / f'{gid}_mode{mode}.json'
            v19.write(out / prior_file, prior)
            parent_record = dict(row, world_file=world_file, world_sha256=world_sha,
                checkpoint_file=prior_file.as_posix(), checkpoint_sha256=v19.sha(out / prior_file),
                input_sha256=prior['input_sha256'], causal_state_sha256=prior['causal_state_sha256'],
                confirmation_t=prior['confirmation_t'], confirmation_sensor_index=prior['confirmation_sensor_index'],
                phase=prior['phase'], request_id=prior['request_id'], remaining_task_s=prior['remaining_task_s'])
            snapshots.append(parent_record)
            source_coverage.append(dict(parent_record, eligible=True, exclusion=None,
                zero_remaining_task=prior['remaining_task_s']<=1e-8,
                less_than_three_seconds_remaining=prior['remaining_task_s']<3.-1e-8))
            checkpoint = _cut(prior, parent_record, cfg)
            request0.append(_request0_facts(prior, cfg))
            fresh_file = Path('checkpoints') / SPLIT / f'{gid}_mode{mode}.json'
            v19.write(out / fresh_file, checkpoint)
            roster.append(dict(row, world_file=world_file, world_sha256=world_sha,
                parent_checkpoint_id=identity, parent_checkpoint_file=prior_file.as_posix(),
                parent_checkpoint_sha256=parent_record['checkpoint_sha256'], checkpoint_file=fresh_file.as_posix(),
                checkpoint_sha256=v19.sha(out / fresh_file), **{k:checkpoint[k] for k in (
                    'input_sha256', 'causal_state_sha256', 'anchor_t', 'anchor_sensor_index', 'source_first_miss_t',
                    'source_first_confirmation_t', 'phase', 'request_id', 'first_fresh_request_t', 'first_fresh_release_t',
                    'remaining_task_s', 'anchor_policy_revision')}))
    if len(roster) != complete['eligible'] or not roster:
        raise ValueError('Dense-source eligibility count differs')
    summary = {SPLIT:dict(source_tasks=len(source_coverage), selected=len(roster),
                         no_source_first_confirmation=len(source_coverage) - len(roster))}
    source_batches = [dict(split=SPLIT, path=str(source.resolve()), plan_sha256=v19.sha(source_plan),
                          summary_sha256=complete['summary_sha256'], complete_sha256=v19.sha(source / 'complete.json'))]
    v19.write(out / 'parent_coverage.json', dict(schema=v19.SCHEMA, summary=summary, rows=source_coverage))
    v19.write(out / 'parent_manifest.json', dict(schema=v19.SCHEMA, primary_source_arm='dense',
        config=cfg, transport_ms=TRANSPORT_MS, checkpoints=snapshots, geometries=geometries,
        coverage_sha256=v19.sha(out / 'parent_coverage.json'), source_batches=source_batches))
    by_id = {row['checkpoint_id']:row for row in roster}
    coverage = [dict(row, preloss_checkpoint=by_id.get(row['checkpoint_id'])) for row in source_coverage]
    v19.write(out / 'coverage.json', dict(schema=SCHEMA, summary=summary, rows=coverage))
    anchor = dict(revision='uniform_first_committed_boundary_v22', rule=ANCHOR_RULE,
        anchor_t=.8, first_fresh_request_t=.8, first_fresh_release_t=1.1, retained_requests=[0],
        original_tasks=len(roster), original_coverage=len(coverage), no_tracking_or_physical_clock_reset=True,
        chosen_without_source_future_events=True, cold_start=False)
    v19.write(out / 'anchor_rule_v22.json', anchor)
    v19.write(out / 'request0_feasibility_v22.json', dict(status='offline_facts_only', tasks=request0, task_count=len(request0)))
    v19.write(out / 'manifest.json', dict(schema=SCHEMA, cohort='fresh_v25', source_revision=REVISION,
        primary_source_arm='dense', transport_ms=TRANSPORT_MS, compute_slot_ms=SLOT_MS,
        config=cfg, preloss_lead_s=None, anchor_rule=ANCHOR_RULE, anchor_rule_v22=anchor, cold_start=False,
        anchor_rule_v22_file='anchor_rule_v22.json', anchor_rule_v22_sha256=v19.sha(out / 'anchor_rule_v22.json'),
        request0_feasibility_file='request0_feasibility_v22.json', request0_feasibility_sha256=v19.sha(out / 'request0_feasibility_v22.json'),
        parent_manifest_file='parent_manifest.json', parent_manifest_sha256=v19.sha(out / 'parent_manifest.json'),
        parent_coverage_file='parent_coverage.json', parent_coverage_sha256=v19.sha(out / 'parent_coverage.json'),
        parent_checkpoint_ids=list(by_id), checkpoints=roster, geometries=geometries, coverage_summary=summary,
        coverage_sha256=v19.sha(out / 'coverage.json'), source_batches=source_batches, engine_input_fields=list(ENGINE_FIELDS),
        source_future_event_metadata_only=True, new_treatment_outcomes_used_for_selection=False,
        generator_sha256=v19.sha(__file__), source_plan_sha256=v19.sha(source_plan),
        original_map_disjointness_sha256=plan['disjoint_original_manifest_sha256'],
        physical_prefix_preserved_exactly=True))
    counts = collections.Counter(row['family'] for row in roster)
    print(f'Frozen analysis checkpoints {len(roster)}/{len(coverage)}: {dict(counts)}', flush=True)


def pack(directory, out):
    with ZipFile(out, 'x', ZIP_DEFLATED) as archive:
        for path in sorted(directory.rglob('*')):
            if path.is_file():
                archive.write(path, path.relative_to(directory.parent).as_posix())
    with ZipFile(out) as archive:
        invalid = archive.testzip()
    if invalid:
        raise ValueError(f'Corrupt archive member {invalid}')
    print(f'{out}: {v19.sha(out)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old-root', type=Path, default=ROOT / 'results/recovery_checkpoints_uniform_early_v22')
    parser.add_argument('--source-out', type=Path, required=True)
    parser.add_argument('--checkpoints-out', type=Path, required=True)
    parser.add_argument('--input-zip', type=Path, required=True)
    parser.add_argument('--source-zip', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--extract-only', action='store_true')
    args = parser.parse_args()
    if not args.extract_only:
        make_source(args.source_out, args.old_root, args.workers)
    extract(args.source_out, args.checkpoints_out)
    pack(args.checkpoints_out, args.input_zip)
    if args.source_zip is not None:
        pack(args.source_out, args.source_zip)


if __name__ == '__main__':
    main()
