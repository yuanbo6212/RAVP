"""Preserve the original 40 tasks at t=.8, or their true t0 with --cold-start.

Only new input files are written. The V21 engine schema is reused unchanged;
the independent V22 anchor rule is recorded alongside it. No planner is run.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.extract_recovery_checkpoints_v19 import read, sha, digest, write, scheduler_context
from experiments.extract_recovery_checkpoints_v21 import SCHEMA, ENGINE_FIELDS
from ravp.execution_schedule_v13 import buffer_slice, release_steps


ANCHOR_T = .8
FRESH_COMPUTE_MS = 100
TRANSPORT_MS = 200
ANCHOR_RULE = (
    'Uniform t=0.8s: the first original dense request has released and completed '
    'its entire committed prefix; preserve it and exclude the just-open request 1. '
    'The first fresh request is at 0.8s and fixed modeled release is at 1.1s.'
)
COLD_ANCHOR_RULE = (
    'True t=0 initial source snapshot before request0: no inherited actual sensors '
    'or issued decisions; retain the original single-state initial motion buffer '
    'and its inertial coast. First new request is at 0s, fixed modeled release at .3s.'
)
COLD_ENGINE_FIELDS = (*ENGINE_FIELDS, 'cold_start', 'initial_pending_buffer',
                      'initial_pending_start_t', 'source_initial_snapshot')


def _equal(actual, expected, message):
    if actual != expected:
        raise ValueError(message)


def _near(actual, expected, message):
    if not np.allclose(actual, expected, rtol=0., atol=1e-9):
        raise ValueError(message)


def _cut(old, row, cfg):
    """Select existing sensor/decision bytes; never synthesize a new state."""
    dt = cfg['dt']
    tick = round(ANCHOR_T / dt)
    _near(tick * dt, ANCHOR_T, 'Uniform anchor must be on the original sensor grid')
    sensors = copy.deepcopy(old['prefix_sensors'][:tick])
    _equal(len(sensors), tick, 'Source history does not reach the uniform anchor')
    for index, sensor in enumerate(sensors):
        _near(sensor['t'], (index + 1) * dt, 'Inherited sensor clock is not absolute/contiguous')
        if sensor['reset_after_recovery'] or not sensor['safe'] or not sensor['dynamics']['valid']:
            raise ValueError('Uniform anchor must precede confirmation and retain a valid physical prefix')
    sensor = sensors[-1]
    _near(sensor['t'], ANCHOR_T, 'Anchor sensor differs from the uniform time')
    _equal(sensor['phase'], 'committed', 'Uniform anchor must finish a committed prefix')
    _equal(sensor['request_id'], 0, 'Uniform anchor must follow the first issued request')
    decisions = copy.deepcopy(old['prefix_decisions'][:1])
    _equal(len(decisions), 1, 'The first issued source request is absent')
    issued = decisions[0]
    _equal(issued['request_id'], 0, 'Inherited first request ID differs')
    _near(issued['t'], 0., 'The first original request must open at t=0')
    if issued['solver_error'] is not None:
        raise ValueError('The first inherited source response failed')
    _equal(issued['committed_steps'], round(cfg['prefix_s'] / dt),
           'The first source command must execute its whole committed prefix')
    _near(issued['release_t'] + issued['committed_steps'] * dt, ANCHOR_T,
          'The uniform anchor must equal the first complete issued boundary')
    opening = next((d for d in old['prefix_decisions'] if abs(d['t'] - ANCHOR_T) <= 1e-8), None)
    if opening is None or opening['request_id'] != 1:
        raise ValueError('The original next request is not at the uniform boundary')
    for key, actual in (('state', sensor['state']), ('mask', sensor['mask_after']),
                        ('history_key', sensor['history_key']), ('tracking', sensor['tracking'])):
        if key == 'state':
            _near(opening[key], actual, 'Boundary state differs from the original request snapshot')
        else:
            _equal(opening[key], actual, 'Boundary ' + key + ' differs from the original request snapshot')
    context = scheduler_context(issued, sensor, cfg)
    _near(context['next_request_trigger_t'], ANCHOR_T, 'Boundary is not a natural source request time')
    _equal(context['remaining_wait_steps'], 0, 'Inherited request has not yet released')
    _equal(context['remaining_committed_steps'], 0, 'Inherited committed controls are not complete')
    _equal(decisions, old['prefix_decisions'][:1], 'Inherited issued controls were changed')
    _equal(sensors, old['prefix_sensors'][:tick], 'Inherited actual sensors were changed')
    run = 0
    for sample in sensors:
        run = 0 if sample['target_detection'] else run + 1
    first_miss = old['source_recovery_event']['first_miss']
    delay = release_steps(FRESH_COMPUTE_MS + TRANSPORT_MS, dt) * dt
    checkpoint = dict(
        checkpoint_id=row['checkpoint_id'], parent_checkpoint_id=row['checkpoint_id'],
        source_mode=row['source_mode'], source_arm='dense', anchor_t=ANCHOR_T,
        anchor_sensor_index=tick - 1, request_id=0, phase='committed',
        state=copy.deepcopy(sensor['state']), mask=sensor['mask_after'],
        history_key=sensor['history_key'], tracking=copy.deepcopy(sensor['tracking']),
        raw_miss_count=run, raw_miss_age=run * dt, prefix_sensors=sensors, prefix_decisions=decisions,
        source_recovery_event=copy.deepcopy(old['source_recovery_event']),
        source_recovery_event_metadata_only=True, source_first_miss_t=first_miss,
        source_first_confirmation_t=old['confirmation_t'], preloss_lead_s=None,
        anchor_policy_revision='uniform_first_committed_boundary_v22', anchor_rule_v22=ANCHOR_RULE,
        scheduler=context, source_request_at_anchor={k:copy.deepcopy(opening[k]) for k in (
            'request_id', 't', 'state', 'mask', 'history_key', 'tracking')},
        first_fresh_request_t=ANCHOR_T, first_fresh_release_t=ANCHOR_T + delay,
        remaining_task_s=max(0., cfg['episode_s'] - ANCHOR_T),
        parent_checkpoint_file=row['checkpoint_file'], parent_checkpoint_sha256=row['checkpoint_sha256'],
        source_episode_path=old['source_episode_path'], source_episode_sha256=old['source_episode_sha256'],
        source_plan_path=old['source_plan_path'], source_plan_sha256=old['source_plan_sha256'],
        world_file=row['world_file'],
        causal_field_ledger=dict(
            cut='Original sensor at t=.8, after request0 complete commit, before original request1',
            no_new_source_response='Only original source request0 is retained; source request1 is excluded',
            preserved='Exact original sensors, state, mask, history, Tracking/raw misses and issued control buffer',
            clocks='Absolute physical/sensor/deadline clocks are inherited; no time or Tracking reset',
            future_source_event='Retrospective metadata only; never an observed confirmation or planner input'),
    )
    checkpoint['input_sha256'] = digest({k:checkpoint[k] for k in ENGINE_FIELDS})
    checkpoint['causal_state_sha256'] = digest({k:checkpoint[k] for k in (
        'anchor_t', 'state', 'mask', 'history_key', 'tracking', 'raw_miss_count', 'phase', 'request_id')})
    return checkpoint


def _request0_facts(old, cfg):
    """Audit initial coasting without creating an incompatible t0 checkpoint."""
    first = old['prefix_decisions'][0]
    _near(first['t'], 0., 'Original request0 snapshot is absent')
    _near(first['pending_start_t'], 0., 'Original initial control clock differs')
    waiting = buffer_slice(first['pending_buffer'], 0, 0, first['reserved_steps'], cfg['dt'])
    _near(waiting, first['waiting_states'], 'Original initial waiting controls cannot be reconstructed')
    _near(waiting[0], first['state'], 'Initial source snapshot and pending buffer differ')
    return dict(checkpoint_id=old['checkpoint_id'], request_t=first['t'], release_t=first['release_t'],
                snapshot_mask=first['mask'], initial_tracking=first['tracking'],
                initial_speed=float(np.linalg.norm(np.asarray(first['state'])[2:4])),
                initial_buffer_states=len(first['pending_buffer']),
                initial_waiting_control_sha256=digest(first['waiting_states']),
                initial_state_sha256=digest(first['state']), initial_history_key=first['history_key'])


def _cold_cut(old, row, cfg):
    """Retain only genuine t0 facts; never retain request0's result or template."""
    _request0_facts(old, cfg)
    first = old['prefix_decisions'][0]
    _equal(len(first['pending_buffer']), 1, 'Original t0 motion buffer must contain one initial state')
    if first['tracking']['lost'] or first['tracking']['misses'] or first['tracking']['failed']:
        raise ValueError('Original t0 Tracking is not an untouched initial automaton')
    initial = {k:copy.deepcopy(first[k]) for k in ('t', 'state', 'mask', 'history_key', 'tracking')}
    delay = release_steps(FRESH_COMPUTE_MS + TRANSPORT_MS, cfg['dt']) * cfg['dt']
    cp = dict(checkpoint_id=row['checkpoint_id'], parent_checkpoint_id=row['checkpoint_id'],
        source_mode=row['source_mode'], source_arm='dense', cold_start=True,
        anchor_t=0., anchor_sensor_index=-1, request_id=-1, phase='initial',
        state=initial['state'], mask=initial['mask'], history_key=initial['history_key'],
        tracking=initial['tracking'], raw_miss_count=0, raw_miss_age=0.,
        prefix_sensors=[], prefix_decisions=[], initial_pending_buffer=copy.deepcopy(first['pending_buffer']),
        initial_pending_start_t=first['pending_start_t'], source_initial_snapshot=initial,
        source_recovery_event=copy.deepcopy(old['source_recovery_event']),
        source_recovery_event_metadata_only=True,
        source_first_miss_t=old['source_recovery_event']['first_miss'],
        source_first_confirmation_t=old['confirmation_t'], preloss_lead_s=None,
        anchor_policy_revision='true_initial_snapshot_v22', anchor_rule_v22=COLD_ANCHOR_RULE,
        scheduler=dict(tick=0, active_buffer_start_t=0., active_buffer=copy.deepcopy(first['pending_buffer']),
            active_buffer_offset_steps=0, remaining_wait_steps=0, remaining_committed_steps=0,
            next_request_trigger_t=0., next_request_at_checkpoint=True, inherited_issued_command=False),
        source_request_at_anchor=copy.deepcopy(initial), first_fresh_request_t=0., first_fresh_release_t=delay,
        remaining_task_s=cfg['episode_s'], parent_checkpoint_file=row['checkpoint_file'],
        parent_checkpoint_sha256=row['checkpoint_sha256'], source_episode_path=old['source_episode_path'],
        source_episode_sha256=old['source_episode_sha256'], source_plan_path=old['source_plan_path'],
        source_plan_sha256=old['source_plan_sha256'], world_file=row['world_file'],
        causal_field_ledger=dict(cut='True source t0 snapshot before any solver request or future actual sensor',
            no_source_response='No source request, template, selected branch or policy is inherited',
            preserved='Original initial state/velocity, observation-derived mask/history, untouched Tracking and initial motion buffer',
            initial_motion='One original state supplies inertial coasting, not a synthetic issued command or position hold',
            clocks='Absolute episode begins at original t0; no elapsed task, sensor, confirmation or deadline is reset',
            future_source_event='Retrospective metadata only; never planner observation or treatment selection'))
    cp['input_sha256'] = digest({key:cp[key] for key in COLD_ENGINE_FIELDS})
    cp['causal_state_sha256'] = digest({key:cp[key] for key in (
        'anchor_t', 'state', 'mask', 'history_key', 'tracking', 'raw_miss_count', 'phase', 'request_id')})
    return cp


def extract(parent_root, out, *, cold_start=False):
    parent_root, out = Path(parent_root), Path(out)
    parent = read(parent_root / 'manifest.json')
    _equal(parent['schema'], 'first_actual_confirmation_checkpoints_v19', 'Require original V19 parent inputs')
    _equal(sha(parent_root / 'coverage.json'), parent['coverage_sha256'], 'Original parent coverage hash differs')
    parents = [r for r in parent['checkpoints'] if r['source_arm'] == 'dense']
    if len(parents) != 40 or len({r['checkpoint_id'] for r in parents}) != 40:
        raise ValueError('Uniform early inputs must preserve the exact original 40 task IDs')
    prepared, request0 = [], []
    for row in parents:
        source = parent_root / row['checkpoint_file']
        _equal(sha(source), row['checkpoint_sha256'], 'Original parent checkpoint bytes differ')
        old = read(source)
        prepared.append((row, (_cold_cut if cold_start else _cut)(old, row, parent['config'])))
        request0.append(_request0_facts(old, parent['config']))
    # Validate every task before creating any new output directory.
    out.mkdir(parents=True, exist_ok=False)
    for src, dst in (('manifest.json', 'parent_manifest.json'), ('coverage.json', 'parent_coverage.json')):
        (out / dst).write_bytes((parent_root / src).read_bytes())
    geometries = []
    for geometry in parent['geometries']:
        source = parent_root / geometry['world_file']
        _equal(sha(source), geometry['world_sha256'], 'Original world bytes differ')
        dst = out / geometry['world_file']
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(source.read_bytes())
        if (source.parent / 'scene_manifest.json').is_file():
            (dst.parent / 'scene_manifest.json').write_bytes((source.parent / 'scene_manifest.json').read_bytes())
        geometries.append(copy.deepcopy(geometry))
    roster = []
    obsolete = {'checkpoint_file', 'checkpoint_sha256', 'input_sha256', 'causal_state_sha256',
                'confirmation_t', 'confirmation_sensor_index', 'phase', 'request_id', 'remaining_task_s'}
    for row, checkpoint in prepared:
        cp_file = Path('checkpoints') / row['split'] / f"{row['geometry_id']}_mode{row['source_mode']}.json"
        write(out / cp_file, checkpoint)
        record = {k:v for k,v in row.items() if k not in obsolete}
        roster.append(dict(record, parent_checkpoint_id=row['checkpoint_id'],
            parent_checkpoint_file=row['checkpoint_file'], parent_checkpoint_sha256=row['checkpoint_sha256'],
            checkpoint_file=cp_file.as_posix(), checkpoint_sha256=sha(out / cp_file),
            input_sha256=checkpoint['input_sha256'], causal_state_sha256=checkpoint['causal_state_sha256'],
            anchor_t=checkpoint['anchor_t'], anchor_sensor_index=checkpoint['anchor_sensor_index'],
            source_first_miss_t=checkpoint['source_first_miss_t'],
            source_first_confirmation_t=checkpoint['source_first_confirmation_t'],
            phase=checkpoint['phase'], request_id=checkpoint['request_id'],
            first_fresh_request_t=checkpoint['first_fresh_request_t'], first_fresh_release_t=checkpoint['first_fresh_release_t'],
            remaining_task_s=checkpoint['remaining_task_s'], anchor_policy_revision=checkpoint['anchor_policy_revision'],
            cold_start=bool(cold_start)))
    by_id = {r['checkpoint_id']:r for r in roster}
    original = read(parent_root / 'coverage.json')
    coverage = [dict(r, preloss_checkpoint=by_id.get(r['checkpoint_id']) if r['eligible'] else None)
                for r in original['rows'] if r['source_arm'] == 'dense']
    if len(coverage) != 144 or sum(r['eligible'] for r in coverage) != 40:
        raise ValueError('Original 144-task coverage or 40-task eligibility changed')
    summary = {split:dict(source_tasks=sum(r['split'] == split for r in coverage),
        selected=sum(r['split'] == split for r in roster),
        no_source_first_confirmation=sum(r['split'] == split and not r['eligible'] for r in coverage))
        for split in ('development', 'heldout')}
    write(out / 'coverage.json', dict(schema=SCHEMA, summary=summary, rows=coverage))
    anchor = 0. if cold_start else ANCHOR_T
    anchor_rule = COLD_ANCHOR_RULE if cold_start else ANCHOR_RULE
    rule = dict(revision='true_initial_snapshot_v22' if cold_start else 'uniform_first_committed_boundary_v22', anchor_t=anchor,
        rule=anchor_rule, original_tasks=40, original_coverage=144, retained_requests=[] if cold_start else [0],
        cold_start=bool(cold_start), first_fresh_request_t=anchor, first_fresh_release_t=roster[0]['first_fresh_release_t'],
        chosen_without_source_future_events=True, schema_reused_for_engine_compatibility=SCHEMA,
        no_tracking_or_physical_clock_reset=True)
    write(out / 'anchor_rule_v22.json', rule)
    request0_report = dict(status='true_cold_start_inputs_prepared' if cold_start else 'offline_facts_only', task_count=len(request0),
        earliest_possible_request_t=0., earliest_fixed_modeled_release_t=.3,
        compatible_with_current_v21_resume_engine=False,
        separate_v22_executor='ravp/execution_recovery_window_chain_v22.py',
        compatible_with_separate_v22_executor=bool(cold_start),
        facts=dict(all_original_request0_at_zero=all(r['request_t'] == 0. for r in request0),
            all_original_release_at_point3=all(abs(r['release_t'] - .3) < 1e-8 for r in request0),
            all_initial_tracking_clear=all(not r['initial_tracking']['lost'] and r['initial_tracking']['misses'] == 0 for r in request0),
            min_initial_speed=min(r['initial_speed'] for r in request0),
            max_initial_speed=max(r['initial_speed'] for r in request0),
            all_initial_buffers_single_state=all(r['initial_buffer_states'] == 1 for r in request0)),
        required_changes_only=[
            'Add an explicit pre-request0 bootstrap contract with anchor_sensor_index=-1, no inherited sensors or decisions, and inherited_requests=0; current V21 indexes their last elements.',
            'Initialize the original t0 world state, initial observation-derived mask/history and original initial Tracking; never reuse the future source request0 response/template.',
            'Install the original one-state initial pending command buffer at t0 and preserve its inertial coast through .3s; initial velocities are nonzero, so position hold would change the physical experiment.',
            'Skip inherited transaction replay/prime; make the variant issue request0 at t0 using compensated pending prediction and the same 100+200ms fixed modeled release.',
            'Extend extraction and independent bootstrap/provenance verification for empty prefixes, initial sensor/history accounting and absolute clocks; keep the same 40 task IDs and 144-task source coverage.',
        ], tasks=request0)
    write(out / 'request0_feasibility_v22.json', request0_report)
    manifest = dict(schema=SCHEMA, primary_source_arm='dense', config=parent['config'], transport_ms=TRANSPORT_MS,
        preloss_lead_s=None, anchor_rule=anchor_rule, anchor_rule_v22=rule, cold_start=bool(cold_start),
        anchor_rule_v22_file='anchor_rule_v22.json', anchor_rule_v22_sha256=sha(out / 'anchor_rule_v22.json'),
        request0_feasibility_file='request0_feasibility_v22.json', request0_feasibility_sha256=sha(out / 'request0_feasibility_v22.json'),
        parent_manifest_sha256=sha(parent_root / 'manifest.json'), parent_coverage_sha256=sha(parent_root / 'coverage.json'),
        parent_root=str(parent_root.resolve()), parent_manifest_file='parent_manifest.json', parent_coverage_file='parent_coverage.json',
        parent_checkpoint_ids=[r['checkpoint_id'] for r in parents], checkpoints=roster, geometries=geometries,
        coverage_summary=summary, coverage_sha256=sha(out / 'coverage.json'), source_batches=parent['source_batches'],
        extractor_sha256=sha(__file__), engine_input_fields=list(COLD_ENGINE_FIELDS if cold_start else ENGINE_FIELDS),
        extractor_source_sha256={name:sha(ROOT / name) for name in (
            'experiments/extract_uniform_early_checkpoints_v22.py',
            'experiments/extract_recovery_checkpoints_v21.py', 'experiments/extract_recovery_checkpoints_v19.py',
            'ravp/execution_recovery_window_chain_v22.py')},
        source_future_event_metadata_only=True, new_treatment_outcomes_used_for_selection=False,
        physical_prefix_preserved_exactly=True, original_v21_anchor_rule_replaced_only_in_new_collection=True)
    write(out / 'manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cold-start', action='store_true', help='Use true t0 inputs and first modeled release .3s; requires the separate V22 executor')
    args = parser.parse_args()
    manifest = extract(args.parent_root, args.out, cold_start=args.cold_start)
    print(json.dumps(dict(output=str(args.out), checkpoints=len(manifest['checkpoints']),
        coverage=manifest['coverage_summary'], anchor_t=manifest['checkpoints'][0]['anchor_t'], cold_start=args.cold_start,
        first_fresh_release_t=manifest['checkpoints'][0]['first_fresh_release_t']), ensure_ascii=False))


if __name__ == '__main__':
    main()
