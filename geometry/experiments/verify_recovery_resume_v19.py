"""Independent V19 same-confirmation restoration, quota and physical audit.

V19 inherits the real V18 dense history through its first actual two-frame
confirmation. A checkpoint may interrupt a pending response or an already
issued prefix; those immutable controls remain common before the first new
request. New requests use an explicit simulated 100ms compute slot plus 200ms
transport, while separately measured wall time is never passed off as that
modeled clock. Frozen V14/V18 audit helpers are imported, never runtimes.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import verify_connector_loop_v18 as v18

v16, v14, physical = v18.v16, v18.v14, v18.physical
scalar, cubic, maps = v18.scalar, v18.cubic, v18.maps
read, sha, same, equal = v18.read, v18.sha, v18.same, v18.equal
METHODS = ('dense', 'interval_view', 'continuation_full')
METHOD_FLAGS = v18.METHOD_FLAGS
bank_reference = v18.bank_reference
profile_motion_reference = v18.profile_motion_reference
features_reference = v18.features_reference
ranking_key = v18.ranking_key
significantly_less = v18.significantly_less
ENGINE_FIELDS = ('checkpoint_id', 'source_mode', 'confirmation_sensor_index', 'confirmation_t',
    'state', 'mask', 'history_key', 'phase', 'request_id', 'prefix_sensors', 'prefix_decisions', 'source_recovery_event')


def checkpoint_reference(source, meta, cfg):
    """Find the first real recovery, with independent scalar evidence replay.

    Returns None when the source dense episode has no actual confirmation.
    The inclusive request slice uses the sensor's source request_id, rather
    than request snapshot time, so a new request at the same timestamp as
    confirmation is excluded. No post-confirmation sensor is consumed.
    """
    assert source['metrics']['connector'] in ('dense', 'interval_view') and source['metrics']['transport_ms'] == 200
    mode, mask, tracking = source['metrics']['mode'], 63, scalar._fresh_tracking()
    first, _, _ = scalar.observation_tokens_scalar(meta, [meta['initial']], [0.])
    mask = scalar._mask_update(first, mask, mode)
    history = hashlib.sha256(repr(scalar._repr_tokens(first[mode])).encode()).hexdigest()
    run, maxrun, path, previous_state = 0, 0, 0., np.asarray(meta['initial'], float)
    for index, sensor in enumerate(source['sensors']):
        expected_t = (index+1)*cfg['dt']
        equal(sensor['t'], expected_t, 'Source dense sensor clock')
        current, detection, _ = scalar.observation_tokens_scalar(meta, [sensor['state']], [sensor['t']])
        tokens = [row[0] for row in current]
        seen = bool(detection[0][mode])
        equal(sensor['target_detection'], seen, 'Source checkpoint scalar target evidence')
        equal(sensor['mask_before'], mask, 'Source checkpoint prior support')
        mask = scalar._mask_update(tokens, mask, mode)
        equal(sensor['mask_after'], mask, 'Source checkpoint posterior support')
        tracking = scalar._tracking_reference(tracking, seen, sensor['t'], cfg)
        equal(sensor['tracking'], tracking, 'Source checkpoint confirmation automaton')
        equal(sensor['reset_after_recovery'], tracking['recovered'], 'Actual confirmation reset')
        run = 0 if seen else run+1
        maxrun = max(maxrun, run)
        state = np.asarray(sensor['state'], float)
        path += float(np.linalg.norm(state[:2]-previous_state[:2]))
        previous_state = state
        token = scalar._repr_tokens([tokens[mode]])[0]
        history = hashlib.sha256((history+repr((sensor['t'], sensor['request_id'], sensor['phase'], token))).encode()).hexdigest()
        equal(sensor['history_key'], history, 'Source checkpoint causal history')
        if tracking['recovered']:
            request = sensor['request_id']
            assert sensor['phase'] in ('waiting', 'committed') and 0 <= request < len(source['decisions'])
            event = dict(first_miss=tracking['first_miss'], trigger=tracking['loss_trigger'],
                deadline=tracking['deadline'], recovered_at=sensor['t'],
                recovery_time_s=sensor['t']-tracking['first_miss'])
            equal(source['recovery_events'][0], event, 'First actual source recovery event')
            return dict(source_mode=mode, confirmation_sensor_index0=index, confirmation_sensor_index=index,
                confirmation_t=sensor['t'], state=sensor['state'], mask=mask, history_key=history,
                phase=sensor['phase'], request_id=request,
                prefix_sensors=source['sensors'][:index+1], prefix_decisions=source['decisions'][:request+1],
                source_recovery_event=event, post_reset_tracking=scalar._fresh_tracking(),
                raw_miss_count=run, maximum_raw_miss_count=maxrun, prefix_path_m=path)
        if tracking['failed']:
            break
    return None


def verify_checkpoint(checkpoint, source, meta, cfg):
    reference = checkpoint_reference(source, meta, cfg)
    assert reference is not None, 'Checkpoint source has no actual confirmed recovery'
    for key in ('source_mode', 'confirmation_sensor_index', 'confirmation_t', 'state', 'mask',
                'history_key', 'phase', 'request_id', 'prefix_sensors', 'prefix_decisions', 'source_recovery_event'):
        equal(checkpoint[key], reference[key], 'Exact first-confirmation checkpoint '+key)
    assert reference['raw_miss_count'] == 0
    decision = source['decisions'][reference['request_id']]
    assert decision['t'] < reference['confirmation_t']+1e-8
    if reference['phase'] == 'waiting':
        assert reference['confirmation_t'] <= decision['release_t']+1e-8
    else:
        assert decision['execution_states'] is not None
        assert decision['release_t'] < reference['confirmation_t']+1e-8
    return reference


def unfinished_transaction_reference(checkpoint, cfg):
    """Causal schedule/buffer at confirmation; never reads a future live mask."""
    decision = checkpoint['prefix_decisions'][-1]
    dt, now = cfg['dt'], checkpoint['confirmation_t']
    tick = round(now/dt)
    if checkpoint['phase'] == 'waiting':
        start_t = decision['pending_start_t']
        buffer = np.asarray(decision['pending_buffer'], float)
        remaining_wait = round(decision['release_t']/dt)-tick
        assert remaining_wait >= 0
        same(physical.pending_reference(buffer, round(start_t/dt), tick, 0, dt)[0],
             checkpoint['state'], 'Checkpoint within previously issued pending controls')
        return dict(phase='waiting', pending_start_t=start_t, pending_buffer=buffer.tolist(),
            remaining_wait_steps=remaining_wait, scheduled_release_t=decision['release_t'],
            pending_template=decision['template_states'], pending_selected_branch=decision['selected_branch'],
            pending_solver_error=decision['solver_error'],
            permitted_current_request_fields=['request_id', 't', 'state', 'mask', 'tracking', 'history_key',
                'planned_t', 'planned_state', 'planned_tracking', 'external_total_ms', 'release_t',
                'wait_steps', 'reserved_steps', 'pending_start_t', 'pending_buffer', 'template_states',
                'selected_branch', 'solver_error', 'info'],
            forbidden_current_request_observation_fields=['release_mask', 'release_tracking'])
    assert checkpoint['phase'] == 'committed'
    start_t = decision['release_t']
    buffer = np.asarray(decision['execution_states'], float)
    committed = decision['committed_steps']
    end_tick = round(start_t/dt)+committed
    assert tick <= end_tick
    same(physical.pending_reference(buffer, round(start_t/dt), tick, 0, dt)[0],
         checkpoint['state'], 'Checkpoint within an already issued prefix')
    return dict(phase='committed', pending_start_t=start_t, pending_buffer=buffer.tolist(),
        remaining_committed_steps=end_tick-tick, next_new_request_t=end_tick*dt)


# Static copy of the frozen V18 independent generator audit. Only the initial
# activation boundary changes to V19 restore_confirmation(t_confirm).
def audit_fresh_continuations(data, meta, cfg, contract, confirmation_t):
    counts, previous_lost, until = Counter(), False, confirmation_t+contract['observed_continuation_s']
    flags = METHOD_FLAGS[data['metrics']['connector']]
    raw_counts, run = {0: 0}, 0
    for sample in data['sensors']:
        run = 0 if sample['target_detection'] else run+1
        raw_counts[round(sample['t']/cfg['dt'])] = run
    for decision in data['decisions']:
        if previous_lost and not decision['tracking']['lost'] and not decision['tracking']['failed']:
            until = decision['planned_t']+contract['observed_continuation_s']
        previous_lost = decision['tracking']['lost']
        if decision['solver_error'] is not None:
            continue
        info, continuation, connector = decision['info'], decision['info']['continuation'], decision['info']['connector']
        counts['continuation_logs'] += 1
        equal(continuation['sustained'], flags[0], 'Sustained ablation flag')
        equal(continuation['deadline'], flags[1], 'Deadline ablation flag')
        equal(continuation['observed_until_t'], until if math.isfinite(until) else None,
              'Causal observed lost-to-tracking continuation trigger')
        branch = (info['evaluated_policy'] or {}).get('branches', [])
        tail = branch[0]['tail_id'] if branch else None
        selected = info['prefix_id'] >= 200 and tail is not None and tail >= 2100
        retained = info['prefix_id'] == 100 and tail is not None and tail >= 2100
        equal(continuation['selected_tail'], tail, 'Actual chosen continuation tail label')
        equal(continuation['selected'], selected, 'Fresh continuation selection')
        equal(continuation['retained'], retained, 'Historical issued continuation retention')
        counts['retained_continuations'] += retained
        equal(connector['local_method'], 'dense' if data['metrics']['connector'] == 'dense' else 'interval_view', 'Underlying local connector')
        if not any(flags):
            assert not continuation['attempted'] and continuation['reason'] == 'baseline' and not continuation['options']
            assert not selected and not retained
            continue
        statuses = v14.pending_tasks_reference(decision, meta, cfg,
            raw_counts[round(decision['t']/cfg['dt'])], True)
        witness = connector.get('witness')
        if witness is not None:
            seed = np.asarray(witness['states'], float)
            nominal, source = connector['mode'], 'witness'
        elif decision['planned_t'] <= until+1e-8 and not decision['tracking']['lost']:
            sound = [mode for mode in range(6) if decision['mask'] & (1 << mode)
                     and not statuses[mode]['lost'] and not statuses[mode]['failed'] and statuses[mode]['misses'] == 0]
            if not sound:
                assert not continuation['attempted'] and not continuation['options'] and not selected
                continue
            seed = np.asarray(decision['planned_state'], float)[None]
            nominal = min(sound, key=lambda mode: (-meta['weights'][mode], mode))
            source = 'observed_recovery'
        else:
            assert not continuation['attempted'] and not continuation['options'] and not selected
            continue
        step = len(seed)-1
        timeline = decision['planned_t']+np.arange(round(cfg['horizon_s']/cfg['dt'])+1)*cfg['dt']
        end = int(np.searchsorted(timeline, cfg['episode_s']+1e-8, side='right'))
        if end-step < 3:
            assert not continuation['attempted'] and continuation['reason'] == 'fewer_than_two_samples_after_witness'
            assert not continuation['options'] and not selected
            continue
        assert continuation['attempted'] and continuation['reason'] == 'ranked_continuations'
        equal(continuation['source'], source, 'Causal witness versus observed-recovery seed')
        equal(continuation['anchor_step'], step, 'Unchanged witness endpoint index')
        equal(continuation['anchor_t'], decision['planned_t']+step*cfg['dt'], 'Absolute continuation origin')
        equal(continuation['task_end_t'], cfg['episode_s'], 'Original mission endpoint')
        equal(continuation['end_t'], timeline[end-1], 'Rank truncation at real task end')
        equal(continuation['nominal_mode'], nominal, 'Nominal mode from current snapshot support')
        assert decision['mask'] & (1 << nominal)
        assert 0. <= continuation['elapsed_ms'] <= info['wall_ms']+1e-5
        paths, times = bank_reference(seed, decision['planned_t'], decision['mask'], meta, cfg, contract)
        nominal_safe, feature_rows = [], {}
        for bank_id, path in enumerate(paths):
            profile_motion_reference(path, cfg['dt'])
            safe = all(physical.chord_clearance_reference(meta, cfg, path[j], path[j+1],
                times[j], times[j+1], nominal) for j in range(step, len(path)-1))
            if not safe:
                continue
            nominal_safe.append(bank_id)
            detected = []
            for j in range(step, end):
                target, bus, _ = scalar.predict_world_scalar(meta, float(times[j]))
                detected.append(scalar.visible_scalar(path[j], target[nominal], meta['static'],
                    [bus[nominal]], meta['bus_half'], meta['altitude']))
            sustained, deadline = features_reference(detected, times[step:end], cfg, contract['sustained_s'])
            distance = float(np.linalg.norm(np.diff(path[step:end, :2], axis=0), axis=1).sum())
            feature_rows[bank_id] = dict(sustained=sustained, deadline=deadline, distance=distance, detected=detected,
                key=ranking_key(sustained, deadline, distance, bank_id, flags))
        equal(continuation['nominal_safe_bank_ids'], nominal_safe, 'Independent full-horizon nominal admission')
        if nominal_safe:
            same_input_orders = {name: sorted(nominal_safe, key=lambda bank: ranking_key(
                feature_rows[bank]['sustained'], feature_rows[bank]['deadline'],
                feature_rows[bank]['distance'], bank, METHOD_FLAGS[name]))
                for name in ('sustained_only', 'deadline_only', 'continuation_full')}
            counts['same_input_rank_comparisons'] += 1
            for left, right in (('sustained_only', 'deadline_only'), ('sustained_only', 'continuation_full'),
                                ('deadline_only', 'continuation_full')):
                counts[f'same_input_{left}_vs_{right}_top1_diff'] += same_input_orders[left][:1] != same_input_orders[right][:1]
                counts[f'same_input_{left}_vs_{right}_top2_diff'] += same_input_orders[left][:2] != same_input_orders[right][:2]
        options = continuation['options']
        assert len(options) == min(contract['continuation_count'], len(nominal_safe))
        ids = [option['bank_id'] for option in options]
        assert len(ids) == len(set(ids)) and set(ids) <= set(nominal_safe)
        for chosen in ids:
            for omitted in set(nominal_safe)-set(ids):
                assert not significantly_less(feature_rows[omitted]['key'], feature_rows[chosen]['key']), 'Continuation ranking omitted a better bank member'
        for a, b in zip(ids, ids[1:]):
            assert not significantly_less(feature_rows[b]['key'], feature_rows[a]['key']), 'Continuation options out of rank order'
        representatives = []
        if witness is not None:
            coast = v16.extended_reference(seed, decision['planned_t'], decision['mask'], meta, cfg, False)
            brake = v16.extended_reference(seed, decision['planned_t'], decision['mask'], meta, cfg, True)
            head = round(cfg['prefix_s']/cfg['dt'])
            representatives = [(200, coast[:head+1])]
            if not np.array_equal(coast[:head+1], brake[:head+1]):
                representatives.append((201, brake[:head+1]))
        head = round(cfg['prefix_s']/cfg['dt'])
        for option in options:
            bank_id, path = option['bank_id'], np.asarray(option['states'], float)
            same(path, paths[bank_id], 'Independent nine-reference servo trajectory')
            same(path[:step+1], seed, 'Recovery prefix remains unchanged')
            equal(option['tail_id'], 2100+bank_id, 'Bank tail identity')
            equal(option['sustained_features'], feature_rows[bank_id]['sustained'], 'Scalar sustained rank feature')
            equal(option['deadline_features'], feature_rows[bank_id]['deadline'], 'Scalar task/deadline rank feature')
            equal(option['distance_m'], feature_rows[bank_id]['distance'], 'Rank travel distance')
            equal(option['nominal_detection'], feature_rows[bank_id]['detected'], 'Scalar nominal post-confirmation camera')
            pid = option['prefix_id']
            if pid == 210+bank_id:
                representatives.append((pid, path[:head+1]))
            else:
                assert any(pid == previous and np.allclose(path[:head+1], prefix, rtol=0., atol=2e-7)
                           for previous, prefix in representatives), 'Continuation prefix grouping has no causal parent'
            counts['verified_continuation_options'] += 1
        counts['attempted_continuations'] += 1
        counts[source+'_continuations'] += 1
        counts['bank_paths_reconstructed'] += 9
        if selected:
            candidates = [option for option in options if option['tail_id'] == tail and option['prefix_id'] == info['prefix_id']]
            assert len(candidates) == 1, 'Selected continuation is absent from this request bank'
            path = np.asarray(candidates[0]['states'], float)
            same(decision['template_states'], path, 'Fresh selected trajectory equals recorded bank option')
            same(branch[0]['anchor'], path[-1, :2], 'Selected continuation anchor')
            for j in range(len(path)-1):
                for mode in range(6):
                    if decision['mask'] & (1 << mode):
                        assert physical.chord_clearance_reference(meta, cfg, path[j], path[j+1], times[j], times[j+1], mode), 'Selected continuation not admitted for every possible mode'
                cubic.audit_committed_cubic_safety(meta, cfg, path[j], path[j+1], times[j], times[j+1], decision['mask'])
            counts['fresh_selected_continuations'] += 1
        elif info['prefix_id'] >= 210:
            assert info['evaluated_policy'] is None
            matching = [option for option in options if option['prefix_id'] == info['prefix_id']]
            assert matching
            same(decision['template_states'], np.asarray(matching[0]['states'])[:head+1], 'Fallback new continuation prefix')
    return dict(counts)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def audit_work(decisions, quota=48):
    counts = Counter()
    for decision in decisions:
        if decision['solver_error'] is not None:
            counts['fresh_solver_errors_without_work_ledger'] += 1
            continue
        info, work = decision['info'], decision['info']['candidate_work']
        equal(work['cap'], quota, 'Common exact-candidate quota')
        units = work['units']
        equal(work['exact_evaluated'], len(units), 'Completed full-candidate ledger length')
        equal(info['search_completed_candidates'], len(units), 'Scorer completion count')
        charge = 9 if info['continuation']['attempted'] else 0
        equal(work['nominal_bank_charge'], charge, 'Nine-path continuation-bank charge')
        equal(work['total'], charge+len(units), 'Full quota accounting including rejected candidates')
        assert work['total'] <= quota
        equal(work['stop_reason'], 'quota' if work['total'] == quota else 'candidate_pool', 'Quota stop classification')
        for unit in units:
            assert set(unit) == {'prefix_id', 'tail_id', 'stage', 'admitted'}
            assert isinstance(unit['prefix_id'], int) and isinstance(unit['tail_id'], int)
            assert type(unit['admitted']) is bool
            assert unit['stage'] in ('incumbent', 'fallback', 'prefix_priority', 'round_robin')
            if unit['stage'] == 'incumbent':
                assert unit['prefix_id'] == 100
        policy = info['evaluated_policy']
        if policy is not None:
            tail = policy['branches'][0]['tail_id']
            assert any(unit['prefix_id'] == info['prefix_id'] and unit['tail_id'] == tail
                       and unit['admitted'] and ((unit['stage'] == 'incumbent') == info['retention_kept'])
                       for unit in units), 'Selected candidate is absent from charged completed work'
        counts['quota_ledgers'] += 1
        counts['exact_evaluated_units'] += len(units)
        counts['rejected_candidate_units'] += sum(not unit['admitted'] for unit in units)
        counts['nominal_bank_units'] += charge
        counts['quota_stops'] += work['stop_reason'] == 'quota'
    return dict(counts)


def audit_engine_source(engine_text, planner_text):
    """Check narrow causal interfaces and the absence of wall cutoff in quota search."""
    tree = ast.parse(engine_text)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute) and node.func.attr == 'decide'
        and isinstance(node.func.value, ast.Name) and node.func.value.id == 'planner']
    assert len(calls) == 1 and len(calls[0].args) == 5
    call = calls[0]
    assert isinstance(call.args[0], ast.Constant) and call.args[0].value == 'visibility_100'
    for index, name in ((1, 'solve_t'), (2, 'solve_state'), (3, 'snapshot_mask'), (4, 'solver_status')):
        assert isinstance(call.args[index], ast.Name) and call.args[index].id == name
    assert not any(isinstance(node, ast.Name) and node.id in ('mode', 'source_mode', 'checkpoint')
                   for argument in call.args for node in ast.walk(argument))
    waiting = [node for node in ast.walk(tree) if isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name)
        and node.test.left.id == 'source_phase' and len(node.test.comparators) == 1
        and isinstance(node.test.comparators[0], ast.Constant) and node.test.comparators[0].value == 'waiting']
    assert len(waiting) == 1
    forbidden = {'release_state', 'release_mask', 'release_tracking', 'execution_states',
                 'issued_seed_dynamics_valid', 'committed_steps', 'pending_coverage_steps'}
    for statement in waiting[0].body:
        for node in ast.walk(statement):
            if (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load)
                    and isinstance(node.value, ast.Name) and node.value.id == 'issued'
                    and isinstance(node.slice, ast.Constant)):
                assert node.slice.value not in forbidden, 'Waiting restoration read a future release result'
    planner = ast.parse(planner_text)
    quota_class = next(node for node in planner.body if isinstance(node, ast.ClassDef) and node.name == '_WorkLimitedPlanner')
    decide = next(node for node in quota_class.body if isinstance(node, ast.FunctionDef) and node.name == 'decide')
    assert not any(isinstance(node, ast.Name) and node.id in ('cutoff', 'stop_at') for node in ast.walk(decide)), 'Quota scorer has a wall-clock cutoff'
    prefixes = next(node for node in quota_class.body if isinstance(node, ast.FunctionDef) and node.name == '_prefixes')
    local_calls = [node for node in ast.walk(prefixes) if isinstance(node, ast.Call)
                   and isinstance(node.func, ast.Name) and node.func.id == 'solve_connection']
    assert len(local_calls) == 1 and all(keyword.arg != 'stop_at' for keyword in local_calls[0].keywords)
    return True


def verify_episode_v19(data, checkpoint, source, meta, cfg, continuation_contract, *, quota=48, score_every=1):
    reference = verify_checkpoint(checkpoint, source, meta, cfg)
    equal(checkpoint['tracking'], scalar._fresh_tracking(), 'Checkpoint post-confirmation task reset')
    equal(checkpoint['raw_miss_count'], 0, 'Checkpoint raw miss reset')
    equal(checkpoint['input_sha256'], digest({key: checkpoint[key] for key in ENGINE_FIELDS}), 'Checkpoint complete engine-input hash')
    equal(checkpoint['causal_state_sha256'], digest({key: checkpoint[key] for key in (
        'confirmation_t', 'state', 'mask', 'history_key', 'tracking', 'raw_miss_count', 'phase', 'request_id')}), 'Checkpoint causal-state hash')
    metrics, resume = data['metrics'], data['resume']
    method = metrics['connector']
    assert method in METHODS and metrics['arm'] == method and metrics['transport_ms'] == 200
    equal(resume['checkpoint_id'], checkpoint['checkpoint_id'], 'Shared source checkpoint')
    equal(resume['confirmation_t'], reference['confirmation_t'], 'Shared actual confirmation time')
    equal(resume['confirmation_sensor_index'], reference['confirmation_sensor_index'], 'Shared sensor index')
    equal(resume['issued_request_id'], reference['request_id'], 'Inherited request identity')
    equal(resume['source_phase'], reference['phase'], 'Inherited physical phase')
    inherited = reference['request_id']+1
    equal(resume['inherited_requests'], inherited, 'No source request after confirmation included')
    equal(resume['transport_ms'], 200, 'Shared transport')
    equal(resume['compute_slot_ms'], 100, 'Explicit simulated compute slot')
    equal(resume['work_quota'], quota, 'Shared candidate-work quota')
    equal(data['sensors'][:len(reference['prefix_sensors'])], reference['prefix_sensors'], 'Immutable sensor prefix through actual confirmation')
    for index in range(inherited-1):
        equal(data['decisions'][index], source['decisions'][index], 'Immutable fully past source transaction')
    old, current = source['decisions'][inherited-1], data['decisions'][inherited-1]
    if reference['phase'] == 'committed':
        equal(current, old, 'Already released source transaction is unchanged')
    else:
        for key, value in old.items():
            if key not in {'release_state', 'release_mask', 'release_tracking', 'execution_states',
                           'issued_seed_dynamics_valid', 'committed_steps', 'pending_coverage_steps'}:
                equal(current[key], value, 'Immutable pending response/source schedule '+key)
    context = unfinished_transaction_reference(checkpoint, cfg)
    scheduled_end = (context['scheduled_release_t']+current.get('committed_steps', 0)*cfg['dt']
                     if reference['phase'] == 'waiting' else context['next_new_request_t'])
    bridge = resume['bridge']
    expected_bridge_end = min(cfg['episode_s'], scheduled_end)
    equal(bridge['end_t'], expected_bridge_end, 'Finish the same inherited response and remaining commit')
    bridge_tick = round(bridge['end_t']/cfg['dt'])
    equal(data['sensors'][:bridge_tick], source['sensors'][:bridge_tick], 'No new method changes the inherited physical bridge')
    equal(bridge['added_sensor_frames'], bridge_tick-len(reference['prefix_sensors']), 'Inherited remaining sensor steps')
    last_sensor = data['sensors'][bridge_tick-1]
    same(bridge['state'], last_sensor['state'], 'Restored bridge physical state')
    equal(bridge['mask'], last_sensor['mask_after'], 'Restored bridge live belief')
    equal(bridge['history_key'], last_sensor['history_key'], 'Restored bridge available history')
    bridge_tracking = scalar._fresh_tracking() if last_sensor['reset_after_recovery'] else last_sensor['tracking']
    equal(bridge['tracking'], bridge_tracking, 'Restored bridge task status')
    raw_run = 0
    for sensor in data['sensors'][:bridge_tick]:
        raw_run = 0 if sensor['target_detection'] else raw_run+1
    equal(bridge['raw_miss_count'], raw_run, 'Restored bridge raw miss count')
    active_start = current['release_t'] if current['execution_states'] is not None else current['pending_start_t']
    equal(bridge['active_buffer_start_t'], active_start, 'Old control buffer release remains absolute')
    active_buffer = current['execution_states'] if current['execution_states'] is not None else current['pending_buffer']
    equal(bridge['source_seed_primed'], bool(current.get('issued_seed_dynamics_valid') and len(active_buffer)-round(cfg['prefix_s']/cfg['dt']) >= 2), 'Issued old-policy memory restoration')
    equal(bridge['observed_continuation_until_t'], reference['confirmation_t']+continuation_contract['observed_continuation_s'], 'Causal recovery activation at actual confirmation')
    fresh = data['decisions'][inherited:]
    equal(resume['new_requests'], len(fresh), 'Fresh request count')
    equal(resume['first_new_request_t'], fresh[0]['t'] if fresh else None, 'First common natural request boundary')
    if fresh:
        equal(fresh[0]['t'], bridge['end_t'], 'Fresh policy waits for inherited transaction')
    measured = [decision['external_total_ms'] for decision in fresh]
    equal(metrics['external_p95_ms'], float(np.percentile(measured, 95)) if measured else None, 'Fresh-only real solver latency statistic')
    for decision in fresh:
        equal(decision['modeled_compute_ms'], 100, 'Modeled compute is separate from real wall time')
        elapsed = decision['external_total_ms']
        assert math.isfinite(elapsed) and elapsed >= 0.
        equal(decision['compute_slot_exceeded'], elapsed > 100, 'Measured compute-slot exceedance flag')
        equal(decision['wait_steps'], 3, 'Common modeled compute plus transport schedule')
        equal(decision['reserved_steps'], 3, 'Common pending-control prediction interval')
        equal(decision['release_t'], decision['t']+.3, 'Fixed-slot physical release')
        equal(decision['continuous_arrival_t'], decision['t']+.3, 'Modeled continuous arrival')
        equal(decision['quantization_ms'], 0., 'Modeled slot is sensor aligned')
        if decision['solver_error'] is None:
            assert 0. <= decision['info']['wall_ms'] <= elapsed+1e-5
    work = audit_work(fresh, quota)

    # Adapt only clock bookkeeping for the unchanged physical auditor. Real
    # wall values were checked above; inherited requests retain measured time.
    mapped_decisions = []
    for index, decision in enumerate(data['decisions']):
        if index < inherited:
            mapped_decisions.append(decision); continue
        info = dict(decision['info'])
        if 'wall_ms' in info:
            info['wall_ms'] = min(info['wall_ms'], 100.)
        mapped_decisions.append(dict(decision, external_total_ms=100., info=info))
    mapped_metrics = {key: value for key, value in metrics.items() if key != 'connector'}
    all_effective = [row['external_total_ms'] for row in mapped_decisions]
    mapped_metrics['external_p95_ms'] = float(np.percentile(all_effective, 95)) if all_effective else None
    with patch.dict(v14.ARM_SPECS, {method: v16.COMMON}):
        result = v14.verify_episode_v14(dict(data, decisions=mapped_decisions, metrics=mapped_metrics), meta, cfg, score_every)

    # The inherited requests belong to the parent dense arm, not the resumed
    # arm. Check only fresh connector/generator logs under the new method.
    connector_decisions = []
    for decision in fresh:
        if decision['solver_error'] is not None:
            connector_decisions.append(decision); continue
        info = decision['info']; connector = info['connector']
        assert connector['budget_ms'] is None
        if connector.get('attempted'):
            assert connector['elapsed_ms'] >= 0. and connector['elapsed_ms'] <= info['wall_ms']+1e-5
            assert connector['budget_overrun_ms'] == 0. and connector['stop_reason'] != 'budget_exhausted'
        adapted = dict(connector, budget_ms=18.)
        if adapted.get('attempted'):
            adapted.update(elapsed_ms=min(adapted['elapsed_ms'], 18.), budget_overrun_ms=0.)
        branches = (info['evaluated_policy'] or {}).get('branches', [])
        tail = branches[0]['tail_id'] if branches else None
        replaced = info['prefix_id'] >= 210 or (info['prefix_id'] >= 200 and tail is not None and tail >= 2100)
        if replaced:
            adapted['selected'] = False
        adapted_info = dict(info, connector=adapted)
        if replaced:
            adapted_info['prefix_id'] = 0
        connector_decisions.append(dict(decision, info=adapted_info))
    connector_counts = v18.ORIGINAL_CONNECTOR_AUDIT(dict(data, decisions=connector_decisions), meta, cfg)
    continuation_counts = audit_fresh_continuations(dict(data, decisions=fresh), meta, cfg,
                                                   continuation_contract, reference['confirmation_t'])
    result.update(metrics=dict(metrics), quota_counts=work, fresh_connector_counts=connector_counts,
                  fresh_continuation_counts=continuation_counts, inherited_requests=inherited,
                  new_requests=len(fresh), confirmation_t=reference['confirmation_t'])
    return result


def resolve_source_batches(manifest, project, source_root=None):
    result = {}
    for batch in manifest['source_batches']:
        split = batch['split']
        candidates = []
        if source_root:
            candidates.extend((Path(source_root)/split, Path(source_root)))
        candidates.extend((project/'results/connector_loop_v18_server'/split, Path(batch['path'])))
        root = next((value for value in candidates if (value/'plan.json').is_file()
                     and sha(value/'plan.json') == batch['plan_sha256']), None)
        assert root is not None, 'Matching original V18 source is unavailable: '+split
        for name in ('plan', 'summary', 'complete'):
            equal(sha(root/(name+'.json')), batch[name+'_sha256'], 'Source batch '+name)
        plan = read(root/'plan.json')
        assert plan['revision'] == 'connector_closed_loop_v18' and not plan['technical'] and plan['transport_ms'] == [200]
        equal(plan['config'], manifest['config'], 'Original absolute task configuration')
        receipt = read(root/'independent_verification.json')
        assert receipt['status'] == 'passed'
        verified = {row['file']: row['sha256'] for row in receipt['prediction_hashes']}
        result[split] = dict(root=root, plan=plan, verified=verified,
            audit_receipt_sha256=sha(root/'independent_verification.json'))
    assert set(result) == {'development', 'heldout'}
    return result


def audit_checkpoint_inventory(root, plan, project, source_root=None):
    manifest = read(root/plan['checkpoint_manifest_file'])
    equal(sha(root/plan['checkpoint_manifest_file']), plan['checkpoint_manifest_sha256'], 'Original checkpoint manifest bytes')
    coverage = read(root/plan['coverage_file'])
    equal(sha(root/plan['coverage_file']), plan['coverage_sha256'], 'Complete original source coverage bytes')
    assert manifest['schema'] == coverage['schema'] == 'first_actual_confirmation_checkpoints_v19'
    equal(manifest['coverage_sha256'], plan['coverage_sha256'], 'Input coverage binding')
    equal(plan['config'], manifest['config'], 'Same absolute task parameters')
    equal(plan['source_batches'], manifest['source_batches'], 'Original source batch identities')
    equal(plan['geometries'], manifest['geometries'], 'All 24 maps retained, including maps without recovery')
    sources = resolve_source_batches(manifest, project, source_root)
    roster = {row['checkpoint_id']: row for row in manifest['checkpoints']}
    assert len(roster) == len(manifest['checkpoints'])
    expected_coverage = {(split, arm, g['geometry_id'], mode)
        for split, source in sources.items() for arm in manifest['cohorts']
        for g in source['plan']['geometries'] for mode in source['plan']['modes']}
    coverage_keys = [(row['split'], row['source_arm'], row['geometry_id'], row['source_mode']) for row in coverage['rows']]
    assert len(coverage_keys) == len(set(coverage_keys)) == len(expected_coverage) and set(coverage_keys) == expected_coverage
    eligible, stats = set(), Counter()
    for row in coverage['rows']:
        split, arm, gid, mode = row['split'], row['source_arm'], row['geometry_id'], row['source_mode']
        source = sources[split]
        relative = f'{gid}/{arm}_d200_mode{mode}.json'
        path = source['root']/relative
        digest_raw = sha(path)
        equal(row['source_episode_sha256'], digest_raw, 'Source raw trace binding')
        equal(source['verified'][relative], digest_raw, 'Source trace belongs to prior passed independent physical audit')
        data = read(path)
        equal(row['source_task_success'], data['metrics']['mission_success'], 'Source final success recorded, never used to filter')
        first = next((i for i, sensor in enumerate(data['sensors']) if sensor['reset_after_recovery']), None)
        equal(row['eligible'], first is not None, 'First actual confirmation is the only eligibility rule')
        stats['source_tasks'] += 1
        if first is None:
            equal(row['exclusion'], 'no_actual_first_confirmation', 'Recorded no-event source exclusion')
            continue
        meta = read(source['root']/gid/'world.json')
        reference = checkpoint_reference(data, meta, manifest['config'])
        checkpoint_id = f'{split}/{arm}/{gid}/mode{mode}'
        equal(row['checkpoint_id'], checkpoint_id, 'Checkpoint identity')
        eligible.add(checkpoint_id)
        entry = roster[checkpoint_id]
        values = dict(reference, checkpoint_id=checkpoint_id)
        equal(entry['input_sha256'], digest({key: values[key] for key in ENGINE_FIELDS}), 'Checkpoint engine input independently reconstructed')
        causal = dict(values, tracking=scalar._fresh_tracking(), raw_miss_count=0)
        equal(entry['causal_state_sha256'], digest({key: causal[key] for key in
            ('confirmation_t', 'state', 'mask', 'history_key', 'tracking', 'raw_miss_count', 'phase', 'request_id')}), 'Checkpoint reset-state identity')
        equal(entry['confirmation_sensor_index'], first, 'Source first confirmation frame index')
        equal(entry['confirmation_t'], reference['confirmation_t'], 'Source first confirmation absolute clock')
        equal(entry['remaining_task_s'], max(0., manifest['config']['episode_s']-reference['confirmation_t']), 'Short/zero post-recovery exposure retained')
        equal(entry['world_sha256'], sha(source['root']/gid/'world.json'), 'Original checkpoint world bytes')
        stats[arm+'_eligible'] += 1
        stats[reference['phase']+'_checkpoints'] += 1
    assert eligible == set(roster)
    summary = {}
    for split in sources:
        summary[split] = {}
        for arm in manifest['cohorts']:
            rows = [row for row in coverage['rows'] if row['split'] == split and row['source_arm'] == arm]
            summary[split][arm] = dict(tasks=len(rows), eligible=sum(row['eligible'] for row in rows),
                excluded_no_first_confirmation=sum(not row['eligible'] for row in rows),
                eligible_source_tasks_ending_failed=sum(row['eligible'] and not row['source_task_success'] for row in rows),
                zero_remaining=sum(row.get('zero_remaining_task', False) for row in rows),
                shorter_than_three_seconds=sum(row.get('less_than_three_seconds_remaining', False) for row in rows))
    equal(coverage['summary'], summary, 'Coverage summary from the full original task grid')
    equal(manifest['coverage_summary'], summary, 'Checkpoint coverage summary')
    equal(plan['coverage_summary'], summary, 'Run retains full coverage and exclusions')
    selected = plan['checkpoints']
    ids = [row['checkpoint_id'] for row in selected]
    assert len(ids) == len(set(ids)) and set(ids) <= set(roster)
    eligible_for_run = {row['checkpoint_id'] for row in manifest['checkpoints'] if row['source_arm'] == plan['cohort']
                        and (plan['split'] == 'both' or row['split'] == plan['split'])}
    if not plan['technical']:
        assert set(ids) == eligible_for_run, 'Formal matched run omitted an eligible source checkpoint'
    for row in selected:
        assert row['source_arm'] == plan['cohort'] and row['checkpoint_id'] in eligible_for_run
        equal({key: value for key, value in row.items() if key != 'input_checkpoint_file'}, roster[row['checkpoint_id']], 'Unmodified selected checkpoint roster entry')
        equal(sha(root/row['input_checkpoint_file']), row['checkpoint_sha256'], 'Copied checkpoint file hash')
        equal(sha(root/row['world_file']), row['world_sha256'], 'Copied immutable source world')
    return sources, dict(stats)


def _audit_checkpoint(job):
    root, entry, files, cfg, continuation_contract, source_root, quota, score_every = job
    root, source_root = Path(root), Path(source_root)
    checkpoint = read(root/entry['input_checkpoint_file'])
    source = read(source_root/entry['geometry_id']/f"{entry['source_arm']}_d200_mode{entry['source_mode']}.json")
    meta = read(root/entry['world_file'])
    results, records = [], []
    for record in files:
        path = root/record['file']; data = read(path)
        equal(data['metrics']['connector'], record['method'], 'Matched method case')
        equal(data['metrics']['mode'], entry['source_mode'], 'Matched environment mode')
        result = verify_episode_v19(data, checkpoint, source, meta, cfg, continuation_contract, quota=quota, score_every=score_every)
        results.append(dict(record=record, metrics=result['metrics'], counts=result['counts'], window_counts=result['window_counts'],
            quota_counts=result['quota_counts'], fresh_connector_counts=result['fresh_connector_counts'],
            fresh_continuation_counts=result['fresh_continuation_counts'], sensor_frames=result['sensor_frames'],
            decisions=result['decisions'], new_requests=result['new_requests']))
        records.append(dict(record, sha256=sha(path)))
    return entry, results, records


def verify_root(root, *, workers=1, score_every=1, source_root=None, source_archive=None,
                receipt_name='independent_verification.json'):
    root, project = Path(root), Path(__file__).resolve().parents[1]
    plan = read(root/'plan.json')
    assert plan['revision'] == plan['schema'] == 'matched_recovery_resume_v19'
    assert plan['cohort'] in ('dense', 'interval_view') and plan['split'] in ('both', 'development', 'heldout')
    equal(plan['primary'], plan['cohort'] == 'dense', 'Primary and sensitivity remain separate')
    assert 1 <= workers <= 8 and score_every >= 1 and plan['workers'] == 1
    methods, quota, repeats = plan['methods'], plan['work_quota'], plan['repeats']
    assert methods and len(methods) == len(set(methods)) and set(methods) <= set(METHODS)
    assert isinstance(quota, int) and quota > 9 and isinstance(repeats, int) and repeats > 0
    if not plan['technical']:
        assert set(methods) == set(METHODS) and quota == 48 and repeats == 1
    equal(plan['transport_ms'], 200, 'Modeled transport')
    equal(plan['compute_slot_ms'], 100, 'Modeled compute slot')
    equal(plan['task_end_absolute_s'], 10., 'Original absolute mission endpoint')
    contract = plan['experiment_contract']
    equal(contract['methods'], list(METHODS), 'V19 method set')
    for key, expected in (('transport_ms', 200), ('compute_slot_ms', 100), ('work_quota', 48), ('nominal_bank_charge', 9)):
        equal(contract[key], expected, 'Locked quota/clock contract '+key)
    manifest = {name.replace('\\', '/'): value for name, value in plan['source_sha256'].items()}
    required = {name for name in physical.REQUIRED_SOURCE if name.startswith('ravp/')} | {
        'experiments/run_recovery_resume_v19.py', 'experiments/extract_recovery_checkpoints_v19.py',
        'experiments/run_generalization_v8.py', 'experiments/run_shift_v6.py',
        'ravp/planner_recovery_resume_v19.py', 'ravp/execution_recovery_resume_v19.py',
        'ravp/planner_connector_v18.py', 'ravp/planner_connector_v17.py', 'ravp/planner_connector_v16.py',
        'ravp/window_connector_v17.py', 'ravp/window_connector_v16.py', 'ravp/window_connector_v15.py',
        'ravp/window_view_v16.py', 'ravp/window_preimage_v15.py', 'ravp/execution_window_v14.py', 'ravp/execution_schedule_v13.py'}
    assert required <= set(manifest)
    archive = None
    if source_archive:
        with zipfile.ZipFile(source_archive) as saved:
            assert set(manifest) <= set(saved.namelist())
            archive = {name: saved.read(name) for name in manifest}
    for name, expected in manifest.items():
        equal(sha(project/name) if archive is None else hashlib.sha256(archive[name]).hexdigest(), expected, 'Frozen resume runtime '+name)
    def source_text(name):
        return (project/name).read_text(encoding='utf8') if archive is None else archive[name].decode('utf8')
    audit_engine_source(source_text('ravp/execution_recovery_resume_v19.py'), source_text('ravp/planner_recovery_resume_v19.py'))
    equal(sha(root/'protocol.md'), plan['protocol_sha256'], 'Separate fixed-work/fixed-release protocol')
    sources, coverage_counts = audit_checkpoint_inventory(root, plan, project, source_root)
    # run_generalization imports this unchanged transitive helper; V19 records
    # it through the frozen V18 parent manifest rather than adding to old plans.
    auxiliary = 'experiments/run_budget_v7.py'
    for source in sources.values():
        equal(sha(project/auxiliary), source['plan']['source_sha256'][auxiliary], 'Historically frozen transitive ordering helper')
    entries = {entry['checkpoint_id']: entry for entry in plan['checkpoints']}
    equal(plan['matched_checkpoints'], len(entries), 'Matched checkpoint denominator')
    files = plan['episode_files']; file_keys = [(row['checkpoint_id'], row['method'], row['repeat']) for row in files]
    expected_keys = {(identity, method, repeat) for identity in entries for method in methods for repeat in range(repeats)}
    assert len(file_keys) == len(set(file_keys)) == len(expected_keys) and set(file_keys) == expected_keys
    assert len({row['file'] for row in files}) == len(files)
    equal(plan['expected_episodes'], len(files), 'Matched case denominator')
    order_rows = plan['case_method_orders']
    assert {(row['checkpoint_id'], row['repeat']) for row in order_rows} == {(identity, repeat) for identity in entries for repeat in range(repeats)}
    assert all(len(row['methods']) == len(methods) and set(row['methods']) == set(methods) for row in order_rows)
    equal(file_keys, [(row['checkpoint_id'], method, row['repeat']) for row in order_rows for method in row['methods']], 'Declared execution order')
    jobs = []
    for identity, entry in entries.items():
        source = sources[entry['split']]
        jobs.append((str(root), entry, [row for row in files if row['checkpoint_id'] == identity], plan['config'],
            source['plan']['experiment_contract'], str(source['root']), quota, score_every))
    if workers == 1:
        batches = [_audit_checkpoint(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            batches = list(pool.map(_audit_checkpoint, jobs))
    results, records, expected_rows = [], [], {}
    totals = {key: Counter() for key in ('counts', 'window_counts', 'quota_counts', 'fresh_connector_counts', 'fresh_continuation_counts')}
    by_method = {method: Counter() for method in methods}
    for entry, rows, hashes in batches:
        for result in rows:
            results.append(result)
            for key, counter in totals.items():
                counter.update(result[key])
            by_method[result['metrics']['connector']].update(result['fresh_continuation_counts'])
            record = result['record']; key = record['checkpoint_id'], record['method'], record['repeat']
            expected_rows[key] = dict(checkpoint_id=entry['checkpoint_id'], split=entry['split'], geometry_id=entry['geometry_id'],
                family=entry['family'], source_arm=plan['cohort'], source_mode=entry['source_mode'], confirmation_t=entry['confirmation_t'],
                weight=entry['mode_prior'], repeat=record['repeat'], work_quota=quota, **result['metrics'])
        records.extend(hashes)
    summary, complete = read(root/'summary.json'), read(root/'complete.json')
    assert summary['status'] == complete['status'] == 'completed' and complete['frozen_sources_unchanged']
    equal(summary['cohort'], plan['cohort'], 'Primary/sensitivity summary scope')
    assert summary['episodes'] == complete['episodes'] == len(results) == len(files)
    summary_keys = [(row['checkpoint_id'], row['connector'], row['repeat']) for row in summary['rows']]
    equal(summary_keys, file_keys, 'Completed case order')
    for row, key in zip(summary['rows'], summary_keys):
        equal(row, expected_rows[key], 'Independent resumed execution metrics')
    hashes = {(row['checkpoint_id'], row['method'], row['repeat']): row for row in records}
    journal = [json.loads(line) for line in (root/'metrics.jsonl').read_text(encoding='utf8').splitlines()]
    equal([(row['checkpoint_id'], row['method'], row['repeat']) for row in journal], file_keys, 'Complete source-bound result journal')
    for row, key in zip(journal, file_keys):
        equal({name: value for name, value in row.items() if name != 'metrics'}, hashes[key], 'Committed raw case hash')
        equal(row['metrics'], expected_rows[key], 'Committed resumed metrics')
    checkpoint = read(root/'checkpoint.json')
    equal(checkpoint['completed_files'], [{name: value for name, value in row.items() if name != 'metrics'} for row in journal], 'Final checkpoint completion ledger')
    equal(checkpoint['completed_episodes'], len(files), 'Complete final ledger denominator')
    report = dict(status='passed', revision=plan['revision'], cohort=plan['cohort'], primary=plan['primary'], technical=plan['technical'],
        matched_checkpoints=len(entries), episodes=len(results), methods=methods, work_quota=quota,
        audited_sensor_frames=sum(row['sensor_frames'] for row in results), audited_requests=sum(row['decisions'] for row in results),
        fresh_requests=sum(row['new_requests'] for row in results), coverage_counts=coverage_counts,
        **{key: dict(value) for key, value in totals.items()},
        continuation_counts_by_arm={method: dict(value) for method, value in by_method.items()},
        source_checkpoint_sensor_transition_and_absolute_clock_independently_recomputed=True,
        exact_source_prefix_and_inflight_transaction_preserved=True,
        waiting_restore_future_actual_release_fields_not_read_by_engine_branch=True,
        source_and_new_timing_semantics_audited_separately=True,
        fresh_actual_wall_p95_and_simulated_compute_slot_exceedance_recomputed=True,
        common_fixed_release_and_48_candidate_ledger_checked=True,
        inherited_dense_connector_logs_not_relabelled_as_new_arm=True,
        fresh_nominal_scores_witnesses_continuations_and_all_live_physics_recomputed=True,
        primary_sensitivity_and_short_exposure_cases_preserved=True,
        raw_input_files_modified=False, workers=workers, selected_score_every=score_every,
        source_archive_sha256=sha(source_archive) if archive else None,
        verifier_sha256=sha(__file__), helper_sha256={Path(module.__file__).name: sha(module.__file__) for module in
            (v18, v16, v14, physical, scalar, cubic, maps)},
        transitive_runtime_helper_sha256={auxiliary: sha(project/auxiliary)},
        source_audit_receipt_sha256={split: source['audit_receipt_sha256'] for split, source in sources.items()},
        prediction_hashes=records, input_receipt_sha256={name: sha(root/name) for name in
            ('plan.json', 'protocol.md', plan['checkpoint_manifest_file'], plan['coverage_file'], 'summary.json', 'complete.json', 'metrics.jsonl', 'checkpoint.json')})
    assert Path(receipt_name).name == receipt_name and receipt_name.endswith('.json')
    with (root/receipt_name).open('x', encoding='utf8') as stream:
        json.dump(report, stream, indent=2)
    return {key: value for key, value in report.items() if key != 'prediction_hashes'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--score-every', type=int, default=1)
    parser.add_argument('--source-root')
    parser.add_argument('--source-archive')
    parser.add_argument('--receipt-name', default='independent_verification.json')
    args = parser.parse_args()
    print(json.dumps(verify_root(args.root, workers=args.workers, score_every=args.score_every,
        source_root=args.source_root, source_archive=args.source_archive, receipt_name=args.receipt_name), indent=2))


if __name__ == '__main__':
    main()
