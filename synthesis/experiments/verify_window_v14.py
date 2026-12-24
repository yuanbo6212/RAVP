"""Independent V14 nominal-policy, pending-task and physical execution audit.

The frozen V12/V13 verifier checks every executed interval and sensor frame.
Only its feedback-template and seed hooks are replaced for V14's single
nominal trajectory. V14 planners, event evaluators and execution code are not
imported. Additional selected-path scoring is deterministic (every N requests,
last request, and every protected replacement), while live task/clock checks
and per-mode pending predictions always cover every episode and request.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import verify_execution_delay_v12 as delay

scalar, cubic, maps = delay.scalar, delay.cubic, delay.maps
read, sha, equal, same = delay.read, delay.sha, delay.equal, delay.same
ARM_SPECS = {
    'loss_window': dict(objective='loss', ordering='window_100', propagate_wait=False, protect_window=False),
    'timed_window': dict(objective='timed', ordering='window_100', propagate_wait=False, protect_window=False),
    'timed_wait_window': dict(objective='timed', ordering='window_100', propagate_wait=True, protect_window=False),
    'timed_wait_protect_window': dict(objective='timed', ordering='window_100', propagate_wait=True, protect_window=True),
    'timed_wait_protect_visibility': dict(objective='timed', ordering='visibility_100', propagate_wait=True, protect_window=True),
}
HELDOUT = ('loss_window', 'timed_wait_protect_window', 'timed_wait_protect_visibility')


def trajectory_events_reference(states, start_t, mask, initial, meta, cfg):
    """Scalar camera + frozen scalar task transitions, including task cutoff."""
    dt = cfg['dt']
    times = start_t + np.arange(len(states))*dt
    modes = [k for k in range(6) if mask & (1 << k)]
    statuses = {k: dict(initial[k]) for k in modes}
    first = {k: None for k in modes}
    misses = {k: 0. for k in modes}
    all_misses = {k: 0. for k in modes}
    for k, status in statuses.items():
        if status['recovered'] and not status['failed']:
            statuses[k] = scalar._fresh_tracking()
    for j in range(1, len(states)):
        now = float(times[j])
        targets, buses, _ = scalar.predict_world_scalar(meta, now)
        for k in modes:
            detected = scalar.visible_scalar(states[j], targets[k], meta['static'],
                [buses[k]], meta['bus_half'], meta['altitude'])
            all_misses[k] += (not detected)*dt
            if now > cfg['episode_s']+1e-8:
                continue
            misses[k] += (not detected)*(min(now, cfg['episode_s'])-times[j-1])
            status = scalar._tracking_reference(statuses[k], detected, min(now, cfg['episode_s']), cfg)
            if status['recovered']:
                if first[k] is None:
                    first[k] = min(now, cfg['episode_s'])
                status = scalar._fresh_tracking()
            statuses[k] = status
    terminal = {k: bool(times[-1] >= cfg['episode_s']-1e-8 and
                           (statuses[k]['lost'] or statuses[k]['misses'] > 0)) for k in modes}
    deadline = {k: bool(statuses[k]['failed']) for k in modes}
    return dict(recovery=first, loss=misses, all_loss=all_misses,
                failure={k: deadline[k] or terminal[k] for k in modes},
                deadline=deadline, terminal=terminal)


def padded_seed_reference(states, start_t, mask, meta, cfg):
    """Continue the unchanged issued suffix by physical coast/rest plus yaw."""
    values = [np.asarray(s, float).copy() for s in states]
    wanted = round(cfg['horizon_s']/cfg['dt'])+1
    weights = np.array([w if mask & (1 << k) else 0. for k, w in enumerate(meta['weights'])])
    weights /= weights.sum()
    moving = np.linalg.norm(values[-1][2:4]) >= 1e-9
    limit = .95*math.pi/3*cfg['dt']
    while len(values) < wanted:
        j = len(values)
        value = values[-1].copy()
        if moving:
            value[:2] += value[2:4]*cfg['dt']
        target, _, _ = scalar.predict_world_scalar(meta, start_t+j*cfg['dt'])
        mean = np.asarray(target)[:, :2].T @ weights
        delta = mean-value[:2]
        if not moving or np.linalg.norm(delta) >= 1e-12:
            bearing = math.atan2(delta[1], delta[0])
            change = math.atan2(math.sin(bearing-value[4]), math.cos(bearing-value[4]))
            value[4] += max(-limit, min(limit, change))
        values.append(value)
    return np.asarray(values[:wanted])


def pending_tasks_reference(decision, meta, cfg, raw_count, propagate):
    dt, mask = cfg['dt'], int(decision['mask'])
    tick = round(decision['t']/dt)
    states = delay.pending_reference(decision['pending_buffer'],
        round(decision['pending_start_t']/dt), tick, decision['reserved_steps'], dt)
    statuses = [dict(decision['tracking']) for _ in range(6)]
    counts = [raw_count]*6
    if not propagate:
        for field in ('planned_mode_tracking', 'planned_mode_raw_miss_count', 'planned_mode_raw_miss_age'):
            assert decision[field] is None, 'Disabled pending propagation supplied a hypothetical state'
        equal(decision['wait_prediction_steps'], 0, 'Disabled prediction steps')
        equal(decision['wait_prediction_times'], [], 'Disabled prediction times')
        equal(decision['wait_prediction_detections'], [], 'Disabled prediction evidence')
        equal(decision['wait_prediction_mask'], mask, 'Snapshot prediction support')
        return statuses
    times = decision['t']+np.arange(1, len(states))*dt
    _, detections, _ = scalar.observation_tokens_scalar(meta, states[1:].tolist(), times.tolist())
    for k in range(6):
        if not mask & (1 << k):
            continue
        for j, now in enumerate(times):
            seen = bool(detections[j][k])
            statuses[k] = scalar._tracking_reference(statuses[k], seen, float(now), cfg)
            counts[k] = 0 if seen else counts[k]+1
            if statuses[k]['recovered']:
                statuses[k] = scalar._fresh_tracking()
    equal(decision['planned_mode_tracking'], statuses, 'Independent six-mode pending automata')
    equal(decision['planned_mode_raw_miss_count'], counts, 'Six-mode pending raw misses')
    equal(decision['planned_mode_raw_miss_age'], [count*dt for count in counts], 'Six-mode pending raw ages')
    equal(decision['wait_prediction_steps'], len(states)-1, 'Pending prediction steps')
    equal(decision['wait_prediction_mask'], mask, 'Pending prediction snapshot support')
    equal(decision['wait_prediction_times'], times.tolist(), 'Pending absolute sensor times')
    equal(decision['wait_prediction_detections'], detections, 'Scalar hypothetical pending camera')
    return statuses


def verify_episode_v14(data, meta, cfg, score_every=1):
    metrics = data['metrics']
    arm, transport = metrics['arm'], int(metrics['transport_ms'])
    assert arm in ARM_SPECS and transport in (0, 200) and score_every >= 1
    spec = ARM_SPECS[arm]
    equal(metrics['method'], f'{arm}_d{transport}', 'Raw V14 condition')
    equal(metrics['source_method'], f'compensated_d{transport}', 'Underlying physical engine')
    equal(metrics['execution_arm'], 'compensated', 'Compensated execution arm')
    for key, expected in spec.items():
        equal(metrics[key], expected, 'V14 arm '+key)
    raw_counts = {0: 0}
    run = 0
    for sensor in data['sensors']:
        run = 0 if sensor['target_detection'] else run+1
        raw_counts[round(sensor['t']/cfg['dt'])] = run
    counts = Counter()
    contexts = {}
    current = [None]
    original_seed_check = delay.check_seed_source
    for decision in data['decisions']:
        equal(decision['ordering'], spec['ordering'], 'Requested V14 ordering')
        initial = pending_tasks_reference(decision, meta, cfg,
            raw_counts[round(decision['t']/cfg['dt'])], spec['propagate_wait'])
        contexts[decision['request_id']] = (decision, initial)
        counts['pending_mode_automata'] += int(decision['mask']).bit_count()
        counts['pending_requests'] += 1

    def selected_template(decision, world, config):
        info, template = decision['info'], decision['template_states']
        assert decision['ordering'] == spec['ordering']
        equal(info['objective'], spec['objective'], 'Selected objective')
        equal(info['search_mode'], spec['ordering'].split('_')[0], 'Selected ordering')
        equal(info['budget_ms'], 100, 'Fixed search budget')
        for key, value in decision['selected_window_diagnostics'].items():
            equal(value, info.get(key), 'Duplicated selected-window diagnostics '+key)
        assert info['wall_ms'] >= 0 and math.isfinite(info['wall_ms'])
        assert decision['external_total_ms']+1e-5 >= info['wall_ms']
        current[0] = decision['request_id']
        same(template[0], decision['planned_state'], 'Nominal start state')
        head = round(config['prefix_s']/config['dt'])
        assert len(template) >= head+1
        policy = info.get('evaluated_policy')
        if policy is None:
            assert info['fallback'] and decision['selected_branch'] is None
            assert len(template) == head+1
            for field in ('predicted_failure_probability', 'predicted_deadline_failure_probability',
                          'predicted_terminal_unconfirmed_probability', 'cost'):
                assert info[field] is None
            equal(info['predicted_recovery_times'], {}, 'Fallback has no scored full policy')
            return None
        assert not info['fallback'] and len(policy['branches']) == 1
        mask = int(decision['mask'])
        equal(policy['root_mask'], mask, 'Nominal support')
        equal(policy['creation_t'], decision['planned_t'], 'Nominal planning origin')
        equal(policy['start_t'], decision['planned_t']+config['prefix_s'], 'Nominal tail start')
        equal(policy['end_t'], decision['planned_t']+config['horizon_s'], 'Nominal absolute end')
        equal(policy['source_deadline'], decision['tracking']['deadline'], 'Snapshot source deadline')
        equal(policy['prefix_id'], info['prefix_id'], 'Selected shared prefix')
        branch = policy['branches'][0]
        equal(branch['mask'], mask, 'One executable trajectory covers every possible mode')
        expected = np.vstack((np.asarray(template)[:head+1], np.asarray(branch['states'])[1:]))
        same(template, expected, 'Selected nominal template/tail identity')
        assert len(template) == round(config['horizon_s']/config['dt'])+1
        selected = dict(mask=mask, tail_id=int(branch['tail_id']), anchor=branch['anchor'], nominal_branch_mask=mask)
        equal(decision['selected_branch'], selected, 'Nominal source branch')
        equal(sorted(info['predicted_recovery_times']), [str(k) for k in range(6) if mask & (1 << k)],
              'Recovery diagnostics include all and only possible modes')
        counts['nominal_policies'] += 1
        return selected

    def check_seed(info, template, seed, planned_t, planned_state, mask, config):
        original_seed_check(info, template, seed, planned_t, planned_state, mask, config)
        # selected_template runs immediately before this hook in the frozen audit.
        decision, initial = contexts[current[0]]
        protected = {}
        incumbent = None
        if info['retention_available']:
            index = round((planned_t-seed['start_t'])/config['dt'])
            suffix = np.asarray(seed['branches'][0]['states'])[index:]
            if info['prefix_id'] == 100:
                same(np.asarray(template)[:round(config['prefix_s']/config['dt'])+1],
                     suffix[:round(config['prefix_s']/config['dt'])+1], 'Unchanged physically issued prefix')
            incumbent = padded_seed_reference(suffix, planned_t, mask, world, config)
            if info['retention_kept']:
                same(template, incumbent, 'Retained full issued remainder with physical padding')
            if spec['protect_window']:
                safe = all(delay.chord_clearance_reference(world, config, a, b,
                    planned_t+j*config['dt'], planned_t+(j+1)*config['dt'], k)
                    for j, (a, b) in enumerate(zip(incumbent, incumbent[1:]))
                    for k in range(6) if mask & (1 << k))
                if safe:
                    reference = trajectory_events_reference(incumbent, planned_t, mask, initial, world, config)
                    protected = {str(k): at for k, at in reference['recovery'].items()
                        if initial[k]['lost'] and not initial[k]['failed'] and at is not None}
        else:
            assert not info['retention_kept'] and info['prefix_id'] != 100
        equal(info['protected_modes'], [int(k) for k in protected], 'Independent protected incumbent modes')
        equal(info['protected_recovery_times'], protected, 'Absolute incumbent recovery commitments')
        assert isinstance(info['protection_rejections'], int) and info['protection_rejections'] >= 0
        if not spec['protect_window']:
            assert info['protection_rejections'] == 0
        should_score = (decision['request_id'] % score_every == 0 or
            decision['request_id'] == len(data['decisions'])-1 or bool(protected))
        if info['evaluated_policy'] is None or not should_score:
            return
        reference = trajectory_events_reference(template, planned_t, mask, initial, world, config)
        modes = list(reference['failure'])
        total_mass = sum(world['weights'][k] for k in modes)
        weight = {k: world['weights'][k]/total_mass for k in modes}
        equal(info['predicted_failure_probability'], sum(weight[k]*reference['failure'][k] for k in modes), 'Exact weighted task failure')
        equal(info['predicted_deadline_failure_probability'], sum(weight[k]*reference['deadline'][k] for k in modes), 'Exact weighted deadline failure')
        equal(info['predicted_terminal_unconfirmed_probability'], sum(weight[k]*reference['terminal'][k] for k in modes), 'Exact weighted task-terminal unconfirmed')
        equal(info['predicted_recovery_times'], {str(k): reference['recovery'][k] for k in modes}, 'Per-mode first timely confirmation')
        for k, at in protected.items():
            recovered_at = reference['recovery'][int(k)]
            assert recovered_at is not None and recovered_at <= at+1e-8, 'Replacement delays protected confirmation'
        path = np.asarray(template)
        if spec['objective'] == 'timed':
            times = planned_t+np.arange(len(path))*config['dt']
            path = path[times <= config['episode_s']+1e-8]
        motion = .01*np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).sum()
        motion += .002*np.square(np.diff(path[:, 2:4], axis=0)).sum()/config['dt']
        loss = reference['all_loss'] if spec['objective'] == 'loss' else reference['loss']
        equal(info['cost'], sum(weight[k]*loss[k] for k in modes)+motion, 'Selected nominal loss/motion cost')
        counts['scored_policies'] += 1
        counts['scored_mode_trajectories'] += len(modes)
        counts['protected_mode_commitments'] += len(protected)

    # These hooks close over the immutable raw V14 records; only the metrics
    # label is adapted for the existing physical engine verifier.
    world = meta
    mapped_metrics = {key: value for key, value in metrics.items() if key not in
        {'source_method', 'execution_arm', 'ordering', 'objective', 'propagate_wait', 'protect_window'}}
    mapped_metrics.update(arm='compensated', method=f'compensated_d{transport}')
    with patch.object(delay, 'selected_template', selected_template), patch.object(delay, 'check_seed_source', check_seed):
        result = delay.verify_episode_v12(dict(data, metrics=mapped_metrics), meta, cfg)
    result['metrics'] = dict(metrics)
    result['window_counts'] = dict(counts)
    return result


def audit_call_source(text):
    """Bind planner inputs to snapshot data and independently predicted wait."""
    tree = ast.parse(text)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute) and node.func.attr == 'decide'
        and isinstance(node.func.value, ast.Name) and node.func.value.id == 'planner']
    assert len(calls) == 1 and len(calls[0].args) == 5 and not calls[0].keywords
    call = calls[0]
    for index, expected in ((0, 'ordering'), (2, 'solve_state'), (3, 'snapshot_mask'), (4, 'solver_status')):
        assert isinstance(call.args[index], ast.Name) and call.args[index].id == expected
    assert not any(isinstance(n, ast.Name) and n.id == 'mode'
                   for argument in call.args for n in ast.walk(argument)), 'Actual mode enters planner'
    helper = [node for node in tree.body if isinstance(node, ast.FunctionDef)
              and node.name == 'predict_wait_tracking']
    assert len(helper) == 1
    equal([argument.arg for argument in helper[0].args.args],
          ['world', 'cfg', 'pending_states', 'start_t', 'mask', 'snapshot_status', 'raw_misses'],
          'Mode-independent pending helper interface')
    assert not any(isinstance(n, ast.Name) and n.id == 'mode' for n in ast.walk(helper[0])), \
        'Hypothetical pending propagation reads actual mode'
    return True


def _audit_geometry(job):
    root_name, geometry, meta, cfg, conditions, modes, score_every = job
    root = Path(root_name)
    results, records = [], []
    for condition in conditions:
        for mode in modes:
            path = root/geometry['geometry_id']/f'{condition}_mode{mode}.json'
            data = read(path)
            equal(data['metrics']['method'], condition, 'Episode inventory condition')
            equal(data['metrics']['mode'], mode, 'Episode inventory mode')
            audited = verify_episode_v14(data, meta, cfg, score_every)
            results.append(dict(metrics=audited['metrics'], counts=audited['counts'],
                window_counts=audited['window_counts'], sensor_frames=audited['sensor_frames'],
                decisions=audited['decisions']))
            records.append(dict(file=path.relative_to(root).as_posix(), sha256=sha(path)))
    return geometry, results, records


def verify_root(root, *, source_archive=None, score_every=1, workers=1,
                receipt_name='independent_verification.json'):
    root, project = Path(root), Path(__file__).resolve().parents[1]
    plan = read(root/'plan.json')
    assert plan['revision'] == 'common_nominal_timed_window_v14'
    assert plan['stage'] in ('technical_development', 'technical_heldout', 'locked_development', 'locked_heldout')
    assert isinstance(score_every, int) and score_every >= 1
    assert isinstance(workers, int) and 1 <= workers <= 8
    assert plan['workers'] == 1 and plan['budget_ms'] == 100
    geometries = maps.geometry_entries(plan)
    arms, transports, modes = plan['arms'], plan['transport_ms'], plan['modes']
    assert arms and len(set(arms)) == len(arms) and set(arms) <= set(ARM_SPECS)
    assert transports and len(set(transports)) == len(transports) and set(transports) <= {0, 200}
    assert modes and len(set(modes)) == len(modes) and all(mode in range(6) for mode in modes)
    equal(plan['arm_specs'], {arm: ARM_SPECS[arm] for arm in arms}, 'Locked V14 arm definitions')
    conditions = [f'{arm}_d{transport}' for transport in transports for arm in arms]
    equal(plan['conditions'], conditions, 'Full declared condition product')
    equal(plan['condition_specs'], {f'{arm}_d{transport}': dict(arm=arm,
        transport_ms=transport, **ARM_SPECS[arm]) for transport in transports for arm in arms},
        'Condition parameter binding')
    expected_count = len(geometries)*len(conditions)*len(modes)
    equal(plan['expected_episodes'], expected_count, 'Declared episode denominator')
    heldout = plan['stage'].endswith('heldout')
    equal(plan['heldout'], heldout, 'Held-out stage identity')
    if plan['stage'].startswith('locked_'):
        indices = (24, 25) if heldout else (22, 23)
        assert {(g['family'], g['index']) for g in geometries} == {(f, i) for f in maps.FAMILIES for i in indices}
        assert set(arms) == set(HELDOUT if heldout else ARM_SPECS)
        assert set(transports) == {0, 200} and modes == list(range(6))
    order = plan['geometry_condition_orders']
    equal([row['geometry_id'] for row in order], [g['geometry_id'] for g in geometries], 'Declared execution map order')
    assert all(len(row['conditions']) == len(conditions) and set(row['conditions']) == set(conditions) for row in order)

    manifest = {name.replace('\\', '/'): digest for name, digest in plan['source_sha256'].items()}
    required = delay.REQUIRED_SOURCE | {'ravp/window_events_v14.py', 'ravp/planner_window_v14.py',
        'ravp/execution_window_v14.py', 'ravp/execution_schedule_v13.py', 'experiments/run_window_v14.py'}
    assert required <= set(manifest), 'V14 runtime manifest omitted a dependency'
    archive = None
    if source_archive is not None:
        with zipfile.ZipFile(source_archive) as source:
            assert set(manifest) <= set(source.namelist())
            archive = {name: source.read(name) for name in manifest}
    for name, expected in manifest.items():
        actual = sha(project/name) if archive is None else hashlib.sha256(archive[name]).hexdigest()
        equal(actual, expected, 'Recorded V14 source '+name)
    runtime = 'ravp/execution_window_v14.py'
    audit_call_source((project/runtime).read_text(encoding='utf8') if archive is None else archive[runtime].decode('utf8'))
    for name in ('experiments/verify_execution_delay_v12.py', 'experiments/verify_windows_v2.py',
                 'experiments/verify_windows_v4.py', 'experiments/verify_search_v8.py'):
        if name in manifest:
            equal(sha(project/name), manifest[name], 'Loaded frozen audit helper '+name)
    assert plan['protocol_sha256'] is not None
    equal(sha(root/'protocol.md'), plan['protocol_sha256'], 'Run-local locked protocol')
    equal(sha(project/plan['protocol_path']), plan['protocol_sha256'], 'Project locked protocol')
    metadata, scene_receipts, attempts = maps.audit_scene_inventory(root, plan, geometries)
    jobs = [(str(root), geometry, metadata[geometry['geometry_id']], plan['config'],
             conditions, modes, score_every) for geometry in geometries]
    if workers == 1:
        batches = [_audit_geometry(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            batches = list(pool.map(_audit_geometry, jobs))
    all_results, records, expected_rows = [], [], {}
    totals, window_totals = Counter(), Counter()
    for geometry, results, hashes in batches:
        for result in results:
            all_results.append(result)
            totals.update(result['counts'])
            window_totals.update(result['window_counts'])
            metrics = result['metrics']
            key = (geometry['family'], geometry['seed'], metrics['method'], metrics['mode'])
            assert key not in expected_rows
            expected_rows[key] = dict(geometry, weight=metadata[geometry['geometry_id']]['weights'][metrics['mode']], **metrics)
        records.extend(hashes)
    complete, summary = read(root/'complete.json'), read(root/'summary.json')
    equal(complete['status'], 'completed', 'Batch completion')
    equal(summary['status'], 'completed', 'Summary completion')
    equal(summary['stage'], plan['stage'], 'Summary stage')
    assert complete['episodes'] == summary['episodes'] == len(all_results) == expected_count
    keys = [(r['family'], r['seed'], r['method'], r['mode']) for r in summary['rows']]
    assert len(keys) == len(set(keys)) == expected_count and set(keys) == set(expected_rows)
    for row, key in zip(summary['rows'], keys):
        equal(row, expected_rows[key], 'Fully reconstructed raw summary row')
    report = dict(status='passed', revision=plan['revision'], stage=plan['stage'],
        geometry_count=len(geometries), episodes=expected_count,
        audited_sensor_frames=sum(r['sensor_frames'] for r in all_results),
        audited_requests=sum(r['decisions'] for r in all_results), counts=dict(totals),
        window_counts=dict(window_totals), selected_score_every=score_every,
        selected_score_rule='request_id % N == 0, final request, every protected replacement',
        all_live_physics_clock_camera_belief_task_and_metrics_checked=True,
        all_requests_per_mode_pending_tasks_recomputed=True,
        selected_task_events_use_independent_scalar_tracking=True,
        nominal_template_is_common_to_every_snapshot_mode=True,
        protected_recovery_times_bound_to_physically_issued_incumbent=True,
        actual_world_mode_excluded_from_pending_and_planner_source_interfaces=True,
        physical_and_planner_failures_retained=True,
        exact_cross_mode_action_replay_not_asserted_without_completed_work_ids=True,
        raw_input_files_modified=False, map_parallel_workers=workers,
        execution_failure_counts=dict(Counter(r['metrics']['execution_failure'] for r in all_results
            if r['metrics']['execution_failure'] is not None)),
        all_recorded_source_hashes_checked=True, source_archive_sha256=None if archive is None else sha(source_archive),
        verifier_sha256=sha(__file__), independent_helper_sha256={Path(module.__file__).name: sha(module.__file__)
            for module in (delay, scalar, cubic, maps)}, scene_generation_attempts=attempts,
        scene_receipts=scene_receipts, prediction_hashes=records,
        input_receipt_sha256={name: sha(root/name) for name in
            ('plan.json', 'protocol.md', 'scene_manifest.json', 'summary.json', 'complete.json')})
    assert Path(receipt_name).name == receipt_name and receipt_name.endswith('.json')
    with (root/receipt_name).open('x', encoding='utf8') as stream:
        json.dump(report, stream, indent=2)
    return {key: value for key, value in report.items() if key != 'prediction_hashes'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root')
    parser.add_argument('--source-archive')
    parser.add_argument('--score-every', type=int, default=1)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--receipt-name', default='independent_verification.json')
    args = parser.parse_args()
    print(json.dumps(verify_root(args.root, source_archive=args.source_archive,
        score_every=args.score_every, workers=args.workers, receipt_name=args.receipt_name), indent=2))


if __name__ == '__main__':
    main()
