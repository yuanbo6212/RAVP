"""Independent V16 closed-loop physical and connector-witness verification.

Every actual sensor/task/clock/continuous-control check is delegated to the
unchanged independent V14/V13 auditors. Connector proposals are separately
reconstructed from the snapshot's possible-mode pending automata and scalar
absolute-time forecasts. No planner, connector or execution runtime is imported.
"""
from __future__ import annotations

import argparse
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
from experiments import verify_window_v14 as v14

physical, scalar, cubic, maps = v14.delay, v14.scalar, v14.cubic, v14.maps
read, sha, same, equal = v14.read, v14.sha, v14.same, v14.equal
METHODS = ('view_window', 'dense')
COMMON = dict(objective='timed', ordering='visibility_100', propagate_wait=True, protect_window=False)


def yaw_reference(previous, target_xy, position, dt, rate=math.pi/3):
    delta = np.asarray(target_xy)-np.asarray(position)
    if np.linalg.norm(delta) < 1e-12:
        return previous
    bearing = float(np.arctan2(delta[1], delta[0]))
    change = float(np.arctan2(np.sin(bearing-previous), np.cos(bearing-previous)))
    limit = .95*rate*dt
    return previous+max(-limit, min(limit, change))


def witness_reference(witness, state, start_t, horizon, cfg, predict, static, half,
                      altitude, bus_amax):
    """Recompute one constant-acceleration connection with scalar camera/rays."""
    dt, margin = cfg['dt'], cfg['margin']
    acceleration = np.asarray(witness['acceleration'], float)
    states = np.asarray(witness['states'], float)
    step = witness['confirm_step']
    assert isinstance(step, int) and step >= 2 and len(states) == step+1
    assert acceleration.shape == (2,) and np.isfinite(acceleration).all()
    assert states.shape == (step+1, 5) and np.isfinite(states).all()
    assert step*dt <= horizon+1e-8 and np.linalg.norm(acceleration) <= 1.5+1e-9
    assert any(abs(acceleration[0]-value) <= 1e-12 for value in (-1.2, -.6, 0., .6, 1.2))
    same(states[0], state, 'Connector starts at compensated planned state')
    expected = []
    detections = []
    forecasts = []
    previous_yaw = float(state[4])
    for j in range(step+1):
        elapsed = j*dt
        target, buses, velocity = predict(start_t+elapsed)
        forecasts.append((target, buses, velocity))
        position = np.asarray(state[:2])+elapsed*np.asarray(state[2:4])+.5*elapsed**2*acceleration
        speed = np.asarray(state[2:4])+elapsed*acceleration
        if j:
            previous_yaw = yaw_reference(previous_yaw, target[:2], position, dt)
        expected.append([*position, *speed, previous_yaw])
        detections.append(scalar.visible_scalar(states[j], target, static, buses, half, altitude))
    same(states, expected, 'Analytic constant acceleration and V6 finite-rate yaw')
    assert max(np.linalg.norm(states[0, 2:4]), np.linalg.norm(states[-1, 2:4])) <= 3.+1e-9
    equal(witness['detected'], detections, 'Scalar five-point witness history')
    pairs = [j for j in range(2, len(states)) if detections[j-1] and detections[j]]
    assert pairs and pairs[0] == step, 'Witness must end at first two-future-frame confirmation'
    equal(witness['effort'], float(acceleration@acceleration)*step*dt, 'Constant acceleration effort')
    inflation = margin+(1.5+bus_amax)*dt**2/8
    for j, (a, b) in enumerate(zip(states, states[1:])):
        assert physical.dynamics_reference(a, b, dt)['valid'], 'Witness continuous dynamics'
        p0, p1 = [*a[:2], altitude], [*b[:2], altitude]
        xy = cubic.hermite_unit_coefficients(a, b, dt)
        curve = np.zeros((4, 3)); curve[:, :2] = xy; curve[0, 2] = altitude
        for lower, upper in static:
            assert not scalar.segment_box_scalar(p0, p1, np.asarray(lower)-inflation, np.asarray(upper)+inflation), 'Witness inflated static chord'
            assert not cubic.swept_polynomial_hits_box(curve, np.asarray(lower)-margin, np.asarray(upper)+margin), 'Witness true cubic static clearance'
        _, bus0, velocity0 = forecasts[j]
        _, bus1, velocity1 = forecasts[j+1]
        for k, extent in enumerate(half):
            relative0, relative1 = np.asarray(p0)-bus0[k], np.asarray(p1)-bus1[k]
            assert not scalar.segment_box_scalar(relative0, relative1, -np.asarray(extent)-inflation, np.asarray(extent)+inflation), 'Witness inflated dynamic chord'
            bus_acceleration = (np.asarray(velocity1[k])-velocity0[k])/dt
            assert not cubic.swept_cubic_hits_moving_box(curve, dt,
                np.asarray(bus0[k])-extent-margin, np.asarray(bus0[k])+extent+margin,
                velocity0[k], bus_acceleration), 'Witness true cubic dynamic clearance'
    return states, detections


def extended_reference(witness, start_t, mask, meta, cfg, brake):
    result = [np.asarray(row, float).copy() for row in witness]
    count, dt = round(cfg['horizon_s']/cfg['dt'])+1, cfg['dt']
    weights = np.array([w if mask & (1 << k) else 0. for k, w in enumerate(meta['weights'])])
    weights /= weights.sum()
    while len(result) < count:
        previous = result[-1]
        velocity = previous[2:4]
        speed = float(np.linalg.norm(velocity))
        fraction = min(1., .9*1.5*dt/speed) if brake and speed > 0. else 0.
        next_velocity = velocity*(1.-fraction)
        position = previous[:2]+.5*dt*(velocity+next_velocity)
        targets, _, _ = scalar.predict_world_scalar(meta, start_t+len(result)*dt)
        mean = np.asarray(targets)[:, :2].T @ weights
        yaw = yaw_reference(previous[4], mean, position, dt)
        result.append(np.array([*position, *next_velocity, yaw]))
    return np.asarray(result)


def audit_connector_decisions(data, meta, cfg):
    counts = Counter()
    raw_count, raw_counts = 0, {0: 0}
    for sensor in data['sensors']:
        raw_count = 0 if sensor['target_detection'] else raw_count+1
        raw_counts[round(sensor['t']/cfg['dt'])] = raw_count
    method = data['metrics']['connector']
    for decision in data['decisions']:
        if decision['solver_error'] is not None:
            counts['solver_error_without_returned_connector_trace'] += 1
            continue
        info, trace = decision['info'], decision['info']['connector']
        counts['connector_traces'] += 1
        equal(trace['method'], method, 'Raw connector method')
        equal(trace['budget_ms'], 18., 'Internal connector allowance')
        selected = info['prefix_id'] >= 200
        equal(trace['selected'], selected, 'Actual selected connector prefix')
        statuses = v14.pending_tasks_reference(decision, meta, cfg,
            raw_counts[round(decision['t']/cfg['dt'])], True)
        active = [k for k in range(6) if decision['mask'] & (1 << k)
                  and not statuses[k]['failed'] and statuses[k]['first_miss'] is not None
                  and (statuses[k]['lost'] or statuses[k]['misses'] > 0)]
        if not active:
            assert not trace['attempted'] and trace['reason'] == 'tracking' and not selected
            continue
        mode = min(active, key=lambda k: (-float(meta['weights'][k]), k))
        equal(trace['mode'], mode, 'Highest-prior possible at-risk mode; no actual-mode selection')
        status = statuses[mode]
        deadline = status['deadline'] if status['deadline'] is not None else status['first_miss']+cfg['recovery_s']
        equal(trace['deadline'], deadline, 'Existing absolute loss-origin deadline')
        end = min(cfg['episode_s'], deadline, decision['planned_t']+2.)
        steps = math.floor((end-decision['planned_t'])/cfg['dt']+1e-8)
        if steps < 2:
            assert not trace['attempted'] and trace['reason'] == 'less_than_two_future_samples' and not selected
            counts['insufficient_two_future_frames'] += 1
            continue
        assert trace['attempted'] and trace['reason'] == 'searched'
        counts['attempted_connectors'] += 1
        horizon = steps*cfg['dt']
        equal(trace['horizon_s'], horizon, 'Task/deadline/two-second lookahead truncation')
        assert trace['elapsed_ms'] >= 0. and trace['elapsed_ms'] <= info['wall_ms']+1e-5
        assert trace['budget_overrun_ms'] >= max(0., trace['elapsed_ms']-18.)-1e-5
        assert all(isinstance(value, int) and value >= 0 for value in trace['work'].values())
        witness = trace['witness']
        if witness is None:
            assert not trace['hit_by_deadline'] and trace['first_confirmation_s'] is None and not selected
            assert trace['stop_reason'] in ('budget_exhausted', 'finite_search_exhausted')
            counts['no_returned_witness'] += 1
            continue
        assert trace['stop_reason'] == 'verified_witness' and trace['hit_by_deadline']
        def predict(absolute_t):
            targets, buses, velocities = scalar.predict_world_scalar(meta, absolute_t)
            return targets[mode], [buses[mode]], [velocities[mode]]
        states, _ = witness_reference(witness, decision['planned_state'], decision['planned_t'], horizon,
            cfg, predict, meta['static'], meta['bus_half'], meta['altitude'], meta['bus_amax'])
        equal(trace['first_confirmation_s'], witness['confirm_step']*cfg['dt'], 'Relative witness confirmation')
        assert decision['planned_t']+trace['first_confirmation_s'] <= min(deadline, cfg['episode_s'])+1e-8
        counts['verified_witnesses'] += 1
        counts['witness_continuous_intervals'] += len(states)-1
        coast = extended_reference(states, decision['planned_t'], decision['mask'], meta, cfg, False)
        brake = extended_reference(states, decision['planned_t'], decision['mask'], meta, cfg, True)
        head = round(cfg['prefix_s']/cfg['dt'])
        same_prefix = np.array_equal(coast[:head+1], brake[:head+1])
        equal(trace['prefixes_proposed'], 1 if same_prefix else 2, 'Coast/brake prefix grouping')
        if selected:
            counts['selected_connector_prefixes'] += 1
            prefix_id = info['prefix_id']
            assert prefix_id in ((200,) if same_prefix else (200, 201))
            candidates = {2000: coast, 2001: brake}
            if info['evaluated_policy'] is None:
                expected = coast if prefix_id == 200 else brake
                same(decision['template_states'], expected[:head+1], 'Selected fallback connector prefix')
            else:
                tail_id = info['evaluated_policy']['branches'][0]['tail_id']
                assert tail_id in candidates
                if not same_prefix:
                    equal(prefix_id, 200 if tail_id == 2000 else 201, 'Tail/prefix grouping identity')
                same(decision['template_states'], candidates[tail_id], 'Selected witness plus physical coast/brake extension')
    return dict(counts)


def verify_episode_v16(data, meta, cfg, score_every=1):
    metrics = data['metrics']
    method, transport = metrics['connector'], metrics['transport_ms']
    assert method in METHODS and metrics['arm'] == method
    equal(metrics['method'], f'{method}_d{transport}', 'V16 raw condition')
    for field, expected in COMMON.items():
        equal(metrics[field], expected, 'Common V16 controller '+field)
    mapped = dict(data, metrics={key: value for key, value in metrics.items() if key != 'connector'})
    with patch.dict(v14.ARM_SPECS, {method: COMMON}):
        result = v14.verify_episode_v14(mapped, meta, cfg, score_every)
    result['metrics'] = dict(metrics)
    result['connector_counts'] = audit_connector_decisions(data, meta, cfg)
    return result


def _audit_geometry(job):
    root, geometry, meta, cfg, conditions, modes, score_every = job
    root = Path(root)
    results, hashes = [], []
    for condition in conditions:
        for mode in modes:
            path = root/geometry['geometry_id']/f'{condition}_mode{mode}.json'
            data = read(path)
            equal(data['metrics']['method'], condition, 'Episode condition inventory')
            equal(data['metrics']['mode'], mode, 'Episode mode inventory')
            result = verify_episode_v16(data, meta, cfg, score_every)
            results.append({key: value for key, value in result.items() if key != 'events'})
            hashes.append(dict(file=path.relative_to(root).as_posix(), sha256=sha(path)))
    return geometry, results, hashes


def verify_root(root, *, workers=1, score_every=1, source_archive=None,
                receipt_name='independent_verification.json'):
    root, project = Path(root), Path(__file__).resolve().parents[1]
    plan = read(root/'plan.json')
    assert plan['revision'] == 'connector_closed_loop_v16'
    assert plan['split'] in ('development', 'heldout')
    equal(plan['stage'], ('technical_' if plan['technical'] else 'locked_')+plan['split'], 'Split/stage')
    equal(plan['common_controller'], dict(COMMON, budget_ms=100), 'Locked common controller')
    assert plan['workers'] == 1 and 1 <= workers <= 8 and score_every >= 1
    geometries = maps.geometry_entries(plan)
    methods, delays, modes = plan['methods'], plan['transport_ms'], plan['modes']
    assert methods and len(methods) == len(set(methods)) and set(methods) <= set(METHODS)
    assert delays and len(delays) == len(set(delays)) and set(delays) <= {0, 200}
    assert modes and len(modes) == len(set(modes)) and all(k in range(6) for k in modes)
    conditions = [f'{method}_d{delay}' for delay in delays for method in methods]
    equal(plan['conditions'], conditions, 'Condition product')
    equal(plan['condition_specs'], {f'{method}_d{delay}': dict(connector=method, arm=method, transport_ms=delay)
        for delay in delays for method in methods}, 'Connector binding')
    expected = len(geometries)*len(conditions)*len(modes)
    equal(plan['expected_episodes'], expected, 'Task denominator')
    if not plan['technical']:
        indices = (22, 23) if plan['split'] == 'development' else (24, 25)
        assert {(g['family'], g['index']) for g in geometries} == {(f, i) for f in maps.FAMILIES for i in indices}
        assert set(methods) == set(METHODS) and set(delays) == {0, 200} and modes == list(range(6))
    orders = plan['geometry_condition_orders']
    equal([row['geometry_id'] for row in orders], [g['geometry_id'] for g in geometries], 'Map execution orders')
    assert all(len(row['conditions']) == len(conditions) and set(row['conditions']) == set(conditions) for row in orders)
    manifest = {name.replace('\\', '/'): value for name, value in plan['source_sha256'].items()}
    required = physical.REQUIRED_SOURCE | {'experiments/run_connector_loop_v16.py', 'ravp/planner_connector_v16.py',
        'ravp/window_connector_v16.py', 'ravp/window_view_v16.py', 'ravp/window_connector_v15.py',
        'ravp/window_preimage_v15.py', 'ravp/window_events_v14.py', 'ravp/planner_window_v14.py',
        'ravp/execution_window_v14.py', 'ravp/execution_schedule_v13.py'}
    assert required <= set(manifest)
    archive = None
    if source_archive:
        with zipfile.ZipFile(source_archive) as source:
            assert set(manifest) <= set(source.namelist())
            archive = {name: source.read(name) for name in manifest}
    for name, digest in manifest.items():
        equal(sha(project/name) if archive is None else hashlib.sha256(archive[name]).hexdigest(), digest, 'Frozen source '+name)
    runtime = 'ravp/execution_window_v14.py'
    v14.audit_call_source((project/runtime).read_text(encoding='utf8') if archive is None else archive[runtime].decode('utf8'))
    equal(sha(root/'protocol.md'), plan['protocol_sha256'], 'Run locked protocol')
    equal(sha(project/'docs/CONNECTOR_LOOP_PROTOCOL_V16_20261118.md'), plan['protocol_sha256'], 'Project locked protocol')
    metadata, scene_receipts, attempts = maps.audit_scene_inventory(root, plan, geometries)
    jobs = [(str(root), g, metadata[g['geometry_id']], plan['config'], conditions, modes, score_every) for g in geometries]
    if workers == 1:
        batches = [_audit_geometry(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            batches = list(pool.map(_audit_geometry, jobs))
    results, hashes, expected_rows = [], [], {}
    counts, window_counts, connector_counts = Counter(), Counter(), Counter()
    for geometry, rows, files in batches:
        for row in rows:
            results.append(row)
            counts.update(row['counts']); window_counts.update(row['window_counts']); connector_counts.update(row['connector_counts'])
            metric = row['metrics']
            key = geometry['family'], geometry['seed'], metric['method'], metric['mode']
            assert key not in expected_rows
            expected_rows[key] = dict(geometry, weight=metadata[geometry['geometry_id']]['weights'][metric['mode']], **metric)
        hashes.extend(files)
    summary, complete = read(root/'summary.json'), read(root/'complete.json')
    assert summary['status'] == complete['status'] == 'completed'
    equal(summary['split'], plan['split'], 'Summary split')
    assert summary['episodes'] == complete['episodes'] == len(results) == expected
    keys = [(row['family'], row['seed'], row['method'], row['mode']) for row in summary['rows']]
    assert len(keys) == len(set(keys)) == expected and set(keys) == set(expected_rows)
    for row, key in zip(summary['rows'], keys):
        equal(row, expected_rows[key], 'All raw metrics')
    report = dict(status='passed', revision=plan['revision'], stage=plan['stage'], split=plan['split'],
        episodes=expected, geometry_count=len(geometries), audited_sensor_frames=sum(row['sensor_frames'] for row in results),
        audited_requests=sum(row['decisions'] for row in results), counts=dict(counts), window_counts=dict(window_counts),
        connector_counts=dict(connector_counts), selected_score_every=score_every, workers=workers,
        all_live_physics_camera_belief_task_and_schedule_recomputed=True,
        all_pending_modes_and_at_risk_max_prior_selection_recomputed=True,
        witness_forecasts_use_absolute_planned_time=True,
        all_witnesses_analytic_xy_rate_limited_yaw_scalar_fivepoint_and_continuous_clearance_checked=True,
        selected_connector_prefix_and_coast_brake_tail_provenance_checked=True,
        all_failures_preserved=True, raw_input_files_modified=False, frozen_sources_checked=True,
        verifier_sha256=sha(__file__), helper_sha256={Path(module.__file__).name: sha(module.__file__)
            for module in (v14, physical, scalar, cubic, maps)}, source_archive_sha256=sha(source_archive) if archive else None,
        scene_generation_attempts=attempts, scene_receipts=scene_receipts, prediction_hashes=hashes,
        input_receipt_sha256={name: sha(root/name) for name in ('plan.json', 'protocol.md', 'scene_manifest.json', 'summary.json', 'complete.json')})
    assert Path(receipt_name).name == receipt_name and receipt_name.endswith('.json')
    with (root/receipt_name).open('x', encoding='utf8') as stream:
        json.dump(report, stream, indent=2)
    return {key: value for key, value in report.items() if key != 'prediction_hashes'}


def verify_regression(path, receipt_name='connectors_v16_rerun_independent_verification.json'):
    """Separately check both exact returned witnesses in all 35 fixed cases."""
    path = Path(path); data = read(path); project = Path(__file__).resolve().parents[1]
    assert data['schema'] == 'v16_locked_delay_rerun' and len(data['rows']) == 35
    for name, digest in data['source_sha256'].items():
        equal(sha(project/name), digest, 'Regression source '+name)
    for name, digest in data['input_sha256'].items():
        equal(sha(name), digest, 'Regression input '+name)
    counts = Counter()
    for row in data['rows']:
        meta = row['world_metadata']
        def predict(t):
            target = np.asarray(meta['target_initial_xyz'])+t*np.asarray(meta['target_velocity_xyz'])
            buses = np.asarray(meta['initial_obstacle_centres'], float).reshape((-1, 3))+t*np.asarray(meta['obstacle_velocities'], float).reshape((-1, 3))
            return target, buses, np.asarray(meta['obstacle_velocities'], float).reshape((-1, 3))
        for method in METHODS:
            result = row['v16'][method]
            assert result['witness'] is not None and result['hit_by_deadline']
            states, _ = witness_reference(result['witness'], row['state'], 0., data['config']['deadline_s'],
                data['config'], predict, meta['static'], np.asarray(meta['bus_half']).reshape((-1, 3)), meta['altitude'], meta['bus_amax'])
            equal(result['first_confirmation_s'], (len(states)-1)*data['config']['dt'], 'Regression confirmation')
            counts['witnesses'] += 1; counts['continuous_intervals'] += len(states)-1
        a, b = row['v16']['view_window']['first_confirmation_s'], row['original_v15']['dense']['first_confirmation_s']
        equal(row['matches_v15_dense_confirmation'], abs(a-b) < 1e-9, 'Regression paired confirmation')
        assert row['confirms_no_later_than_v15_dense'] == (a <= b+1e-9)
    report = dict(status='passed', scope='separate fixed-case regression; excluded from closed-loop denominator',
        cases=35, counts=dict(counts), input_sha256=sha(path), verifier_sha256=sha(__file__))
    with (path.parent/receipt_name).open('x', encoding='utf8') as stream:
        json.dump(report, stream, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--score-every', type=int, default=1)
    parser.add_argument('--source-archive')
    parser.add_argument('--receipt-name', default='independent_verification.json')
    parser.add_argument('--regression')
    args = parser.parse_args()
    if args.root:
        print(json.dumps(verify_root(args.root, workers=args.workers, score_every=args.score_every,
            source_archive=args.source_archive, receipt_name=args.receipt_name), indent=2))
    if args.regression:
        print(json.dumps(verify_regression(args.regression), indent=2))
    if not args.root and not args.regression:
        parser.error('Supply a closed-loop root or --regression')


if __name__ == '__main__':
    main()
