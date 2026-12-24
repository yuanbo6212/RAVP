"""Independent V18 physical, continuation-generator and original-map audit.

Frozen V14/V16 helpers check actual execution and nominal task scores. The
new independent hook reconstructs all nine feedback-servo references and
their rank features using scalar forecasts/camera/task transitions. Returned
connector witnesses retain the frozen V16 strict checks. Fresh bank options
and historically retained bank tails are identified separately.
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
from experiments import verify_connector_loop_v16 as v16

v14, physical, scalar, cubic, maps = v16.v14, v16.physical, v16.scalar, v16.cubic, v16.maps
read, sha, same, equal = v16.read, v16.sha, v16.same, v16.equal
METHOD_FLAGS = {'dense': (False, False), 'interval_view': (False, False),
                'sustained_only': (True, False), 'deadline_only': (False, True),
                'continuation_full': (True, True)}
METHODS = tuple(METHOD_FLAGS)
RELATIVE_BANK = ((0., 0.), (-1.8, 0.), (1.8, 0.), (-3.6, 0.), (3.6, 0.),
                 (-1.8, -1.6), (1.8, -1.6), (0., -2.6))
ORIGINAL_CONNECTOR_AUDIT = v16.audit_connector_decisions


def audit_contract(contract):
    equal(contract['methods'], {name: dict(sustained=s, deadline=d,
        local_connector='dense' if name == 'dense' else 'interval_view')
        for name, (s, d) in METHOD_FLAGS.items()}, 'V18 arm capabilities')
    equal(contract['relative_bank'], RELATIVE_BANK, 'Target-relative reference offsets')
    for key, expected in (('connector_budget_ms', 18.), ('outer_budget_ms', 100),
            ('continuation_count', 2), ('new_tail_first', 2100), ('new_prefix_first', 210),
            ('position_time_s', .65), ('offset_transition_s', 1.5)):
        equal(contract[key], expected, 'Locked continuation constant '+key)
    assert math.isfinite(contract['sustained_s']) and contract['sustained_s'] > 0.
    assert math.isfinite(contract['observed_continuation_s']) and contract['observed_continuation_s'] > 0.


def cap_reference(vector, limit):
    length = math.hypot(float(vector[0]), float(vector[1]))
    return np.asarray(vector, float)/(max(1., length/limit))


def bank_reference(seed, start_t, mask, meta, cfg, contract):
    """Scalar per-bank servo, preserving seed p/v/yaw without refitting."""
    seed = np.asarray(seed, float)
    count, dt, anchor_index = round(cfg['horizon_s']/cfg['dt'])+1, cfg['dt'], len(seed)-1
    times = start_t+np.arange(count)*dt
    weights = np.array([weight if mask & (1 << mode) else 0.
                        for mode, weight in enumerate(meta['weights'])])
    weights /= weights.sum()
    mean = []
    for now in times:
        targets, _, _ = scalar.predict_world_scalar(meta, float(now))
        mean.append(np.asarray(targets)[:, :2].T @ weights)
    mean = np.asarray(mean)
    anchor = seed[-1]
    lead = mean[min(count-1, anchor_index+round(1./dt))]-mean[anchor_index]
    size = math.hypot(float(lead[0]), float(lead[1]))
    forward = lead/size if size > 1e-8 else np.array([math.cos(anchor[4]), math.sin(anchor[4])])
    side = np.array([-forward[1], forward[0]])
    offset = anchor[:2]-mean[anchor_index]
    paths = []
    for bank_id in range(9):
        reference = []
        for j in range(anchor_index, count):
            if bank_id == 8:
                point = anchor[:2]
            else:
                lateral, longitudinal = contract['relative_bank'][bank_id]
                shift = lateral*side+longitudinal*forward
                fraction = min(1., (j-anchor_index)*dt/contract['offset_transition_s'])
                blend = fraction*fraction*(3.-2.*fraction)
                point = mean[j]+offset+blend*shift
            reference.append(np.asarray(point, float))
        path = [row.copy() for row in seed]
        for j in range(anchor_index+1, count):
            previous = path[-1]
            r0, r1 = reference[j-anchor_index-1], reference[j-anchor_index]
            desired = cap_reference((r1-r0)/dt+(r0-previous[:2])/contract['position_time_s'], .98*3.)
            velocity = previous[2:4]+cap_reference(desired-previous[2:4], .9*1.5*dt)
            position = previous[:2]+.5*dt*(previous[2:4]+velocity)
            yaw = v16.yaw_reference(previous[4], mean[j], position, dt)
            path.append(np.array([*position, *velocity, yaw]))
        paths.append(np.asarray(path))
    return np.asarray(paths), times


def profile_motion_reference(path, dt):
    """Each servo interval has constant a, with affine velocity and yaw."""
    for a, b in zip(path, path[1:]):
        same(b[:2], a[:2]+.5*dt*(a[2:4]+b[2:4]), 'Continuation trapezoidal integration')
        assert max(np.linalg.norm(a[2:4]), np.linalg.norm(b[2:4])) <= 3.+1e-8
        assert np.linalg.norm(b[2:4]-a[2:4])/dt <= 1.5+1e-8
        assert abs(b[4]-a[4])/dt <= math.pi/3+1e-8


def features_reference(detected, times, cfg, sustained_s):
    """Scalar event replay; returns the specified two lexicographic features."""
    future = [not bool(value) for value in detected[1:]]
    count = len(future)
    dwell = min(count, round(sustained_s/cfg['dt']))
    first_loss = next((j+1 for j in range(count-cfg['loss_frames']+1)
                       if all(future[j:j+cfg['loss_frames']])), count+1)
    first_miss_dwell = next((j+1 for j, missed in enumerate(future[:dwell]) if missed), dwell+1)
    sustained = [int(first_loss+cfg['loss_frames']-1 <= dwell),
                 min(dwell, sum(future[:dwell])), -min(dwell+1, first_miss_dwell)]
    status, first_recovered = scalar._fresh_tracking(), None
    for seen, now in zip(detected[1:], times[1:]):
        if now > cfg['episode_s']+1e-8:
            break
        status = scalar._tracking_reference(status, bool(seen), float(now), cfg)
        if status['recovered']:
            if first_recovered is None:
                first_recovered = float(now)
            status = scalar._fresh_tracking()
    terminal = times[-1] >= cfg['episode_s']-1e-8 and (status['lost'] or status['misses'] > 0)
    start = float(times[min(first_loss, count)])
    latest = min(start+cfg['recovery_s'], cfg['episode_s'])
    remaining = latest-(first_recovered if first_recovered is not None else times[-1])
    pressure = max(0., .5-remaining) if first_loss <= count else 0.
    tail = min(count, round(1./cfg['dt']))
    deadline = [int(status['failed']), int(terminal),
                int(first_loss <= count and first_recovered is None), pressure, sum(future[count-tail:])]
    return sustained, deadline


def ranking_key(sustained, deadline, distance, bank_id, flags):
    use_sustained, use_deadline = flags
    return (*((deadline[:2]) if use_deadline else ()),
            *((sustained) if use_sustained else ()),
            *((deadline[2:]) if use_deadline else ()), distance, bank_id)


def significantly_less(left, right, tolerance=2e-7):
    # The final bank-id tie breaker is relevant only to exactly identical
    # floating distances, so indistinguishable numerical ties stay accepted.
    for a, b in zip(left[:-1], right[:-1]):
        if a < b-tolerance:
            return True
        if a > b+tolerance:
            return False
    return False


def audit_continuations(data, meta, cfg, contract):
    counts, previous_lost, until = Counter(), False, -math.inf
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


def verify_episode_v18(data, meta, cfg, contract, score_every=1):
    audit_contract(contract)
    assert data['metrics']['connector'] in METHODS
    def connector_hook(raw, world, config):
        # Frozen V16 checks every original witness and at-risk mode. Its
        # coast/brake-only selected-tail condition is replaced only for fresh
        # V18 bank prefixes, then independently checked above on original data.
        decisions = []
        for decision in raw['decisions']:
            if decision['solver_error'] is not None:
                decisions.append(decision); continue
            info = decision['info']
            branch = (info['evaluated_policy'] or {}).get('branches', [])
            tail = branch[0]['tail_id'] if branch else None
            replace = info['prefix_id'] >= 210 or (info['prefix_id'] >= 200 and tail is not None and tail >= 2100)
            if replace:
                connector = dict(info['connector'], selected=False)
                info = dict(info, prefix_id=0, connector=connector)
                decision = dict(decision, info=info)
            decisions.append(decision)
        result = ORIGINAL_CONNECTOR_AUDIT(dict(raw, decisions=decisions), world, config)
        result.update({'v18_'+key: value for key, value in audit_continuations(raw, world, config, contract).items()})
        return result
    with patch.object(v16, 'METHODS', METHODS), patch.object(v16, 'audit_connector_decisions', connector_hook):
        return v16.verify_episode_v16(data, meta, cfg, score_every)


def audit_reused_worlds(root, plan, project, source_root=None):
    receipt = read(root/'world_reuse_receipt.json')
    equal(sha(root/'world_reuse_receipt.json'), plan['world_reuse_receipt_sha256'], 'Original-map reuse receipt')
    equal(receipt['schema'], 'v18_exact_v14_world_reuse', 'Exact V14 reuse schema')
    equal(receipt['source_world_batch'], plan['source_world_batch'], 'Original V14 batch identity')
    assert receipt['byte_identical_world_and_generation_files'] and receipt['config_equal_to_original_v14']
    candidates = []
    if source_root is not None:
        base = Path(source_root)
        candidates.extend((base/f"window_v14_{plan['split']}", base/plan['split'], base))
    if receipt.get('source_world_batch_relative_to_project'):
        candidates.append(project/receipt['source_world_batch_relative_to_project'])
    candidates.append(Path(receipt['source_world_batch']))
    source = next((path for path in candidates if (path/'plan.json').is_file()
                   and sha(path/'plan.json') == receipt['source_plan_sha256']), None)
    assert source is not None, 'Original V14 batch with matching plan hash is unavailable'
    equal(receipt['source_plan_sha256'], plan['source_plan_sha256'], 'Source plan receipt binding')
    equal(sha(source/'scene_manifest.json'), receipt['source_scene_manifest_sha256'], 'Original V14 manifest hash')
    equal(receipt['source_scene_manifest_sha256'], plan['source_scene_manifest_sha256'], 'Source scene manifest binding')
    original = read(source/'plan.json')
    equal(original['revision'], 'common_nominal_timed_window_v14', 'Original map experiment')
    equal(original['stage'], 'locked_'+plan['split'], 'Original map split')
    equal(original['config'], plan['config'], 'Task/dynamics remain the original V14 configuration')
    if receipt.get('source_independent_verification_sha256') is not None:
        equal(sha(source/'independent_verification.json'), receipt['source_independent_verification_sha256'], 'Source independent verification receipt')
    old_manifest, new_manifest = read(source/'scene_manifest.json'), read(root/'scene_manifest.json')
    old = {row['geometry_id']: row for row in old_manifest['geometries']}
    new = {row['geometry_id']: row for row in new_manifest['geometries']}
    declared = {row['geometry_id']: row for row in original['geometries']}
    geometries = {row['geometry_id']: row for row in plan['geometries']}
    assert set(new) == set(geometries)
    records = {row['geometry_id']: row for row in receipt['geometries']}
    assert len(records) == len(receipt['geometries']) == len(geometries) and set(records) == set(geometries)
    for gid, geometry in geometries.items():
        equal(geometry, declared[gid], 'Same original V14 geometry declaration')
        equal(new[gid], old[gid], 'Unchanged original generation receipt')
        entry = records[gid]
        for name, key in (('world.json', 'world'), ('scene_manifest.json', 'scene_manifest')):
            relative = f'{gid}/{name}'
            equal(entry['source_'+key], relative, 'Source map file path')
            assert (source/relative).read_bytes() == (root/relative).read_bytes(), 'V18 map was regenerated or edited'
            digest = sha(root/relative)
            equal(entry['source_'+key+'_sha256'], digest, 'Source map bytes')
            equal(entry['target_'+key+'_sha256'], digest, 'Copied map bytes')
    return dict(source_world_batch_resolved=str(source), source_plan_sha256=sha(source/'plan.json'),
                source_scene_manifest_sha256=sha(source/'scene_manifest.json'), byte_identical_maps=len(geometries))


def _audit_geometry(job):
    root, geometry, meta, cfg, contract, conditions, modes, score_every = job
    root = Path(root)
    results, records = [], []
    for condition in conditions:
        for mode in modes:
            path = root/geometry['geometry_id']/f'{condition}_mode{mode}.json'
            data = read(path)
            equal(data['metrics']['method'], condition, 'V18 raw condition')
            equal(data['metrics']['mode'], mode, 'V18 raw mode')
            result = verify_episode_v18(data, meta, cfg, contract, score_every)
            results.append({key: value for key, value in result.items() if key != 'events'})
            records.append(dict(file=path.relative_to(root).as_posix(), sha256=sha(path)))
    return geometry, results, records


def verify_root(root, *, workers=1, score_every=1, source_archive=None, world_source_root=None,
                receipt_name='independent_verification.json'):
    root, project = Path(root), Path(__file__).resolve().parents[1]
    plan = read(root/'plan.json')
    equal(plan['revision'], 'connector_closed_loop_v18', 'V18 experiment revision')
    assert plan['split'] in ('development', 'heldout')
    equal(plan['stage'], ('technical_' if plan['technical'] else 'locked_')+plan['split'], 'V18 split/stage')
    equal(plan['common_controller'], dict(v16.COMMON, budget_ms=100), 'Shared task objective and controller')
    equal(plan['connector_budget_ms'], 18., 'Shared connector allocation')
    equal(plan['internal_cutoff_ms'], 92., 'Shared outer-search cutoff')
    equal(plan['primary_transport_ms'], 200, 'Prespecified principal latency')
    assert plan['workers'] == 1 and 1 <= workers <= 8 and score_every >= 1
    geometries = maps.geometry_entries(plan)
    methods, modes, transports = plan['methods'], plan['modes'], plan['transport_ms']
    assert methods and len(methods) == len(set(methods)) and set(methods) <= set(METHODS)
    assert modes and len(modes) == len(set(modes)) and all(mode in range(6) for mode in modes)
    assert transports in ([0], [200])
    equal(plan['supplementary_zero_delay'], transports == [0], 'Separate zero-delay supplement')
    if not plan['technical']:
        indices = (22, 23) if plan['split'] == 'development' else (24, 25)
        assert {(g['family'], g['index']) for g in geometries} == {(family, i) for family in maps.FAMILIES for i in indices}
        assert set(methods) == set(METHODS) and modes == list(range(6)) and transports == [200]
    contract = plan['experiment_contract']
    audit_contract(contract)
    conditions = [f'{method}_d{transports[0]}' for method in methods]
    equal(plan['conditions'], conditions, 'Declared five-arm condition inventory')
    equal(plan['condition_specs'], {condition: dict(connector=method, arm=method, transport_ms=transports[0])
        for condition, method in zip(conditions, methods)}, 'V18 arm bindings')
    expected = len(geometries)*len(methods)*len(modes)
    equal(plan['expected_episodes'], expected, 'V18 episode denominator')
    equal(plan['matched_tasks'], len(geometries)*len(modes), 'V18 matched task denominator')
    orders = plan['geometry_condition_orders']
    equal([row['geometry_id'] for row in orders], [g['geometry_id'] for g in geometries], 'V18 map execution order')
    assert all(len(row['conditions']) == len(conditions) and set(row['conditions']) == set(conditions) for row in orders)

    manifest = {name.replace('\\', '/'): digest for name, digest in plan['source_sha256'].items()}
    required = physical.REQUIRED_SOURCE | {'experiments/run_connector_loop_v18.py', 'experiments/run_connector_loop_v16.py',
        'ravp/planner_connector_v18.py', 'ravp/planner_connector_v17.py', 'ravp/planner_connector_v16.py',
        'ravp/window_connector_v17.py', 'ravp/window_connector_v16.py', 'ravp/window_view_v16.py',
        'ravp/window_connector_v15.py', 'ravp/window_preimage_v15.py', 'ravp/window_events_v14.py',
        'ravp/planner_window_v14.py', 'ravp/execution_window_v14.py', 'ravp/execution_schedule_v13.py'}
    assert required <= set(manifest), 'V18 runtime manifest omitted a dependency'
    archive = None
    if source_archive is not None:
        with zipfile.ZipFile(source_archive) as source:
            assert set(manifest) <= set(source.namelist())
            archive = {name: source.read(name) for name in manifest}
    for name, expected_hash in manifest.items():
        equal(sha(project/name) if archive is None else hashlib.sha256(archive[name]).hexdigest(), expected_hash, 'Frozen V18 source '+name)
    for module in (v16, v14, physical, scalar, cubic, maps):
        name = Path(module.__file__).resolve().relative_to(project).as_posix()
        if name in manifest:
            equal(sha(module.__file__), manifest[name], 'Loaded independent audit helper '+name)
    runtime = 'ravp/execution_window_v14.py'
    v14.audit_call_source((project/runtime).read_text(encoding='utf8') if archive is None else archive[runtime].decode('utf8'))
    equal(plan['protocol_name'], 'embedded_locked_continuation_protocol', 'Separate V18 locked protocol')
    equal(sha(root/'protocol.md'), plan['protocol_sha256'], 'V18 embedded protocol bytes')
    reuse = audit_reused_worlds(root, plan, project, world_source_root)
    metadata, scene_receipts, attempts = maps.audit_scene_inventory(root, plan, geometries)
    jobs = [(str(root), geometry, metadata[geometry['geometry_id']], plan['config'], contract,
             conditions, modes, score_every) for geometry in geometries]
    if workers == 1:
        batches = [_audit_geometry(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            batches = list(pool.map(_audit_geometry, jobs))
    results, records, expected_rows = [], [], {}
    counts, window_counts, connector_counts = Counter(), Counter(), Counter()
    by_method = {method: Counter() for method in methods}
    for geometry, rows, files in batches:
        for row in rows:
            results.append(row)
            counts.update(row['counts']); window_counts.update(row['window_counts']); connector_counts.update(row['connector_counts'])
            metric = row['metrics']
            by_method[metric['connector']].update(row['connector_counts'])
            key = geometry['family'], geometry['seed'], metric['method'], metric['mode']
            assert key not in expected_rows
            expected_rows[key] = dict(geometry, weight=metadata[geometry['geometry_id']]['weights'][metric['mode']], **metric)
        records.extend(files)
    summary, complete = read(root/'summary.json'), read(root/'complete.json')
    assert summary['status'] == complete['status'] == 'completed'
    assert complete['frozen_sources_unchanged'] is True
    equal(summary['split'], plan['split'], 'Summary split')
    assert summary['episodes'] == complete['episodes'] == len(results) == expected
    keys = [(row['family'], row['seed'], row['method'], row['mode']) for row in summary['rows']]
    assert len(keys) == len(set(keys)) == expected and set(keys) == set(expected_rows)
    for row, key in zip(summary['rows'], keys):
        equal(row, expected_rows[key], 'V18 actual-execution summary row')
    journal = [json.loads(line) for line in (root/'metrics.jsonl').read_text(encoding='utf8').splitlines()]
    expected_files = [f"{row['geometry_id']}/{condition}_mode{mode}.json"
        for row in orders for condition in row['conditions'] for mode in modes]
    equal([row['file'] for row in journal], expected_files, 'Complete prespecified execution journal')
    file_hashes = {row['file']: row['sha256'] for row in records}
    for row in journal:
        equal(row['sha256'], file_hashes[row['file']], 'Per-episode committed raw hash')
        metric = row['metrics']; key = metric['family'], metric['seed'], metric['method'], metric['mode']
        equal(metric, expected_rows[key], 'Committed execution journal metrics')
    checkpoint = read(root/'checkpoint.json')
    equal(checkpoint['completed_files'], [{key: row[key] for key in ('file', 'sha256')} for row in journal], 'Final checkpoint ledger')
    equal(checkpoint['completed_episodes'], expected, 'Final checkpoint denominator')
    report = dict(status='passed', revision=plan['revision'], stage=plan['stage'], split=plan['split'],
        technical=plan['technical'], transport_ms=transports, episodes=expected,
        matched_tasks=plan['matched_tasks'], geometry_count=len(geometries),
        audited_sensor_frames=sum(row['sensor_frames'] for row in results), audited_requests=sum(row['decisions'] for row in results),
        counts=dict(counts), window_counts=dict(window_counts), connector_counts=dict(connector_counts),
        connector_counts_by_arm={method: dict(value) for method, value in by_method.items()},
        all_live_physics_sensor_belief_absolute_task_clocks_and_nominal_scores_recomputed=True,
        original_v16_witness_risk_mode_and_timing_checks_reused=True,
        all_nine_servo_paths_and_nominal_admission_reconstructed=True,
        sustained_deadline_features_and_top_two_rank_independently_checked=True,
        rank_floating_tie_tolerance=2e-7,
        observed_recovery_trigger_rebuilt_from_consecutive_actual_snapshots=True,
        fresh_bank_selected_trajectory_and_historical_seed_retention_separated=True,
        selected_fresh_bank_all_mode_continuous_geometry_checked=True,
        same_input_rank_counters_use_reconstructed_bank_only=True,
        same_input_rank_counter_unit='actual request checkpoint, not independent maps or paired outcomes',
        original_v14_map_bytes_independently_checked=reuse, all_failures_retained=True,
        raw_input_files_modified=False, workers=workers, selected_score_every=score_every,
        frozen_source_hashes_checked=True, source_archive_sha256=sha(source_archive) if archive else None,
        verifier_sha256=sha(__file__), helper_sha256={Path(module.__file__).name: sha(module.__file__)
            for module in (v16, v14, physical, scalar, cubic, maps)},
        scene_generation_attempts=attempts, scene_receipts=scene_receipts, prediction_hashes=records,
        input_receipt_sha256={name: sha(root/name) for name in ('plan.json', 'protocol.md', 'world_reuse_receipt.json',
            'scene_manifest.json', 'summary.json', 'complete.json', 'metrics.jsonl', 'checkpoint.json')})
    assert Path(receipt_name).name == receipt_name and receipt_name.endswith('.json')
    with (root/receipt_name).open('x', encoding='utf8') as stream:
        json.dump(report, stream, indent=2)
    return {key: value for key, value in report.items() if key != 'prediction_hashes'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--score-every', type=int, default=1)
    parser.add_argument('--source-archive')
    parser.add_argument('--world-source-root')
    parser.add_argument('--receipt-name', default='independent_verification.json')
    args = parser.parse_args()
    print(json.dumps(verify_root(args.root, workers=args.workers, score_every=args.score_every,
        source_archive=args.source_archive, world_source_root=args.world_source_root,
        receipt_name=args.receipt_name), indent=2))


if __name__ == '__main__':
    main()
