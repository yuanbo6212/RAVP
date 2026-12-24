"""Offline finite-search reachability of the five common V19 re-loss cases.

All controls begin at the first NEW modeled release. The immutable source
bridge and first pending interval remain unchanged. Search uses the first
request's snapshot support, known pending-state forecast, frozen V6 body-yaw
law, 0.1s five-point sensing and inflated swept admission. It never receives
future actual observations. Actual modes label the previously recorded cases;
every searched path is shared/admitted over all snapshot-supported modes.
This is an offline mechanism diagnostic, not an online controller benchmark.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ravp.scenes_v2 import World
from ravp.windows_v2 import safe_segments, _TARGET_POINTS
from experiments.verify_execution_delay_v12 import dynamics_reference, chord_clearance_reference, pending_reference, same, sha
from experiments import verify_windows_v4 as cubic
from experiments import verify_windows_v2 as scalar


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def world_from(meta):
    values = dict(meta)
    for name in ('initial', 'anchors', 'static', 'weights', 'bus_half'):
        values[name] = np.asarray(values[name], float)
    values['static'] = values['static'].reshape((-1, 2, 3))
    return World(**values)


def secondary_events(data):
    anchor = data['resume']['confirmation_t']
    lost, events = False, []
    for sensor in data['sensors']:
        if sensor['t'] <= anchor+1e-8:
            continue
        status = sensor['tracking']
        if status['lost'] and not lost:
            events.append(dict(first_miss=status['first_miss'], trigger=sensor['t'], deadline=status['deadline']))
        lost = bool(status['lost'] and not sensor['reset_after_recovery'])
    return events


def controls(directions=16):
    return np.array([[0., 0.]]+[[amplitude*math.cos(angle), amplitude*math.sin(angle)]
        for amplitude in (.75, 1.5) for angle in np.arange(directions)*2*math.pi/directions])


def advance_batch(states, acceleration, times, world, weights, dt):
    elapsed = times-times[0]
    result = np.repeat(states[:, None], len(times), axis=1)
    result[:, :, :2] = states[:, None, :2]+elapsed[None, :, None]*states[:, None, 2:4]+.5*elapsed[None, :, None]**2*acceleration[:, None]
    result[:, :, 2:4] = states[:, None, 2:4]+elapsed[None, :, None]*acceleration[:, None]
    target, _ = world.predict(times)
    mean = np.einsum('tkd,k->td', target[:, :, :2], weights)
    limit = .95*math.pi/3*dt
    for j in range(1, len(times)):
        delta = mean[j]-result[:, j, :2]
        bearing = np.arctan2(delta[:, 1], delta[:, 0])
        difference = np.arctan2(np.sin(bearing-result[:, j-1, 4]), np.cos(bearing-result[:, j-1, 4]))
        result[:, j, 4] = np.where(np.linalg.norm(delta, axis=1) < 1e-12,
            result[:, j-1, 4], result[:, j-1, 4]+np.clip(difference, -limit, limit))
    return result


def coast_prediction_misses(states, now, world, modes, weights, dt, offsets):
    steps = [max(1, round(offset/dt)) for offset in offsets if now+offset <= 10.+1e-8]
    if not steps:
        return np.zeros(len(states))
    times = now+np.arange(max(steps)+1)*dt
    coast = advance_batch(states, np.zeros((len(states), 2)), times, world, weights, dt)
    target, bus = world.predict(times[steps])
    detected = world.camera(coast[:, steps, None], target[None, :, modes], bus[None, :, modes])
    return np.einsum('ntk,k->n', ~detected, weights[modes])/len(steps)


def beam_search(start_state, start_t, initial_run, world, mask, *, beam_width=512,
                phase_steps=2, directions=16, forecast_offsets=(.5, 1.), forecast_weight=.25):
    dt = .1
    modes = np.flatnonzero([bool(mask & (1 << k)) for k in range(6)])
    weights = world.weights*np.array([bool(mask & (1 << k)) for k in range(6)])
    weights /= weights.sum()
    bank = controls(directions)
    paths = np.asarray(start_state, float)[None, None]
    runs = np.asarray(initial_run, int)[None]
    missed = np.zeros_like(runs)
    maximum = runs.copy()
    actions = np.empty((1, 0, 2))
    energy, length = np.zeros(1), np.zeros(1)
    now, work, frontier = start_t, defaultdict(int), []
    while now < 10.-1e-8:
        nsteps = min(phase_steps, round((10.-now)/dt))
        ids = np.repeat(np.arange(len(paths)), len(bank))
        acceleration = np.tile(bank, (len(paths), 1))
        origin = paths[ids, -1]
        times = now+np.arange(nsteps+1)*dt
        segment = advance_batch(origin, acceleration, times, world, weights, dt)
        work['proposed_phases'] += len(segment)
        keep = np.linalg.norm(segment[:, :, 2:4], axis=2).max(axis=1) <= 3.+1e-9
        ids, acceleration, segment = ids[keep], acceleration[keep], segment[keep]
        if not len(ids):
            return None, dict(work), frontier
        _, buses = world.predict(times)
        safe = safe_segments(segment[:, None], buses[:, modes].transpose(1, 0, 2, 3)[None],
            world.static, world.bus_half, altitude=world.altitude,
            margin=.35+(1.5+world.bus_amax)*dt**2/8).all(axis=1)
        work['phase_mode_sweeps'] += int(len(segment)*len(modes))
        ids, acceleration, segment = ids[safe], acceleration[safe], segment[safe]
        if not len(ids):
            return None, dict(work), frontier
        target, buses = world.predict(times[1:])
        detected = world.camera(segment[:, 1:, None], target[None, :, modes], buses[None, :, modes])
        next_runs, next_missed, next_max = runs[ids].copy(), missed[ids].copy(), maximum[ids].copy()
        valid = np.ones(len(ids), bool)
        for j in range(nsteps):
            next_runs = np.where(detected[:, j], 0, next_runs+1)
            next_missed += ~detected[:, j]
            next_max = np.maximum(next_max, next_runs)
            valid &= (next_runs < 3).all(axis=1)
            frontier.append(dict(t=float(times[j+1]), safe_phase_candidates=len(ids),
                no_three_miss_candidates=int(valid.sum())))
        work['camera_poses'] += int(detected.size)
        ids, acceleration, segment = ids[valid], acceleration[valid], segment[valid]
        next_runs, next_missed, next_max = next_runs[valid], next_missed[valid], next_max[valid]
        if not len(ids):
            return None, dict(work), frontier
        phase_energy = np.square(acceleration).sum(axis=1)*nsteps*dt
        phase_length = np.linalg.norm(np.diff(segment[:, :, :2], axis=1), axis=2).sum(axis=1)
        next_energy, next_length = energy[ids]+phase_energy, length[ids]+phase_length
        future = coast_prediction_misses(segment[:, -1], times[-1], world, modes, weights, dt, forecast_offsets)
        score = next_missed @ weights[modes]+forecast_weight*future+.001*next_length+.0001*next_energy
        order = np.lexsort((np.arange(len(ids)), score))
        # Preserve distinct physical states instead of keeping hundreds of
        # nearly identical low-motion paths with the same current visibility.
        terminal = segment[order, -1]
        bins = np.column_stack((np.rint(terminal[:, :2]/.12), np.rint(terminal[:, 2:4]/.18),
            np.rint(terminal[:, 4]/.12), next_runs[order])).astype(np.int64)
        _, first = np.unique(bins, axis=0, return_index=True)
        selected = order[np.sort(first)[:beam_width]]
        paths = np.concatenate((paths[ids[selected]], segment[selected, 1:]), axis=1)
        actions = np.concatenate((actions[ids[selected]], acceleration[selected, None]), axis=1)
        runs, missed, maximum = next_runs[selected], next_missed[selected], next_max[selected]
        energy, length = next_energy[selected], next_length[selected]
        now = float(times[-1])
        work['beam_states_kept'] += len(paths)
    eligible = np.flatnonzero((runs == 0).all(axis=1))
    if not len(eligible):
        return None, dict(work), frontier
    best = min(eligible, key=lambda index: (float(missed[index] @ weights[modes]), float(length[index]), float(energy[index])))
    return dict(states=paths[best], phase_acceleration=actions[best], max_miss_runs=maximum[best],
        missed_samples=missed[best], energy=float(energy[best]), path_m=float(length[best])), dict(work), frontier


def clearance_slack(states, times, world, mask):
    modes = np.flatnonzero([bool(mask & (1 << k)) for k in range(6)])
    _, bus = world.predict(times)
    def admitted(extra):
        return bool(safe_segments(states[None, None], bus[:, modes].transpose(1, 0, 2, 3)[None],
            world.static, world.bus_half, altitude=world.altitude,
            margin=.35+(1.5+world.bus_amax)*.1**2/8+extra).all())
    assert admitted(0.)
    lower, upper = 0., 2.
    for _ in range(18):
        middle = .5*(lower+upper)
        if admitted(middle): lower = middle
        else: upper = middle
    return lower


def verify_witness(witness, start_t, world, meta, mask, initial_run):
    states = np.asarray(witness['states']); times = start_t+np.arange(len(states))*.1
    modes = np.flatnonzero([bool(mask & (1 << k)) for k in range(6)])
    runs, maximum = np.asarray(initial_run).copy(), np.asarray(initial_run).copy()
    detected = []
    weights = np.array([weight if mask & (1 << k) else 0. for k, weight in enumerate(meta['weights'])])
    weights /= weights.sum()
    for j in range(1, len(states)):
        row = []
        target, buses, _ = scalar.predict_world_scalar(meta, float(times[j]))
        mean = np.asarray(target)[:, :2].T @ weights
        delta = mean-states[j, :2]
        expected_yaw = states[j-1, 4]
        if np.linalg.norm(delta) >= 1e-12:
            bearing = math.atan2(delta[1], delta[0])
            difference = math.atan2(math.sin(bearing-expected_yaw), math.cos(bearing-expected_yaw))
            expected_yaw += max(-.95*math.pi/3*.1, min(.95*math.pi/3*.1, difference))
        same(states[j, 4], expected_yaw, 'Independent frozen V6 shared body-yaw policy')
        for mode in modes:
            row.append(scalar.visible_scalar(states[j], target[mode], meta['static'], [buses[mode]], meta['bus_half'], meta['altitude']))
        runs = np.where(row, 0, runs+1); maximum = np.maximum(maximum, runs)
        assert (runs < 3).all()
        detected.append(row)
        assert dynamics_reference(states[j-1], states[j], .1)['valid']
        for mode in modes:
            assert chord_clearance_reference(meta, {'margin': .35}, states[j-1], states[j], times[j-1], times[j], int(mode))
        cubic.audit_committed_cubic_safety(meta, {'margin': .35}, states[j-1], states[j], times[j-1], times[j], mask)
    assert (runs == 0).all() and abs(times[-1]-10.) < 1e-8
    return dict(independent_scalar_and_continuous_checks_passed=True,
        detections=detected, maximum_miss_samples=maximum.tolist(),
        swept_admission_slack_m=clearance_slack(states, times, world, mask),
        minimum_speed_slack_mps=3.-float(np.linalg.norm(states[:, 2:4], axis=1).max()),
        minimum_acceleration_slack_mps2=1.5-float(np.linalg.norm(np.diff(states[:, 2:4], axis=0), axis=1).max()/.1),
        minimum_yaw_rate_slack_radps=math.pi/3-float(np.abs(np.diff(states[:, 4])).max()/.1))


def run(root, out):
    root, out = Path(root), Path(out)
    plan = read(root/'plan.json'); cfg = plan['config']
    assert plan['work_quota'] == 24
    grouped = defaultdict(list)
    checkpoint_lookup = {row['checkpoint_id']: row for row in plan['checkpoints']}
    for record in plan['episode_files']:
        data = read(root/record['file'])
        events = secondary_events(data)
        if events:
            grouped[record['checkpoint_id']].append((record, data, events))
    cases = [(identity, rows) for identity, rows in grouped.items()
             if len(rows) == 3 and {row[0]['method'] for row in rows} == {'dense', 'interval_view', 'continuation_full'}]
    assert len(cases) == 5
    output = []
    for identity, rows in cases:
        record, data, events = next(row for row in rows if row[0]['method'] == 'dense')
        entry = checkpoint_lookup[identity]; meta = read(root/entry['world_file']); world = world_from(meta)
        first = data['decisions'][data['resume']['inherited_requests']]
        start_t, state, mask = first['planned_t'], np.asarray(first['planned_state'], float), first['mask']
        assert abs(start_t-first['release_t']) < 1e-8
        same(state, first['release_state'], 'Predicted state equals first actual release before any new command')
        for _, other, _ in rows:
            request = other['decisions'][other['resume']['inherited_requests']]
            same(request['release_state'], state, 'All arms share first controllable physical state')
            assert request['mask'] == mask and request['release_t'] == first['release_t']
        modes = np.flatnonzero([bool(mask & (1 << k)) for k in range(6)])
        snapshot_run = 0
        for sensor in data['sensors']:
            if sensor['t'] > first['t']+1e-8: break
            snapshot_run = 0 if sensor['target_detection'] else snapshot_run+1
        known_pending = pending_reference(first['pending_buffer'], round(first['pending_start_t']/.1),
            round(first['t']/.1), first['reserved_steps'], .1)
        same(known_pending, first['waiting_states'], 'First wait uses only previously issued controls')
        same(known_pending[-1], state, 'First controllable state is predicted before wait observations')
        pending_times = first['t']+np.arange(1, len(known_pending))*.1
        target, buses = world.predict(pending_times)
        predicted = world.camera(known_pending[1:, None], target[:, modes], buses[:, modes])
        initial_runs = np.full(len(modes), snapshot_run, int)
        for detection in predicted:
            initial_runs = np.where(detection, 0, initial_runs+1)
        actual_run, prefix_max = 0, 0
        for sensor in data['sensors']:
            if sensor['t'] <= data['resume']['confirmation_t']+1e-8: continue
            if sensor['t'] > start_t+1e-8: break
            actual_run = 0 if sensor['target_detection'] else actual_run+1
            prefix_max = max(prefix_max, actual_run)
        # All five snapshots already identify one mode; no unseen hypothesis
        # is dropped or chosen using the actual future world label.
        assert len(modes) == 1 and int(modes[0]) == entry['source_mode']
        assert initial_runs[0] == actual_run, 'Predicted immutable prefix agrees with actual reference; observations do not initialize search'
        item = dict(checkpoint_id=identity, source_files=[dict(file=row[0]['file'], sha256=sha(root/row[0]['file'])) for row in rows],
            source_world_sha256=sha(root/entry['world_file']), initial_snapshot_t=first['t'],
            first_controllable_t=start_t, initial_state=state.tolist(), snapshot_mask=mask,
            supported_modes=modes.tolist(), baseline_secondary_events=events,
            baseline_first_miss_lead_s=events[0]['first_miss']-start_t,
            immutable_prefix_max_miss_samples=prefix_max, all_active_modes_shared=True,
            initial_raw_miss_count_from_snapshot_and_pending_prediction=initial_runs.tolist(),
            oracle_mode_selection=False, searches=[])
        if prefix_max >= 3:
            item.update(found_avoidance_witness=False,
                conclusion='The third immutable waiting miss occurs no later than the first new control release; this secondary-loss event cannot be prevented by any post-release action.',
                causally_unavoidable_before_control=True)
            output.append(item); print(json.dumps(dict(case=identity, conclusion=item['conclusion'])), flush=True); continue
        schedules = [dict(beam_width=512, phase_steps=2, directions=16, forecast_offsets=(.5, 1.), forecast_weight=.25),
                     dict(beam_width=1024, phase_steps=1, directions=16, forecast_offsets=(.3, .6, 1.), forecast_weight=.5)]
        found = None
        for settings in schedules:
            began = time.perf_counter()
            witness, work, frontier = beam_search(state, start_t, initial_runs, world, mask, **settings)
            item['searches'].append(dict(settings=settings, elapsed_s=time.perf_counter()-began,
                work=work, frontier=frontier, found=witness is not None))
            print(json.dumps(dict(case=identity, settings=settings, work=work, found=witness is not None)), flush=True)
            if witness is not None:
                found = witness; break
        item['found_avoidance_witness'] = found is not None
        if found is None:
            item['conclusion'] = 'No full-task no-three-miss path found in the declared finite beam/control searches; no global infeasibility claim.'
        else:
            audit = verify_witness(found, start_t, world, meta, mask, initial_runs)
            before = round((events[0]['first_miss']-start_t)/.1)
            coast = state[:2]+before*.1*state[2:4]
            audit['pre_baseline_loss_deviation_from_coast_m'] = float(np.linalg.norm(found['states'][before, :2]-coast))
            audit['acceleration_only_position_radius_at_baseline_loss_m'] = .5*1.5*(before*.1)**2
            earlier = max(0, before-1)
            earlier_coast = state[:2]+earlier*.1*state[2:4]
            audit['strictly_before_baseline_first_miss_t'] = start_t+earlier*.1
            audit['strictly_before_baseline_first_miss_deviation_from_coast_m'] = float(np.linalg.norm(found['states'][earlier, :2]-earlier_coast))
            audit['strictly_before_baseline_first_miss_position_radius_m'] = .5*1.5*(earlier*.1)**2
            original = next(sensor['state'] for sensor in data['sensors'] if abs(sensor['t']-events[0]['first_miss']) < 1e-8)
            audit['at_baseline_first_miss_deviation_from_recorded_path_m'] = float(np.linalg.norm(found['states'][before, :2]-np.asarray(original)[:2]))
            found['times_absolute'] = start_t+np.arange(len(found['states']))*.1
            found['interval_acceleration'] = np.diff(found['states'][:, 2:4], axis=0)/.1
            item.update(witness={key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in found.items()},
                witness_audit=audit, conclusion='A shared snapshot-supported open-loop path avoids every future three-miss trigger and ends confirmed at the original task endpoint.')
        output.append(item)
    report = dict(schema='offline_reloss_reachability_v20', source_root=str(root), performance_experiment=False,
        scenario='Synthetic fixed-height civilian geometry simulator', source_plan_sha256=sha(root/'plan.json'),
        script_sha256=sha(__file__), cases=len(output), found_avoidance_witnesses=sum(row['found_avoidance_witness'] for row in output),
        causally_unavoidable_before_first_release=sum(row.get('causally_unavoidable_before_control', False) for row in output),
        sensing_dt=.1, vmax=3., amax=1.5, yaw_rate=math.pi/3, body_yaw_policy='frozen V6 weighted-mean tracking',
        scope='Finite full-horizon beam search with shared snapshot support; no wall cutoff. No future actual observation enters control generation.',
        results=output)
    with out.open('x', encoding='utf8') as stream: json.dump(report, stream, indent=2, allow_nan=False)
    return {key: value for key, value in report.items() if key != 'results'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='results/recovery_resume_v19_server/recovery_resume_v19_quota24')
    parser.add_argument('--out', default='results/reachability_reloss_v20.json')
    args = parser.parse_args(); print(json.dumps(run(args.root, args.out), indent=2))


if __name__ == '__main__': main()
