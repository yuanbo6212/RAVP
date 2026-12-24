"""Compensated V13 scheduling with causal per-mode pending-task prediction.

The real environment alone consumes ``mode``. Pending predictions use every
currently possible mode and never alter the actual sensor posterior mask.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import time

import numpy as np

from ravp.planner_v2 import Tracking, mask_update
from ravp.windows_v2 import safe_segments
from ravp.execution_schedule_v13 import (
    DELAYS_MS, release_steps, replay, buffer_slice, nominal_template, interval_dynamics,
)


def predict_wait_tracking(world, cfg, pending_states, start_t, mask, snapshot_status, raw_misses):
    """Propagate six hypothetical automata on known pending controls.

    No actual-mode argument or future measured observation enters this helper.
    Modes outside the snapshot mask remain unpropagated snapshot copies.
    """
    states = np.asarray(pending_states, dtype=float)
    if states.ndim != 2 or states.shape[1] != 5 or len(states) < 2:
        raise ValueError('Pending states must contain at least one future sensing interval')
    if not isinstance(mask, (int, np.integer)) or mask <= 0 or mask >> 6:
        raise ValueError('Require a nonempty six-mode snapshot mask')
    times = float(start_t)+np.arange(1, len(states))*cfg.dt
    _, detection, _ = world.observation_tokens(states[1:], times)
    if np.asarray(detection).shape != (len(states)-1, 6):
        raise ValueError('World must provide six hypothetical detection sequences')
    original = asdict(snapshot_status) if isinstance(snapshot_status, Tracking) else dict(snapshot_status)
    predicted, counts = [], []
    for hypothesis in range(6):
        status = Tracking(**original)
        run = int(raw_misses)
        if mask & (1 << hypothesis):
            for sample, now in enumerate(times):
                seen = bool(detection[sample, hypothesis])
                status.update(seen, float(now), cfg)
                run = 0 if seen else run+1
                if status.recovered:
                    status = Tracking()
        status.raw_miss_count = run
        status.raw_miss_age = run*cfg.dt
        predicted.append(status)
        counts.append(run)
    return tuple(predicted), dict(planned_mode_tracking=[asdict(status) for status in predicted],
        planned_mode_raw_miss_count=counts,
        planned_mode_raw_miss_age=[run*cfg.dt for run in counts],
        wait_prediction_steps=len(states)-1, wait_prediction_mask=int(mask),
        wait_prediction_times=times.tolist(), wait_prediction_detections=np.asarray(detection, bool).tolist())


def episode(planner, ordering, transport_ms, mode, *, clock=time.perf_counter,
            measured_observation=None, execution_world=None, forecast_update=None, reject_invalid_late=False):
    if ordering not in ('window_100', 'visibility_100') or transport_ms not in DELAYS_MS:
        raise ValueError('Unknown ordering or delay condition')
    arm = 'compensated'
    planner.reset_episode()
    w, c = planner.w, planner.c
    physical = w if execution_world is None else execution_world
    observe = physical.observation_tokens if measured_observation is None else measured_observation
    d = planner.d
    total_ticks = int(round(c.episode_s/c.dt))
    prefix_steps = int(round(c.prefix_s/c.dt))
    state = physical.initial.copy()
    status = Tracking()
    mask, tick, buffer_start = 63, 0, 0
    buffer = state[None].copy()
    tokens, _, _ = observe(buffer, np.array([0.]))
    mask = mask_update(tokens, mask, mode)
    history = hashlib.sha256(repr(tokens[mode]).encode()).hexdigest()
    sensors, decisions, events = [], [], []
    path, run, maxrun, failure = 0., 0, 0, None

    def advance(states, phase, request_id):
        nonlocal state, tick, status, mask, history, run, maxrun, path, failure
        for nextstate in states[1:]:
            if tick >= total_ticks or status.failed or failure:
                break
            now = (tick+1)*c.dt
            segment = np.asarray([state, nextstate])
            dynamics = interval_dynamics(segment, c.dt, d)
            _, buses = physical.predict(np.array([tick*c.dt, now]))
            inflation = (d.amax+physical.bus_amax)*c.dt*c.dt/8
            safe = bool(safe_segments(segment, buses[:, mode], physical.static, physical.bus_half,
                altitude=physical.altitude, margin=c.margin+inflation))
            tokens, detect, busdetect = observe(nextstate[None], np.array([now]))
            current = [z[0] for z in tokens]
            oldmask = mask
            mask = mask_update(current, mask, mode)
            if not mask & (1 << mode):
                raise RuntimeError('Actual mode excluded by sensor update')
            seen = bool(detect[0, mode])
            status.update(seen, now, c)
            run = 0 if seen else run+1
            maxrun = max(maxrun, run)
            path += float(np.linalg.norm(nextstate[:2]-state[:2]))
            history = hashlib.sha256((history+repr((now, request_id, phase, current[mode]))).encode()).hexdigest()
            sensors.append(dict(t=now, state=nextstate.copy(), phase=phase, request_id=request_id,
                target_detection=seen, observation=current[mode], bus_detection=bool(busdetect[0, mode]),
                mask_before=oldmask, mask_after=mask, tracking=asdict(status), history_key=history,
                safe=safe, dynamics=dynamics, reset_after_recovery=bool(status.recovered)))
            state = nextstate.copy()
            tick += 1
            if status.recovered:
                events.append(dict(first_miss=status.first_miss, trigger=status.loss_trigger,
                    deadline=status.deadline, recovered_at=now, recovery_time_s=now-status.first_miss))
                status = Tracking()
            if not safe:
                failure = 'clearance_violation'
            elif not dynamics['valid']:
                failure = 'dynamics_violation'

    while tick < total_ticks and not status.failed and not failure:
        request_id = len(decisions)
        snapshot_tick, snapshot_state, snapshot_mask = tick, state.copy(), mask
        snapshot_status = asdict(status)
        snapshot_history = history
        started = clock()
        start_request_budget = getattr(planner, 'start_request_budget', None)
        if start_request_budget is not None:
            start_request_budget(started)
        if forecast_update is not None:
            forecast_update(snapshot_tick*c.dt)
        reserved = release_steps(100+transport_ms, c.dt)
        pending_forecast = buffer_slice(buffer, buffer_start, tick, reserved, c.dt)
        solve_tick = tick+reserved
        solve_state = pending_forecast[-1].copy()
        solver_status = Tracking(**snapshot_status)
        solver_status.raw_miss_count = run
        solver_status.raw_miss_age = run*c.dt
        wait_log = dict(planned_mode_tracking=None, planned_mode_raw_miss_count=None,
            planned_mode_raw_miss_age=None, wait_prediction_steps=0, wait_prediction_mask=snapshot_mask,
            wait_prediction_times=[], wait_prediction_detections=[])
        planner.wait_tracking = None
        if getattr(planner, 'propagate_wait', False):
            planner.wait_tracking, wait_log = predict_wait_tracking(w, c, pending_forecast,
                snapshot_tick*c.dt, snapshot_mask, snapshot_status, run)
        prepare_wait = getattr(planner, 'prepare_wait_scenarios', None)
        if prepare_wait is not None:
            prepare_wait(pending_forecast, snapshot_tick*c.dt, snapshot_mask, snapshot_status, run)
        error = None
        try:
            record, info = planner.decide(ordering, solve_tick*c.dt,
                solve_state, snapshot_mask, solver_status)
            template, branch = nominal_template(record, info, w.weights)
        except (RuntimeError, ValueError) as exc:
            error = str(exc)
            record, info, template, branch = None, {}, None, None
        elapsed_ms = (clock()-started)*1000
        wait_steps = release_steps(elapsed_ms+transport_ms, c.dt)
        release_tick = tick+wait_steps
        waiting_states = buffer_slice(buffer, buffer_start, tick, wait_steps, c.dt)
        decision = dict(request_id=request_id, t=snapshot_tick*c.dt,
            state=snapshot_state, mask=snapshot_mask, tracking=snapshot_status,
            history_key=snapshot_history, arm=arm, ordering=ordering, transport_ms=transport_ms,
            **wait_log,
            selected_window_diagnostics={key: info.get(key) for key in (
                'protected_modes', 'protection_rejections', 'retention_kept',
                'predicted_failure_probability', 'predicted_recovery_times')},
            reserved_steps=reserved, planned_t=solve_tick*c.dt, planned_state=solve_state,
            planned_tracking=snapshot_status, external_total_ms=elapsed_ms,
            continuous_arrival_t=snapshot_tick*c.dt+(elapsed_ms+transport_ms)/1000,
            release_t=release_tick*c.dt, wait_steps=wait_steps,
            quantization_ms=wait_steps*c.dt*1000-elapsed_ms-transport_ms,
            pending_start_t=buffer_start*c.dt, pending_buffer=buffer.copy(),
            waiting_states=waiting_states, info=info, solver_error=error,
            template_states=template, selected_branch=branch,
            execution_states=None, release_state=None, release_mask=None)
        decisions.append(decision)
        advance(waiting_states, 'waiting', request_id)
        if tick >= total_ticks or status.failed or failure:
            break
        if error:
            failure = 'planner_error: '+error
            break
        applied = replay(template, state, c.dt)
        if reject_invalid_late and wait_steps > reserved:
            arrived = clock()
            admissible = all(interval_dynamics(applied[j:j+2], c.dt, d)['valid']
                             for j in range(len(applied)-1))
            decision.update(release_guard_wall_ms=(clock()-arrived)*1000, release_guard_rejected=not admissible)
            if not admissible:
                # The acknowledged buffer remains active while the next request
                # starts from the state actually reached at packet arrival.
                decision.update(rejected_template_state=state.copy(), release_mask=mask)
                continue
        decision.update(release_state=state.copy(), release_mask=mask,
            execution_states=applied, release_tracking=asdict(status))
        buffer, buffer_start = applied, tick
        # Apply the same nominal continuation rule to the physically issued
        # controls in both arms. Re-anchoring changes neither a(t) nor yaw rate.
        planner.memory.reset()
        planner.nominal_branch_mask = None
        planner.nominal_branch_probability = None
        seed_dynamic = bool(branch is not None and all(
            interval_dynamics(applied[j:j+2], c.dt, d)['valid']
            for j in range(len(applied)-1)))
        decision['issued_seed_dynamics_valid'] = seed_dynamic
        if seed_dynamic and len(applied)-prefix_steps >= 2:
            policy = dict(creation_t=tick*c.dt, start_t=(tick+prefix_steps)*c.dt,
                end_t=(tick+len(applied)-1)*c.dt, root_mask=snapshot_mask,
                source_deadline=snapshot_status['deadline'],
                branches=[dict(mask=snapshot_mask, states=applied[prefix_steps:],
                    tail_id=branch['tail_id'], anchor=branch['anchor'])])
            planner.prime_policy('window_100', policy)
        # Start the next request before the issued buffer's checked prefix
        # expires. Complete policies still execute the original .5 seconds.
        committed_steps = min(prefix_steps, max(0, len(applied)-1-reserved))
        decision['committed_steps'] = committed_steps
        decision['pending_coverage_steps'] = len(applied)-1-committed_steps
        advance(buffer_slice(buffer, buffer_start, tick, committed_steps, c.dt), 'committed', request_id)

    success = failure is None and not status.failed and not status.lost and status.misses == 0
    latencies = [x['external_total_ms'] for x in decisions]
    return dict(metrics=dict(method=f'{arm}_d{transport_ms}', arm=arm, transport_ms=transport_ms,
        mode=mode, mission_success=bool(success), end_time=tick*c.dt, path_m=path,
        max_no_detection_s=maxrun*c.dt, visible_fraction=sum(s['target_detection'] for s in sensors)/max(1,len(sensors)),
        lost=bool(status.lost or events), recovered=bool(events), recovery_events=len(events),
        deadline_failed=bool(status.failed), execution_failure=failure,
        clearance_violations=sum(not s['safe'] for s in sensors),
        dynamics_violations=sum(not s['dynamics']['valid'] for s in sensors),
        planning_calls=len(decisions), external_p95_ms=float(np.percentile(latencies,95)) if latencies else None,
        waiting_sensor_steps=sum(s['phase']=='waiting' for s in sensors),
        late_releases=sum(x['wait_steps']>x['reserved_steps'] for x in decisions)),
        decisions=decisions, sensors=sensors, recovery_events=events, final_tracking=asdict(status))
