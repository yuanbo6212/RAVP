"""V13: retain command coverage for the next pending solver interval.

The controller sees only the request snapshot. The environment processes the
pending commands and observations after decide returns, without exposing those
observations to that completed solve. All releases use the next 100 ms tick.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import math
import time

import numpy as np

from ravp.dynamics_v2 import DynamicsConfig
from ravp.planner_v2 import Tracking, mask_update
from ravp.windows_v2 import safe_segments


DELAYS_MS = (0, 100, 200, 400)
ARMS = ('stale', 'compensated')


def release_steps(milliseconds, dt=.1):
    if not math.isfinite(milliseconds) or milliseconds < 0:
        raise ValueError('Latency must be finite and nonnegative')
    return max(1, int(math.ceil(milliseconds/(1000*dt)-1e-10)))


def replay(template, actual, dt=.1):
    """Re-anchor the same continuous acceleration and yaw-rate command."""
    template = np.asarray(template, float)
    actual = np.asarray(actual, float)
    if template.ndim != 2 or template.shape[1] != 5 or not len(template):
        raise ValueError('Expected nonempty template (T,5)')
    tau = np.arange(len(template))*dt
    output = template.copy()
    dp, dv = actual[:2]-template[0, :2], actual[2:4]-template[0, 2:4]
    output[:, :2] += dp+tau[:, None]*dv
    output[:, 2:4] += dv
    output[:, 4] += actual[4]-template[0, 4]
    output[0] = actual
    return output


def buffer_slice(buffer, start_tick, tick, steps, dt=.1):
    """Read an already issued command; coast after its recorded end."""
    offset = tick-start_tick
    if offset < 0:
        raise ValueError('Command buffer queried before release')
    buffer = np.asarray(buffer, float)
    end = offset+steps
    if end < len(buffer):
        return buffer[offset:end+1].copy()
    extra = end+1-len(buffer)
    tau = np.arange(1, extra+1)*dt
    pad = np.repeat(buffer[-1:], extra, axis=0)
    pad[:, :2] += tau[:, None]*pad[:, 2:4]
    return np.vstack((buffer, pad))[offset:end+1].copy()


def nominal_template(record, info, weights):
    policy = info.get('evaluated_policy')
    if policy is None:
        return np.asarray(record['states'], float).copy(), None
    branches = policy['branches']
    mass = lambda m: sum(weights[k] for k in range(len(weights)) if m & (1 << k))
    branch = min(branches, key=lambda b: (-mass(b['mask']), b['mask']))
    full = np.vstack((record['states'], np.asarray(branch['states'])[1:]))
    return full, dict(mask=int(policy['root_mask']), tail_id=int(branch['tail_id']),
                     anchor=branch['anchor'], nominal_branch_mask=int(branch['mask']))


def interval_dynamics(states, dt=.1, cfg=None):
    """Cubic Hermite continuous speed/acceleration and affine yaw bounds."""
    cfg = cfg or DynamicsConfig(dt=dt)
    a, b = np.asarray(states, float)
    p0, p1, v0, v1 = a[:2], b[:2], a[2:4], b[2:4]
    c2 = 3*(p1-p0)-dt*(2*v0+v1)
    c3 = -2*(p1-p0)+dt*(v0+v1)
    A, B, C = v0, 2*c2/dt, 3*c3/dt
    poly = [2*np.dot(C,C), 3*np.dot(B,C), np.dot(B,B)+2*np.dot(A,C), np.dot(A,B)]
    nz = np.flatnonzero(poly)
    roots = np.roots(np.asarray(poly)[nz[0]:]) if len(nz) else []
    us = [0., 1.]+[min(1., max(0., float(r.real))) for r in roots
        if abs(r.imag) < 1e-8 and -1e-10 <= r.real <= 1+1e-10]
    speed = max(float(np.linalg.norm(A+B*u+C*u*u)) for u in us)
    accel = max(float(np.linalg.norm(B/dt)), float(np.linalg.norm((B+2*C)/dt)))
    yaw = float(abs(b[4]-a[4])/dt)
    return dict(valid=bool(speed <= cfg.vmax+1e-8 and accel <= cfg.amax+1e-8
                          and yaw <= cfg.yaw_rate+1e-8),
                max_speed=speed, max_accel=accel, max_yaw_rate=yaw)


def episode(planner, arm, transport_ms, mode, *, clock=time.perf_counter):
    if arm not in ARMS or transport_ms not in DELAYS_MS:
        raise ValueError('Unknown delay condition')
    planner.reset_episode()
    w, c = planner.w, planner.c
    d = planner.d
    total_ticks = int(round(c.episode_s/c.dt))
    prefix_steps = int(round(c.prefix_s/c.dt))
    state = w.initial.copy()
    status = Tracking()
    mask, tick, buffer_start = 63, 0, 0
    buffer = state[None].copy()
    tokens, _, _ = w.observation_tokens(buffer, np.array([0.]))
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
            _, buses = w.predict(np.array([tick*c.dt, now]))
            inflation = (d.amax+w.bus_amax)*c.dt*c.dt/8
            safe = bool(safe_segments(segment, buses[:, mode], w.static, w.bus_half,
                altitude=w.altitude, margin=c.margin+inflation))
            tokens, detect, busdetect = w.observation_tokens(nextstate[None], np.array([now]))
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
        reserved = release_steps(100+transport_ms, c.dt)
        pending_forecast = buffer_slice(buffer, buffer_start, tick, reserved, c.dt)
        solve_tick = tick+reserved if arm == 'compensated' else tick
        solve_state = pending_forecast[-1].copy() if arm == 'compensated' else state.copy()
        solver_status = Tracking(**snapshot_status)
        solver_status.raw_miss_count = run
        solver_status.raw_miss_age = run*c.dt
        error = None
        try:
            record, info = planner.decide('window_100', solve_tick*c.dt,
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
            history_key=snapshot_history, arm=arm, transport_ms=transport_ms,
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
