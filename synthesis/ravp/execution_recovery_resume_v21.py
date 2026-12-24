"""V19 physical and timing loop with an earlier, pre-confirmation anchor.

The historical commit and waiting transaction are replayed exactly as in V19.
The tracking automaton is restored without a synthetic confirmation event.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib
import time

import numpy as np

from ravp.execution_schedule_v13 import buffer_slice, interval_dynamics, nominal_template, release_steps, replay
from ravp.execution_window_v14 import predict_wait_tracking
from ravp.planner_recovery_resume_v19 import COMPUTE_SLOT_MS, TRANSPORT_MS
from ravp.planner_recovery_resume_v20 import Planner as V20Planner
from ravp.planner_recovery_resume_v21 import METHOD, WORK_QUOTA, Planner as V21Planner
from ravp.planner_v2 import Tracking, mask_update
from ravp.windows_v2 import safe_segments


def resume_episode(world,cfg,method,checkpoint,*,work_quota=WORK_QUOTA):
    """Finish the issued transaction at the fork, then replan at a shared clock."""
    planner_type = V21Planner if method==METHOD else V20Planner
    planner = planner_type(world,cfg,connector=method,work_quota=work_quota)
    planner.reset_episode()
    c,d,w = cfg,planner.d,world
    mode = int(checkpoint['source_mode'])
    total_ticks = round(c.episode_s/c.dt)
    prefix_steps = round(c.prefix_s/c.dt)
    reserved = release_steps(COMPUTE_SLOT_MS+TRANSPORT_MS,c.dt)
    anchor_t = float(checkpoint['anchor_t'])
    tick = round(anchor_t/c.dt)
    source_index = checkpoint['anchor_sensor_index']
    source_request = checkpoint['request_id']
    source_phase = checkpoint['phase']
    sensors = deepcopy(checkpoint['prefix_sensors'])
    decisions = deepcopy(checkpoint['prefix_decisions'])
    if len(sensors)!=source_index+1 or len(sensors)!=tick or len(decisions)!=source_request+1:
        raise ValueError('Checkpoint must stop at its pre-confirmation sensor and inherited request')
    last = sensors[-1]
    if (last['t']!=anchor_t or last['phase']!=source_phase or last['request_id']!=source_request
            or decisions[-1]['request_id']!=source_request or any(s['reset_after_recovery'] for s in sensors)):
        raise ValueError('Checkpoint must precede the first actual recovery')
    if checkpoint['tracking']!=last['tracking']:
        raise ValueError('Checkpoint must preserve its actual tracking automaton')
    state = np.asarray(checkpoint['state'],float).copy()
    mask,history = int(checkpoint['mask']),checkpoint['history_key']
    if not np.array_equal(state,last['state']) or mask!=last['mask_after'] or history!=last['history_key']:
        raise ValueError('Checkpoint state, mask and history must match its sensor')
    status = Tracking(**checkpoint['tracking'])
    observe_recovery = getattr(planner,'observe_actual_recovery',None)
    predict_confirmation = getattr(planner,'predict_pending_confirmation',None)
    path = float(np.linalg.norm(np.diff(np.asarray([w.initial,*[s['state'] for s in sensors]])[:,:2],axis=0),axis=1).sum())
    run = maxrun = 0
    for sample in sensors:
        run = 0 if sample['target_detection'] else run+1
        maxrun = max(maxrun,run)
    if run!=checkpoint['raw_miss_count']:
        raise ValueError('Checkpoint raw miss count differs from inherited observations')
    events = []
    failure = None
    buffer = None
    buffer_start = 0

    def advance(states,phase,request_id):
        nonlocal state,tick,status,mask,history,run,maxrun,path,failure
        for nextstate in states[1:]:
            if tick>=total_ticks or status.failed or failure:
                break
            now = (tick+1)*c.dt
            segment = np.asarray([state,nextstate])
            dynamics = interval_dynamics(segment,c.dt,d)
            _,buses = w.predict(np.array([tick*c.dt,now]))
            inflation = (d.amax+w.bus_amax)*c.dt*c.dt/8
            safe = bool(safe_segments(segment,buses[:,mode],w.static,w.bus_half,
                                       altitude=w.altitude,margin=c.margin+inflation))
            tokens,det,busdet = w.observation_tokens(nextstate[None],np.array([now]))
            current = [row[0] for row in tokens]
            oldmask = mask
            mask = mask_update(current,mask,mode)
            if not mask & (1 << mode):
                raise RuntimeError('Actual mode excluded by sensor update')
            seen = bool(det[0,mode])
            status.update(seen,now,c)
            run = 0 if seen else run+1
            maxrun = max(maxrun,run)
            path += float(np.linalg.norm(nextstate[:2]-state[:2]))
            history = hashlib.sha256((history+repr((now,request_id,phase,current[mode]))).encode()).hexdigest()
            sensors.append(dict(t=now,state=nextstate.copy(),phase=phase,request_id=request_id,
                target_detection=seen,observation=current[mode],bus_detection=bool(busdet[0,mode]),
                mask_before=oldmask,mask_after=mask,tracking=asdict(status),history_key=history,
                safe=safe,dynamics=dynamics,reset_after_recovery=bool(status.recovered)))
            state = nextstate.copy()
            tick += 1
            if status.recovered:
                events.append(dict(first_miss=status.first_miss,trigger=status.loss_trigger,deadline=status.deadline,
                                   recovered_at=now,recovery_time_s=now-status.first_miss))
                status = Tracking()
                if observe_recovery is not None:
                    observe_recovery(now)
            if not safe:
                failure = 'clearance_violation'
            elif not dynamics['valid']:
                failure = 'dynamics_violation'

    def prime(decision):
        planner.memory.reset()
        planner.nominal_branch_mask = None
        planner.nominal_branch_probability = None
        branch = decision['selected_branch']
        if decision['issued_seed_dynamics_valid'] and len(buffer)-prefix_steps>=2:
            mask_at_issue = decision['mask']
            policy = dict(creation_t=buffer_start*c.dt,start_t=(buffer_start+prefix_steps)*c.dt,
                end_t=(buffer_start+len(buffer)-1)*c.dt,root_mask=mask_at_issue,
                source_deadline=decision['tracking']['deadline'],branches=[dict(mask=mask_at_issue,
                    states=buffer[prefix_steps:],tail_id=branch['tail_id'],anchor=branch['anchor'])])
            planner.prime_policy('window_100',policy)

    def apply(decision):
        nonlocal buffer,buffer_start,failure
        if tick>=total_ticks or status.failed or failure:
            return
        if decision['solver_error']:
            failure = 'planner_error: '+decision['solver_error']
            return
        buffer = replay(np.asarray(decision['template_states'],float),state,c.dt)
        buffer_start = tick
        branch = decision['selected_branch']
        seed_valid = bool(branch is not None and all(interval_dynamics(buffer[j:j+2],c.dt,d)['valid']
                                                    for j in range(len(buffer)-1)))
        commit = min(prefix_steps,max(0,len(buffer)-1-decision['reserved_steps']))
        decision.update(release_state=state.copy(),release_mask=mask,execution_states=buffer,release_tracking=asdict(status),
                        issued_seed_dynamics_valid=seed_valid,committed_steps=commit,
                        pending_coverage_steps=len(buffer)-1-commit)
        prime(decision)
        advance(buffer_slice(buffer,buffer_start,tick,commit,c.dt),'committed',decision['request_id'])

    issued = decisions[-1]
    if source_phase=='waiting':
        buffer = np.asarray(issued['pending_buffer'],float)
        buffer_start = round(issued['pending_start_t']/c.dt)
        release = round(issued['release_t']/c.dt)
        if tick>release:
            raise ValueError('Checkpoint waiting phase lies beyond the recorded release')
        # Discard results after the recorded anchor. The
        # response template and its scheduled timing were fixed before the cut.
        for key in ('release_tracking','issued_seed_dynamics_valid','committed_steps','pending_coverage_steps'):
            issued.pop(key,None)
        issued.update(execution_states=None,release_state=None,release_mask=None)
        advance(buffer_slice(buffer,buffer_start,tick,release-tick,c.dt),'waiting',source_request)
        apply(issued)
    elif source_phase=='committed':
        buffer = np.asarray(issued['execution_states'],float)
        buffer_start = round(issued['release_t']/c.dt)
        left = buffer_start+issued['committed_steps']-tick
        if left<0:
            raise ValueError('Checkpoint after the inherited commit interval')
        prime(issued)
        advance(buffer_slice(buffer,buffer_start,tick,left,c.dt),'committed',source_request)
    else:
        raise ValueError('Unknown checkpoint physical phase')

    bridge = dict(end_t=tick*c.dt,added_sensor_frames=len(sensors)-source_index-1,
                  active_buffer_start_t=buffer_start*c.dt,mask=mask,history_key=history,state=state.copy(),
                  tracking=asdict(status),raw_miss_count=run,
                  source_seed_primed=bool(issued.get('issued_seed_dynamics_valid') and len(buffer)-prefix_steps>=2),
                  observed_continuation_until_t=None)

    while tick<total_ticks and not status.failed and not failure:
        request_id = len(decisions)
        t,snapshot_state,snapshot_mask = tick*c.dt,state.copy(),mask
        snapshot_status,snapshot_history = asdict(status),history
        started = time.perf_counter()
        pending = buffer_slice(buffer,buffer_start,tick,reserved,c.dt)
        solve_state = pending[-1].copy()
        solver_status = Tracking(**snapshot_status)
        solver_status.raw_miss_count,solver_status.raw_miss_age = run,run*c.dt
        planner.wait_tracking,wait_log = predict_wait_tracking(w,c,pending,t,snapshot_mask,snapshot_status,run)
        if predict_confirmation is not None:
            predict_confirmation(snapshot_status,snapshot_mask,wait_log)
        release = tick+reserved
        solve_t = release*c.dt
        error = None
        try:
            record,info = planner.decide('visibility_100',solve_t,solve_state,snapshot_mask,solver_status)
            template,branch = nominal_template(record,info,w.weights)
        except (RuntimeError,ValueError) as exc:
            error = str(exc)
            info,template,branch = {},None,None
        elapsed = (time.perf_counter()-started)*1000
        decision = dict(request_id=request_id,t=t,state=snapshot_state,mask=snapshot_mask,tracking=snapshot_status,
            history_key=snapshot_history,arm='compensated',ordering='visibility_100',transport_ms=TRANSPORT_MS,
            **wait_log,selected_window_diagnostics={key:info.get(key) for key in (
                'protected_modes','protection_rejections','retention_kept','predicted_failure_probability','predicted_recovery_times')},
            reserved_steps=reserved,planned_t=solve_t,planned_state=solve_state,planned_tracking=snapshot_status,
            external_total_ms=elapsed,modeled_compute_ms=COMPUTE_SLOT_MS,compute_slot_exceeded=elapsed>COMPUTE_SLOT_MS,
            continuous_arrival_t=t+(COMPUTE_SLOT_MS+TRANSPORT_MS)/1000,
            release_t=solve_t,wait_steps=reserved,quantization_ms=reserved*c.dt*1000-COMPUTE_SLOT_MS-TRANSPORT_MS,
            pending_start_t=buffer_start*c.dt,pending_buffer=buffer.copy(),waiting_states=pending,
            info=info,solver_error=error,template_states=template,selected_branch=branch,
            execution_states=None,release_state=None,release_mask=None)
        decisions.append(decision)
        advance(pending,'waiting',request_id)
        apply(decision)

    success = failure is None and not status.failed and not status.lost and status.misses==0
    fresh = decisions[source_request+1:]
    timings = [row['external_total_ms'] for row in fresh]
    metrics = dict(method=f'{method}_d200',arm=method,transport_ms=TRANSPORT_MS,mode=mode,
        mission_success=bool(success),end_time=tick*c.dt,path_m=path,max_no_detection_s=maxrun*c.dt,
        visible_fraction=sum(s['target_detection'] for s in sensors)/len(sensors),lost=bool(status.lost or events),
        recovered=bool(events),recovery_events=len(events),deadline_failed=bool(status.failed),execution_failure=failure,
        clearance_violations=sum(not s['safe'] for s in sensors),dynamics_violations=sum(not s['dynamics']['valid'] for s in sensors),
        planning_calls=len(decisions),external_p95_ms=float(np.percentile(timings,95)) if timings else None,
        waiting_sensor_steps=sum(s['phase']=='waiting' for s in sensors),late_releases=sum(s['wait_steps']>s['reserved_steps'] for s in decisions),
        source_method='compensated_d200',execution_arm='compensated',connector=method,
        ordering='visibility_100',objective='timed',propagate_wait=True,protect_window=False)
    return dict(metrics=metrics,decisions=decisions,sensors=sensors,recovery_events=events,final_tracking=asdict(status),
        resume=dict(checkpoint_id=checkpoint['checkpoint_id'],anchor_t=anchor_t,anchor_sensor_index=source_index,
            source_recovery_event=checkpoint['source_recovery_event'],issued_request_id=source_request,source_phase=source_phase,
            inherited_requests=source_request+1,first_new_request_t=fresh[0]['t'] if fresh else None,new_requests=len(fresh),
            bridge=bridge,transport_ms=TRANSPORT_MS,compute_slot_ms=COMPUTE_SLOT_MS,work_quota=work_quota))
