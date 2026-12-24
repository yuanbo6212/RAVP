"""Independent V2 feedback/deadline audits.

This module deliberately does not import a planner. Geometry trace integration
will be bound to the final V2 trace schema; the pure audits below are usable now.
"""
from __future__ import annotations

import json
import math
import argparse
import hashlib
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


def canonical_key(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def audit_observation_partition(
    scenario_ids: Sequence[int], partitions: Sequence[Sequence[int]], observation_keys: dict[int, object]
) -> dict:
    """Reject missing worlds, duplicates, mixed observations and oracle splits.

Splitting identical observations into different groups can grant illicit future
information just as surely as placing different observations in one group loses
legitimate feedback information.
"""
    expected = set(scenario_ids)
    assert len(expected) == len(scenario_ids), "Duplicate scenario id in parent node"
    seen = set()
    observation_to_group = {}
    for group_index, group in enumerate(partitions):
        assert group, "Empty observation group"
        keys = set()
        for scenario in group:
            assert scenario in expected, "Unknown scenario in observation group"
            assert scenario not in seen, "Scenario occurs in multiple groups"
            seen.add(scenario)
            keys.add(canonical_key(observation_keys[scenario]))
        assert len(keys) == 1, "Group combines distinct observation histories"
        key = next(iter(keys))
        assert key not in observation_to_group, "Identical observations were split into oracle branches"
        observation_to_group[key] = group_index
    assert seen == expected, "Observation partition is not exhaustive"
    return {"scenarios": len(seen), "observation_groups": len(partitions)}


def audit_shared_history_actions(decisions: Iterable[dict]) -> dict:
    """Each item has history_key and action; hidden scenario id is ignored."""
    action_by_history = {}
    count = 0
    for item in decisions:
        key = canonical_key(item["history_key"])
        action = canonical_key(item["action"])
        if key in action_by_history:
            assert action_by_history[key] == action, "Same observed history selected different controls"
        else:
            action_by_history[key] = action
        count += 1
    return {"decisions": count, "unique_histories": len(action_by_history)}


def audit_fixed_deadline(times: Sequence[float], absolute_deadlines: Sequence[float], tolerance=1e-8) -> dict:
    """Audit one uninterrupted loss episode; caller separates recovered episodes."""
    assert times and len(times) == len(absolute_deadlines), "Empty or inconsistent deadline trace"
    deadline = float(absolute_deadlines[0])
    assert all(math.isfinite(float(t)) for t in times), "Nonfinite time"
    assert all(float(b) > float(a) for a, b in zip(times, times[1:])), "Time is not strictly increasing"
    assert all(abs(float(d)-deadline) <= tolerance for d in absolute_deadlines), "Recovery deadline was reset"
    remaining = [deadline-float(t) for t in times]
    assert all(b < a for a, b in zip(remaining, remaining[1:])), "Recovery budget did not decrease"
    return {"absolute_deadline": deadline, "last_remaining_s": remaining[-1]}


def audit_sampled_dynamics(states: Sequence[Sequence[float]], times: Sequence[float], vmax=3.0, amax=1.5, tolerance=1e-7) -> dict:
    """Independently check sampled x,y,vx,vy,yaw speed/acceleration limits.

This checks recorded samples, not intersample yaw/collision or full quadrotor
feasibility. A separate scalar swept-geometry audit is required for those.
"""
    assert len(states) == len(times) and states, "Empty or inconsistent state trace"
    peak_speed = 0.0
    peak_accel = 0.0
    for state in states:
        assert len(state) == 5 and all(math.isfinite(float(x)) for x in state), "Invalid 5D state"
        speed = math.hypot(state[2], state[3])
        peak_speed = max(peak_speed, speed)
        assert speed <= vmax+tolerance, "Speed limit exceeded"
    for previous, current, t0, t1 in zip(states, states[1:], times, times[1:]):
        dt = float(t1)-float(t0)
        assert dt > 0, "Time is not strictly increasing"
        accel = math.hypot(current[2]-previous[2], current[3]-previous[3])/dt
        peak_accel = max(peak_accel, accel)
        assert accel <= amax+tolerance, "Acceleration limit exceeded"
    return {"samples": len(states), "peak_speed_m_s": peak_speed, "peak_acceleration_m_s2": peak_accel}


def swept_acceleration_hits_box(start, velocity, acceleration, dt, lower, upper, obstacle_velocity=None,
                               tolerance=1e-10, obstacle_acceleration=None):
    """Exact scalar quadratic swept test against a linearly moving AABB.

The point follows p(t)=p0+v0*t+0.5*a*t^2; the box translates at a constant
velocity over this one sensing interval. Box bounds must already include robot
radius. Candidate roots partition time into regions where all inside/outside
predicates are constant, avoiding chord-only collision checks on curved motion.
"""
    assert dt > 0 and len(start) == len(velocity) == len(acceleration) == len(lower) == len(upper)
    obstacle_velocity = [0.0]*len(start) if obstacle_velocity is None else obstacle_velocity
    relative_v = [v-u for v,u in zip(velocity,obstacle_velocity)]
    obstacle_acceleration = [0.0]*len(start) if obstacle_acceleration is None else obstacle_acceleration
    acceleration = [a-b for a,b in zip(acceleration,obstacle_acceleration)]
    times = [0.0, float(dt)]
    for p,v,a,lo,hi in zip(start,relative_v,acceleration,lower,upper):
        assert lo <= hi
        for bound in (lo,hi):
            constant = p-bound
            if abs(a) < tolerance:
                roots = [] if abs(v) < tolerance else [-constant/v]
            else:
                # 0.5*a*t^2 + v*t + constant = 0.
                discriminant = v*v-2*a*constant
                roots = [] if discriminant < -tolerance else [(-v-math.sqrt(max(0.,discriminant)))/a,
                                                            (-v+math.sqrt(max(0.,discriminant)))/a]
            times.extend(max(0.,min(float(dt),r)) for r in roots if -tolerance<=r<=dt+tolerance)
    times = sorted(set(times))
    probes = times+[(a+b)/2 for a,b in zip(times,times[1:])]
    for t in probes:
        point = [p+v*t+.5*a*t*t for p,v,a in zip(start,relative_v,acceleration)]
        if all(lo-tolerance<=x<=hi+tolerance for x,lo,hi in zip(point,lower,upper)):
            return True
    return False


def predict_world_scalar(meta, t):
    """Independent scalar transcription of the fixed world generative model."""
    targets, buses, velocities = [], [], []
    fork = (meta['fork_x']+2.)/meta['speed']
    for mode in range(6):
        target_mode, bus_sign = mode//2, (-1.,1.)[mode%2]
        x, y = -2.+meta['speed']*t, -4.
        if meta['family'] not in ('easy','dynamic_crossing','covered_passage'):
            x = min(x,meta['fork_x'])
            if t>fork:
                if target_mode==0:y=-4.+meta['speed']*(t-fork)
                elif target_mode==1:x=meta['fork_x']+meta['speed']*(t-fork)
                else:y=-4.-.7*meta['speed']*(t-fork)
        targets.append([x,meta['mirror']*y,.9])
        if meta['family']=='easy':
            buses.append([22.,18.,1.7]);velocities.append([0.,0.,0.])
        else:
            tau=max(t-1.5,0.)
            lateral=.5*meta['bus_amax']*tau*tau if tau<=1. else meta['bus_amax']*(tau-.5)
            buses.append([1.5+bus_sign*lateral,meta['mirror']*(-7.2+meta['bus_offset']+1.25*t),1.7])
            velocities.append([bus_sign*meta['bus_amax']*min(1.,max(0.,t-1.5)),1.25*meta['mirror'],0.])
    return targets,buses,velocities


def segment_box_scalar(a,b,lower,upper):
    entry,leave=0.,1.
    for x0,x1,lo,hi in zip(a,b,lower,upper):
        delta=x1-x0
        if abs(delta)<=1e-12:
            if x0<lo or x0>hi:return False
        else:
            u,v=(lo-x0)/delta,(hi-x0)/delta
            entry=max(entry,min(u,v));leave=min(leave,max(u,v))
            if entry>leave:return False
    return True


def visible_scalar(state,target,static,occluder_centres=(),occluder_half=(),altitude=3.):
    """Independent rectangular pinhole frustum and five-point ray audit."""
    origin=[state[0],state[1],altitude]
    cp,sp=math.cos(-math.pi/6),math.sin(-math.pi/6)
    cy,sy=math.cos(state[4]),math.sin(state[4])
    passed=0
    for shift in ((0.,0.,0.),(.25,0.,0.),(-.25,0.,0.),(0.,0.,.5),(0.,0.,-.5)):
        point=[target[j]+shift[j] for j in range(3)]
        ray=[point[j]-origin[j] for j in range(3)]
        horizontal=cy*ray[0]+sy*ray[1]
        forward=cp*horizontal+sp*ray[2]
        right=-sy*ray[0]+cy*ray[1]
        up=-sp*horizontal+cp*ray[2]
        distance=math.sqrt(sum(v*v for v in ray))
        if forward<=1e-10 or abs(right)>forward*math.tan(math.radians(50))+1e-12:continue
        if abs(up)>forward*math.tan(math.radians(40))+1e-12 or distance>25.+1e-12 or distance<=1e-10:continue
        if any(segment_box_scalar(origin,point,lo,hi) for lo,hi in static):continue
        blocked=False
        for centre,half in zip(occluder_centres,occluder_half):
            lo=[centre[j]-half[j] for j in range(3)];hi=[centre[j]+half[j] for j in range(3)]
            if segment_box_scalar(origin,point,lo,hi):blocked=True;break
        if not blocked:passed+=1
    return passed>=3


def observation_tokens_scalar(meta, states, times):
    """Return six scenario histories, target detections and bus detections."""
    histories=[[] for _ in range(6)]
    target_detections=[];bus_detections=[]
    for state,t in zip(states,times):
        targets,buses,velocities=predict_world_scalar(meta,float(t))
        td=[];bd=[]
        for mode in range(6):
            target_seen=visible_scalar(state,targets[mode],meta['static'],[buses[mode]],meta['bus_half'],meta['altitude'])
            bus_seen=visible_scalar(state,buses[mode],meta['static'],altitude=meta['altitude'])
            target_position=tuple(round(v/.25) for v in targets[mode][:2]) if target_seen else None
            bus_evidence=tuple(round(v/.25) for v in buses[mode][:2]+velocities[mode][:2]) if bus_seen else None
            histories[mode].append((target_seen,target_position,bus_evidence))
            td.append(target_seen);bd.append(bus_seen)
        target_detections.append(td);bus_detections.append(bd)
    return [tuple(h) for h in histories],target_detections,bus_detections


def feedback_counterexample() -> dict:
    """Bus feedback while the target is hidden creates a genuine policy fork.

There are six joint worlds: three target modes, two equally likely bus turns.
The target stays hidden when the bus direction is observed. That observation
reveals which recovery channel remains open. Every world shares the first
committed wait prefix. A fixed channel succeeds in half the worlds; choosing a
channel after observing bus direction succeeds in all worlds. This is a unit
fixture, not evidence of a new robotics contribution.
"""
    worlds = []
    for target_mode, target_weight in enumerate((.4, .35, .25)):
        for bus_mode in (0, 1):
            worlds.append({"id": len(worlds), "target_mode": target_mode,
                           "bus_mode": bus_mode, "weight": target_weight*.5})
    fixed = max(sum(w["weight"] for w in worlds if w["bus_mode"] == channel) for channel in (0, 1))
    adaptive = sum(w["weight"] for w in worlds)
    prefix_decisions = [{"history_key": {"t": 0, "target_detected": False, "bus_turn": None},
                         "action": [0.0, 0.0], "world_id": w["id"]} for w in worlds]
    audit_shared_history_actions(prefix_decisions)
    observations = {w["id"]: {"target_detected": False, "bus_turn": w["bus_mode"]} for w in worlds}
    partition = [[w["id"] for w in worlds if w["bus_mode"] == b] for b in (0, 1)]
    audit_observation_partition([w["id"] for w in worlds], partition, observations)
    tails = [{"history_key": observations[w["id"]], "action": {"channel": w["bus_mode"]},
              "world_id": w["id"]} for w in worlds]
    audit_shared_history_actions(tails)
    return {"fixed_openloop_value": fixed, "observation_feedback_value": adaptive,
            "worlds": len(worlds), "nonterminal_observation_groups": len(partition)}


def _fresh_tracking():
    return dict(misses=0,first_miss=None,lost=False,deadline=None,reid_run=0,
                recovered=False,failed=False,loss_trigger=None)


def _tracking_reference(previous,detected,t,cfg):
    """Independent operational event reference, anchored to first missing sample."""
    out=previous.copy()
    if out['recovered'] or out['failed']:return out
    if out['lost']:
        out['reid_run']=(out['reid_run']+1) if detected else 0
        if out['reid_run']>=cfg['reid_frames'] and t<=out['deadline']+1e-8:
            out['recovered']=True
    elif detected:
        out['misses']=0;out['first_miss']=None
    else:
        out['first_miss']=t if out['first_miss'] is None else out['first_miss']
        out['misses']+=1
        if out['misses']>=cfg['loss_frames']:
            out['lost']=True
            out['deadline']=out['first_miss']+cfg['recovery_s']
            out['loss_trigger']=t
            out['reid_run']=0
    if out['deadline'] is not None and t>out['deadline']+1e-8 and not out['recovered']:
        out['failed']=True
    return out


def _equal(actual,expected,label,tolerance=2e-7):
    if isinstance(expected,dict):
        assert set(actual)==set(expected),label+' keys differ'
        for key in expected:_equal(actual[key],expected[key],label+'.'+str(key),tolerance)
    elif isinstance(expected,(list,tuple)):
        assert len(actual)==len(expected),label+' lengths differ'
        for i,(a,b) in enumerate(zip(actual,expected)):_equal(a,b,label+f'[{i}]',tolerance)
    elif isinstance(expected,(float,np.floating)):
        assert actual is not None and math.isclose(float(actual),float(expected),rel_tol=0,abs_tol=tolerance),(label,actual,expected)
    else:
        assert actual==expected,(label,actual,expected)


def _mask_update(keys,mask,actual):
    key=canonical_key(keys[actual])
    return sum(1<<k for k in range(6) if mask&(1<<k) and canonical_key(keys[k])==key)


def _partition_masks(keys,mask):
    groups={}
    for k in range(6):
        if mask&(1<<k):
            key=canonical_key(keys[k]);groups[key]=groups.get(key,0)|(1<<k)
    return list(groups.values())


def _repr_tokens(tokens):
    # The scientific runner's repr hashes contain NumPy int scalars. Recreate
    # that representation for this runtime; physical tokens are checked through
    # canonical JSON separately, so hashes are not the sole causal evidence.
    converted=[]
    for detected,target,bus in tokens:
        converted.append((bool(detected),None if target is None else tuple(np.int64(v) for v in target),
                          None if bus is None else tuple(np.int64(v) for v in bus)))
    return tuple(converted)


def verify_episode(data,meta,cfg,shared_actions):
    metrics=data['metrics'];mode=int(metrics['mode']);method=metrics['method']
    sensors=data['sensors'];decisions=data['decisions']
    state=list(meta['initial']);now=0.;mask=63;tracking=_fresh_tracking()
    initial,_,_=observation_tokens_scalar(meta,[state],[0.])
    mask=_mask_update(initial,mask,mode)
    history=hashlib.sha256(repr(_repr_tokens(initial[mode])).encode()).hexdigest()
    path=0.;maxrun=0;run=0;events=[];sensor_index=0;deadline_checks=0
    for decision in decisions:
        _equal(decision['state'],state,'decision initial state')
        _equal(decision['t'],now,'decision initial time')
        _equal(decision['tracking'],tracking,'decision tracking')
        _equal(decision['mask'],mask,'decision mask')
        _equal(decision['history_key'],history,'decision history')
        prefix=decision['prefix_states'];dt=decision['prefix_dt'];accel=decision['prefix_accel']
        times=[float(decision['t'])+j*dt for j in range(len(prefix))]
        assert len(accel)==len(prefix)-1 and len(prefix)>=2
        _equal(dt,cfg['dt'],'prefix sensing dt')
        _equal(times[-1],decision['committed_until'],'committed prefix end')
        _equal(times[-1]-times[0],cfg['prefix_s'],'committed prefix duration')
        _equal(prefix[0],state,'prefix starts at current state')
        audit_sampled_dynamics(prefix,times)
        for p0,p1,t0,t1,a in zip(prefix,prefix[1:],times,times[1:],accel):
            h=t1-t0
            expected=[p0[j]+p0[j+2]*h+.5*a[j]*h*h for j in range(2)]
            _equal(p1[:2],expected,'constant acceleration position')
            _equal(p1[2:4],[p0[j+2]+a[j]*h for j in range(2)],'constant acceleration velocity')
            assert math.hypot(*a)<=1.5+1e-7
            assert abs((p1[4]-p0[4])/h)<=math.pi/3+1e-7
        predicted,td,bd=observation_tokens_scalar(meta,prefix[1:],times[1:])
        hashes=[hashlib.sha256(repr(_repr_tokens(h)).encode()).hexdigest() for h in predicted]
        _equal(decision['info']['per_mode_observation_hash'],hashes,'predicted observation hashes')
        groups=decision['info']['observation_partition']
        target_only=[tuple((z[0],z[1],None) for z in hist) for hist in predicted]
        target_groups=_partition_masks(target_only,mask)
        assert sorted(decision['info']['target_only_partition'])==sorted(target_groups),'Target-only information partition differs'
        bus_refines=len(_partition_masks(predicted,mask))>len(target_groups)
        _equal(decision['info']['bus_refines_observation'],bus_refines,'occluder feedback adds a non-target observation branch')
        feedback=method in ('window_feedback','feedback_dense','feedback_uniform') or (method=='reactive_recovery' and tracking['lost'])
        if feedback:
            expected_groups=_partition_masks(predicted,mask)
            assert sorted(groups)==sorted(expected_groups),'Feedback partition disagrees with observable sensor histories'
            ids=[k for k in range(6) if mask&(1<<k)]
            audit_observation_partition(ids,[[k for k in ids if g&(1<<k)] for g in groups],dict(enumerate(predicted)))
        else:
            _equal(groups,[mask],'openloop group')
        tails=decision['info']['tails']
        if not decision['info']['fallback']:
            assert sorted(t['mask'] for t in tails)==sorted(groups),'One tail must be shared by each observable group'
        scope=(meta['family'],meta['seed'],method,history)
        if scope in shared_actions:
            _equal(prefix,shared_actions[scope]['prefix'],'shared physical history prefix')
            _equal(decision['info']['prefix_id'],shared_actions[scope]['prefix_id'],'shared physical history control')
        else:shared_actions[scope]=dict(prefix=prefix,prefix_id=decision['info']['prefix_id'])
        # Only actual executed sensing samples are checked for physical safety.
        # A failed mission can terminate before the end of its admitted prefix.
        for j in range(len(prefix)-1):
            if sensor_index>=len(sensors):break
            sample=sensors[sensor_index]
            if sample['t']>times[-1]+1e-8:break
            t0,t1=times[j],times[j+1]
            _equal(sample['t'],t1,'sensor time')
            _equal(sample['state'],prefix[j+1],'sensor follows committed prefix')
            a=accel[j];p0=prefix[j];p1=prefix[j+1];h=t1-t0
            point=[p0[0],p0[1],meta['altitude']]
            velocity=[p0[2],p0[3],0.];acceleration=[a[0],a[1],0.]
            for lo,hi in meta['static']:
                assert not swept_acceleration_hits_box(point,velocity,acceleration,h,
                    [v-cfg['margin'] for v in lo],[v+cfg['margin'] for v in hi]),'Static collision on true acceleration curve'
            _,bus0,bv0=predict_world_scalar(meta,t0)
            _,bus1,bv1=predict_world_scalar(meta,t1)
            ba=[(bv1[mode][k]-bv0[mode][k])/h for k in range(3)]
            half=meta['bus_half'][0]
            assert not swept_acceleration_hits_box(point,velocity,acceleration,h,
                [bus0[mode][k]-half[k]-cfg['margin'] for k in range(3)],
                [bus0[mode][k]+half[k]+cfg['margin'] for k in range(3)],
                bv0[mode],obstacle_acceleration=ba),'Dynamic collision on true relative acceleration curve'
            observations=[predicted[k][j] for k in range(6)]
            _equal(sample['observation'],observations[mode],'actual observable token')
            _equal(sample['target_detection'],bool(td[j][mode]),'target visibility')
            _equal(sample['bus_detection'],bool(bd[j][mode]),'bus visibility')
            _equal(sample['mask_before'],mask,'prior mask')
            mask=_mask_update(observations,mask,mode)
            _equal(sample['mask_after'],mask,'posterior mask')
            assert mask&(1<<mode),'Posterior excluded actual world'
            previous_deadline=tracking['deadline']
            tracking=_tracking_reference(tracking,bool(td[j][mode]),t1,cfg)
            _equal(sample['tracking'],tracking,'operational tracking state')
            if previous_deadline is not None:
                _equal(tracking['deadline'],previous_deadline,'uninterrupted loss deadline')
                deadline_checks+=1
            run=0 if td[j][mode] else run+1;maxrun=max(maxrun,run)
            path+=math.dist(p0[:2],p1[:2])
            current=_repr_tokens([observations[mode]])[0]
            history=hashlib.sha256((history+repr((float(t1),decision['info']['prefix_id'],current))).encode()).hexdigest()
            _equal(sample['history_key'],history,'causal history hash')
            _equal(sample['reset_after_recovery'],tracking['recovered'],'recovery reset flag')
            if tracking['recovered']:
                events.append(dict(first_miss=tracking['first_miss'],trigger=tracking['loss_trigger'],
                    deadline=tracking['deadline'],recovered_at=t1,recovery_time_s=t1-tracking['first_miss']))
                assert t1<=tracking['deadline']+1e-8
                tracking=_fresh_tracking()
            state=list(p1);now=t1;sensor_index+=1
            if tracking['failed']:break
    assert sensor_index==len(sensors),'Sensing samples not covered by selected prefixes'
    _equal(data['final_tracking'],tracking,'final tracking')
    _equal(data['recovery_events'],events,'recovery event list')
    uncached=[d['info']['wall_ms'] for d in decisions if not d['info']['cache_hit']]
    feedback_decisions=[d for d in decisions if len(d['info']['observation_partition'])>1]
    nonterminal=sum(d['info']['bus_refines_observation'] and
                    any(d['t']<s['t']<=d['committed_until'] and not s['target_detection'] and s['bus_detection']
                        for s in sensors) for d in feedback_decisions)
    expected=dict(method=method,mode=mode,
        mission_success=metrics['execution_failure'] is None and not tracking['failed'] and not tracking['lost'] and tracking['misses']==0,
        lost=bool(tracking['lost'] or events),recovered=bool(events),recovery_events=len(events),
        deadline_failed=bool(tracking['failed']),execution_failure=metrics['execution_failure'],end_time=now,
        path_m=path,max_no_detection_s=maxrun*cfg['dt'],
        visible_fraction=sum(s['target_detection'] for s in sensors)/max(1,len(sensors)),
        recovery_time_s=float(np.mean([e['recovery_time_s'] for e in events])) if events else None,
        fixed_deadline=tracking['deadline'] if tracking['deadline'] is not None else events[-1]['deadline'] if events else None,
        planning_calls=len(decisions),uncached_calls=len(uncached),
        planning_uncached_ms_p95=float(np.percentile(uncached,95)) if uncached else None,
        predicted_feedback_decisions=len(feedback_decisions),nonterminal_feedback_decisions=nonterminal)
    _equal(metrics,expected,'episode metrics')
    return dict(frames=len(sensors),decisions=len(decisions),deadline_checks=deadline_checks,
                metrics=expected,world=meta,events=events)


def verify_root(root,allow_audit_source_changes=False):
    root=Path(root);plan=json.loads((root/'plan.json').read_text(encoding='utf-8'))
    source=Path(__file__).resolve().parents[1]
    changed_audit=[]
    for name,expected in plan['source_sha256'].items():
        normalized=name.replace('\\','/')
        actual=hashlib.sha256((source/normalized).read_bytes()).hexdigest()
        if actual!=expected:
            if allow_audit_source_changes and normalized in ('experiments/verify_windows_v2.py','tests/test_feedback_v2.py'):
                changed_audit.append(normalized)
            else:raise AssertionError('Frozen source hash changed: '+name)
    shared={};records=[];audited=[]
    for family in plan['families']:
        for seed in plan['seeds']:
            case=root/f'{family}_{seed:03d}'
            meta=json.loads((case/'world.json').read_text(encoding='utf-8'))
            _equal(meta['family'],family,'world family');_equal(meta['seed'],seed,'world seed')
            for method in plan['methods']:
                for mode in plan['modes']:
                    path=case/f'{method}_mode{mode}.json'
                    data=json.loads(path.read_text(encoding='utf-8'))
                    _equal(data['metrics']['method'],method,'method identity');_equal(data['metrics']['mode'],mode,'mode identity')
                    audit=verify_episode(data,meta,plan['config'],shared)
                    audited.append(audit)
                    records.append(dict(file=str(path.relative_to(root)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    complete=json.loads((root/'complete.json').read_text())
    assert complete['episodes']==len(records)
    summary=json.loads((root/'summary.json').read_text())
    assert summary['episode_count']==len(records)
    for row in summary['table']:
        rr=[a for a in audited if a['metrics']['method']==row['method'] and (row['family']=='all' or a['world']['family']==row['family'])]
        assert row['episodes']==len(rr)
        total=sum(a['world']['weights'][a['metrics']['mode']] for a in rr)
        for dest,key in [('mission_success','mission_success'),('mean_max_no_detection_s','max_no_detection_s'),
                         ('path_m','path_m'),('visible_fraction','visible_fraction')]:
            value=sum(a['metrics'][key]*a['world']['weights'][a['metrics']['mode']] for a in rr)/total
            _equal(row[dest],value,'aggregate '+dest)
        for dest,key in [('deadline_failures','deadline_failed'),('lost_episodes','lost'),('recovered_episodes','recovered'),
                         ('nonterminal_feedback_decisions','nonterminal_feedback_decisions')]:
            _equal(row[dest],sum(a['metrics'][key] for a in rr),'aggregate '+dest)
        _equal(row['execution_failures'],sum(a['metrics']['execution_failure'] is not None for a in rr),'aggregate execution failures')
    report=dict(status='passed_with_audit_source_changes' if changed_audit else 'passed',
                stage=plan['stage'],episodes=len(records),audited_sensor_frames=sum(a['frames'] for a in audited),
                audited_decisions=sum(a['decisions'] for a in audited),fixed_deadline_continuations=sum(a['deadline_checks'] for a in audited),
                shared_history_groups=len(shared),independent_scalar_geometry_and_sensor_recomputed=True,
                true_constant_acceleration_executed_sweeps_checked=True,
                posterior_history_hashes_partitions_and_metrics_recomputed=True,
                all_policy_source_hashes_unchanged=True,changed_audit_source_files=changed_audit,
                verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),prediction_hashes=records)
    path=root/'independent_verification.json'
    with path.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
    return {k:v for k,v in report.items() if k!='prediction_hashes'}


def main():
    p=argparse.ArgumentParser();p.add_argument('root',nargs='?');p.add_argument('--allow-audit-source-changes',action='store_true')
    a=p.parse_args()
    if a.root:print(json.dumps(verify_root(a.root,a.allow_audit_source_changes),indent=2))
    else:print(json.dumps({'kind':'unit_fixture_only',**feedback_counterexample()},indent=2))


if __name__=='__main__':main()
