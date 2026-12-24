"""Independent cubic execution audits for persistent V4 recovery plans.

No planner, scene or geometry module is imported here. The unchanged V2 scalar
sensor/world implementation is reused as an independent observation reference.
The normalized cubic p(u), u in [0,1], is reconstructed from both endpoint
positions and velocities. Its acceleration need not be constant.

Polynomial root partitioning evaluates continuous swept AABB intersection and
continuous speed/acceleration extrema, within explicit floating tolerances. It
is a model-level numerical check, not interval-arithmetic or flight certification.
"""
from __future__ import annotations

import json
import math
import sys
import hashlib
import struct
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from experiments.verify_windows_v2 import (
    canonical_key, audit_observation_partition, audit_shared_history_actions,
    predict_world_scalar, observation_tokens_scalar, visible_scalar,
)


def hermite_unit_coefficients(start_state, end_state, duration):
    """Return four ascending coefficients of xy position over normalized time."""
    a=np.asarray(start_state,dtype=float);b=np.asarray(end_state,dtype=float)
    T=float(duration)
    if a.shape!=(5,) or b.shape!=(5,) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Expected finite [x,y,vx,vy,yaw] endpoint states')
    if not math.isfinite(T) or T<=0:raise ValueError('Duration must be finite and positive')
    delta=b[:2]-a[:2]
    return np.array([a[:2],T*a[2:4],3*delta-T*(2*a[2:4]+b[2:4]),
                     -2*delta+T*(a[2:4]+b[2:4])],dtype=float)


def evaluate_cubic(coefficients,u,duration):
    c=np.asarray(coefficients,dtype=float)
    if c.ndim!=2 or c.shape[0]!=4 or not np.isfinite(c).all():
        raise ValueError('Expected four finite ascending position coefficients')
    T=float(duration);s=float(u)
    if not math.isfinite(T) or T<=0:raise ValueError('Positive finite duration required')
    return (c[0]+c[1]*s+c[2]*s*s+c[3]*s*s*s,
            (c[1]+2*c[2]*s+3*c[3]*s*s)/T,
            (2*c[2]+6*c[3]*s)/(T*T))


def _unit_real_roots(coefficients,tolerance=1e-8):
    c=np.asarray(coefficients,dtype=float).copy()
    while len(c)>1 and c[-1]==0.:c=c[:-1]
    if len(c)<2:return []
    scale=float(np.max(np.abs(c)))
    if scale==0.:return []
    result=[]
    for value in np.polynomial.polynomial.polyroots(c/scale):
        if abs(value.imag)<=tolerance*max(1.,abs(value.real)) and -tolerance<=value.real<=1.+tolerance:
            result.append(min(1.,max(0.,float(value.real))))
    return result


def continuous_cubic_extrema(coefficients,duration):
    """Find speed extrema analytically through a cubic stationary polynomial."""
    c=np.asarray(coefficients,dtype=float);T=float(duration)
    if c.ndim!=2 or c.shape[0]!=4 or not np.isfinite(c).all() or T<=0 or not math.isfinite(T):
        raise ValueError('Invalid cubic coefficients or duration')
    velocity=np.array([c[1],2*c[2],3*c[3]])/T
    speed_squared=np.zeros(5)
    for axis in range(c.shape[1]):
        speed_squared+=np.convolve(velocity[:,axis],velocity[:,axis])
    candidates=[0.,1.]+_unit_real_roots(np.polynomial.polynomial.polyder(speed_squared))
    speeds=[float(np.linalg.norm(evaluate_cubic(c,u,T)[1])) for u in candidates]
    accelerations=[float(np.linalg.norm(evaluate_cubic(c,u,T)[2])) for u in (0.,1.)]
    return dict(max_speed=max(speeds),max_acceleration=max(accelerations),
                speed_extremum_unit_times=candidates,
                jerk_norm=float(np.linalg.norm(6*c[3]/T**3)))


def swept_polynomial_hits_box(coefficients,lower,upper,tolerance=1e-9):
    """Continuous p(u) / closed AABB intersection for degree <=3.

All crossings of box faces partition normalized time. The position relative to
every face is sign-constant between crossings. We additionally probe polynomial
stationary points, so a double-root tangency cannot disappear due to a small
complex roundoff component from the cubic root solver.
"""
    c=np.asarray(coefficients,dtype=float)
    lo=np.asarray(lower,dtype=float);hi=np.asarray(upper,dtype=float)
    if c.ndim!=2 or c.shape[0]!=4 or lo.shape!=(c.shape[1],) or hi.shape!=lo.shape:
        raise ValueError('Coefficient and AABB dimensions do not agree')
    if not np.isfinite(c).all() or not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo>hi):
        raise ValueError('Finite coefficients and lower <= upper required')
    controls=np.array([c[0],c[0]+c[1]/3,c[0]+2*c[1]/3+c[2]/3,c.sum(axis=0)])
    if np.any(controls.max(axis=0)<lo-tolerance) or np.any(controls.min(axis=0)>hi+tolerance):
        return False
    if np.all(controls>=lo-tolerance) and np.all(controls<=hi+tolerance):
        return True
    times=[0.,1.]
    for axis in range(c.shape[1]):
        times+=_unit_real_roots(np.polynomial.polynomial.polyder(c[:,axis]))
        for bound in (lo[axis],hi[axis]):
            equation=c[:,axis].copy();equation[0]-=bound
            times+=_unit_real_roots(equation)
    times=sorted(set(times))
    probes=times+[(a+b)/2 for a,b in zip(times,times[1:])]
    for u in probes:
        point=c[0]+u*(c[1]+u*(c[2]+u*c[3]))
        if np.all(point>=lo-tolerance) and np.all(point<=hi+tolerance):return True
    return False


def swept_cubic_hits_moving_box(coefficients,duration,lower_at_start,upper_at_start,
                                obstacle_velocity=None,obstacle_acceleration=None,tolerance=1e-9):
    """Cubic robot against a constant-acceleration translating AABB.

Bounds are expressed in world coordinates at interval start. Only obstacle
translation after that start is subtracted from robot position coefficients.
"""
    relative=np.asarray(coefficients,dtype=float).copy();T=float(duration)
    dimensions=relative.shape[1]
    velocity=np.zeros(dimensions) if obstacle_velocity is None else np.asarray(obstacle_velocity,dtype=float)
    acceleration=np.zeros(dimensions) if obstacle_acceleration is None else np.asarray(obstacle_acceleration,dtype=float)
    if velocity.shape!=(dimensions,) or acceleration.shape!=(dimensions,) or T<=0:
        raise ValueError('Invalid obstacle motion or duration')
    relative[1]-=T*velocity
    relative[2]-=.5*T*T*acceleration
    return swept_polynomial_hits_box(relative,lower_at_start,upper_at_start,tolerance)


def audit_cubic_segment(start_state,end_state,duration,mean_acceleration=None,*,
                        vmax=3.,amax=1.5,yaw_rate_limit=math.pi/3,tolerance=2e-7):
    """Validate one recorded sensing interval without assuming constant accel."""
    c=hermite_unit_coefficients(start_state,end_state,duration)
    extrema=continuous_cubic_extrema(c,duration)
    assert extrema['max_speed']<=vmax+tolerance,'Continuous cubic speed limit exceeded'
    assert extrema['max_acceleration']<=amax+tolerance,'Continuous cubic acceleration limit exceeded'
    yaw_rate=abs(float(end_state[4])-float(start_state[4]))/duration
    assert yaw_rate<=yaw_rate_limit+tolerance,'Sample interval yaw-rate limit exceeded'
    if mean_acceleration is not None:
        expected=(np.asarray(end_state[2:4])-np.asarray(start_state[2:4]))/duration
        assert np.allclose(expected,mean_acceleration,rtol=0,atol=tolerance),'Recorded mean acceleration does not integrate to velocity change'
    return dict(coefficients=c.tolist(),**extrema,max_yaw_rate=yaw_rate)


def retention_policy_digest(creation_t,branches):
    """Independent byte-level ancestry ID reference for immutable branch states."""
    ordered=[]
    for branch in branches:
        states=np.asarray(branch['states'],dtype='<f8',order='C')
        assert states.ndim==2 and states.shape[1]==5 and len(states)>=2
        ordered.append((int(branch['mask']),hashlib.sha256(states.tobytes(order='C')).digest(),states))
    digest=hashlib.sha256(b'RecoveryMemoryV4\0');digest.update(struct.pack('<d',float(creation_t)))
    for mask,_,states in sorted(ordered,key=lambda item:(item[0],item[1])):
        encoded=str(mask).encode('ascii')
        digest.update(struct.pack('<I',len(encoded)));digest.update(encoded)
        digest.update(struct.pack('<Q',len(states)));digest.update(states.tobytes(order='C'))
    return digest.hexdigest()


def audit_retention_trace(decisions,cfg):
    """Prove retained prefixes are exact suffixes of earlier issued tails.

Newly installed policies are processed only after the current prefix ancestry
is validated; a replacement cannot authorize its own already-executed prefix.
"""
    dt=float(cfg['dt']);prefix_s=float(cfg['prefix_s'])
    n=int(round(prefix_s/dt));memory=None;policies={};retained=0;kept=0;installed_count=0
    for decision in decisions:
        info=decision['info'];t=float(decision['t']);state=np.asarray(decision['state'],float)
        mask=int(decision['mask']);kind=info.get('prefix_kind','constant_acceleration')
        disabled=decision.get('method')=='active_no_retention'
        available=False;branch=None;index=None
        if memory is not None and not disabled:
            candidates=[b for b in memory['branches'] if mask&int(b['mask'])==mask]
            if len(candidates)==1:
                branch=candidates[0]
                offset=(t-memory['start_t'])/dt;index=int(round(offset))
                states=np.asarray(branch['states'],float)
                available=(0<=index and abs(offset-index)<=1e-6 and index+n<len(states)
                           and np.allclose(state,states[index],rtol=0,atol=1e-6))
        if 'retention_available' in info:
            assert bool(info['retention_available'])==bool(available),'Declared retained-policy availability differs from observable suffix compatibility'
        if kind in ('retained_polynomial','retained_cubic'):
            assert available and memory is not None,'Retained prefix has no compatible ancestral policy'
            assert info['origin_policy_id']==memory['policy_id'],'Retained ancestry id is not the current installed policy'
            assert info['origin_policy_id'] in policies,'Retained curve references an unissued policy'
            for actual,expected,label in [(info['origin_creation_t'],memory['creation_t'],'creation'),
                    (info['origin_start_t'],memory['start_t'],'start'),
                    (info['origin_end_t'],memory['start_t']+(len(branch['states'])-1)*dt,'end')]:
                assert abs(float(actual)-float(expected))<=1e-8,'Retained absolute '+label+' time was changed'
            assert info['slice_start_index']==index,'Retained sample offset differs from absolute time'
            assert int(info['branch_mask'])==int(branch['mask']) and mask&int(branch['mask'])==mask,'Retained branch not supported by current observable belief'
            assert info['tail_id']==branch['tail_id'],'Retained tail id changed'
            assert np.allclose(info['anchor'],branch['anchor'],rtol=0,atol=1e-8),'Retained anchor changed'
            assert info['source_deadline']==memory['source_deadline'],'Retained source-deadline provenance changed'
            assert np.allclose(decision['prefix_states'],np.asarray(branch['states'])[index:index+n+1],rtol=0,atol=1e-8),'Retained prefix does not equal original immutable trajectory slice'
            assert t+prefix_s<=float(info['origin_end_t'])+1e-8,'Retained control extends beyond its original absolute end time'
            retained+=1
        else:
            assert kind=='constant_acceleration','Unknown prefix curve kind'
        if info.get('retention_kept'):
            assert kind in ('retained_polynomial','retained_cubic'),'Kept incumbent did not execute its retained prefix'
            assert info.get('installed_policy') is None,'Kept incumbent was silently replaced'
            assert info.get('incumbent_cost') is not None and abs(info['cost']-info['incumbent_cost'])<=1e-8,'Kept incumbent cost differs'
            kept+=1
        issued=info.get('installed_policy')
        if issued is not None:
            assert abs(issued['creation_t']-t)<=1e-8 and abs(issued['start_t']-t-prefix_s)<=1e-8,'Installed policy time is inconsistent with committed prefix'
            assert issued['source_deadline']==decision['tracking']['deadline'],'New policy source deadline differs from actual loss clock'
            assert retention_policy_digest(issued['creation_t'],issued['branches'])==issued['policy_id'],'Installed policy id does not hash its immutable states'
            assert issued['policy_id'] not in policies,'An old policy id was reissued as a new forecast'
            tails=info.get('selected_tail_records',[])
            assert sorted(int(b['mask']) for b in issued['branches'])==sorted(int(b['mask']) for b in tails),'Installed branches differ from selected conditional tails'
            for b in issued['branches']:
                tail=next(v for v in tails if int(v['mask'])==int(b['mask']))
                assert b['tail_id']==tail['tail_id'] and np.allclose(b['anchor'],tail['anchor'],rtol=0,atol=1e-8),'Issued policy metadata differs from selected tail'
                if 'states' in tail:assert np.allclose(b['states'],tail['states'],rtol=0,atol=1e-8),'Issued states differ from selected tail'
                assert np.allclose(b['states'][0],decision['prefix_states'][-1],rtol=0,atol=1e-8),'Conditional tail does not begin at common prefix end'
                end=issued['start_t']+(len(b['states'])-1)*dt
                assert abs(end-issued['end_t'])<=1e-8,'Issued absolute end does not match immutable branch duration'
            policies[issued['policy_id']]=issued;memory=issued;installed_count+=1
    return dict(installed_policies=installed_count,retained_prefixes=retained,kept_incumbents=kept,
                ancestry_ids=len(policies))



import argparse
from experiments.verify_windows_v2 import (
    _equal, _fresh_tracking, _tracking_reference, _mask_update,
    _partition_masks, _repr_tokens,
)

def audit_committed_cubic_safety(meta,cfg,p0,p1,t0,t1,belief_mask):
    h=float(t1)-float(t0)
    xy=hermite_unit_coefficients(p0,p1,h)
    curve=np.zeros((4,3));curve[:,:2]=xy;curve[0,2]=meta['altitude']
    for lo,hi in meta['static']:
        assert not swept_polynomial_hits_box(curve,
            [v-cfg['margin'] for v in lo],[v+cfg['margin'] for v in hi]),'Static collision on true cubic curve'
    _,bus0,bv0=predict_world_scalar(meta,t0)
    _,bus1,bv1=predict_world_scalar(meta,t1)
    half=meta['bus_half'][0]
    for mode in range(6):
        if not belief_mask&(1<<mode):continue
        bus_acceleration=[(bv1[mode][k]-bv0[mode][k])/h for k in range(3)]
        assert not swept_cubic_hits_moving_box(curve,h,
            [bus0[mode][k]-half[k]-cfg['margin'] for k in range(3)],
            [bus0[mode][k]+half[k]+cfg['margin'] for k in range(3)],
            bv0[mode],bus_acceleration),'Dynamic collision for a possible world before committed prefix ends'


def audit_installed_tails(decisions,meta,cfg):
    """Check every issued conditional backup, including unexecuted branches."""
    count=0;intervals=0;world_intervals=0
    for decision in decisions:
        policy=decision['info'].get('installed_policy')
        if policy is None:continue
        for branch in policy['branches']:
            states=branch['states'];mask=int(branch['mask']);start=float(policy['start_t'])
            assert mask and mask&int(decision['mask'])==mask,'Installed branch includes impossible parent worlds'
            for j,(p0,p1) in enumerate(zip(states,states[1:])):
                t0=start+j*cfg['dt'];t1=start+(j+1)*cfg['dt']
                audit_cubic_segment(p0,p1,t1-t0)
                audit_committed_cubic_safety(meta,cfg,p0,p1,t0,t1,mask)
                intervals+=1;world_intervals+=mask.bit_count()
            count+=1
    return dict(installed_branches=count,installed_curve_intervals=intervals,
                installed_world_curve_intervals=world_intervals)

def verify_episode_v4(data,meta,cfg,shared_actions):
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
        prefix_kind=decision['info'].get('prefix_kind','constant_acceleration')
        for p0,p1,t0,t1,mean_accel in zip(prefix,prefix[1:],times,times[1:],accel):
            checked=audit_cubic_segment(p0,p1,t1-t0,mean_accel)
            if prefix_kind=='constant_acceleration':
                coeff=np.asarray(checked['coefficients'])
                assert np.linalg.norm(coeff[3])<=1e-8,'Declared constant-acceleration prefix is genuinely cubic'
        predicted,td,bd=observation_tokens_scalar(meta,prefix[1:],times[1:])
        hashes=[hashlib.sha256(repr(_repr_tokens(h)).encode()).hexdigest() for h in predicted]
        _equal(decision['info']['per_mode_observation_hash'],hashes,'predicted observation hashes')
        groups=decision['info']['observation_partition']
        target_only=[tuple((z[0],z[1],None) for z in hist) for hist in predicted]
        target_groups=_partition_masks(target_only,mask)
        assert sorted(decision['info']['target_only_partition'])==sorted(target_groups),'Target-only information partition differs'
        bus_refines=len(_partition_masks(predicted,mask))>len(target_groups)
        _equal(decision['info']['bus_refines_observation'],bus_refines,'occluder feedback adds a non-target observation branch')
        feedback=method!='baseline_long'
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
            p0=prefix[j];p1=prefix[j+1];h=t1-t0
            audit_committed_cubic_safety(meta,cfg,p0,p1,t0,t1,int(decision['mask']))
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
    retention=audit_retention_trace(decisions,cfg)
    retained_tail_safety=audit_installed_tails(decisions,meta,cfg)
    retention.update(retained_tail_safety)
    return dict(retention=retention,frames=len(sensors),decisions=len(decisions),deadline_checks=deadline_checks,
                metrics=expected,world=meta,events=events,decision_records=decisions)


def verify_root_v4(root,allow_audit_source_changes=False):
    root=Path(root);plan=json.loads((root/'plan.json').read_text(encoding='utf-8'))
    source=Path(__file__).resolve().parents[1]
    required={'ravp/planner_v2.py','ravp/planner_refined_v3.py','ravp/planner_active_v4.py',
              'ravp/scenes_v2.py','ravp/dynamics_v2.py','ravp/dynamics_refined_v3.py',
              'ravp/windows_v2.py','ravp/recovery_memory_v4.py','ravp/trajectory_features_v4.py',
              'experiments/run_windows_v4.py','experiments/verify_windows_v2.py',
              'experiments/verify_windows_v4.py'}
    normalized_manifest={name.replace('\\','/') for name in plan['source_sha256']}
    assert required<=normalized_manifest,'Frozen manifest omitted a runtime or independent-audit dependency'
    changed_audit=[]
    for name,expected in plan['source_sha256'].items():
        normalized=name.replace('\\','/')
        actual=hashlib.sha256((source/normalized).read_bytes()).hexdigest()
        if actual!=expected:
            if allow_audit_source_changes and normalized in ('experiments/verify_windows_v4.py','tests/test_recovery_v4_audit.py'):
                changed_audit.append(normalized)
            else:raise AssertionError('Frozen source hash changed: '+name)
    shared={};records=[];audited=[];metadata_hashes=[]
    for family in plan['families']:
        for seed in plan['seeds']:
            case=root/f'{family}_{seed:03d}'
            meta=json.loads((case/'world.json').read_text(encoding='utf-8'))
            metadata_hashes.append(dict(file=str((case/'world.json').relative_to(root)),
                sha256=hashlib.sha256((case/'world.json').read_bytes()).hexdigest()))
            _equal(meta['family'],family,'world family');_equal(meta['seed'],seed,'world seed')
            for method in plan['methods']:
                for mode in plan['modes']:
                    path=case/f'{method}_mode{mode}.json'
                    data=json.loads(path.read_text(encoding='utf-8'))
                    _equal(data['metrics']['method'],method,'method identity');_equal(data['metrics']['mode'],mode,'mode identity')
                    audit=verify_episode_v4(data,meta,plan['config'],shared)
                    audited.append(audit)
                    records.append(dict(file=str(path.relative_to(root)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    complete=json.loads((root/'complete.json').read_text())
    assert complete['status']=='completed'
    assert complete['episodes']==len(records)
    summary=json.loads((root/'summary.json').read_text())
    assert summary['status']=='completed'
    assert summary['episode_count']==len(records)
    assert summary['geometry_count']==len(plan['families'])*len(plan['seeds'])
    expected_table={(family,method) for family in plan['families']+['all'] for method in plan['methods']}
    assert {(row['family'],row['method']) for row in summary['table']}==expected_table,'Aggregate table omitted or added a frozen condition'
    assert len(summary['table'])==len(expected_table),'Duplicated aggregate table row'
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
        latencies=[d['info']['wall_ms'] for a in rr for d in a['decision_records'] if not d['info']['cache_hit']]
        episode_p95=[a['metrics']['planning_uncached_ms_p95'] for a in rr if a['metrics']['planning_uncached_ms_p95'] is not None]
        for key,value in [('planning_uncached_ms_p95',float(np.percentile(latencies,95)) if latencies else None),
                          ('planning_uncached_ms_mean',float(np.mean(latencies)) if latencies else None),
                          ('median_episode_planning_p95_ms',float(np.median(episode_p95)) if episode_p95 else None)]:
            if key in row:_equal(row[key],value,'aggregate latency '+key)
    report=dict(status='passed_with_audit_source_changes' if changed_audit else 'passed',
                stage=plan['stage'],episodes=len(records),audited_sensor_frames=sum(a['frames'] for a in audited),
                audited_decisions=sum(a['decisions'] for a in audited),fixed_deadline_continuations=sum(a['deadline_checks'] for a in audited),
                shared_history_groups=len(shared),independent_scalar_geometry_and_sensor_recomputed=True,
                retention_counts={key:sum(a['retention'][key] for a in audited) for key in ['installed_policies','retained_prefixes','kept_incumbents',
                    'installed_branches','installed_curve_intervals','installed_world_curve_intervals']},
                all_installed_unexecuted_branches_dynamics_and_safety_checked=True,
                cubic_continuous_speed_and_acceleration_checked=True,
                true_cubic_relative_acceleration_sweeps_checked=True,
                posterior_history_hashes_partitions_and_metrics_recomputed=True,
                all_policy_source_hashes_unchanged=True,changed_audit_source_files=changed_audit,
                verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),prediction_hashes=records,
                source_metadata_sha256=metadata_hashes,
                input_receipt_sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ['plan.json','summary.json','episodes.csv','complete.json']})
    path=root/'independent_verification.json'
    with path.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
    return {k:v for k,v in report.items() if k!='prediction_hashes'}



def main():
    p=argparse.ArgumentParser();p.add_argument('root',nargs='?')
    p.add_argument('--allow-audit-source-changes',action='store_true');args=p.parse_args()
    if args.root:print(json.dumps(verify_root_v4(args.root,args.allow_audit_source_changes),indent=2))
    else:print(json.dumps({'kind':'cubic_audit_helpers_ready','trace_schema_bound':True}))

if __name__=='__main__':main()
