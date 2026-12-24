"""Independent V22 two-window chain, input, physical clock and quota audit."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch
import zipfile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import verify_recovery_resume_v21 as base
from experiments import verify_phase_switch_v21 as phase

read,sha,equal,same=base.read,base.sha,base.equal,base.same
PARAMETERS=np.array([[.4,.8,1.1,-1.8,-2],[.4,.8,1.1,-1.8,1],[.4,.8,1.1,-1.8,4],
    [1.4,.8,1.1,-1.8,-2],[1.4,.8,1.1,-1.8,1],[1.4,.8,1.1,-1.8,4],
    [.4,1.6,1.9,-2.8,1],[1.4,.3,1.9,-2.8,-2],[3.,.3,1.1,-1.8,1]])
TOTAL=Counter()
SCHEME='original_v21'
ORIGINAL_REFERENCE=base.checkpoint_reference
ORIGINAL_EPISODE=base.verify_episode_v21


def crossing_reference(meta,state,targets,modes,times):
    options=[]
    for box in np.asarray(meta['static']):
        if max(box[1,:2]-box[0,:2])<5 or not box[0,2]<=meta['altitude']<=box[1,2]:continue
        axis=int(np.argmax(box[1,:2]-box[0,:2]));other=1-axis;centre=box[:,:2].mean(axis=0)
        for mode in modes:
            sign=1 if targets[-1,mode,axis]>=centre[axis] else -1
            side_sign=1 if state[other]>=centre[other] else -1
            edge=float(box[int(sign>0),axis]);side=float(box[int(side_sign>0),other])
            lead=(edge-state[axis])*sign
            if lead<2 or (state[other]-side)*side_sign<.25:continue
            front=(targets[:,mode,other]-side)*side_sign;advance=(targets[:,mode,axis]-edge)*sign
            hits=[j for j in range(1,len(times)) if front[j]<=0<front[j-1] and -.2<advance[j]<5.]
            if not hits:continue
            j=hits[0];delay=times[j]-times[0]
            if delay<max(2.5,lead/3.) or delay>7.:continue
            frame=[axis,other,sign,side_sign,edge,side]
            options.append(((times[j],-meta['weights'][mode],-lead,mode),frame,j,mode))
    return min(options,key=lambda r:r[0])[1:] if options else None


def guides_reference(corner,cross):
    axis,other,sign,side_sign,edge,side=corner
    first=np.empty((9,2));second=np.empty((9,2))
    first[:,axis]=edge+sign*PARAMETERS[:,0];first[:,other]=side+side_sign*PARAMETERS[:,1]
    second[:,axis]=edge+sign*PARAMETERS[:,2];second[:,other]=side+side_sign*PARAMETERS[:,3]
    switch=np.maximum(1,cross+PARAMETERS[:,4].astype(int));speed=np.full(9,.993*3.)
    return first,second,switch,speed


def path_reference(state,mean,first,second,switch,speed,dt):
    states=[np.asarray(state,float).copy()]
    for j in range(1,len(mean)):
        old=states[-1];transfer=j>switch;delta=(second if transfer else first)-old[:2]
        distance=math.hypot(*delta)
        desired_speed=min(speed,math.sqrt(1.5*1.5*distance)) if transfer else speed
        desired=delta*desired_speed/max(distance,1e-9);change=desired-old[2:4]
        norm=math.hypot(*change);new=old[2:4]+change/max(1.,norm/(.98*1.5*dt))
        position=old[:2]+.5*dt*(old[2:4]+new)
        yaw=base.v16.yaw_reference(old[4],mean[j],position,dt)
        states.append([*position,*new,yaw])
    return np.asarray(states)


def conditioned_reference(path,times,modes,meta,cfg,preferred):
    """Identify motion groups from measured histories before delayed yaw control."""
    path=np.asarray(path,float)
    targets,_,_=base.v20.forecasts(meta,times,sum(1<<k for k in modes))
    detection=np.asarray([base.v20.scalar_camera(path,times,k,meta) for k in modes]).T
    paths={k:path.copy() for k in modes};branches=[]
    if preferred not in modes or np.all(targets[:,modes]==targets[:,modes[:1]]):return detection,branches,paths
    support={k:set(modes) for k in modes};request={k:set(modes) for k in modes}
    for start in range(0,len(path)-1,8):
        finish=min(start+8,len(path)-1)
        if start and any(preferred not in request[k] for k in modes):
            branches.append(dict(release_step=start,observation_step=start-3,
                masks=[sum(1<<j for j in request[k]) for k in modes]))
        aims={}
        for k in modes:
            allowed=sorted(request[k]);weights=np.asarray([meta['weights'][j] for j in allowed]);weights/=weights.sum()
            aims[k]=targets[:,preferred,:2] if preferred in request[k] else np.einsum('tmd,m->td',targets[:,allowed,:2],weights)
        for j in range(start+1,finish+1):
            for column,k in enumerate(modes):
                if start:
                    paths[k][j,4]=base.v16.yaw_reference(paths[k][j-1,4],aims[k][j],path[j,:2],cfg['dt'])
                rows,seen,_=base.scalar.observation_tokens_scalar(meta,[paths[k][j].tolist()],[float(times[j])])
                actual=rows[k][0]
                support[k]={other for other in support[k] if rows[other][0]==actual}
                assert k in support[k]
                detection[j,column]=bool(seen[0][k])
            if j==start+5:request={k:set(support[k]) for k in modes}
    # This cross-world test uses each branch's actual own measurements after
    # yaw diverges. Equal realized observation histories must share controls.
    history={k:'shared_actual_snapshot_history' for k in modes};commands={}
    for j in range(1,len(path)):
        for k in modes:
            key=(j,history[k])
            if key in commands:same(paths[k][j],commands[key],'Nonanticipativity on actual branch observation histories')
            else:commands[key]=paths[k][j].copy()
            rows,_,_=base.scalar.observation_tokens_scalar(meta,[paths[k][j].tolist()],[float(times[j])])
            observation=base.scalar._repr_tokens([rows[k][0]])[0]
            history[k]=hashlib.sha256((history[k]+repr((j,observation))).encode()).hexdigest()
    for k in modes:
        same(paths[k][:6],path[:6],'First issued0.5s prefix is common before feedback')
        base.v19.profile_motion_reference(paths[k],cfg['dt'])
    return detection,branches,paths


def audit_chain(data,meta,cfg):
    counts=Counter();raw={0:0};run=0;issued=None
    for sensor in data['sensors']:
        run=0 if sensor['target_detection'] else run+1;raw[round(sensor['t']/cfg['dt'])]=run
    for d in data['decisions'][data['resume']['inherited_requests']:]:
        if d['solver_error'] is not None:continue
        info=d['info'];chain=info.get('window_chain');alias=data['metrics']['connector']
        if alias=='anticipatory_view':assert chain is None;continue
        assert chain is not None
        branches=(info['evaluated_policy'] or {}).get('branches',[]);tail=branches[0]['tail_id'] if branches else -1
        equal(chain['selected'],270<=info['prefix_id']<279 and 2700<=tail<2709,'New chain actual selection')
        equal(chain['retained'],info['prefix_id']==100 and 2700<=tail<2709,'New chain actual retention')
        counts['retained_new_chain_paths']+=chain['retained']
        mass=sum(meta['weights'][k] for k in range(6) if d['mask']&(1<<k))
        expected_inc=0.
        if issued is not None and info['retention_available']:
            modes_old=[k for k in issued['credited_modes'] if d['mask']&(1<<k)]
            expected_inc=cfg['recovery_s']*sum(meta['weights'][k] for k in modes_old)/mass
            if 'incumbent_modes' in chain:
                equal(chain['incumbent_modes'],modes_old,'Retained chain credit follows earlier checked modes only')
                equal(chain['incumbent_credit_s'],expected_inc,'Retained posterior-mass credit')
        if chain['retained']:
            assert issued is not None and tail==issued['tail_id']
            if 'selected_credit_s' in chain:equal(chain['selected_credit_s'],expected_inc,'Actually retained checked chain credit')
            if chain.get('extended_issued_to_t') is not None:
                offset=round((d['planned_t']-issued['start_t'])/cfg['dt'])
                same(d['template_states'],np.asarray(issued['states'])[offset:],'Long retained buffer is exact checked ancestral suffix')
                counts['extended_retained_chain_paths']+=1
        elif not chain['selected']:
            if 'selected_credit_s' in chain:equal(chain['selected_credit_s'],0.,'No credit for unrelated selected motion')
            issued=None
        if not chain['attempted']:
            assert not chain['options'];continue
        assert d['planned_t']<=4.4 and not d['tracking']['lost']
        assert not any(s['reset_after_recovery'] and s['t']<=d['t']+1e-8 for s in data['sensors'])
        modes=[k for k in range(6) if d['mask']&(1<<k)]
        count=max(round(cfg['horizon_s']/cfg['dt']),round((cfg['episode_s']-d['planned_t'])/cfg['dt']))
        times=d['planned_t']+np.arange(count+1)*cfg['dt'];targets,_,mean=base.v20.forecasts(meta,times,d['mask'])
        state=np.asarray(d['planned_state'],float);forecast=crossing_reference(meta,state,targets,modes,times)
        assert forecast is not None
        corner,cross,mode=forecast;equal(chain['corner'],corner,'Geometry-selected corner depends on snapshot support')
        equal(chain['cross_step'],cross,'Absolute modeled flank-crossing time')
        equal(chain['mode'],mode,'Forecast mode selected without hidden actual mode')
        first,second,switch,speed=guides_reference(corner,cross)
        for key,value in (('guides_first',first),('guides_second',second),('switch_steps',switch),('cruise',speed)):
            same(chain[key],value,'Fixed nine-chain parameter bank '+key)
        equal(chain['nominal_bank_size'],9,'Common nominal work budget')
        equal(info['continuation']['source'],'two_window_corner_chain_v22','Actual nominal bank source')
        equal(info['continuation']['reason'],'corner_window_chain_bank','Bank substitution provenance')
        if 'yaw_forecast_mode' in chain:
            equal(chain['yaw_forecast_mode'],mode,'One modeled root-supported yaw hypothesis, shared before new observations')
            yaw_mean=targets[:,mode,:2]
        else:yaw_mean=mean
        paths=[path_reference(state,yaw_mean,first[i],second[i],int(switch[i]),speed[i],cfg['dt']) for i in range(9)]
        end=int(np.searchsorted(times,cfg['episode_s']+1e-8,side='right'))
        statuses=base.v14.pending_tasks_reference(d,meta,cfg,raw[round(d['t']/cfg['dt'])],True)
        pending_confirmed=[]
        for k in modes:
            status=deepcopy(d['tracking'])
            for at,seen in zip(d['wait_prediction_times'],d['wait_prediction_detections']):
                status=base.scalar._tracking_reference(status,bool(seen[k]),at,cfg)
                if status['recovered']:pending_confirmed.append(k);break
        if info['retention_available']:
            offset=round((d['planned_t']-d['pending_start_t'])/cfg['dt'])
            suffix=np.asarray(d['pending_buffer'])[offset:]
            reference_issued=base.v14.padded_seed_reference(suffix,d['planned_t'],d['mask'],meta,cfg)
            used=min(len(reference_issued),len(mean));reference=np.empty((len(mean),5));reference[:used]=reference_issued[:used]
            if used<len(mean):
                reference[used:]=base.v20.path_reference(reference_issued[used-1],(0.,0.,0.),0,mean[used-1:],cfg)[1:]
        else:reference=base.v20.path_reference(state,(0.,0.,0.),0,mean,cfg)
        refseen=np.asarray([base.v20.scalar_camera(reference[:end],times[:end],k,meta) for k in modes]).T
        old=[base.tracking_profile(refseen[:,j],times[:end],statuses[k],cfg,k in pending_confirmed) for j,k in enumerate(modes)]
        equal(chain['reference_profiles'],old,'Causal issued/inertial reference across both future windows')
        for option in chain['options']:
            i=option['bank_id'];assert 0<=i<9;path=paths[i]
            equal(option['prefix_id'],270+i,'Chain prefix identity')
            equal(option['tail_id'],2700+i,'Chain tail identity')
            same(option['states'],path,'Independent two-guide velocity-continuous full path and yaw')
            base.v19.profile_motion_reference(path,cfg['dt'])
            for j in range(len(path)-1):
                for k in modes:assert base.physical.chord_clearance_reference(meta,cfg,path[j],path[j+1],times[j],times[j+1],k)
                base.cubic.audit_committed_cubic_safety(meta,cfg,path[j],path[j+1],times[j],times[j+1],d['mask'])
            seen=np.asarray([base.v20.scalar_camera(path[:end],times[:end],k,meta) for k in modes]).T
            equal(option['detections'],seen.tolist(),'All-prior-support scalar five-point camera sequences')
            profiles=[base.tracking_profile(seen[:,j],times[:end],statuses[k],cfg,k in pending_confirmed) for j,k in enumerate(modes)]
            equal(option['profiles'],profiles,'Predicted first and secondary clocks on every supported mode')
            target=profiles[modes.index(mode)]
            assert target['first'] is None or target['first']<cross
            assert target['second'] is None and not target['first_unresolved'] and not target['failed'] and seen[-1,modes.index(mode)]
            if 'credited_modes' in option:
                credited=[k for k,a,b,terminal in zip(modes,profiles,old,seen[-1]) if terminal and
                    (a['first'] is None or a['first']<cross) and a['second'] is None and
                    not a['first_unresolved'] and not a['failed'] and (b['second'] is not None or b['first_unresolved'])]
                equal(option['credited_modes'],credited,'Two-window improvement credited only on validated modeled hypotheses')
                credit=cfg['recovery_s']*sum(meta['weights'][k] for k in credited)/sum(meta['weights'][k] for k in modes)
                equal(option['credit_s'],credit,'Declared probability-mass terminal credit')
                bridge=min(end,1+round((cfg['prefix_s']+.3)/cfg['dt']))
                shared=[base.tracking_profile(seen[:bridge,j],times[:bridge],statuses[k],cfg,k in pending_confirmed) for j,k in enumerate(modes)]
                assert all(not a['first_unresolved'] or b['first_unresolved'] for a,b in zip(shared,old))
            counts['independently_verified_chain_options']+=1
        if chain['selected']:
            option=next(o for o in chain['options'] if o['prefix_id']==info['prefix_id'] and o['tail_id']==tail)
            full=round(cfg['horizon_s']/cfg['dt'])+1;path=paths[option['bank_id']]
            expected=path if chain.get('extended_issued_to_t') is not None else path[:full]
            same(d['template_states'],expected,'Exactly the declared checked policy is issued')
            if chain.get('extended_issued_to_t') is not None:
                equal(chain['extended_issued_to_t'],times[-1],'Extended buffer ends at original checked path boundary')
                counts['extended_issued_chain_paths']+=1
            head=round(cfg['prefix_s']/cfg['dt'])+1
            same(np.asarray(d['template_states'])[:head],path[:head],'First emitted0.5s prefix uses root-support forecast only')
            same(branches[0]['anchor'],second[option['bank_id']],'Selected downstream observation anchor')
            if 'selected_credit_s' in chain:equal(chain['selected_credit_s'],option['credit_s'],'Credit belongs to exact selected new path')
            issued=dict(tail_id=tail,start_t=d['planned_t'],states=option['states'],credited_modes=option.get('credited_modes',[]))
            counts['selected_new_chain_paths']+=1
        counts['chain_banks']+=1;counts['independently_integrated_chain_paths']+=9
    return dict(counts)


def physical_score_audit(data,meta,cfg,score_every=1):
    """V14 physical hooks with explicit long-buffer and terminal-credit rules."""
    metrics=data['metrics'];method=metrics['arm'];transport=metrics['transport_ms'];counts=Counter()
    equal(metrics['method'],method+'_d200','Raw condition label');assert transport==200
    for key,value in base.v16.COMMON.items():equal(metrics[key],value,'Shared V14 execution flag '+key)
    raw={0:0};run=0
    for s in data['sensors']:run=0 if s['target_detection'] else run+1;raw[round(s['t']/cfg['dt'])]=run
    contexts={};current=[None];delay=base.v14.delay;old_seed=delay.check_seed_source;preferred_ancestry=[None]
    for d in data['decisions']:
        contexts[d['request_id']]=(d,base.v14.pending_tasks_reference(d,meta,cfg,raw[round(d['t']/cfg['dt'])],True))
        counts['pending_requests']+=1;counts['pending_mode_automata']+=int(d['mask']).bit_count()

    def selected(d,world,c):
        info=d['info'];path=np.asarray(d['template_states']);head=round(c['prefix_s']/c['dt'])
        current[0]=d['request_id'];same(path[0],d['planned_state'],'Actual template starts at planned state')
        for key,value in (('objective','timed'),('search_mode','visibility'),('budget_ms',100)):
            equal(info[key],value,'Unchanged exact scoring engine '+key)
        for key,value in d['selected_window_diagnostics'].items():equal(value,info.get(key),'Duplicated diagnostics '+key)
        policy=info['evaluated_policy'];assert info['wall_ms']>=0 and d['external_total_ms']+1e-5>=info['wall_ms']
        chain=info.get('window_chain') or {}
        if chain.get('selected'):preferred_ancestry[0]=chain['yaw_forecast_mode']
        elif not chain.get('retained'):preferred_ancestry[0]=None
        if policy is None:
            assert info['fallback'] and d['selected_branch'] is None and len(path)==head+1
            for field in ('predicted_failure_probability','predicted_deadline_failure_probability',
                          'predicted_terminal_unconfirmed_probability','cost'):assert info[field] is None
            equal(info['predicted_recovery_times'],{},'Unscored fallback has no fabricated recovery value');return None
        assert not info['fallback'] and len(policy['branches'])==1
        branch=policy['branches'][0];mask=d['mask']
        for key,value in (('root_mask',mask),('creation_t',d['planned_t']),('start_t',d['planned_t']+c['prefix_s']),
            ('source_deadline',d['tracking']['deadline']),('prefix_id',info['prefix_id'])):
            equal(policy[key],value,'Actual nominal policy provenance '+key)
        equal(branch['mask'],mask,'Shared executed path, no pre-observation mode split')
        same(path,np.vstack((path[:head+1],np.asarray(branch['states'])[1:])),'Actual full buffer/tail identity')
        equal(policy['end_t'],d['planned_t']+(len(path)-1)*c['dt'],'Actual issued endpoint')
        full=round(c['horizon_s']/c['dt'])+1;chain=info.get('window_chain') or {}
        if len(path)!=full:
            assert len(path)>full and chain.get('extended_issued_to_t') is not None
            equal(policy['end_t'],chain['extended_issued_to_t'],'Only an explicitly checked chain may extend the buffer')
        chosen=dict(mask=mask,tail_id=branch['tail_id'],anchor=branch['anchor'],nominal_branch_mask=mask)
        equal(d['selected_branch'],chosen,'One nominal executed branch')
        equal(sorted(info['predicted_recovery_times']),[str(k) for k in range(6) if mask&(1<<k)],'All supported-mode diagnostics')
        counts['nominal_policies']+=1;return chosen

    def seed(info,template,old,planned_t,state,mask,c):
        old_seed(info,template,old,planned_t,state,mask,c)
        d,statuses=contexts[current[0]];path=np.asarray(template);full=round(c['horizon_s']/c['dt'])+1
        if info['retention_available']:
            offset=round((planned_t-old['start_t'])/c['dt']);suffix=np.asarray(old['branches'][0]['states'])[offset:]
            if info['prefix_id']==100:same(path[:round(c['prefix_s']/c['dt'])+1],suffix[:round(c['prefix_s']/c['dt'])+1],'Exact issued old prefix')
            if info['retention_kept']:
                incumbent=base.v14.padded_seed_reference(suffix,planned_t,mask,meta,c)
                same(path[:full],incumbent,'Exact rescored6s incumbent')
                if len(path)>full:same(path,suffix,'Extension preserves full original already issued suffix')
        else:assert not info['retention_kept'] and info['prefix_id']!=100
        equal(info['protected_modes'],[],'No hidden protected-mode optimization')
        equal(info['protected_recovery_times'],{},'No undeclared protected recovery')
        equal(info['protection_rejections'],0,'Same protection flag')
        if info['evaluated_policy'] is None:return
        ref=base.v14.trajectory_events_reference(path[:full],planned_t,mask,statuses,meta,c)
        modes=list(ref['failure']);mass=sum(meta['weights'][k] for k in modes);weights={k:meta['weights'][k]/mass for k in modes}
        ordinary_ref=ref;chain=info.get('window_chain') or {}
        if 'conditioned_detections' in chain:
            forecast_times=planned_t+np.arange(full)*c['dt']
            preferred=chain.get('conditioned_preferred_mode',preferred_ancestry[0])
            if preferred not in modes:
                assert chain.get('incumbent_modes');preferred=chain['incumbent_modes'][0]
            assert preferred in modes
            detections,branches,branch_paths=conditioned_reference(path[:full],forecast_times,modes,meta,c,preferred)
            equal(chain['conditioned_detections'],detections.tolist(),'Conditional policy scalar camera, including nonterminal observations')
            equal(chain['conditioned_branches'],branches,'First distinguishing observation and next legal delayed release')
            ref={key:{} for key in ordinary_ref}
            for k in modes:
                one=base.v14.trajectory_events_reference(branch_paths[k],planned_t,1<<k,statuses,meta,c)
                for key in ref:ref[key][k]=one[key][k]
            equal(chain['base_fail'],sum(weights[k]*ordinary_ref['failure'][k] for k in modes),'Original nominal failure retained separately')
            counts['conditioned_policy_scores']+=1;counts['causal_observation_branches']+=len(branches)
            counts['nonanticipative_branch_action_frames']+=(full-1)*len(modes)
        for field,name in (('predicted_failure_probability','failure'),('predicted_deadline_failure_probability','deadline'),
            ('predicted_terminal_unconfirmed_probability','terminal')):
            equal(info[field],sum(weights[k]*ref[name][k] for k in modes),'Frozen6s nominal task scorer '+field)
        equal(info['predicted_recovery_times'],{str(k):ref['recovery'][k] for k in modes},'Unchanged first timely modeled confirmation')
        bounded=path[:full];times=planned_t+np.arange(len(bounded))*c['dt'];bounded=bounded[times<=c['episode_s']+1e-8]
        motion=.01*np.linalg.norm(np.diff(bounded[:,:2],axis=0),axis=1).sum()+.002*np.square(np.diff(bounded[:,2:4],axis=0)).sum()/c['dt']
        ordinary=sum(weights[k]*ordinary_ref['loss'][k] for k in modes)+motion
        conditioned=sum(weights[k]*ref['loss'][k] for k in modes)+motion
        credit=chain.get('selected_credit_s',0.)
        assert 0<=credit<=c['recovery_s']+1e-8
        if 'base_cost' in chain:equal(chain['base_cost'],ordinary,'Independently recomputed ordinary6s score')
        if 'conditioned_cost' in chain:equal(chain['conditioned_cost'],conditioned,'Explicit conditional6s task cost')
        equal(info['cost'],conditioned-credit,'Explicit new score = conditional6s cost minus validated chain credit')
        counts['scored_policies']+=1;counts['scored_mode_trajectories']+=len(modes)
    mapped={k:v for k,v in metrics.items() if k not in {'source_method','execution_arm','ordering','objective','propagate_wait','protect_window'}}
    mapped.update(arm='compensated',method='compensated_d200')
    with patch.object(delay,'selected_template',selected),patch.object(delay,'check_seed_source',seed):
        result=delay.verify_episode_v12(dict(data,metrics=mapped),meta,cfg)
    result.update(metrics=metrics,window_counts=dict(counts));return result


def bank_hook(data,meta,cfg):
    counts=Counter(audit_chain(data,meta,cfg));shadow=deepcopy(data)
    # The aliases are explicit in the runner; both actual planners subclass
    # phase-switch/before_recovery, unlike the old V21 V20 baseline alias.
    shadow['metrics']['connector']='before_recovery'
    for d in shadow['decisions'][shadow['resume']['inherited_requests']:]:
        if d['solver_error'] is not None:continue
        chain=d['info'].get('window_chain') or {}
        if chain.get('selected'):
            d['info']['prefix_id']=0;d['info']['before_recovery']['selected']=False
            counts['chain_bank_callback_label_shadows']+=1
    counts.update(phase.bank_hook(shadow,meta,cfg));TOTAL.update(counts)
    return dict(counts)


def checkpoint_reference(source,meta,cfg):
    if SCHEME=='original_v21':return ORIGINAL_REFERENCE(source,meta,cfg)
    first=base.v19.checkpoint_reference(source,meta,cfg);assert first is not None
    common=dict(source_mode=source['metrics']['mode'],source_recovery_event=first['source_recovery_event'],
        source_first_miss_t=first['source_recovery_event']['first_miss'],source_first_confirmation_t=first['confirmation_t'])
    if SCHEME=='uniform_08':
        sensor=source['sensors'][7];equal(sensor['t'],.8,'Uniform actual sensor boundary')
        q=source['decisions'][0];assert sensor['request_id']==0 and sensor['phase']=='committed'
        equal(q['release_t']+q['committed_steps']*cfg['dt'],.8,'Original issued request0 completes at uniform boundary')
        assert source['decisions'][1]['t']==.8
        run=0
        for s in source['sensors'][:8]:run=0 if s['target_detection'] else run+1
        return dict(common,anchor_t=.8,anchor_sensor_index=7,request_id=0,phase='committed',state=sensor['state'],
            mask=sensor['mask_after'],history_key=sensor['history_key'],tracking=sensor['tracking'],raw_miss_count=run,
            prefix_sensors=source['sensors'][:8],prefix_decisions=source['decisions'][:1])
    assert SCHEME=='cold_t0'
    q=source['decisions'][0];equal(q['t'],0.,'Original t0 source snapshot')
    equal(q['state'],meta['initial'],'True initial physical state')
    equal(q['tracking'],base.scalar._fresh_tracking(),'Original untouched t0 automaton')
    tokens,_,_=base.scalar.observation_tokens_scalar(meta,[meta['initial']],[0.])
    mode=source['metrics']['mode'];mask=base.scalar._mask_update(tokens,63,mode)
    history=hashlib.sha256(repr(base.scalar._repr_tokens(tokens[mode])).encode()).hexdigest()
    equal(q['mask'],mask,'Cold mask from actual initial evidence')
    equal(q['history_key'],history,'Cold initial history from scalar evidence')
    initial={k:q[k] for k in ('t','state','mask','history_key','tracking')}
    equal(q['pending_buffer'],[q['state']],'Original single-state inertial buffer')
    return dict(common,cold_start=True,anchor_t=0.,anchor_sensor_index=-1,request_id=-1,phase='initial',
        state=q['state'],mask=mask,history_key=history,tracking=q['tracking'],raw_miss_count=0,
        prefix_sensors=[],prefix_decisions=[],initial_pending_buffer=[q['state']],initial_pending_start_t=0.,
        source_initial_snapshot=initial)


def verify_checkpoint(cp,source,meta,cfg):
    ref=checkpoint_reference(source,meta,cfg)
    for key,value in ref.items():equal(cp[key],value,'Exact V22 input source field '+key)
    assert cp['source_recovery_event_metadata_only']
    equal(cp['input_sha256'],base.v19.digest({k:cp[k] for k in base.FIELDS}),'Complete actual V22 engine input hash')
    equal(cp['causal_state_sha256'],base.v19.digest({k:cp[k] for k in (
        'anchor_t','state','mask','history_key','tracking','raw_miss_count','phase','request_id')}),'Unmodified actual boot state hash')
    return ref


def verify_episode(data,cp,source,meta,cfg,*,quota=24,score_every=1):
    if not cp.get('cold_start'):
        descriptive={'raw_alias','actual_planner_module','actual_planner_class','planner_display_name','execution_method'}
        adapted=dict(data,metrics={k:v for k,v in data['metrics'].items() if k not in descriptive})
        result=ORIGINAL_EPISODE(adapted,cp,source,meta,cfg,quota=quota,score_every=score_every)
        result['metrics']=data['metrics']
        return result
    ref=verify_checkpoint(cp,source,meta,cfg);metrics,resume=data['metrics'],data['resume']
    method=metrics['connector'];assert method in base.METHODS
    for key,value in (('checkpoint_id',cp['checkpoint_id']),('anchor_t',0.),('anchor_sensor_index',-1),
        ('issued_request_id',-1),('source_phase','initial'),('inherited_requests',0),('transport_ms',200),
        ('compute_slot_ms',100),('work_quota',quota),('first_new_request_t',0.)):
        equal(resume[key],value,'True cold-start execution contract '+key)
    equal(resume['source_recovery_event'],ref['source_recovery_event'],'Source event remains retrospective metadata')
    fresh=data['decisions'];equal(resume['new_requests'],len(fresh),'Zero inherited requests')
    assert fresh
    for key,value in (('t',0.),('request_id',0),('state',cp['state']),('mask',cp['mask']),
        ('tracking',cp['tracking']),('history_key',cp['history_key']),('pending_start_t',0.),
        ('pending_buffer',cp['initial_pending_buffer'])):
        equal(fresh[0][key],value,'No synthetic initial control transaction '+key)
    wait=base.physical.pending_reference(cp['initial_pending_buffer'],0,0,3,cfg['dt'])
    same(fresh[0]['waiting_states'],wait,'Initial velocity coasts, without freezing position')
    same(fresh[0]['planned_state'],wait[-1],'Common first solve state at0.3s')
    equal(fresh[0]['release_t'],.3,'Common initial release')
    bridge=resume['bridge']
    for key,value in (('end_t',0.),('added_sensor_frames',0),('active_buffer_start_t',0.),('state',cp['state']),
        ('mask',cp['mask']),('history_key',cp['history_key']),('tracking',cp['tracking']),('raw_miss_count',0),
        ('source_seed_primed',False),('observed_continuation_until_t',None)):
        equal(bridge[key],value,'No inherited future observation/control '+key)
    for d in fresh:
        elapsed=d['external_total_ms'];assert math.isfinite(elapsed) and elapsed>=0
        for key,value in (('modeled_compute_ms',100),('compute_slot_exceeded',elapsed>100),('wait_steps',3),
            ('reserved_steps',3),('release_t',d['t']+.3),('continuous_arrival_t',d['t']+.3),('quantization_ms',0.)):
            equal(d[key],value,'Fixed release, measured actual caller latency '+key)
        if d['solver_error'] is None:assert 0<=d['info']['wall_ms']<=elapsed+1e-5
    equal(metrics['external_p95_ms'],float(np.percentile([d['external_total_ms'] for d in fresh],95)),'Actual fresh caller P95')
    work=base.v19.audit_work(fresh,quota);mapped=[]
    for d in fresh:
        info=dict(d['info'])
        if 'wall_ms' in info:info['wall_ms']=min(info['wall_ms'],100.)
        mapped.append(dict(d,external_total_ms=100.,info=info))
    descriptive={'connector','raw_alias','actual_planner_module','actual_planner_class','planner_display_name','execution_method'}
    m={k:v for k,v in metrics.items() if k not in descriptive};m['external_p95_ms']=100.
    with patch.dict(base.v14.ARM_SPECS,{method:base.v16.COMMON}):
        result=base.v14.verify_episode_v14(dict(data,decisions=mapped,metrics=m),meta,cfg,score_every)
    result.update(metrics=metrics,quota_counts=work,actual_event_counts=base.actual_events(data,cfg),
        bank_counts=bank_hook(data,meta,cfg),new_requests=len(fresh))
    return result


def verify_root(root,*,source_root=None,source_archive=None,allow_technical_source_drift=False,
                receipt_name='independent_verification.json'):
    global SCHEME
    root=Path(root);actual=read(root/'plan.json');SCHEME=actual['input_scheme']
    assert actual['revision']==actual['schema']=='matched_recovery_window_chain_v22'
    assert SCHEME in ('original_v21','uniform_08','cold_t0') and actual['work_quota']==24
    contract=actual['experiment_contract'];bindings=actual['arm_bindings']
    assert contract['variant']=='recovery_window_chain_v22'
    equal(bindings['anticipatory_view']['module'],'ravp.planner_phase_switch_v21','Explicit actual baseline alias')
    equal(bindings['before_recovery']['module'],'ravp.planner_window_chain_v22','Explicit new planner alias')
    equal(contract['new_contract']['variant'],'two_window_corner_chain_v22','Declared new generator')
    equal(actual['executor_module'],'ravp.execution_recovery_window_chain_v22' if SCHEME=='cold_t0'
        else 'ravp.execution_recovery_resume_v21','Separate cold bootstrap contract')
    required={'ravp/window_chain_v22.py','ravp/planner_window_chain_v22.py','ravp/planner_phase_switch_v21.py',
        'experiments/run_recovery_window_chain_v22.py'}
    if SCHEME=='cold_t0':required.add('ravp/execution_recovery_window_chain_v22.py')
    assert required<=set(actual['source_sha256'])
    manifest=read(root/actual['checkpoint_manifest_file'])
    if SCHEME=='cold_t0':assert manifest['cold_start']
    if not actual['technical']:assert len(actual['checkpoints'])==40 and actual['expected_episodes']==80
    for d in actual['episode_files']:
        data=read(root/d['file']);binding=bindings[d['method']]
        for key,value in (('actual_planner_module',binding['module']),('planner_display_name',binding['display_name']),
            ('execution_method','before_recovery'),('raw_alias',d['method'])):
            equal(data['metrics'][key],value,'Raw alias keeps actual implementation provenance '+key)
    original_read=base.read
    # The frozen wrapper consumes only its own format labels. Actual bytes,
    # source hashes, inputs, raw trajectories and scoring are never changed.
    def format_read(path):
        value=original_read(path)
        if Path(path).resolve()==(root/'plan.json').resolve():
            value=deepcopy(value);value.update(revision='matched_recovery_resume_v21',schema='matched_recovery_resume_v21',
                preloss_lead_s=2.4,experiment_contract=value['experiment_contract']['new_contract'])
        elif Path(path).resolve()==(root/actual['checkpoint_manifest_file']).resolve():
            value=deepcopy(value);value['preloss_lead_s']=2.4
        return value
    TOTAL.clear();phase.COUNTS.clear()
    with patch.object(base,'read',format_read),patch.object(base,'FIELDS',tuple(manifest['engine_input_fields'])),\
            patch.object(base,'checkpoint_reference',checkpoint_reference),patch.object(base,'verify_checkpoint',verify_checkpoint),\
            patch.object(base,'verify_episode_v21',verify_episode),patch.object(base,'audit_banks',bank_hook),\
            patch.object(base.v14,'verify_episode_v14',physical_score_audit):
        base.verify_root(root,workers=1,score_every=1,source_root=source_root,source_archive=source_archive,
            allow_technical_source_drift=allow_technical_source_drift,receipt_name='base_v21_physical_verification.json')
    report=read(root/'base_v21_physical_verification.json')
    report.update(revision=actual['revision'],input_scheme=SCHEME,stage=actual['stage'],arm_bindings=bindings,
        actual_method_names=actual['actual_method_names'],base_verifier_sha256=report['verifier_sha256'],
        verifier_sha256=sha(__file__),base_receipt_sha256=sha(root/'base_v21_physical_verification.json'),
        chain_counts=dict(TOTAL),source_roster_original40_coverage144_unchanged=True,
        first_emitted_prefix_reconstructed_from_current_belief_support_only=True,
        immutable_model_forecast_is_not_actual_future_observation=True,
        alias_and_input_format_shadows_only_no_raw_physics_score_or_quota_shadow=True)
    assert Path(receipt_name).name==receipt_name
    with (root/receipt_name).open('x',encoding='utf-8') as stream:json.dump(report,stream,ensure_ascii=False,indent=2)
    return {k:v for k,v in report.items() if k not in ('prediction_hashes','input_receipt_sha256','helper_sha256')}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--source-root',type=Path);p.add_argument('--source-archive',type=Path)
    p.add_argument('--allow-technical-source-drift',action='store_true');p.add_argument('--receipt-name',default='independent_verification.json')
    a=p.parse_args();print(json.dumps(verify_root(a.root,source_root=a.source_root,source_archive=a.source_archive,
        allow_technical_source_drift=a.allow_technical_source_drift,receipt_name=a.receipt_name),ensure_ascii=False))
