"""Independent runtime audit of V24 joint roots and observed continuation policies.

The schema adapter is added when the final runtime contract is available.
The policy core below uses only frozen scalar sensors, polynomial dynamics
and continuous geometry: no policy, planner or branch generator is imported.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import verify_recovery_window_chain_v22 as v22

base=v22.base
read,sha,equal,same=v22.read,v22.sha,v22.equal,v22.same
METHODS=('branch_translation','joint_trunk')
PROFILES=((15,.98,1.8,False),(15,.66,1.8,False),(30,.34,1.5,False),
          (150,.98,2.1,True),(135,.98,2.0,True),(0,.0,1.0,False))
ORIGINAL_WORK=base.v19.audit_work
ORIGINAL_JOB=base._audit_job
ORIGINAL_CONDITIONED=v22.conditioned_reference
POLICIES=[]
TOTAL=Counter()
JOINT_VALUES={}
INCOMING_JOINT={}
JOINT_OPTIONS=[]
ORIGINAL_PAD=base.v14.padded_seed_reference
CURRENT_TRANSLATION_COUNTS={}


def canonical_token(value):
    """Convert scalar sensor containers without touching quantized values."""
    return base.scalar._repr_tokens([value])[0]


def audit_delayed_policy(decision,paths_by_mode,meta,cfg,*,cycle_steps=8,wait_steps=3,
                         logged_splits=None,consume_pending=True):
    """Check physically executable feedback paths and their observation history.

    A root control block lasts the already committed .5s plus the pending .3s.
    Every later block uses observations only through its request snapshot,
    three sensing ticks before release. No true mode enters the control check:
    modes label counterfactual worlds solely for scalar observation generation.
    """
    dt=float(cfg['dt']);assert cycle_steps==8 and wait_steps==3 and dt==.1
    mask=int(decision['mask']);modes=[k for k in range(6) if mask&(1<<k)]
    paths={int(k):np.asarray(v,float) for k,v in paths_by_mode.items()}
    assert set(paths)==set(modes),'A policy must specify every root-supported world'
    count=len(paths[modes[0]])
    assert count>=cycle_steps+1 and all(p.shape==(count,5) and np.isfinite(p).all() for p in paths.values())
    start=float(decision['planned_t']);times=start+np.arange(count)*dt
    equal(start,float(decision['t'])+wait_steps*dt,'Conditional-policy clock starts after the fixed pending interval')
    initial=np.asarray(decision['planned_state'],float)
    for mode in modes:
        same(paths[mode][0],initial,'Every observation branch starts at the same compensated physical state')
        same(paths[mode][:cycle_steps+1],paths[modes[0]][:cycle_steps+1],
             'Shared committed .5s and pending .3s cannot change before the first new release')
    histories={k:[] for k in modes};support={k:set(modes) for k in modes}
    if consume_pending:
        waiting=np.asarray(decision['waiting_states'],float)
        assert waiting.shape==(wait_steps+1,5) and np.isfinite(waiting).all()
        same(waiting[0],decision['state'],'Known pending input starts at the actual request state')
        same(waiting[-1],initial,'Known issued pending input reaches the common root state')
        pending_times=decision['t']+np.arange(1,len(waiting))*dt
        for j in range(1,len(waiting)):
            base.cubic.audit_cubic_segment(waiting[j-1],waiting[j],dt)
            for mode in modes:
                assert base.physical.chord_clearance_reference(meta,cfg,waiting[j-1],waiting[j],
                    decision['t']+(j-1)*dt,pending_times[j-1],mode),'Pending sensing input is not physically admissible'
            base.cubic.audit_committed_cubic_safety(meta,cfg,waiting[j-1],waiting[j],
                decision['t']+(j-1)*dt,pending_times[j-1],mask)
        rows,_,_=base.scalar.observation_tokens_scalar(meta,waiting[1:].tolist(),pending_times.tolist())
        for j in range(len(pending_times)):
            for mode in modes:
                actual=rows[mode][j]
                support[mode]={other for other in support[mode] if rows[other][j]==actual}
                histories[mode].append(canonical_token(actual))
    # Snapshots are saved immutably. Later pending observations may narrow the
    # live support, but cannot change the already computed released command.
    history_at={0:deepcopy(histories)};support_at={0:deepcopy(support)}
    detection=np.empty((count,len(modes)),dtype=bool);tokens_at=[];counts=Counter()
    for j in range(count):
        tokens={}
        for column,mode in enumerate(modes):
            if j:
                base.cubic.audit_cubic_segment(paths[mode][j-1],paths[mode][j],dt)
                assert base.physical.chord_clearance_reference(meta,cfg,paths[mode][j-1],paths[mode][j],
                    times[j-1],times[j],mode),'Conditional translation violates inflated continuous admission'
                base.cubic.audit_committed_cubic_safety(meta,cfg,paths[mode][j-1],paths[mode][j],
                    times[j-1],times[j],1<<mode)
                counts['continuous_branch_intervals']+=1
            rows,seen,_=base.scalar.observation_tokens_scalar(meta,[paths[mode][j].tolist()],[float(times[j])])
            actual=rows[mode][0];tokens[mode]=canonical_token(actual);detection[j,column]=bool(seen[0][mode])
            # j0 has already been consumed as the last known pending sensor.
            if j:
                support[mode]={other for other in support[mode] if rows[other][0]==actual}
                histories[mode].append(tokens[mode])
                assert mode in support[mode],'Actual mode was excluded by its own scalar evidence'
        tokens_at.append(tokens)
        if j:history_at[j]=deepcopy(histories);support_at[j]=deepcopy(support)
    releases=[]
    for release in range(cycle_steps,count-1,cycle_steps):
        snapshot=release-wait_steps
        groups={}
        for mode in modes:
            key=repr(history_at[snapshot][mode])
            groups.setdefault(key,[]).append(mode)
        end=min(release+cycle_steps,count-1)
        for group in groups.values():
            reference=paths[group[0]][release:end+1]
            for mode in group[1:]:
                same(paths[mode][release:end+1],reference,
                     'Equal request-snapshot histories must share translation and yaw until the next release')
                counts['equal_history_control_block_pairs']+=1
        partition=sorted(sum(1<<k for k in group) for group in groups.values())
        posterior={str(k):sum(1<<other for other in support_at[snapshot][k]) for k in modes}
        releases.append(dict(request_step=snapshot,release_step=release,partition=partition,posterior_masks=posterior))
        counts['delayed_policy_release_checks']+=1
    if logged_splits is not None:
        equal(logged_splits,releases,'Logged branch masks and release times reconstructed from scalar snapshot histories')
    return dict(counts=dict(counts),root_mask=mask,modes=modes,times=times,detections=detection,
        releases=releases,tokens=tokens_at,history_at=history_at,support_at=support_at,
        paths=paths,causal=True,physics=True)


def continuation_reference(state,times,modes,index,side_axis,side_sign,meta,cfg):
    assert 0<=index<len(PROFILES) and side_axis in (0,1) and side_sign in (-1,1)
    targets,_,mean=base.v20.forecasts(meta,times,sum(1<<k for k in modes))
    lead=np.asarray(state[2:4],float).copy()
    if np.linalg.norm(lead)<1e-8:lead=np.array([math.cos(state[4]),math.sin(state[4])])
    lead/=np.linalg.norm(lead);outward=np.array([-lead[1],lead[0]])
    if outward[side_axis]*side_sign<0:outward=-outward
    angle,fraction,duration,brake=PROFILES[index]
    acceleration=1.5*fraction*(math.cos(math.radians(angle))*lead+math.sin(math.radians(angle))*outward)
    steps=round(duration/cfg['dt']);path=[np.asarray(state,float).copy()]
    for j in range(1,len(times)):
        old=np.asarray(path[-1],float);v=old[2:4]
        if j<=steps:delta=cfg['dt']*acceleration
        elif brake:delta=-v*min(1.,.98*1.5*cfg['dt']/max(np.linalg.norm(v),1e-12))
        else:delta=np.zeros(2)
        new=v+delta;new/=max(1.,np.linalg.norm(new)/3.)
        p=old[:2]+.5*cfg['dt']*(v+new)
        yaw=base.v16.yaw_reference(old[4],mean[j],p,cfg['dt'])
        path.append([*p,*new,yaw])
    return np.asarray(path)


def motion_cost(path,dt):
    path=np.asarray(path)
    return float(.01*np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1).sum()+
        .002*np.square(np.diff(path[:,2:4],axis=0)).sum()/dt)


def task_at(initial,detection,times,cfg):
    status=deepcopy(initial)
    for j in range(1,len(times)):
        status=base.scalar._tracking_reference(status,bool(detection[j]),float(times[j]),cfg)
        if status['recovered']:status=base.scalar._fresh_tracking()
    return status


def delayed_splits_reference(path,times,modes,preferred,meta):
    tokens,_,_=base.scalar.observation_tokens_scalar(meta,path.tolist(),times.tolist())
    targets,_,_=base.v20.forecasts(meta,times,sum(1<<k for k in modes))
    preferred_group={k for k in modes if np.array_equal(targets[:,k],targets[:,preferred])}
    first={}
    for release in range(8,len(path)-1,8):
        request=release-3;groups={}
        for mode in modes:groups.setdefault(repr(tokens[mode][:request+1]),[]).append(mode)
        for group in groups.values():
            if set(group)&preferred_group or any(k in first for k in group):continue
            for k in group:first[k]=(release,tuple(group))
    return sorted(set(first.values()))


def audit_translation_work(decisions,quota=24):
    shadow=deepcopy(decisions);counts=Counter()
    for original,decision in zip(decisions,shadow):
        if decision['solver_error'] is not None:continue
        work=original['info']['candidate_work'];translation=original['info'].get('branch_translation')
        charge=0 if translation is None else translation['branch_charge']
        assert isinstance(charge,int) and charge in (0,6)
        equal(work.get('branch_charge',0),charge,'Every constructed six-profile bank consumes Q24 units')
        equal(work['total'],work['exact_evaluated']+work['nominal_bank_charge']+charge,'Total work includes translational alternatives')
        assert work['total']<=quota
        old=decision['info']['candidate_work'];old['total']-=charge;old['cap']-=charge
        # The frozen checker receives the residual allocation; its exact unit
        # ledger, stage/admission and chosen candidate remain untouched.
        check=ORIGINAL_WORK([decision],quota-charge)
        counts.update(check);counts['translation_bank_units']+=charge
        counts['translation_banks_charged']+=int(charge>0)
    return dict(counts)


def audit_work(decisions,quota=24):
    counts=Counter()
    for original in decisions:
        decision=deepcopy(original)
        if decision['solver_error'] is not None:
            counts.update(audit_translation_work([decision],quota));continue
        work=decision['info']['candidate_work'];joint=decision['info'].get('joint_trunk')
        trunk=0 if joint is None else joint['trunk_charge'];child=0 if joint is None else joint['child_charge']
        assert trunk in (0,3) and isinstance(child,int) and 0<=trunk+child<=10
        equal(work.get('joint_trunk_charge',0),trunk,'Charged three common-root trajectories')
        equal(work.get('joint_child_charge',0),child,'Every queried joint continuation profile is charged')
        work['cap']-=trunk+child;work['total']-=trunk+child
        counts.update(audit_translation_work([decision],quota-trunk-child))
        counts['joint_root_units']+=trunk;counts['joint_child_units']+=child
    return dict(counts)


def first_status(detection,times,initial,cfg):
    task=deepcopy(initial);episodes=int(task['lost']);first=None;lag=0.
    for j in range(1,len(times)):
        old=task['lost'];task=base.scalar._tracking_reference(task,bool(detection[j]),float(times[j]),cfg)
        episodes+=int(task['lost'] and not old)
        if task['recovered']:
            if first is None:first=float(times[j]);lag=first-task['first_miss']
            task=base.scalar._fresh_tracking()
        if task['failed']:break
    if first is None and task['lost']:lag=max(0.,float(times[-1])-task['first_miss'])
    return dict(first=first,first_delay=lag,episodes=episodes,failed=task['failed'],
        terminal_unconfirmed=bool(task['misses']>0 or task['lost']))


def shaped_root(state,forecast,corner,spec,cfg):
    axis,other,sign,side_sign,edge,side=corner
    def goal(a,b):
        point=np.empty(2);point[axis]=edge+sign*a;point[other]=side+side_sign*b;return point
    gate,turn,exit_view=goal(spec[0],spec[1]),goal(spec[4],spec[5]),goal(spec[6],spec[7])
    path=[np.asarray(state,float).copy()];cruise=3.*spec[8];dt=cfg['dt']
    for j in range(1,len(forecast)):
        old=path[-1];beyond=j>spec[3];aim=exit_view if beyond else turn if j>spec[2] else gate
        delta=aim-old[:2];distance=np.linalg.norm(delta)
        speed=min(cruise,math.sqrt(1.5*1.5*distance)) if beyond else cruise
        desired=delta*speed/max(distance,1e-9);dv=desired-old[2:4]
        dv/=max(1.,np.linalg.norm(dv)/(.98*1.5*dt));velocity=old[2:4]+dv
        position=old[:2]+.5*dt*(old[2:4]+velocity)
        yaw=base.v16.yaw_reference(old[4],forecast[j],position,dt)
        path.append(np.array([*position,*velocity,yaw]))
    return np.asarray(path)


def joint_pad(option,t,cfg):
    offset=round((t-option['start_t'])/cfg['dt']);n=round(cfg['horizon_s']/cfg['dt'])+1
    suffix=np.asarray(option['states'],float)[offset:];assert len(suffix)>=1
    path=[row.copy() for row in suffix[:n]]
    while len(path)<n:
        old=path[-1];v=old[2:4];speed=np.linalg.norm(v)
        new=v*max(0.,1.-.98*1.5*cfg['dt']/max(speed,1e-12))
        p=old[:2]+.5*cfg['dt']*(v+new);path.append(np.array([*p,*new,old[4]]))
    return np.asarray(path)


def padded_reference(states,t,mask,meta,cfg):
    option=INCOMING_JOINT.get(round(t,8))
    if option is None:return ORIGINAL_PAD(states,t,mask,meta,cfg)
    offset=round((t-option['start_t'])/cfg['dt']);suffix=np.asarray(option['states'])[offset:]
    shared=min(len(states),len(suffix));n=round(cfg['horizon_s']/cfg['dt'])+1
    if not len(suffix) or len(suffix)>=n or not np.allclose(np.asarray(states)[:shared],suffix[:shared],rtol=0,atol=1e-6):
        return ORIGINAL_PAD(states,t,mask,meta,cfg)
    return joint_pad(option,t,cfg)


def validate_child_query(path,times,observations,group,release,profiles,corner,statuses,meta,cfg,modes):
    cols=[modes.index(k) for k in group];choices=[]
    for local,index in enumerate(profiles):
        candidate=continuation_reference(path[release],times[release:],group,index,corner[1],corner[3],meta,cfg)
        if not all(base.physical.chord_clearance_reference(meta,cfg,a,b,times[release+j],times[release+j+1],k)
            for j,(a,b) in enumerate(zip(candidate,candidate[1:])) for k in group):continue
        det=np.asarray([base.v20.scalar_camera(candidate,times[release:],k,meta) for k in group]).T
        full=np.vstack((observations[:release+1,cols],det[1:]))
        outcomes=[first_status(full[:,i],times,statuses[k],cfg) for i,k in enumerate(group)]
        if any(o['failed'] or o['terminal_unconfirmed'] for o in outcomes):continue
        score=(sum(o['episodes']>1 for o in outcomes),max(o['first_delay'] for o in outcomes),
            int((~det).sum()),motion_cost(candidate,cfg['dt']),local)
        choices.append((score,index,candidate,det))
    return min(choices,key=lambda row:row[0]) if choices else None


def audit_root_search(d,meta,cfg,statuses):
    trace=d['info']['joint_trunk'];counts=Counter();assert abs(d['planned_t']-1.1)<1e-8
    modes=[k for k in range(6) if d['mask']&(1<<k)]
    times=d['planned_t']+np.arange(round((cfg['episode_s']-d['planned_t'])/cfg['dt'])+1)*cfg['dt']
    targets,_,_=base.v20.forecasts(meta,times,d['mask']);state=np.asarray(d['planned_state'])
    setup=v22.crossing_reference(meta,state,targets,modes,times);assert setup is not None
    corner,cross,preferred=setup;equal(trace['corner'],corner,'Joint root corner from all snapshot hypotheses')
    equal(trace['root_mask'],d['mask'],'Joint root prior support');equal(trace['preferred_mode'],preferred,'Causal preferred forecast')
    differing=[k for k in modes if not np.array_equal(targets[:,preferred],targets[:,k])]
    assert differing
    tokens=np.rint(targets[:,:,:2]/.25).astype(int)
    possible=np.flatnonzero(np.any(tokens[:,preferred,None]!=tokens[:,differing],axis=(1,2)))
    assert len(possible);gate=max(8,((int(possible[0])+3+7)//8)*8)-3
    assert gate>=18 and gate+8<cross
    equal(trace['informative_request_t'],times[gate],'Potential informative request respects the delayed lattice')
    equal(trace['root_release_t'],d['planned_t'],'Root absolute release')
    equal(trace['corner_cross_t'],times[cross],'Predicted building-flank crossing')
    axis,_,sign,_,edge,_=corner;lead=(edge-state[axis])*sign
    moving=[-8.,.50,gate-16,cross-3,.4,.85,1.1,-1.8,.993]
    wider=[-10.,2.25,gate-16,cross,.4,.55,1.1,-1.8,.94]
    direct=[-.60*lead,.85,gate-16,cross,1.4,.55,1.1,-1.8,.993]
    specs=np.asarray([wider,moving,direct] if gate*cfg['dt']>4. else [moving,direct,wider])
    same(trace['specs'],specs,'Fixed root-shaping rule, independent of actual target mode')
    roots=[shaped_root(state,targets[:,preferred,:2],corner,spec,cfg) for spec in specs]
    for path in roots:
        for a,b in zip(path,path[1:]):base.cubic.audit_cubic_segment(a,b,cfg['dt'])
    equal(trace['trunk_charge'],3,'All three generated shaped roots are charged')
    observations={i:np.asarray([base.v20.scalar_camera(p,times,k,meta) for k in modes]).T for i,p in enumerate(roots)}
    nominal={i:values.copy() for i,values in observations.items()};nodes={i:[] for i in range(3)};charge=0
    for record in trace['evaluations']:
        row=record['root_candidate_id'];release=record['release_step'];group=tuple(record['group'])
        assert 0<=row<3 and (release,group) in delayed_splits_reference(roots[row],times,modes,preferred,meta)
        profiles=list(((4,3) if len(group)==1 else (0,3))[:10-3-charge]);assert profiles
        equal(record['profiles'],profiles,'Charged finite child-profile subset and shared ten-unit joint limit')
        charge+=len(profiles)
        result=validate_child_query(roots[row],times,observations[row],group,release,profiles,corner,statuses,meta,cfg,modes)
        if result is None:assert 'winner' not in record;continue
        score,index,path,det=result;equal(record['winner'],index,'Independent scalar/absolute-deadline child winner')
        node=dict(release_step=release,request_step=release-3,release_t=float(times[release]),request_t=float(times[release-3]),
            mask=sum(1<<k for k in group),modes=list(group),root_mask=d['mask'],preferred=preferred,
            side_axis=corner[1],side_sign=corner[3],profile=index,states=path,first_failure_mass=0.)
        nodes[row].append(node);cols=[modes.index(k) for k in group];observations[row][release+1:,cols]=det[1:]
        counts['independently_selected_joint_children']+=1
    equal(trace['child_charge'],charge,'Every logged attempted child evaluation, including failures, is charged')
    root_group=[k for k in modes if np.array_equal(targets[:,k],targets[:,preferred])]
    options=[]
    for option in trace['options']:
        row=option['bank_id'];path=roots[row]
        for key,value in (('prefix_id',275+row),('tail_id',2705+row),('start_t',d['planned_t']),('corner',corner),
            ('preferred',preferred),('credited_modes',root_group),('modes',modes)):
            equal(option[key],value,'Selected joint option provenance '+key)
        same(option['spec'],specs[row],'Chosen trunk spec');same(option['states'],path,'Independent shaped trunk integration')
        equal(option['children'],[{**n,'states':n['states'].tolist()} for n in nodes[row]],'Logged selected child paths and observable split provenance')
        equal(option['detections'],observations[row].tolist(),'Joint whole-task conditional scalar observations')
        outcomes=[first_status(observations[row][:,i],times,statuses[k],cfg) for i,k in enumerate(modes)]
        equal(option['outcomes'],outcomes,'All-mode first confirmation, absolute deadline and task-terminal outcomes')
        assert nodes[row] and not any(o['failed'] or o['terminal_unconfirmed'] for o in outcomes)
        primary=[first_status(nominal[row][:,modes.index(k)],times,statuses[k],cfg) for k in root_group]
        assert all(not o['failed'] and not o['terminal_unconfirmed'] and o['episodes']<=1 and
            (o['first'] is None or o['first']<=times[gate]+.4+1e-8) for o in primary)
        assert all(nominal[row][gate,modes.index(k)] for k in root_group)
        assert all(base.physical.chord_clearance_reference(meta,cfg,a,b,times[j],times[j+1],k)
            for j,(a,b) in enumerate(zip(path,path[1:])) for k in modes)
        compiled={k:path.copy() for k in modes}
        for child in nodes[row]:
            for k in child['modes']:compiled[k][child['release_step']:]=child['states']
        causal=audit_delayed_policy(d,compiled,meta,cfg);counts.update(causal['counts'])
        equal(causal['detections'].tolist(),option['detections'],'Executed branch-world cameras match predicted joint observations')
        options.append(option);counts['verified_joint_options']+=1
    counts['joint_root_trajectories_reintegrated']+=3;counts['joint_child_profiles_recomputed']+=charge
    return options,dict(counts)


def audit_joint(data,meta,cfg):
    JOINT_VALUES.clear();INCOMING_JOINT.clear();JOINT_OPTIONS.clear()
    counts=Counter();current=None;raw={0:0};run=0
    for s in data['sensors']:run=0 if s['target_detection'] else run+1;raw[round(s['t']/cfg['dt'])]=run
    for d in data['decisions'][data['resume']['inherited_requests']:]:
        if d['solver_error'] is not None:continue
        trace=d['info'].get('joint_trunk')
        if data['metrics']['connector']=='branch_translation':assert trace is None;continue
        assert trace is not None
        INCOMING_JOINT[round(d['planned_t'],8)]=current
        statuses=base.v14.pending_tasks_reference(d,meta,cfg,raw[round(d['t']/cfg['dt'])],True)
        options=[]
        if trace['attempted']:
            options,extra=audit_root_search(d,meta,cfg,statuses);counts.update(extra)
            JOINT_OPTIONS.extend(options)
        else:assert not trace['options'] and trace['trunk_charge']==trace['child_charge']==0 and not trace['evaluations']
        values=list(options)
        if 'retained_from_t' in trace:
            assert current is not None;equal(trace['retained_from_t'],current['start_t'],'Immutable root tree ancestry')
            offset=round((d['planned_t']-current['start_t'])/cfg['dt'])
            same(d['planned_state'],np.asarray(current['states'])[offset],'Retained tree current reachable state')
            assert not any(c['release_t']<=d['planned_t']+1e-8 and c['mask']&d['mask'] for c in current['children'])
            values.append(current)
        entries=[];modes=[k for k in range(6) if d['mask']&(1<<k)];mass=sum(meta['weights'][k] for k in modes)
        for option in values:
            path=joint_pad(option,d['planned_t'],cfg);times=d['planned_t']+np.arange(len(path))*cfg['dt']
            end=int(np.searchsorted(times,cfg['episode_s']+1e-8,side='right'))
            children=[c for c in option['children'] if c['release_t']>d['planned_t']+1e-8 and c['mask']&d['mask']]
            compiled={k:path.copy() for k in modes}
            for child in children:
                release=round((child['release_t']-d['planned_t'])/cfg['dt'])
                if release>=len(path):continue
                mask=child['mask']&d['mask'];tail=ORIGINAL_PAD(child['states'],child['release_t'],mask,meta,cfg)
                for k in modes:
                    if mask&(1<<k):compiled[k][release:]=tail[:len(path)-release]
            det=np.ones((len(path),len(modes)),dtype=bool)
            for col,k in enumerate(modes):det[:end,col]=base.v20.scalar_camera(compiled[k][:end],times[:end],k,meta)
            correction=sum(meta['weights'][k]/mass*motion_cost(compiled[k][:end],cfg['dt']) for k in modes)-motion_cost(path[:end],cfg['dt'])
            entry=dict(t=d['planned_t'],root_mask=d['mask'],nominal_states=path,paths=compiled,detections=det,
                children=children,motion_adjustment=correction)
            POLICIES.append(entry);entries.append(entry)
        JOINT_VALUES[d['request_id']]=entries
        selected=next((o for o in options if d['info']['prefix_id']==o['prefix_id']),None)
        tail=(d['info']['evaluated_policy'] or {}).get('branches',[{}])[0].get('tail_id')
        retained='retained_from_t' in trace and d['info']['prefix_id']==100 and current is not None and tail==current['tail_id']
        equal(trace['selected'],selected is not None,'Actual joint root selection')
        equal(trace['retained'],retained,'Actual same-root-tree retention')
        if selected is not None:current=selected;counts['actually_selected_joint_roots']+=1
        elif not retained:current=None
        if retained:counts['actually_retained_joint_roots']+=1
    return dict(counts)


def audit_translation(data,meta,cfg):
    counts=Counter();prior_children=[];raw={0:0};run=0
    for s in data['sensors']:run=0 if s['target_detection'] else run+1;raw[round(s['t']/cfg['dt'])]=run
    profile_cache={}
    for d in data['decisions'][data['resume']['inherited_requests']:]:
        if d['solver_error'] is not None:continue
        info=d['info'];translation=info.get('branch_translation')
        if data['metrics']['connector'] not in METHODS:assert translation is None;continue
        assert translation is not None
        profile_cache={} # Runtime cache is reset for each decide/horizon.
        equal(translation['nominal_budget'],24,'Original common policy work cap')
        modes=[k for k in range(6) if d['mask']&(1<<k)];mass=sum(meta['weights'][k] for k in modes)
        statuses=base.v14.pending_tasks_reference(d,meta,cfg,raw[round(d['t']/cfg['dt'])],True)
        matches=[c for c in prior_children if abs(c['release_t']-d['planned_t'])<1e-8 and
            d['mask']&c['mask']==d['mask'] and np.allclose(c['states'][0],d['planned_state'],rtol=0,atol=1e-6)]
        expected_candidates=[dict(prefix_id=290,tail_id=2900)] if len(matches)==1 else []
        equal(translation['execution_candidates'],expected_candidates,'Only an earlier actually selected conditional child can become a candidate')
        branches=(info['evaluated_policy'] or {}).get('branches',[]);tail=branches[0]['tail_id'] if branches else -1
        equal(translation['selected_branch'],info['prefix_id']==290 and tail==2900,'Actual translational-child selection')
        used=translation['used_child']
        if used is not None:
            assert info['prefix_id']==290 and len(matches)==1
            equal(used,matches[0],'Executed child is immutable provenance from the preceding issued policy')
            padded=base.v14.padded_seed_reference(used['states'],d['planned_t'],d['mask'],meta,cfg)
            length=len(d['template_states']);same(d['template_states'],padded[:length],'Actual emitted child motion including legitimate padding')
            counts['actually_used_translation_children']+=1
        else:assert info['prefix_id']!=290
        local=[];query_keys=[]
        for item in translation['considered']:
            equal(item['t'],d['planned_t'],'Conditional policy has the actual planning origin')
            equal(item['root_mask'],d['mask'],'Conditional policy root is the snapshot support')
            assert item['preferred'] in modes
            path=np.asarray(item['nominal_states'],float);times=item['t']+np.arange(len(path))*cfg['dt']
            full=round(cfg['horizon_s']/cfg['dt'])+1;assert path.shape==(full,5)
            same(path[0],d['planned_state'],'Root of every considered conditional policy')
            nominal=np.asarray([base.v20.scalar_camera(path,times,k,meta) for k in modes]).T
            splits=delayed_splits_reference(path,times,modes,item['preferred'],meta)
            compiled={k:path.copy() for k in modes};children=item['children'];occupied=set()
            end=int(np.searchsorted(times,cfg['episode_s']+1e-8,side='right'));correction=0.
            for child in children:
                release=int(child['release_step']);group=tuple(child['modes']);node_mask=sum(1<<k for k in group)
                assert (release,group) in splits and not occupied.intersection(group)
                occupied.update(group)
                for key,value in (('request_step',release-3),('release_t',times[release]),('request_t',times[release-3]),
                    ('mask',node_mask),('root_mask',d['mask']),('preferred',item['preferred'])):
                    equal(child[key],value,'Observation-conditioned split and physical release '+key)
                assert release>=8 and release%8==0 and release+2<end
                side_axis,side_sign=child['side_axis'],child['side_sign']
                initial={k:task_at(statuses[k],nominal[:,modes.index(k)][:release+1],times[:release+1],cfg) for k in group}
                key=(round(times[release],8),group,path[release].tobytes(),side_axis,side_sign,
                    repr([(initial[k]['misses'],initial[k]['first_miss'],initial[k]['deadline'],initial[k]['reid_run'],initial[k]['failed']) for k in group]))
                query_keys.append(key)
                if key not in profile_cache:
                    ranked=[]
                    groupmass=sum(meta['weights'][k] for k in group)
                    for index in range(6):
                        candidate=continuation_reference(path[release],times[release:],group,index,side_axis,side_sign,meta,cfg)
                        safe=all(base.physical.chord_clearance_reference(meta,cfg,a,b,times[release+j],times[release+j+1],k)
                            for j,(a,b) in enumerate(zip(candidate,candidate[1:])) for k in group)
                        if not safe:continue
                        evidence={k:base.v20.scalar_camera(candidate,times[release:],k,meta) for k in group}
                        refs={k:base.v14.trajectory_events_reference(candidate,times[release],1<<k,initial,meta,cfg) for k in group}
                        fail=sum(meta['weights'][k]/groupmass*refs[k]['failure'][k] for k in group)
                        renewed=sum(meta['weights'][k]/groupmass*(base.tracking_profile(evidence[k],times[release:],initial[k],cfg)['second'] is not None) for k in group)
                        loss=sum(meta['weights'][k]/groupmass*refs[k]['loss'][k] for k in group)
                        score=(fail,renewed,loss+motion_cost(candidate[:end-release],cfg['dt']),index)
                        ranked.append((score,candidate,evidence))
                    assert ranked,'Logged child has no independently safe motion profile'
                    profile_cache[key]=ranked
                ranked=profile_cache[key]
                chosen=next(r for r in ranked if r[0][-1]==child['profile'])
                assert not any(base.v19.significantly_less(r[0],chosen[0]) for r in ranked),'Chosen child is materially worse than another charged profile'
                candidate,evidence=chosen[1:]
                same(child['states'],candidate,'Independent bounded turn/coast/braking and rate-limited body yaw')
                equal(child['first_failure_mass'],chosen[0][0],'Child failure probability carries the original absolute deadlines')
                for j in range(len(candidate)-1):
                    base.cubic.audit_cubic_segment(candidate[j],candidate[j+1],cfg['dt'])
                    base.cubic.audit_committed_cubic_safety(meta,cfg,candidate[j],candidate[j+1],times[release+j],times[release+j+1],node_mask)
                for k in group:compiled[k][release:]=candidate
                joined=np.vstack((path[:release],candidate[:end-release]))
                correction+=(motion_cost(joined,cfg['dt'])-motion_cost(path[:end],cfg['dt']))*sum(meta['weights'][k] for k in group)/mass
                counts['independently_reconstructed_translation_children']+=1
            equal(item['motion_adjustment'],correction,'Weighted child-minus-nominal motion cost')
            causal=audit_delayed_policy(d,compiled,meta,cfg)
            equal(item['conditioned_detections'],causal['detections'].tolist(),'Scalar observations on the actual translated conditional paths')
            counts.update(causal['counts']);counts['complete_conditional_policies']+=1
            entry=dict(t=item['t'],root_mask=d['mask'],nominal_states=path,paths=compiled,detections=causal['detections'],
                children=children,motion_adjustment=correction)
            POLICIES.append(entry);local.append(entry)
        assert len(set(query_keys))<=1,'Multiple uncached six-profile child constructions exceed the reserved Q24 budget'
        if query_keys:assert translation['branch_charge']==6
        selected=next((p for p in local+JOINT_VALUES.get(d['request_id'],[]) if np.array_equal(p['nominal_states'],np.asarray(d['template_states'])[:len(p['nominal_states'])])),None)
        equal(translation['selected_policy_children'],[] if selected is None else selected['children'],'Only the actually selected policy installs future children')
        equal(translation['selected_motion_adjustment'],0. if selected is None else selected['motion_adjustment'],'Actual selected policy motion correction')
        prior_children=translation['selected_policy_children']
    return dict(counts)


def physical_score_audit(data,meta,cfg,score_every=1):
    """Unchanged raw physical replay, with weighted conditional translation motion."""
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
        weighted_motion=motion
        if 'conditioned_detections' in chain:
            weighted_motion=sum(weights[k]*motion_cost(branch_paths[k][forecast_times<=c['episode_s']+1e-8],c['dt']) for k in modes)
        translation=info.get('branch_translation')
        if translation is not None:
            equal(translation['selected_motion_adjustment'],weighted_motion-motion,'Independent selected weighted translation-motion correction')
        conditioned=sum(weights[k]*ref['loss'][k] for k in modes)+weighted_motion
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


def conditioned_reference(path,times,modes,meta,cfg,preferred):
    mask=sum(1<<k for k in modes)
    match=next((p for p in POLICIES if abs(p['t']-times[0])<1e-8 and p['root_mask']==mask and
        np.array_equal(p['nominal_states'],np.asarray(path))),None)
    if match is not None:return match['detections'],[],match['paths']
    return ORIGINAL_CONDITIONED(path,times,modes,meta,cfg,preferred)


def bank_hook(data,meta,cfg):
    counts=Counter(CURRENT_TRANSLATION_COUNTS);shadow=deepcopy(data)
    shadow['metrics']['connector']='anticipatory_view' if data['metrics']['connector']=='phase_switch' else 'before_recovery'
    for d in shadow['decisions'][shadow['resume']['inherited_requests']:]:
        if d['solver_error'] is not None:continue
        if d['info']['prefix_id']==290:
            d['info']['prefix_id']=0;d['info']['before_recovery']['selected']=False
            counts['child_label_shadows_only_in_old_generator_callback']+=1
    counts.update(v22.bank_hook(shadow,meta,cfg));TOTAL.update(counts)
    return dict(counts)


def verify_episode(data,cp,source,meta,cfg,*,quota=24,score_every=1):
    global CURRENT_TRANSLATION_COUNTS
    POLICIES.clear();CURRENT_TRANSLATION_COUNTS=audit_joint(data,meta,cfg)
    CURRENT_TRANSLATION_COUNTS=dict(Counter(CURRENT_TRANSLATION_COUNTS)+Counter(audit_translation(data,meta,cfg)))
    descriptive={'raw_alias','actual_planner_module','actual_planner_class','planner_display_name','execution_method'}
    adapted=dict(data,metrics={k:v for k,v in data['metrics'].items() if k not in descriptive})
    result=v22.ORIGINAL_EPISODE(adapted,cp,source,meta,cfg,quota=quota,score_every=score_every)
    result['metrics']=data['metrics']
    return result


def audit_job(job):
    """Initialize callbacks explicitly in spawned read-only audit processes."""
    v22.SCHEME='uniform_08'
    with patch.object(base,'METHODS',METHODS),\
            patch.object(base,'checkpoint_reference',v22.checkpoint_reference),patch.object(base,'verify_checkpoint',v22.verify_checkpoint),\
            patch.object(base,'verify_episode_v21',verify_episode),patch.object(base,'audit_banks',bank_hook),\
            patch.object(base.v19,'audit_work',audit_work),patch.object(base.v14,'verify_episode_v14',physical_score_audit),\
            patch.object(base.v14,'padded_seed_reference',padded_reference):
        return ORIGINAL_JOB(job)


def verify_root(root,*,source_root=None,source_archive=None,allow_technical_source_drift=False,workers=4,
                receipt_name='independent_verification.json'):
    root=Path(root);actual=read(root/'plan.json');manifest=read(root/actual['checkpoint_manifest_file'])
    assert actual['revision']==actual['schema']=='matched_joint_trunk_v24'
    assert actual['input_scheme']=='uniform_08' and actual['work_quota']==24
    contract=actual['experiment_contract'];bindings=actual['arm_bindings']
    assert contract['variant']=='joint_trunk_conditional_translation_v24'
    expected={'branch_translation':'ravp.planner_branch_translation_v23','joint_trunk':'ravp.planner_joint_trunk_v24'}
    for method,module in expected.items():
        equal(bindings[method]['module'],module,'Explicit V23 actual planner binding')
        equal(bindings[method]['execution_method'],'before_recovery','Common frozen execution method')
    assert set(actual['methods'])<=set(METHODS) and len(actual['methods'])==len(set(actual['methods']))
    if not actual['technical']:assert len(actual['checkpoints'])==40 and actual['expected_episodes']==80 and tuple(actual['methods'])==METHODS
    required={'ravp/branch_translation_v23.py','ravp/planner_branch_translation_v23.py','ravp/window_chain_task_fast_v22.py',
        'ravp/window_chain_fast_v22.py','experiments/run_joint_trunk_v24.py','experiments/run_recovery_window_chain_v22.py',
        'experiments/run_budget_v7.py','ravp/joint_trunk_v24.py','ravp/planner_joint_trunk_v24.py'}
    assert required<=set(actual['source_sha256'])
    for e in actual['episode_files']:
        data=read(root/e['file']);binding=bindings[e['method']]
        for key,value in (('actual_planner_module',binding['module']),('planner_display_name',e['method']),
            ('execution_method','before_recovery'),('raw_alias',e['method'])):
            equal(data['metrics'][key],value,'Raw method alias preserves actual treatment provenance '+key)
    original_read=base.read
    def format_read(path):
        value=original_read(path)
        if Path(path).resolve()==(root/'plan.json').resolve():
            value=deepcopy(value);value.update(revision='matched_recovery_resume_v21',schema='matched_recovery_resume_v21',
                preloss_lead_s=2.4,experiment_contract=value['experiment_contract']['planner_contracts']['joint_trunk'])
        elif Path(path).resolve()==(root/actual['checkpoint_manifest_file']).resolve():
            value=deepcopy(value);value['preloss_lead_s']=2.4
        return value
    TOTAL.clear();v22.TOTAL.clear();v22.SCHEME='uniform_08'
    with patch.object(base,'read',format_read),patch.object(base,'METHODS',METHODS),\
            patch.object(base,'FIELDS',tuple(manifest['engine_input_fields'])),\
            patch.object(base,'checkpoint_reference',v22.checkpoint_reference),patch.object(base,'verify_checkpoint',v22.verify_checkpoint),\
            patch.object(base,'verify_episode_v21',verify_episode),patch.object(base,'audit_banks',bank_hook),\
            patch.object(base.v19,'audit_work',audit_work),patch.object(base.v14,'verify_episode_v14',physical_score_audit),\
            patch.object(base,'_audit_job',audit_job),patch.object(base.v14,'padded_seed_reference',padded_reference):
        base.verify_root(root,workers=workers,score_every=1,source_root=source_root,source_archive=source_archive,
            allow_technical_source_drift=allow_technical_source_drift,receipt_name='base_v21_physical_verification.json')
    report=read(root/'base_v21_physical_verification.json')
    report.update(revision=actual['revision'],input_scheme='uniform_08',stage=actual['stage'],arm_bindings=bindings,
        actual_method_names=actual['actual_method_names'],base_verifier_sha256=report['verifier_sha256'],verifier_sha256=sha(__file__),
        parent_v22_verifier_sha256=sha(v22.__file__),base_receipt_sha256=sha(root/'base_v21_physical_verification.json'),
        translation_counts=report['bank_counts'],audit_workers=workers,fixed_committed_and_pending_prefix_checked=True,
        release_uses_request_snapshot_history_not_live_pending_history=True,
        all_selected_child_profiles_scalar_camera_tracking_and_continuous_clearance_checked=True,
        actual_child_execution_requires_previously_selected_policy_ancestry=True,
        weighted_conditional_translation_motion_and_original_deadlines_checked=True,
        all_constructed_branch_units_counted_in_q24=True,source_and_raw_files_modified=False)
    assert Path(receipt_name).name==receipt_name
    with (root/receipt_name).open('x',encoding='utf-8') as stream:json.dump(report,stream,ensure_ascii=False,indent=2)
    return {k:v for k,v in report.items() if k not in ('prediction_hashes','input_receipt_sha256','helper_sha256')}

