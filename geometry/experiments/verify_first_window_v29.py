"""Independent three-arm V29 first-confirmation-window audit.

Frozen V28 physics, branch, pending-buffer and same-history checks are reused.
New299 motion and its full post-task buffer are separately reconstructed without
importing its generator/planner, from logged bounded velocity-intent parameters.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import json,math
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.verify_window_margin_v28 import validate_files,verify_option,audit_execution
from experiments.verify_reposition_physics_v25 import case,chamber,clean,read,same,sha
from experiments.verify_bridged_windows_v27 import audit_tree
from experiments.verify_windows_v2 import canonical_key,observation_tokens_scalar,predict_world_scalar,visible_scalar
from experiments.verify_connector_loop_v16 import yaw_reference
METHODS=('bridged_windows','window_margin','first_window');EPS=1e-8
SCHEMAS={'matched_first_window_v29':{
    'bridged_windows':dict(module='ravp.planner_bridged_windows_v27',planner_class='Planner',role='frozen_v27'),
    'window_margin':dict(module='ravp.planner_window_margin_targeted_v28',planner_class='Planner',role='v28_targeted_window_margin'),
    'first_window':dict(module='ravp.planner_first_window_v29',planner_class='Planner',role='v29_first_window')}}


def audit_first_option(option,decision,trace,meta,cfg):
    assert option['prefix_id']==299 and option['tail_id']==2990 and not option['children']
    modes=option['modes'];assert len(modes)==1 and decision['mask']==1<<modes[0]
    mode=modes[0];path=np.asarray(option['states']);start=option['start_t'];dt=cfg['dt']
    same(start,decision['planned_t'],'First-window clock');same(path[0],decision['planned_state'],'First-window release state')
    initial=decision['planned_mode_tracking'][mode];assert initial['lost'] and not initial['failed']
    receipt=next(a for a in trace['attempts'] if a['kind']==option['primitive'])
    switches=np.asarray(receipt['switches'],int);velocities=np.asarray(receipt['velocities'],float)
    assert len(velocities)==len(switches)+1 and np.all(np.diff(switches)>=0)
    velocities=velocities/np.maximum(1.,np.linalg.norm(velocities,axis=1,keepdims=True)/3.)
    expected=path[0].copy();task_end=round((cfg['episode_s']-start)/dt);predicted=[]
    for j in range(len(path)):
        targets,buses,_=predict_world_scalar(meta,start+j*dt)
        if j:
            v=expected[2:4]
            if j>task_end:
                cx=float(np.clip(v[0],-.98*1.5*dt,.98*1.5*dt));rest=math.sqrt(max(0.,(.98*1.5*dt)**2-cx*cx))
                change=np.array([-cx,-float(np.clip(v[1],-rest,rest))])
            else:
                desired=velocities[int(np.count_nonzero(j>=switches))];change=desired-v
                change/=max(1.,float(np.linalg.norm(change))/(.98*1.5*dt))
            newv=v+change;p=expected[:2]+.5*dt*(v+newv)
            yaw=yaw_reference(expected[4],np.asarray(targets[mode][:2]),p,dt)
            expected=np.r_[p,newv,yaw];same(path[j],expected,'Independent299 velocity/yaw program')
        predicted.append([visible_scalar(path[j],targets[mode],meta['static'],[buses[mode]],meta['bus_half'],meta['altitude'])])
    same(np.asarray(predicted,dtype=int),np.asarray(option['detections'],dtype=int),'Independent299 whole-path camera')
    samples,triggers,events,status,already=chamber(meta,cfg,path,start,mode,end=cfg['episode_s'],task=initial)
    assert already and not triggers and len(events)==1 and not status['lost'] and not status['failed'] and not status['misses']
    actual=events[0];outcome=option['outcomes'][0]
    same(actual['recovered_at'],outcome['first'],'Independent299 first confirmation')
    same(actual['recovery_time_s'],outcome['first_delay'],'Independent299 first duration')
    assert outcome==receipt['outcome'] and outcome['episodes']==1 and not outcome['failed'] and not outcome['terminal_unconfirmed']
    cap=initial['deadline'];reference=receipt['reference']
    if reference['first'] is not None:cap=min(cap,reference['first']-.2)
    assert actual['recovered_at']<=cap+EPS and actual['recovery_time_s']<=3.+EPS
    return dict(mode=mode,known_at_request=True,first=actual['recovered_at'],duration=actual['recovery_time_s'],deadline=initial['deadline'],reference_cap=cap,primitive=option['primitive'],physical_intervals_including_buffer=len(path)-1,sensor_frames=len(samples))


def verify(root,*,allow_source_mismatch=False):
    root=Path(root);plan=read(root/'plan.json');cfg=plan['config']
    assert plan['schema'] in SCHEMAS and tuple(plan['methods'])==METHODS
    assert plan['arm_bindings']==SCHEMAS[plan['schema']]
    assert plan['work_quota']==24 and plan['transport_ms']==200 and plan['compute_slot_ms']==100
    assert len(plan['episode_files'])==plan['expected_episodes']==3*plan['matched_checkpoints']
    sources=validate_files(root,plan,allow_source_mismatch=allow_source_mismatch)
    checkpoints={c['checkpoint_id']:c for c in plan['checkpoints']};counts=Counter();rows=[];trees=[];branches=[]
    anchors=defaultdict(list);groups=defaultdict(list);roster=set()
    for entry in plan['episode_files']:
        identity=(entry['checkpoint_id'],entry['method'],entry.get('repeat',0));assert identity not in roster;roster.add(identity)
        assert entry['method'] in METHODS and entry.get('repeat',0)==0
        cp=checkpoints[entry['checkpoint_id']];meta=read(root/cp['world_file']);raw=read(root/entry['file'])
        assert raw['metrics']['mode']==cp['source_mode'] and raw['metrics']['method']==entry['method']+'_d200'
        assert raw['metrics']['actual_planner_module']==SCHEMAS[plan['schema']][entry['method']]['module']
        assert raw['metrics']['actual_planner_class']=='Planner'
        skip=raw['resume']['inherited_requests'];decisions=list(raw['decisions'][:skip]);seed=json.dumps(
            [dict(t=d['t'],release=d['release_t'],states=d['execution_states'],policy=d['info'].get('evaluated_policy')) for d in decisions],sort_keys=True)
        prior_children=[];active_margin=None;active_child=None;active_bridge=None;active_first=None
        for decision in raw['decisions'][skip:]:
            info=decision['info'];trace=info.get('window_margin') or {};bridge=info.get('bridged_windows') or {}
            ledger=dict(info['candidate_work']);first=info.get('first_window') or {};first_charge=ledger.pop('first_window_charge',0)
            assert type(first_charge) is int and first_charge==first.get('charge',0)==len(first.get('attempts',[]))
            if entry['method']!='first_window':assert not first and first_charge==0
            ledger['nominal_bank_charge']+=first_charge;counts['first_window_candidate_units']+=first_charge
            first_opts=[o for o in (info.get('joint_trunk') or {}).get('options',[]) if o.get('prefix_id')==299]
            for option in first_opts:
                proof=audit_first_option(option,decision,first,meta,cfg)
                trees.append(dict(task=entry['checkpoint_id'],method=entry['method'],request=decision['t'],release=decision['release_t'],first_window=proof))
                counts['independent_first_window_options']+=1;counts['independent_first_window_intervals']+=len(option['states'])-1
            if first.get('selected'):
                assert info['prefix_id']==299 and len(first_opts)==1
                active_first=first_opts[0];same(decision['execution_states'],active_first['states'][:len(decision['execution_states'])],'Applied first-window controls');counts['selected_first_window']+=1
            elif first.get('retained'):
                assert active_first is not None and info['prefix_id']==100 and info['joint_trunk']['retained']
                offset=round((decision['release_t']-active_first['start_t'])/cfg['dt']);covered=min(len(decision['execution_states']),round((cfg['episode_s']-decision['release_t'])/cfg['dt'])+1)
                same(decision['execution_states'][:covered],active_first['states'][offset:offset+covered],'Retained first-window controls');counts['retained_first_window']+=1
            else:active_first=None
            margin=ledger.pop('window_margin_charge',0)
            assert type(margin) is int and margin==trace.get('charge',0)==len(trace.get('attempts',[]))
            if entry['method']=='bridged_windows':assert not trace and margin==0
            bridge_charge=ledger.pop('bridged_windows_charge',0)
            assert bridge_charge==bridge.get('charge',0)
            if bridge.get('attempted'):assert bridge_charge==1+len(bridge['child_attempts'])
            shared=ledger.pop('shared_windows_charge',0);ledger['nominal_bank_charge']+=margin+bridge_charge+shared
            counts['window_margin_candidate_units']+=margin;counts['bridge_candidate_units']+=bridge_charge
            opts=[o for o in (info.get('joint_trunk') or {}).get('options',[]) if o.get('prefix_id')==298]
            for opt in opts:
                proof=verify_option(opt,decision,meta,cfg)
                trees.append(dict(task=entry['checkpoint_id'],method=entry['method'],request=decision['t'],release=decision['release_t'],**proof))
                counts['independent_margin_trees']+=1;counts['independent_margin_root_intervals']+=proof['root_intervals']
                counts['independent_margin_child_intervals']+=sum(c['continuous_intervals'] for c in proof['children'])
            if trace.get('selected'):
                assert info['prefix_id']==298 and len(opts)==1
                active_margin=opts[0];active_child=None
                same(decision['execution_states'],active_margin['states'][:len(decision['execution_states'])],'Applied window-margin trunk')
                counts['selected_margin_trunks']+=1
            elif trace.get('retained'):
                assert active_margin is not None and info['prefix_id']==100 and info['joint_trunk']['retained']
                offset=round((decision['release_t']-active_margin['start_t'])/cfg['dt'])
                covered=min(len(decision['execution_states']),round((cfg['episode_s']-decision['release_t'])/cfg['dt'])+1)
                same(decision['execution_states'][:covered],active_margin['states'][offset:offset+covered],'Retained window-margin trunk')
                counts['retained_margin_trunks']+=1
            elif not trace.get('child_retained'):active_margin=None
            if bridge.get('selected'):
                opt=next(o for o in info['joint_trunk']['options'] if o['prefix_id']==297)
                audit_tree(opt,decision,meta,cfg);active_bridge=opt;counts['selected_bridge_trunks']+=1
                same(decision['execution_states'][:6],opt['states'][:6],'Frozen bridge controls')
            elif bridge.get('retained'):
                assert active_bridge is not None and info['prefix_id']==100;counts['retained_bridge_trunks']+=1
            else:active_bridge=None
            tr=info.get('branch_translation') or {};child=tr.get('used_child')
            if child is not None and child.get('profile') in ('window_margin_child','early_bridge_stop') and tr.get('selected_branch'):
                assert child in prior_children and decision['mask']&child['mask']==decision['mask']
                same(decision['planned_state'],child['states'][0],'Observed child start')
                same(decision['release_t'],child['release_t'],'Observed child activation clock')
                same(decision['execution_states'][:6],child['states'][:6],'Observed child prefix')
                active_child=child
                branches.append(dict(task=entry['checkpoint_id'],method=entry['method'],profile=child['profile'],
                    request=decision['t'],release=decision['release_t'],mask=decision['mask']))
                counts['applied_margin_children' if child['profile']=='window_margin_child' else 'applied_bridge_children']+=1
            if trace.get('child_retained'):
                assert active_child is not None and active_child['profile']=='window_margin_child' and info['prefix_id']==100
                offset=round((decision['release_t']-active_child['release_t'])/cfg['dt'])
                covered=min(len(decision['execution_states']),round((cfg['episode_s']-decision['release_t'])/cfg['dt'])+1)
                same(decision['execution_states'][:covered],active_child['states'][offset:offset+covered],'Retained observed window-margin child')
                counts['retained_margin_children']+=1
            prior_children.extend(tr.get('selected_policy_children',[]))
            decisions.append(dict(decision,info=dict(info,candidate_work=ledger)))
        result,history=case(dict(raw,decisions=decisions),meta,cfg,'early_reposition');counts.update(result['counts']);counts['episodes']+=1
        counts.update(audit_execution(raw,meta,cfg))
        rows.append(dict(checkpoint_id=entry['checkpoint_id'],method=entry['method'],raw_sha256=sha(root/entry['file']),**result))
        fresh=raw['decisions'][skip:];assert fresh
        anchors[entry['checkpoint_id']].append((seed,fresh[0]))
        for decision in fresh:
            tick=round(decision['t']/cfg['dt'])
            key=(entry['method'],cp['geometry_id'],seed,tick,tuple(map(repr,history[:tick+1])))
            groups[key].append(decision)
    for checkpoint,values in anchors.items():
        assert len(values)==3
        seed,anchor=values[0]
        for other_seed,other in values[1:]:
            assert seed==other_seed
            for field in ('mask','state','tracking','planned_state','pending_start_t','pending_buffer','waiting_states'):assert anchor[field]==other[field],(checkpoint,field)
            counts['identical_input_pairs']+=1
        counts['identical_input_triplets']+=1
    for values in groups.values():
        for other in values[1:]:
            same(values[0]['planned_state'],other['planned_state'],'Same history and same inherited control state')
            same(values[0]['execution_states'],other['execution_states'],'Same history and same issued controls')
            counts['live_equal_history_pairs']+=1
    assert counts['episodes']==plan['expected_episodes']
    return dict(schema='independent_first_window_v29',passed=True,plan_sha256=sha(root/'plan.json'),verifier_sha256=sha(__file__),
        audited_schema=plan['schema'],verified_arm_bindings=plan['arm_bindings'],sources=sources,counts=dict(counts),trees=trees,actual_branches=branches,episodes=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--allow-source-mismatch',action='store_true',help='Technical artifacts only; mismatches stay explicit.')
    args=p.parse_args();result=verify(args.root,allow_source_mismatch=args.allow_source_mismatch)
    with args.out.open('x',encoding='utf8') as stream:json.dump(clean(result),stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(result['counts']))
