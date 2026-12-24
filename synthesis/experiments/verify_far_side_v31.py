"""Strict independent V31 three-arm registered-cohort audit.

Reuse frozen scalar sensing, deadlines and exact swept geometry. Far-side paths
and observed children additionally receive independent intent reconstruction,
all-modal delayed-history checks, acceptance and full post-task buffer replay.
"""
from __future__ import annotations
import argparse,json,math
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.verify_static_approach_v30 import verify_registration,audit_static_option
from experiments.verify_first_window_v29 import audit_first_option
from experiments.verify_window_margin_v28 import validate_files,verify_option,audit_execution
from experiments.verify_reposition_physics_v25 import case,chamber,clean,read,same,sha
from experiments.verify_bridged_windows_v27 import audit_tree
from experiments.verify_far_side_v30_pilot import audit_tree as audit_far_tree
from experiments.verify_windows_v2 import canonical_key,observation_tokens_scalar,predict_world_scalar
from experiments.verify_connector_loop_v16 import yaw_reference
METHODS=('first_window','static_approach','far_side');EPS=1e-8
FAR_SHA='6ea5956b027e6946e486105f9e69317ec5ee51550b20b27f1a0f928ea76f7dd9'
SCHEMAS={'matched_far_side_v31':{
    'first_window':dict(module='ravp.planner_first_window_v29',planner_class='Planner',role='v29_first_window'),
    'static_approach':dict(module='ravp.planner_static_approach_v29',planner_class='Planner',role='v30_static_approach'),
    'far_side':dict(module='ravp.planner_far_side_v30_pilot',planner_class='Planner',role='v31_far_side')}}


def intent_reference(initial,times,velocities,switches,mean_targets,*,brake_after=None,brake_axis=0):
    path=np.empty((len(times),5));path[0]=initial;limit=.98*1.5*.1
    velocities=np.asarray(velocities,float);velocities/=np.maximum(1.,np.linalg.norm(velocities,axis=1,keepdims=True)/3.)
    for j in range(1,len(path)):
        old=path[j-1];v=old[2:4]
        if brake_after is not None and j>brake_after:
            delta=np.zeros(2);delta[brake_axis]=-float(np.clip(v[brake_axis],-limit,limit))
            rest=math.sqrt(max(0.,limit**2-delta[brake_axis]**2));delta[1-brake_axis]=-float(np.clip(v[1-brake_axis],-rest,rest))
        else:
            delta=velocities[int(np.count_nonzero(j>=np.asarray(switches)))]-v
            delta/=max(1.,float(np.linalg.norm(delta))/limit)
        vv=v+delta;pp=old[:2]+.05*(v+vv);yaw=yaw_reference(old[4],mean_targets[j],pp,.1)
        path[j]=np.r_[pp,vv,yaw]
    return path


def audit_far_option(option,decision,trace,meta,cfg):
    assert option.get('far_side') and option['prefix_id']==298 and option['tail_id']==2980
    modes=option['modes'];preferred=option['preferred'];assert preferred==max(modes,key=lambda m:meta['weights'][m])
    root=np.asarray(option['states']);start=option['start_t'];times=start+np.arange(len(root))*cfg['dt']
    targets=np.array([predict_world_scalar(meta,float(t))[0] for t in times]);stop=round((cfg['episode_s']-start)/cfg['dt'])
    expected=intent_reference(root[0],times,trace['root_velocities'],[trace['root_switch']],targets[:,preferred,:2],brake_after=stop,brake_axis=option['corner'][0])
    same(root,expected,'Independent full far-side intent and post-task brake')
    for child in option['children']:
        path=np.asarray(child['states']);offset=child['release_step'];clock=start+offset*cfg['dt']+np.arange(len(path))*cfg['dt']
        tar=np.array([predict_world_scalar(meta,float(t))[0] for t in clock]);weights=np.array(meta['weights'])[child['modes']]
        mean=np.average(tar[:,child['modes'],:2],axis=1,weights=weights)
        expected=intent_reference(path[0],clock,[[0.,0.]],[],mean)
        same(path,expected,'Independent stopped observation-group child')
    proof=audit_far_tree(option,decision,trace,meta,cfg)
    assert trace['charge']==1+len(option['children'])<=3
    for outcome in option['outcomes']:assert outcome['first_delay']<=2.6+EPS
    return dict(first={r['mode']:r['first'] for r in proof['outcomes']},
        children=[dict(request_t=c['request_t'],release_t=c['release_t'],modes=c['modes'],continuous_intervals=len(c['states'])-1) for c in option['children']],
        root_intervals=len(root)-1,far_causal_counts=dict(proof['counts']),outcomes=proof['outcomes'],pending_consumed=True)


def verify(root,*,allow_source_mismatch=False):
    root=Path(root);plan=read(root/'plan.json');cfg=plan['config']
    assert plan['schema'] in SCHEMAS and tuple(plan['methods'])==METHODS
    assert plan['arm_bindings']==SCHEMAS[plan['schema']]
    assert plan['work_quota']==24 and plan['transport_ms']==200 and plan['compute_slot_ms']==100
    assert len(plan['episode_files'])==plan['expected_episodes']==3*plan['matched_checkpoints']
    sources=validate_files(root,plan,allow_source_mismatch=allow_source_mismatch)
    registration=verify_registration(root,plan)
    assert plan['source_sha256']['ravp/planner_far_side_v30_pilot.py']==FAR_SHA
    complete=read(root/'complete.json');assert complete['status']=='completed' and complete['episodes']==plan['expected_episodes'] and complete['frozen_sources_unchanged']
    raw_digests={(x['checkpoint_id'],x['method'],x.get('repeat',0)):x['sha256'] for x in complete['completed_files']}
    assert len(raw_digests)==len(plan['episode_files'])
    checkpoints={c['checkpoint_id']:c for c in plan['checkpoints']};counts=Counter();rows=[];trees=[];branches=[]
    anchors=defaultdict(list);groups=defaultdict(list);roster=set()
    for entry in plan['episode_files']:
        identity=(entry['checkpoint_id'],entry['method'],entry.get('repeat',0));assert identity not in roster;roster.add(identity)
        assert entry['method'] in METHODS and entry.get('repeat',0)==0
        assert sha(root/entry['file'])==raw_digests[identity]
        cp=checkpoints[entry['checkpoint_id']];meta=read(root/cp['world_file']);raw=read(root/entry['file'])
        assert raw['metrics']['mode']==cp['source_mode'] and raw['metrics']['method']==entry['method']+'_d200'
        assert raw['metrics']['actual_planner_module']==SCHEMAS[plan['schema']][entry['method']]['module']
        assert raw['metrics']['actual_planner_class']=='Planner'
        copied=read(root/cp['input_checkpoint_file']);assert raw['sensors'][:len(copied['prefix_sensors'])]==copied['prefix_sensors'];assert raw['decisions'][:len(copied['prefix_decisions'])]==copied['prefix_decisions']
        skip=raw['resume']['inherited_requests'];assert skip==len(copied['prefix_decisions']);decisions=list(raw['decisions'][:skip]);seed=json.dumps(
            [dict(t=d['t'],release=d['release_t'],states=d['execution_states'],policy=d['info'].get('evaluated_policy')) for d in decisions],sort_keys=True)
        prior_children=[];active_margin=None;active_child=None;active_bridge=None;active_first=None;active_far=None;active_far_child=None
        for decision in raw['decisions'][skip:]:
            info=decision['info'];trace=info.get('window_margin') or {};bridge=info.get('bridged_windows') or {}
            work=info['candidate_work'];charges=[v for k,v in work.items() if k.endswith('_charge')]
            assert all(type(v) is int and v>=0 for v in charges)
            assert type(work['exact_evaluated']) is int and len(work['units'])==work['exact_evaluated']
            assert work['cap']==24 and work['total']==sum(charges)+work['exact_evaluated']<=24
            ledger=dict(info['candidate_work']);far=info.get('far_side') or {};far_charge=ledger.pop('far_side_charge',0)
            assert type(far_charge) is int and far_charge==far.get('charge',0)==int(far.get('attempted',False))+len(far.get('children',[])) and 0<=far_charge<=3
            if entry['method']!='far_side':assert not far and far_charge==0
            ledger['nominal_bank_charge']+=far_charge;counts['far_side_candidate_units']+=far_charge
            static=info.get('static_approach') or {};static_charge=ledger.pop('static_approach_charge',0)
            assert type(static_charge) is int and 0<=static_charge<=4 and static_charge==static.get('charge',0)
            if entry['method']=='first_window':assert not static and static_charge==0
            ledger['nominal_bank_charge']+=static_charge;counts['static_approach_candidate_units']+=static_charge
            first=info.get('first_window') or {};first_charge=ledger.pop('first_window_charge',0)
            assert type(first_charge) is int and first_charge==first.get('charge',0)==len(first.get('attempts',[]))
            if entry['method'] not in METHODS:assert not first and first_charge==0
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
                proof=audit_far_option(opt,decision,far,meta,cfg) if opt.get('far_side') else (audit_static_option(opt,decision,static,meta,cfg) if opt.get('static_approach') else verify_option(opt,decision,meta,cfg))
                if opt.get('far_side'):
                    counts['independent_far_side_trees']+=1;counts['far_side_continuous_branch_intervals']+=proof['far_causal_counts']['continuous_branch_intervals'];counts['far_side_delayed_release_checks']+=proof['far_causal_counts']['delayed_policy_release_checks'];counts['far_side_equal_history_blocks']+=proof['far_causal_counts']['equal_history_control_block_pairs']
                if opt.get('static_approach'):
                    counts['independent_static_trees']+=1;counts['static_continuous_branch_intervals']+=proof['static_causal_counts']['continuous_branch_intervals'];counts['static_delayed_release_checks']+=proof['static_causal_counts']['delayed_policy_release_checks'];counts['static_equal_history_blocks']+=proof['static_causal_counts']['equal_history_control_block_pairs']
                trees.append(dict(task=entry['checkpoint_id'],method=entry['method'],request=decision['t'],release=decision['release_t'],**proof))
                counts['independent_margin_trees']+=1;counts['independent_margin_root_intervals']+=proof['root_intervals']
                counts['independent_margin_child_intervals']+=sum(c['continuous_intervals'] for c in proof['children'])
            if trace.get('selected'):
                assert info['prefix_id']==298 and len(opts)==1
                active_margin=opts[0];active_child=None
                same(decision['execution_states'],active_margin['states'][:len(decision['execution_states'])],'Applied window-margin trunk')
                counts['selected_margin_trunks']+=1
                if static.get('selected'):
                    assert active_margin.get('static_approach') and static_charge==1+len(static['branch_groups']);counts['selected_static_trees']+=1
            elif trace.get('retained'):
                assert active_margin is not None and info['prefix_id']==100 and info['joint_trunk']['retained']
                offset=round((decision['release_t']-active_margin['start_t'])/cfg['dt'])
                covered=min(len(decision['execution_states']),round((cfg['episode_s']-decision['release_t'])/cfg['dt'])+1)
                same(decision['execution_states'][:covered],active_margin['states'][offset:offset+covered],'Retained window-margin trunk')
                counts['retained_margin_trunks']+=1
                if static.get('retained'):assert active_margin.get('static_approach');counts['retained_static_trees']+=1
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
            if far.get('selected'):
                active_far=next(o for o in opts if o.get('far_side'));active_far_child=None
                assert info['prefix_id']==298 and far.get('certified') and far_charge>=1
                counts['selected_far_side_trees']+=1
            elif far.get('retained'):
                assert active_far is not None and info['prefix_id']==100 and info['joint_trunk']['retained']
                offset=round((decision['release_t']-active_far['start_t'])/cfg['dt']);covered=min(len(decision['execution_states']),round((cfg['episode_s']-decision['release_t'])/cfg['dt'])+1)
                same(decision['execution_states'][:covered],active_far['states'][offset:offset+covered],'Retained far-side trunk');counts['retained_far_side_trees']+=1
            elif far.get('child_selected'):
                assert active_far is not None and child in active_far['children'] and child.get('far_side') and tr.get('selected_branch') and info['prefix_id']==290
                assert decision['mask']&child['mask']==decision['mask']
                same(decision['t'],child['request_t'],'Far-side actual observed request');same(decision['release_t'],child['release_t'],'Far-side actual delayed release')
                active_far_child=child;counts['applied_far_side_children']+=1
            elif far.get('child_retained'):
                assert active_far_child is not None and info['prefix_id']==100 and info['joint_trunk']['retained']
                offset=round((decision['release_t']-active_far_child['release_t'])/cfg['dt']);covered=min(len(decision['execution_states']),round((cfg['episode_s']-decision['release_t'])/cfg['dt'])+1)
                same(decision['execution_states'][:covered],active_far_child['states'][offset:offset+covered],'Retained far-side observed child');counts['retained_far_side_children']+=1
            else:
                active_far=None;active_far_child=None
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
    return dict(schema='independent_far_side_v31',passed=True,plan_sha256=sha(root/'plan.json'),verifier_sha256=sha(__file__),
        audit_helpers_sha256={name:sha(ROOT/name) for name in ('experiments/verify_static_approach_v30.py','experiments/verify_first_window_v29.py','experiments/verify_window_margin_v28.py','experiments/verify_far_side_v30_pilot.py','experiments/verify_joint_runtime_v24.py')},
        registration=registration,completion_sha256=sha(root/'complete.json'),audited_schema=plan['schema'],verified_arm_bindings=plan['arm_bindings'],sources=sources,counts=dict(counts),trees=trees,actual_branches=branches,episodes=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--allow-source-mismatch',action='store_true',help='Technical artifacts only; source mismatches are explicit.')
    args=p.parse_args();result=verify(args.root,allow_source_mismatch=args.allow_source_mismatch)
    with args.out.open('x',encoding='utf8') as stream:json.dump(clean(result),stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(result['counts']))
