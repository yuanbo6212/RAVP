"""Independent V32 common-bank policy, execution and fixed-budget audit.

Provisional proposals may fail their task. The entire candidate/world matrix
is reconstructed before acceptance or a single/observed assignment is checked.
No V32 planner, execution runtime or outcome scorer is imported.
"""
from __future__ import annotations
import argparse,hashlib,json,math
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.verify_static_approach_v30 import verify_registration as old_registration,audit_static_option,LOCKS
from experiments.verify_first_window_v29 import audit_first_option
from experiments.verify_window_margin_v28 import validate_files,verify_option,audit_execution
from experiments.verify_reposition_physics_v25 import case,chamber,clean,read,same,sha
from experiments.verify_bridged_windows_v27 import audit_tree
from experiments.verify_far_side_v31 import intent_reference
from experiments.verify_joint_runtime_v24 import audit_delayed_policy
from experiments.verify_windows_v2 import canonical_key,observation_tokens_scalar,predict_world_scalar,visible_scalar,_fresh_tracking,_tracking_reference
from experiments.verify_execution_delay_v12 import dynamics_reference,chord_clearance_reference
from experiments.verify_windows_v4 import audit_committed_cubic_safety

METHODS=('shared_suffix','conditional_window');EPS=1e-8
SCHEMAS={'matched_window_policy_v32':{
    'shared_suffix':dict(module='ravp.planner_shared_suffix_v32',planner_class='Planner',role='v32_shared_suffix'),
    'conditional_window':dict(module='ravp.planner_window_policy_v32',planner_class='Planner',role='v32_conditional')}}
FAR_SHA='6ea5956b027e6946e486105f9e69317ec5ee51550b20b27f1a0f928ea76f7dd9'
ALL_MANIFEST='bb673d52727501c7d4ada53025189a03cbbf0e063b8c750624d7985d634aee1c'
ALL_COVERAGE='21b1565054d167537b090f293d40f12b6322b56daa1b4776cddd9ccc71b8763b'
ALL_REGISTRATION='ab040596045ed8dd4cde80a7ca04482840273867f00dfcc4755e6f99f92de8cd'
ALL_RECEIPT='9600fc97dbb0159c5d918b171f84b4525e2b7cf2dd6267244d95e1a928e1eecf'
SOURCE_LOCK='e22ce79abbdf1211ed3914e937b465d58b905bb436a1ad5e6867b6bbcf516b7f'


def verify_registration(root,plan):
    seeds=tuple(sorted({g['seed'] for g in plan['geometries']}))
    if seeds!=(1061,1062,1063,1064):return old_registration(root,plan)
    for file,digest in LOCKS.items():assert plan['source_sha256'][file]==digest
    assert plan['checkpoint_manifest_sha256']==ALL_MANIFEST and plan['coverage_sha256']==ALL_COVERAGE
    manifest=read(root/plan['checkpoint_manifest_file']);coverage=read(root/plan['coverage_file'])['rows']
    assert manifest['source_revision']=='preregistered_all_mode_prefix_v32'
    assert manifest['holdout_lock_sha256']==SOURCE_LOCK and manifest['all_mode_registration_sha256']==ALL_REGISTRATION
    assert manifest['enrollment_uses_dense_future_outcomes'] is False and manifest['new_treatment_outcomes_used_for_selection'] is False
    assert len(plan['geometries'])==24 and len(manifest['checkpoints'])==len(coverage)==144
    intended={(g['geometry_id'],m) for g in plan['geometries'] for m in range(6)}
    assert intended=={(c['geometry_id'],c['source_mode']) for c in coverage}
    assert all(c['eligible'] and c['eligibility']=='registered_all_modes' for c in coverage)
    selected={c['checkpoint_id'] for c in plan['checkpoints']};all_ids={c['checkpoint_id'] for c in manifest['checkpoints']}
    assert selected<=all_ids
    if not plan['technical']:assert selected==all_ids
    for c in plan['checkpoints']:
        cp=read(root/c['input_checkpoint_file'])
        assert cp['source_future_outcomes_used'] is False and cp['source_recovery_event'] is None
        assert cp['source_first_miss_t'] is None and cp['source_first_confirmation_t'] is None
        assert not any(s['reset_after_recovery'] for s in cp['prefix_sensors'])
    return dict(portable=True,cohort='all_modes',seeds=seeds,registered_maps=24,registered_source_tasks=144,
        selected_tasks=len(selected),manifest_sha256=ALL_MANIFEST,coverage_sha256=ALL_COVERAGE,
        all_mode_registration_sha256=ALL_REGISTRATION,independent_input_receipt_sha256=ALL_RECEIPT,
        enrollment_uses_future_outcomes=False)


def first_and_task(detections,times,initial,cfg):
    """Scalar first_status and V14 terminal/loss quantities on the same frames."""
    task=dict(initial);episodes=int(task['lost']);first=None;lag=0.;missed=0.
    for j in range(1,len(times)):
        now=float(times[j])
        if now>cfg['episode_s']+EPS:break
        missed+=(not detections[j])*(min(now,cfg['episode_s'])-float(times[j-1]))
        was=task['lost'];task=_tracking_reference(task,bool(detections[j]),min(now,cfg['episode_s']),cfg)
        if task['lost'] and not was:episodes+=1
        if task['recovered']:
            if first is None:first,lag=min(now,cfg['episode_s']),min(now,cfg['episode_s'])-task['first_miss']
            task=_fresh_tracking()
    # first_status stops after failure; an absorbing failed task cannot later
    # change its state, so the complete replay yields the same profile.
    if first is None and task['lost']:lag=max(0.,min(float(times[-1]),cfg['episode_s'])-task['first_miss'])
    terminal=bool(task['lost'] or task['misses']>0)
    profile=dict(first=first,first_delay=lag,episodes=episodes,failed=bool(task['failed']),terminal_unconfirmed=terminal)
    return profile,bool(task['failed'] or terminal),float(missed)


def keeps(outcomes):
    return all(not (r['failed'] or r['terminal_unconfirmed'] or r['episodes']>1 or r['first_delay']>2.6+EPS) for r in outcomes)


def audit_bank(decision,meta,cfg):
    info=decision['info'];log=info['window_comparison'];proposal=log['proposal'];trace=info['far_side']
    modes=proposal['modes'];preferred=proposal['preferred'];root=np.asarray(proposal['states']);start=proposal['start_t'];dt=cfg['dt']
    assert len(modes)==3 and sum(1<<m for m in modes)==decision['mask']==trace['root_mask']
    assert preferred==max(modes,key=lambda m:meta['weights'][m]) and preferred==trace['preferred']
    same(root[0],decision['planned_state'],'Provisional common start');same(start,decision['planned_t'],'Bank fixed release')
    times=start+np.arange(len(root))*dt;forecast=[predict_world_scalar(meta,float(t)) for t in times]
    targets=np.asarray([f[0] for f in forecast]);buses=np.asarray([f[1] for f in forecast])
    assert all(np.array_equal(buses[:,modes[0]],buses[:,m]) for m in modes)
    stop=round((cfg['episode_s']-start)/dt);end=stop+1
    expected=intent_reference(root[0],times,trace['root_velocities'],[trace['root_switch']],targets[:,preferred,:2],brake_after=stop,brake_axis=proposal['corner'][0])
    same(root,expected,'Provisional trunk and post-task brake')
    bank=[root];assignment=np.zeros(len(modes),int);paths={m:root.copy() for m in modes};seen_modes=set()
    for child,receipt in zip(proposal['children'],trace['children']):
        step=child['release_step'];group=child['modes'];part=np.asarray(child['states'])
        assert child.get('far_side') and receipt['safe'] and group==receipt['modes']
        assert preferred not in group and not seen_modes.intersection(group);seen_modes.update(group)
        assert child['mask']==sum(1<<m for m in group) and child['request_step']==step-3
        same(child['release_t'],start+step*dt,'Provisional child release');same(child['request_t'],start+(step-3)*dt,'Provisional child request')
        same(part[0],root[step],'Common branch state');same(receipt['release_state'],part[0],'Logged common branch state')
        mean=np.average(targets[step:,group,:2],axis=1,weights=np.asarray(meta['weights'])[group])
        same(part,intent_reference(part[0],times[step:],[[0.,0.]],[],mean),'Independent stopped suffix candidate')
        whole=np.vstack((root[:step],part));assert whole.shape==root.shape
        for m in group:paths[m]=whole;assignment[modes.index(m)]=len(bank)
        bank.append(whole)
    assert len(proposal['children'])==len(trace['children']) and seen_modes==set(modes)-{preferred}
    assert trace['charge']==len(bank)==log['bank_size']<=3
    causal=audit_delayed_policy(decision,paths,meta,cfg,consume_pending=True)
    for child in proposal['children']:
        partition=next(r for r in causal['releases'] if r['release_step']==child['release_step'])
        assert child['mask'] in partition['partition'] and child['request_step']==partition['request_step']
    bank=np.asarray(bank);K,S=len(bank),len(modes);safe=np.zeros((K,S),bool);detections=np.zeros((K,len(times),S),bool);outcomes=[];fault=np.zeros(K);cost=np.zeros(K)
    weights=np.asarray(meta['weights'])[modes];weights/=weights.sum()
    for k,path in enumerate(bank):
        assert all(dynamics_reference(path[j-1],path[j],dt)['valid'] for j in range(1,len(path)))
        # The three worlds share identical physical bus trajectories. Check
        # once and copy only this proven exact collision equivalence.
        admitted=all(chord_clearance_reference(meta,cfg,path[j-1],path[j],float(times[j-1]),float(times[j]),modes[0]) for j in range(1,len(path)))
        if admitted:
            for j in range(1,len(path)):audit_committed_cubic_safety(meta,cfg,path[j-1],path[j],float(times[j-1]),float(times[j]),1<<modes[0])
        safe[k,:]=admitted;row=[];fail=[];loss=[]
        for col,m in enumerate(modes):
            for j,now in enumerate(times):
                detections[k,j,col]=visible_scalar(path[j],targets[j,m],meta['static'],[buses[j,m]],meta['bus_half'],meta['altitude'])
            profile,failure,missed=first_and_task(detections[k,:,col],times,decision['planned_mode_tracking'][m],cfg)
            row.append(profile);fail.append(failure);loss.append(missed)
        outcomes.append(row);fault[k]=np.dot(fail,weights)
        motion=.01*np.linalg.norm(np.diff(path[:end,:2],axis=0),axis=1).sum()+.002*np.square(np.diff(path[:end,2:4],axis=0)).sum()/dt
        cost[k]=np.dot(loss,weights)+motion
    same(safe.astype(int),np.asarray(log['matrix_safety'],dtype=int),'Full bank/world continuous safety matrix')
    assert len(log['matrix_outcomes'])==K
    for k in range(K):
        for col in range(S):
            for key,value in outcomes[k][col].items():
                recorded=log['matrix_outcomes'][k][col][key]
                if value is None or isinstance(value,bool):assert value==recorded,(k,col,key)
                else:same(value,recorded,'Complete independent bank profile '+key)
    same(fault,log['failure_probability'],'V14 failure key for every common suffix');same(cost,log['task_cost'],'V14 missed+motion cost for every common suffix')
    eligible=[k for k in range(K) if safe[k].all() and keeps(outcomes[k])]
    # Logged double arrays preserve the exact tie-breaking numbers used by
    # the solver; their values have independently been checked above.
    single=min(eligible,key=lambda k:(log['failure_probability'][k],log['task_cost'][k],k),default=None)
    assert single==log['single_choice']
    same(assignment,log['assignments'],'Fixed observed-group suffix assignment')
    conditional=bool(safe[assignment,np.arange(S)].all() and keeps([outcomes[k][j] for j,k in enumerate(assignment)]))
    assert conditional==log['conditional_admissible']
    same(np.asarray(proposal['detections'],dtype=int),detections[assignment,np.arange(len(times))[:,None],np.arange(S)].astype(int),'Provisional conditional detections')
    return dict(bank=bank,detections=detections,outcomes=outcomes,safety=safe,assignments=assignment,
        single_choice=single,conditional_admissible=conditional,failure=fault,cost=cost,
        bank_sha256=hashlib.sha256(np.asarray(bank,dtype='<f8').tobytes()).hexdigest(),
        candidate_world_pairs=K*S,scalar_matrix_frames=K*S*len(times),physical_candidate_intervals=K*(len(times)-1),
        causal_counts=dict(causal['counts']),charge=len(bank),root_intervals=len(root)-1,
        children=[dict(request_t=c['request_t'],release_t=c['release_t'],modes=c['modes'],continuous_intervals=len(c['states'])-1) for c in proposal['children']])


def audit_selected_option(option,decision,proof,method,meta,cfg):
    assert proof is not None and option.get('far_side') and option['prefix_id']==298 and option['tail_id']==2980
    log=decision['info']['window_comparison'];proposal=log['proposal'];modes=option['modes']
    if method=='shared_suffix':
        k=proof['single_choice'];assert k is not None and not option['children'] and option['shared_suffix_index']==k
        same(option['states'],proof['bank'][k],'Applied best common suffix from identical bank')
        expected=proof['detections'][k];outcomes=proof['outcomes'][k]
    else:
        assert proof['conditional_admissible'] and option['children']==proposal['children']
        same(option['states'],proof['bank'][0],'Conditional nominal trunk')
        a=proof['assignments'];expected=proof['detections'][a,np.arange(proof['detections'].shape[1])[:,None],np.arange(len(modes))]
        outcomes=[proof['outcomes'][k][j] for j,k in enumerate(a)]
    same(np.asarray(option['detections'],dtype=int),expected.astype(int),'Selected policy conditional observation table')
    assert option['outcomes']==outcomes
    assert keeps(outcomes)
    return dict(first={m:o['first'] for m,o in zip(modes,outcomes)},
        children=[] if method=='shared_suffix' else proof['children'],
        root_intervals=proof['root_intervals'],far_causal_counts=proof['causal_counts'])


def verify(root,*,allow_source_mismatch=False):
    root=Path(root);plan=read(root/'plan.json');cfg=plan['config']
    assert plan['schema'] in SCHEMAS and tuple(plan['methods'])==METHODS
    assert plan['arm_bindings']==SCHEMAS[plan['schema']]
    assert plan['work_quota']==24 and plan['transport_ms']==200 and plan['compute_slot_ms']==100
    assert len(plan['episode_files'])==plan['expected_episodes']==2*plan['matched_checkpoints']
    sources=validate_files(root,plan,allow_source_mismatch=allow_source_mismatch)
    registration=verify_registration(root,plan)
    assert plan['source_sha256']['ravp/planner_far_side_v30_pilot.py']==FAR_SHA
    complete=read(root/'complete.json');assert complete['status']=='completed' and complete['episodes']==plan['expected_episodes'] and complete['frozen_sources_unchanged']
    raw_digests={(x['checkpoint_id'],x['method'],x.get('repeat',0)):x['sha256'] for x in complete['completed_files']}
    assert len(raw_digests)==len(plan['episode_files'])
    checkpoints={c['checkpoint_id']:c for c in plan['checkpoints']};counts=Counter();rows=[];trees=[];branches=[];bank_records=[];bank_pairs=defaultdict(dict)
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
            comparison=info.get('window_comparison') or {};assert comparison.get('policy')==('single' if entry['method']=='shared_suffix' else 'conditional')
            bankproof=audit_bank(decision,meta,cfg) if 'proposal' in comparison else None
            if bankproof is not None:
                receipt={k:v for k,v in bankproof.items() if k not in ('bank','detections','outcomes','safety','assignments')}
                bank_records.append(dict(checkpoint_id=entry['checkpoint_id'],method=entry['method'],request=decision['t'],release=decision['release_t'],**receipt))
                bank_pairs[entry['checkpoint_id']].setdefault(entry['method'],[]).append((decision,bankproof))
                counts['independent_bank_matrices']+=1;counts['bank_candidate_world_pairs']+=bankproof['candidate_world_pairs'];counts['bank_scalar_camera_frames']+=bankproof['scalar_matrix_frames'];counts['bank_physical_candidate_intervals']+=bankproof['physical_candidate_intervals']
            work=info['candidate_work'];charges=[v for k,v in work.items() if k.endswith('_charge')]
            assert all(type(v) is int and v>=0 for v in charges)
            assert type(work['exact_evaluated']) is int and len(work['units'])==work['exact_evaluated']
            assert work['cap']==24 and work['total']==sum(charges)+work['exact_evaluated']<=24
            ledger=dict(info['candidate_work']);far=info.get('far_side') or {};far_charge=ledger.pop('far_side_charge',0)
            assert type(far_charge) is int and far_charge==far.get('charge',0)==int(far.get('attempted',False))+len(far.get('children',[])) and 0<=far_charge<=3
            if entry['method']=='shared_suffix':assert not far.get('child_selected') and not far.get('child_retained')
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
                proof=audit_selected_option(opt,decision,bankproof,entry['method'],meta,cfg) if opt.get('far_side') else (audit_static_option(opt,decision,static,meta,cfg) if opt.get('static_approach') else verify_option(opt,decision,meta,cfg))
                if opt.get('far_side'):
                    counts['independent_selected_policy_options']+=1;counts['provisional_policy_continuous_intervals']+=proof['far_causal_counts']['continuous_branch_intervals'];counts['provisional_policy_delayed_checks']+=proof['far_causal_counts']['delayed_policy_release_checks'];counts['provisional_policy_equal_history_blocks']+=proof['far_causal_counts']['equal_history_control_block_pairs']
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
                counts['selected_window_policy_roots']+=1
            elif far.get('retained'):
                assert active_far is not None and info['prefix_id']==100 and info['joint_trunk']['retained']
                offset=round((decision['release_t']-active_far['start_t'])/cfg['dt']);covered=min(len(decision['execution_states']),round((cfg['episode_s']-decision['release_t'])/cfg['dt'])+1)
                same(decision['execution_states'][:covered],active_far['states'][offset:offset+covered],'Retained far-side trunk');counts['retained_window_policy_roots']+=1
            elif far.get('child_selected'):
                assert active_far is not None and child in active_far['children'] and child.get('far_side') and tr.get('selected_branch') and info['prefix_id']==290
                assert decision['mask']&child['mask']==decision['mask']
                same(decision['t'],child['request_t'],'Far-side actual observed request');same(decision['release_t'],child['release_t'],'Far-side actual delayed release')
                active_far_child=child;counts['applied_window_children']+=1
            elif far.get('child_retained'):
                assert active_far_child is not None and info['prefix_id']==100 and info['joint_trunk']['retained']
                offset=round((decision['release_t']-active_far_child['release_t'])/cfg['dt']);covered=min(len(decision['execution_states']),round((cfg['episode_s']-decision['release_t'])/cfg['dt'])+1)
                same(decision['execution_states'][:covered],active_far_child['states'][offset:offset+covered],'Retained far-side observed child');counts['retained_window_children']+=1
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
        assert len(values)==2
        seed,anchor=values[0]
        for other_seed,other in values[1:]:
            assert seed==other_seed
            for field in ('mask','state','tracking','planned_state','pending_start_t','pending_buffer','waiting_states'):assert anchor[field]==other[field],(checkpoint,field)
            counts['identical_input_pairs']+=1
    for values in groups.values():
        for other in values[1:]:
            same(values[0]['planned_state'],other['planned_state'],'Same history and same inherited control state')
            same(values[0]['execution_states'],other['execution_states'],'Same history and same issued controls')
            counts['live_equal_history_pairs']+=1
    for checkpoint,by_method in bank_pairs.items():
        assert set(by_method)==set(METHODS),('First bank present in only one arm',checkpoint)
        left,lp=min(by_method[METHODS[0]],key=lambda x:x[0]['t']);right,rp=min(by_method[METHODS[1]],key=lambda x:x[0]['t'])
        for field in ('t','planned_t','mask','tracking','planned_mode_tracking','pending_start_t'):
            assert left[field]==right[field],(checkpoint,'First bank inputs',field)
        for field in ('state','planned_state','pending_buffer','waiting_states'):
            same(left[field],right[field],'Matched public first-bank input '+field)
        assert lp['bank_sha256']==rp['bank_sha256'] and lp['charge']==rp['charge']
        same(lp['cost'],rp['cost'],'Same bank/world task costs across methods')
        same(lp['failure'],rp['failure'],'Same bank/world failure keys across methods')
        same(lp['safety'].astype(int),rp['safety'].astype(int),'Same bank/world safe candidates across methods')
        counts['same_input_same_bank_pairs']+=1
    assert counts['episodes']==plan['expected_episodes']
    return dict(schema='independent_window_policy_v32',passed=True,plan_sha256=sha(root/'plan.json'),verifier_sha256=sha(__file__),
        audit_helpers_sha256={name:sha(ROOT/name) for name in ('experiments/verify_far_side_v31.py','experiments/verify_static_approach_v30.py','experiments/verify_first_window_v29.py','experiments/verify_window_margin_v28.py','experiments/verify_far_side_v30_pilot.py','experiments/verify_joint_runtime_v24.py')},
        bank_records=bank_records,registration=registration,completion_sha256=sha(root/'complete.json'),audited_schema=plan['schema'],verified_arm_bindings=plan['arm_bindings'],sources=sources,counts=dict(counts),trees=trees,actual_branches=branches,episodes=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--allow-source-mismatch',action='store_true',help='Development only; source mismatches stay explicit.')
    args=p.parse_args();result=verify(args.root,allow_source_mismatch=args.allow_source_mismatch)
    with args.out.open('x',encoding='utf8') as stream:json.dump(clean(result),stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(result['counts']))
