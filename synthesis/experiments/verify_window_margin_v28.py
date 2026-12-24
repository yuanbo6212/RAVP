"""Independent V28 causal branches, live physics and fixed-budget audit.

No planner or execution runtime is imported. Frozen scalar camera, task,
pending-state and continuous-geometry helpers replay the saved evidence.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.verify_reposition_physics_v25 import case,chamber,clean,read,same,sha
from experiments.verify_bridged_windows_v27 import audit_tree
from experiments.verify_windows_v2 import canonical_key,observation_tokens_scalar
from experiments.verify_windows_v2 import _fresh_tracking,_tracking_reference,predict_world_scalar,visible_scalar
from experiments.verify_execution_delay_v12 import pending_reference

METHODS=('bridged_windows','window_margin');SCHEMA='matched_window_margin_v28';EPS=1e-8
SCHEMAS={
    'matched_window_margin_v28':{
        'bridged_windows':dict(module='ravp.planner_bridged_windows_v27',planner_class='Planner',role='frozen_v27'),
        'window_margin':dict(module='ravp.planner_window_margin_v28',planner_class='Planner',role='v28_window_margin')},
    'matched_window_margin_targeted_v28':{
        'bridged_windows':dict(module='ravp.planner_bridged_windows_v27',planner_class='Planner',role='frozen_v27'),
        'window_margin':dict(module='ravp.planner_window_margin_targeted_v28',planner_class='Planner',role='v28_targeted_window_margin')},
}


def validate_files(root,plan,*,allow_source_mismatch=False):
    mismatches=[];checked=[]
    for relative,expected in plan['source_sha256'].items():
        local=ROOT/relative
        if not local.is_file() or sha(local)!=expected:mismatches.append(relative)
        else:checked.append(relative)
    assert allow_source_mismatch or not mismatches,('Source digest mismatch',mismatches)
    for field,digest in (('checkpoint_manifest_file','checkpoint_manifest_sha256'),('coverage_file','coverage_sha256')):
        if field in plan:assert sha(root/plan[field])==plan[digest],field
    for entry in plan['checkpoints']:
        assert sha(root/entry['world_file'])==entry['world_sha256']
        # Historical checkpoint_file/parent_checkpoint_file are provenance
        # pointers; the runner copies the exact input under this explicit path.
        assert sha(root/entry['input_checkpoint_file'])==entry['checkpoint_sha256']
        copied=read(root/entry['input_checkpoint_file'])
        for field in ('checkpoint_id','input_sha256','causal_state_sha256','source_episode_sha256','parent_checkpoint_sha256'):
            if field in entry:assert copied[field]==entry[field],(entry['checkpoint_id'],field)
    return dict(matched_sources=len(checked),source_mismatches=mismatches,strict=not allow_source_mismatch)


def verify_option(option,decision,meta,cfg):
    modes=option['modes'];trunk=np.asarray(option['states']);dt=cfg['dt'];start=option['start_t']
    assert option['prefix_id']==298 and option['tail_id']==2980
    assert modes==[m for m in range(6) if decision['mask']&(1<<m)]
    same(start,decision['planned_t'],'Window-margin candidate time')
    same(trunk[0],decision['planned_state'],'Window-margin candidate start')
    children=option['children'];claimed=set()
    for child in children:
        assert child['profile']=='window_margin_child'
        assert child['mask']==sum(1<<m for m in child['modes']) and child['mask']&decision['mask']==child['mask']
        assert not claimed.intersection(child['modes']);claimed.update(child['modes'])
        assert 0<=child['request_step']<child['release_step']<len(trunk)
    first=audit_tree(option,decision,meta,cfg)
    histories,detections,_=observation_tokens_scalar(meta,trunk.tolist(),(start+np.arange(len(trunk))*dt).tolist())
    receipts=[]
    predicted=np.asarray(detections,dtype=bool)[:,modes].copy()
    for child in children:
        # Recompute all rooted histories, rather than trusting a logged mask.
        request=child['request_step'];key=canonical_key(histories[child['modes'][0]][:request+1])
        actual=[m for m in modes if canonical_key(histories[m][:request+1])==key]
        assert actual==child['modes']
        release=child['release_step'];child_path=np.asarray(child['states'])
        for j in range(release+1,len(trunk)):
            targets,buses,_=predict_world_scalar(meta,start+j*dt)
            for m in actual:
                predicted[j,modes.index(m)]=visible_scalar(child_path[j-release],targets[m],meta['static'],[buses[m]],meta['bus_half'],meta['altitude'])
        receipts.append(dict(request_t=child['request_t'],release_t=child['release_t'],modes=actual,
            scalar_history_tokens=len(actual)*(request+1),continuous_intervals=len(child['states'])-1))
    same(predicted.astype(int),np.asarray(option['detections'],dtype=int),'Complete independent conditional forecast')
    return dict(first=first,children=receipts,root_intervals=len(trunk)-1)


def audit_execution(raw,meta,cfg):
    """Connect requests, old pending controls and applied buffers to real frames."""
    dt=cfg['dt'];frames={round(s['t']/dt):s for s in raw['sensors']};count=Counter()
    decisions=raw['decisions'];skip=raw['resume']['inherited_requests']
    for d in decisions[skip:]:
        tick=round(d['t']/dt);frame=frames[tick]
        same(d['state'],frame['state'],'Actual request state')
        assert d['history_key']==frame['history_key'] and d['mask']==frame['mask_after']
        status=_fresh_tracking() if frame['reset_after_recovery'] else frame['tracking']
        assert d['tracking']==status
        old=next(x for x in reversed(decisions[:d['request_id']]) if x.get('execution_states') is not None and x['release_t']<=d['t']+EPS)
        same(d['pending_start_t'],old['release_t'],'Pending buffer origin')
        same(d['pending_buffer'],old['execution_states'],'The pending buffer was already issued')
        wait=pending_reference(np.asarray(d['pending_buffer']),round(d['pending_start_t']/dt),tick,d['wait_steps'],dt)
        same(wait,d['waiting_states'],'Independent pending replay');same(wait[-1],d['planned_state'],'Independent solve state')
        raw_run=0
        for s in reversed(raw['sensors'][:tick]):
            if s['target_detection']:break
            raw_run+=1
        predicted=[dict(status) for _ in range(6)];runs=[raw_run]*6;seen=[]
        for j in range(1,len(wait)):
            now=d['t']+j*dt;targets,buses,_=predict_world_scalar(meta,now);row=[]
            for m in range(6):
                det=visible_scalar(wait[j],targets[m],meta['static'],[buses[m]],meta['bus_half'],meta['altitude']);row.append(det)
                if d['mask']&(1<<m):
                    predicted[m]=_tracking_reference(predicted[m],det,now,cfg);runs[m]=0 if det else runs[m]+1
                    if predicted[m]['recovered']:predicted[m]=_fresh_tracking()
            seen.append(row)
            if tick+j in frames:same(wait[j],frames[tick+j]['state'],'Real motion while the next plan is pending')
        assert predicted==d['planned_mode_tracking']
        same(np.asarray(seen,dtype=int),np.asarray(d['wait_prediction_detections'],dtype=int),'All six pending observation hypotheses')
        assert runs==d['planned_mode_raw_miss_count']
        count['independent_pending_automata']+=6;count['pending_sensor_steps']+=len(wait)-1
        count['actual_request_and_buffer_links']+=1
        if d.get('execution_states') is None:continue
        start=round(d['release_t']/dt);buffer=np.asarray(d['execution_states'])
        same(buffer[0],d['release_state'],'Actual applied state')
        next_release=next((round(x['release_t']/dt) for x in decisions[d['request_id']+1:] if x.get('execution_states') is not None),round(raw['metrics']['end_time']/dt))
        for k in range(start,min(next_release,round(raw['metrics']['end_time']/dt))+1):
            if k in frames:same(buffer[k-start],frames[k]['state'],'Actual sensors follow the issued buffer');count['issued_sensor_links']+=1
        assert np.isfinite(d['external_total_ms']) and d['external_total_ms']>=0
        assert d['compute_slot_exceeded']==(d['external_total_ms']>100.)
    return count


def verify(root,*,allow_source_mismatch=False):
    root=Path(root);plan=read(root/'plan.json');cfg=plan['config']
    assert plan['schema'] in SCHEMAS and tuple(plan['methods'])==METHODS
    assert plan['arm_bindings']==SCHEMAS[plan['schema']]
    assert plan['work_quota']==24 and plan['transport_ms']==200 and plan['compute_slot_ms']==100
    assert len(plan['episode_files'])==plan['expected_episodes']==2*plan['matched_checkpoints']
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
        prior_children=[];active_margin=None;active_child=None;active_bridge=None
        for decision in raw['decisions'][skip:]:
            info=decision['info'];trace=info.get('window_margin') or {};bridge=info.get('bridged_windows') or {}
            ledger=dict(info['candidate_work']);margin=ledger.pop('window_margin_charge',0)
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
        assert len(values)==2
        seed,anchor=values[0];other_seed,other=values[1];assert seed==other_seed
        for field in ('mask','state','tracking','planned_state','pending_start_t','pending_buffer','waiting_states'):assert anchor[field]==other[field],(checkpoint,field)
        counts['identical_input_pairs']+=1
    for values in groups.values():
        for other in values[1:]:
            same(values[0]['planned_state'],other['planned_state'],'Same history and same inherited control state')
            same(values[0]['execution_states'],other['execution_states'],'Same history and same issued controls')
            counts['live_equal_history_pairs']+=1
    assert counts['episodes']==plan['expected_episodes']
    return dict(schema='independent_window_margin_v28',passed=True,plan_sha256=sha(root/'plan.json'),verifier_sha256=sha(__file__),
        audited_schema=plan['schema'],verified_arm_bindings=plan['arm_bindings'],sources=sources,counts=dict(counts),trees=trees,actual_branches=branches,episodes=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--allow-source-mismatch',action='store_true',help='Technical data only; mismatches remain explicit.')
    args=p.parse_args();result=verify(args.root,allow_source_mismatch=args.allow_source_mismatch)
    with args.out.open('x',encoding='utf8') as stream:json.dump(clean(result),stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(result['counts']))
