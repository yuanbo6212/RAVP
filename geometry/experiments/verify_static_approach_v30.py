"""Independent V30 fixed/registered cohort physics, branch and Q24 audit.

The prior scalar flight/observation/deadline auditors remain unchanged. Static
approach trees additionally consume their actual old pending buffer and every
modal request/release observation before a different control is permitted.
"""
from __future__ import annotations
import argparse,json
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.verify_first_window_v29 import audit_first_option
from experiments.verify_window_margin_v28 import validate_files,verify_option,audit_execution
from experiments.verify_reposition_physics_v25 import case,chamber,clean,read,same,sha
from experiments.verify_bridged_windows_v27 import audit_tree
from experiments.verify_joint_runtime_v24 import audit_delayed_policy
from experiments.verify_windows_v2 import canonical_key,observation_tokens_scalar
METHODS=('first_window','static_approach');EPS=1e-8
SCHEMAS={schema:{'first_window':dict(module='ravp.planner_first_window_v29',planner_class='Planner',role='v29_first_window'),
    'static_approach':dict(module='ravp.planner_static_approach_v29',planner_class='Planner',role=role)} for schema,role in (
        ('matched_static_approach_v30','v30_static_approach'),('static_approach_technical_v29','v29_static_approach_technical'))}
LOCKS={
    'ravp/planner_first_window_v29.py':'1e451e2c3372d2368db3f6372db9a5b69ffbe9d9f2eda10ebf69ad3b4957ab34',
    'ravp/first_window_v29.py':'ccde6d8b261e118a2807593b22e102a9ae6ddbd9b4377b83275536e110ba0f65',
    'ravp/planner_static_approach_v29.py':'d5ffff77e7c20d0947c8e4cc75ceea8ae28010cc96545989a98288a1e327b339',
    'ravp/static_approach_v29.py':'ffe082dec96aff1dd5c4e93a85d10afaa7a96dedf6024d996f30c54ea6726b4f'}
# Pins copied from the independently locked pre-comparison input receipts.
INPUT_PINS={
    (1022,1023,1024,1025):('legacy','721820f878c533614cf32ed0fa0bc9500ab5575ce4492ff685eac8eb00858eeb','20b47b0b36bac0fffdb7570596bbb93e2bf83d645874ed3e006371cf790cb5c4'),
    (1031,1032,1033,1034):('fresh','619d89992add4c60293149241bf2613480162a4e1bf574474ca0ff011b78d2ce','993682e7fc17d0841fea3f30f6785b863260e535667c59a9158b641a642fee50'),
    (1041,1042,1043,1044):('holdout','1ab69b4fe456c5a91dc6de8bb7e5f527e21ca220862745820f475a14602b9b58','f62a439a6c5bffb2560e2b4ca1c6d4d9785fbded5739f868a9897fb9873659e6'),
    (1051,1052,1053,1054):('unseen','8931fb99b1038a4d380d84b7170391d4c3486c4c876fdbb1a897270fd022a77d','ece1fc58f175ee341e4e48386d66478a1d0b7fa0585804081b16a4efba7858eb')}
REGISTRATION_PINS={
    'holdout':dict(revision='unseen_uniform_dense_source_v27',receipt_sha256='ba1302c76e0ec0ad93f88393e26df7ca659b9f5f836e5dfd91e0d73e1512f4b6',eligible=46,maps=24,source_tasks=144),
    'unseen':dict(revision='unseen_uniform_dense_source_v30',receipt_sha256='e9d8c850cf5796a8684325d5f553c5d936f8926e788eebb12175d69b968431db',eligible=29,maps=24,source_tasks=144)}


def verify_registration(root,plan):
    for name,digest in LOCKS.items():assert plan['source_sha256'][name]==digest
    manifest=read(root/plan['checkpoint_manifest_file']);coverage=read(root/plan['coverage_file'])['rows']
    seeds=tuple(sorted({g['seed'] for g in plan['geometries']}));cohort,md,cd=INPUT_PINS[seeds]
    assert plan['checkpoint_manifest_sha256']==md and plan['coverage_sha256']==cd
    assert len(coverage)==144 and len(plan['geometries'])==24
    assert len({(r['geometry_id'],r['source_mode']) for r in coverage})==144
    intended={(r['geometry_id'],mode) for r in plan['geometries'] for mode in range(6)}
    assert intended=={(r['geometry_id'],r['source_mode']) for r in coverage}
    eligible={r['checkpoint_id'] for r in coverage if r['eligible']};assert eligible=={r['checkpoint_id'] for r in manifest['checkpoints']}
    selected={r['checkpoint_id'] for r in plan['checkpoints']}
    assert selected<=eligible
    if not plan['technical']:assert selected==eligible
    if cohort in REGISTRATION_PINS:assert len(eligible)==REGISTRATION_PINS[cohort]['eligible']
    return dict(portable=True,cohort=cohort,seeds=seeds,manifest_sha256=md,coverage_sha256=cd,
        registered_source_tasks=144,registered_maps=24,all_eligible_tasks=len(eligible),selected_tasks=len(selected),
        independent_registration=REGISTRATION_PINS.get(cohort),known_arm_source_pins=LOCKS)


def audit_static_option(option,decision,trace,meta,cfg):
    assert option.get('static_approach') and option['prefix_id']==298 and option['tail_id']==2980
    modes=option['modes'];assert len(modes)==3 and decision['mask']==sum(1<<m for m in modes)
    parent=np.asarray(option['states']);same(parent[0],decision['planned_state'],'Static approach release state')
    same(option['start_t'],decision['planned_t'],'Static approach clock')
    paths={m:parent.copy() for m in modes}
    for child in option['children']:
        assert child['profile']=='window_margin_child' and child['mask']==sum(1<<m for m in child['modes'])
        step=child['release_step'];same(child['states'][0],parent[step],'Static child continuous start')
        for m in child['modes']:paths[m][step:]=np.asarray(child['states'])[:len(parent)-step]
    audit=audit_delayed_policy(decision,paths,meta,cfg,consume_pending=True)
    same(np.asarray(option['detections'],dtype=int),audit['detections'].astype(int),'Independent static full conditional camera')
    groups=trace['branch_groups'];assert trace['charge']==1+len(groups)<=4
    assert groups
    for group in groups:
        release=round((group['release_t']-option['start_t'])/cfg['dt']);request=round((group['request_t']-option['start_t'])/cfg['dt'])
        row=next(r for r in audit['releases'] if r['release_step']==release)
        assert request==row['request_step'] and group['mask'] in row['partition']
    assert len({g['release_t'] for g in groups})==1
    row=next(r for r in audit['releases'] if r['release_step']==round((groups[0]['release_t']-option['start_t'])/cfg['dt']))
    assert sorted(g['mask'] for g in groups)==row['partition']
    first={};children=[]
    for j,m in enumerate(modes):
        samples,triggers,events,status,already=chamber(meta,cfg,paths[m],option['start_t'],m,end=cfg['episode_s'],task=decision['planned_mode_tracking'][m])
        assert int(already)+len(triggers)<=1 and not status['failed'] and not status['lost'] and not status['misses']
        outcome=option['outcomes'][j];observed=events[0]['recovered_at'] if events else None
        if observed is None:assert outcome['first'] is None
        else:same(observed,outcome['first'],'Independent static first confirmation');same(events[0]['recovery_time_s'],outcome['first_delay'],'Independent static first duration')
        assert outcome['episodes']==int(already)+len(triggers) and not outcome['failed'] and not outcome['terminal_unconfirmed']
        first[m]=observed
    for child in option['children']:
        for mode in child['modes']:chamber(meta,cfg,child['states'],child['release_t'],mode,end=child['release_t'])
        children.append(dict(request_t=child['request_t'],release_t=child['release_t'],modes=child['modes'],continuous_intervals=len(child['states'])-1))
    return dict(first=first,children=children,root_intervals=len(parent)-1,static_causal_counts=dict(audit['counts']),pending_consumed=True)


def verify(root,*,allow_source_mismatch=False):
    root=Path(root);plan=read(root/'plan.json');cfg=plan['config']
    assert plan['schema'] in SCHEMAS and tuple(plan['methods'])==METHODS
    assert plan['arm_bindings']==SCHEMAS[plan['schema']]
    assert plan['work_quota']==24 and plan['transport_ms']==200 and plan['compute_slot_ms']==100
    assert len(plan['episode_files'])==plan['expected_episodes']==2*plan['matched_checkpoints']
    sources=validate_files(root,plan,allow_source_mismatch=allow_source_mismatch)
    registration=verify_registration(root,plan)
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
        prior_children=[];active_margin=None;active_child=None;active_bridge=None;active_first=None
        for decision in raw['decisions'][skip:]:
            info=decision['info'];trace=info.get('window_margin') or {};bridge=info.get('bridged_windows') or {}
            ledger=dict(info['candidate_work']);static=info.get('static_approach') or {};static_charge=ledger.pop('static_approach_charge',0)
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
                proof=audit_static_option(opt,decision,static,meta,cfg) if opt.get('static_approach') else verify_option(opt,decision,meta,cfg)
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
    assert counts['episodes']==plan['expected_episodes']
    return dict(schema='independent_static_approach_v30',passed=True,plan_sha256=sha(root/'plan.json'),verifier_sha256=sha(__file__),
        registration=registration,completion_sha256=sha(root/'complete.json'),audited_schema=plan['schema'],verified_arm_bindings=plan['arm_bindings'],sources=sources,counts=dict(counts),trees=trees,actual_branches=branches,episodes=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--allow-source-mismatch',action='store_true',help='Only development artifacts; all digests remain reported.')
    args=p.parse_args();result=verify(args.root,allow_source_mismatch=args.allow_source_mismatch)
    with args.out.open('x',encoding='utf8') as stream:json.dump(clean(result),stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(result['counts']))
