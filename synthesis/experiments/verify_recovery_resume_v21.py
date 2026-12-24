"""Independent V21 pre-loss anchors, physical replay, clocks and charged work.

No V21 runtime/planner is imported. The frozen scalar observation/automaton,
continuous safety and full nominal-score auditors consume the actual raw paths.
Only the modeled clock is mapped for the old wall-clock scheduler callback.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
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
from experiments import verify_recovery_resume_v20 as v20

v19,v18,v16,v14=v20.v19,v20.v18,v20.v16,v20.v14
scalar,physical,cubic=v20.scalar,v20.physical,v20.cubic
read,sha,same,equal=v20.read,v20.sha,v20.same,v20.equal
METHODS=('anticipatory_view','before_recovery')
FIELDS=('checkpoint_id','source_mode','anchor_t','anchor_sensor_index','request_id','phase',
    'state','mask','history_key','tracking','raw_miss_count','prefix_sensors','prefix_decisions','source_recovery_event')


def checkpoint_reference(source,meta,cfg):
    """Use the prior source's actual first confirmation solely to lock the cut."""
    first=v19.checkpoint_reference(source,meta,cfg)
    assert first is not None
    miss=first['source_recovery_event']['first_miss']
    candidates=[d for d in source['decisions'] if d['t']<=miss-2.4+1e-8]
    assert candidates
    opening=candidates[-1]
    anchor=opening['t'];index=round(anchor/cfg['dt'])-1
    assert anchor>0 and index>=0
    sensor=source['sensors'][index]
    equal(sensor['t'],anchor,'Locked natural source request boundary')
    assert not any(s['reset_after_recovery'] for s in source['sensors'][:index+1])
    request=sensor['request_id']
    equal(opening['request_id'],request+1,'Just-open source request is excluded')
    for key,skey in (('state','state'),('mask','mask_after'),('history_key','history_key'),('tracking','tracking')):
        equal(opening[key],sensor[skey],'Common source snapshot '+key)
    run=0
    for s in source['sensors'][:index+1]:
        run=0 if s['target_detection'] else run+1
    return dict(source_mode=source['metrics']['mode'],anchor_t=anchor,anchor_sensor_index=index,
        request_id=request,phase=sensor['phase'],state=sensor['state'],mask=sensor['mask_after'],
        history_key=sensor['history_key'],tracking=sensor['tracking'],raw_miss_count=run,
        prefix_sensors=source['sensors'][:index+1],prefix_decisions=source['decisions'][:request+1],
        source_recovery_event=first['source_recovery_event'],source_first_miss_t=miss,
        source_first_confirmation_t=first['confirmation_t'])


def verify_checkpoint(checkpoint,source,meta,cfg):
    ref=checkpoint_reference(source,meta,cfg)
    for key,value in ref.items():equal(checkpoint[key],value,'Exact pre-loss source field '+key)
    assert checkpoint['source_recovery_event_metadata_only']
    equal(checkpoint['preloss_lead_s'],2.4,'Predeclared pre-loss lead')
    equal(checkpoint['input_sha256'],v19.digest({k:checkpoint[k] for k in FIELDS}),'Complete causal engine input hash')
    equal(checkpoint['causal_state_sha256'],v19.digest({k:checkpoint[k] for k in (
        'anchor_t','state','mask','history_key','tracking','raw_miss_count','phase','request_id')}),'Unreset state hash')
    return ref


def actual_events(data,cfg):
    task=scalar._fresh_tracking();events=[];entries=[]
    for sensor in data['sensors']:
        was=task['lost'];task=scalar._tracking_reference(task,sensor['target_detection'],sensor['t'],cfg)
        equal(sensor['tracking'],task,'Actual task automaton without source recovery insertion')
        if task['lost'] and not was:
            entries.append(dict(first_miss=task['first_miss'],trigger=task['loss_trigger'],deadline=task['deadline']))
        equal(sensor['reset_after_recovery'],task['recovered'],'Actual confirmation causes the reset')
        if task['recovered']:
            events.append(dict(first_miss=task['first_miss'],trigger=task['loss_trigger'],deadline=task['deadline'],
                recovered_at=sensor['t'],recovery_time_s=sensor['t']-task['first_miss']))
            task=scalar._fresh_tracking()
    equal(data['recovery_events'],events,'Every actual recovery and original absolute deadline')
    equal(data['final_tracking'],task,'Final unmodified actual task status')
    return dict(actual_loss_entries=len(entries),actual_first_loss_avoided=int(not entries),
        actual_recoveries=len(events),actual_secondary_entries=max(0,len(entries)-1))


def rest_path(state,option,mean,cfg):
    """Closed-form rest-terminal cubic, then rest; yaw is recomputed scalarly."""
    dt=cfg['dt'];n=int(option['steps']);T=n*dt
    assert n>=1 and n<len(mean)
    p=np.asarray(state[:2]);v=np.asarray(state[2:4]);goal=np.asarray(option['goal'])
    b2=3*(goal-p)-2*T*v;b3=-2*(goal-p)+T*v
    out=[];yaw=float(state[4])
    for j in range(len(mean)):
        u=min(j/n,1.)
        pos=p+T*v*u+b2*u*u+b3*u*u*u
        vel=v+2*b2*u/T+3*b3*u*u/T if j<=n else np.zeros(2)
        if j>=n:pos,vel=goal,np.zeros(2)
        if j:yaw=v16.yaw_reference(yaw,mean[j],pos,dt)
        out.append([*pos,*vel,yaw])
    out[0]=list(state)
    return np.asarray(out)


def tracking_profile(values,times,initial,cfg,confirmed_in_wait=False):
    task=deepcopy(initial);count=int(task['lost'])+int(confirmed_in_wait);seen_lost=task['lost']
    first=0 if confirmed_in_wait else None;second=None
    for j in range(1,len(values)):
        task=scalar._tracking_reference(task,bool(values[j]),float(times[j]),cfg)
        if task['lost'] and not seen_lost:
            count+=1;seen_lost=True
            if first is not None and second is None:second=j-cfg['loss_frames']+1
        if task['recovered']:
            if first is None:first=j
            task=scalar._fresh_tracking();seen_lost=False
        if task['failed']:break
    return dict(first=first,second=second,lost=count>0,first_unresolved=count>0 and first is None,failed=task['failed'])


def audit_banks(data,meta,cfg):
    """Independently integrate every logged new option and check selected ancestry."""
    counts=Counter();run=0;raw={0:0}
    for sensor in data['sensors']:
        run=0 if sensor['target_detection'] else run+1;raw[round(sensor['t']/cfg['dt'])]=run
    for decision in data['decisions'][data['resume']['inherited_requests']:]:
        if decision['solver_error'] is not None:continue
        info=decision['info'];before=info.get('before_recovery');ant=info.get('anticipation',{})
        branches=(info['evaluated_policy'] or {}).get('branches',[])
        tail=branches[0]['tail_id'] if branches else None
        head=round(cfg['prefix_s']/cfg['dt'])
        modes=[k for k in range(6) if decision['mask']&(1<<k)]
        times=decision['planned_t']+np.arange(round(cfg['horizon_s']/cfg['dt'])+1)*cfg['dt']
        _,_,mean=v20.forecasts(meta,times,decision['mask'])
        state=np.asarray(decision['planned_state'])
        first_actual=next((s['t'] for s in data['sensors'] if s['reset_after_recovery'] and s['t']<=decision['t']+1e-8),None)
        if before is not None:
            equal(before['actual_first_confirmation_t'],first_actual,'New generator knows only already actual confirmation')
            equal(before['selected'],info['prefix_id']>=250 and tail is not None and tail>=2500,'New bank actual selection')
            equal(before['retained'],info['prefix_id']==100 and tail is not None and tail>=2500,'New bank actual retention')
            equal(before['selected_tail'],tail,'New bank selected tail diagnostic')
            if first_actual is not None:
                assert not before['preview'] and not before['attempted'] and not before['options']
            if before['attempted']:
                assert before['reason']=='screened_bank' and 1<=len(before['controls'])<=9
                equal(info['continuation']['source'],'before_recovery','Bank charge causal source')
                counts['before_recovery_banks']+=1
                reconstructed=[]
                for option in before['controls']:
                    if option['kind']=='acceleration':
                        path=v20.path_reference(state,option['control'],option['steps'],mean,cfg)
                    else:
                        equal(option['kind'],'rest_viewpoint','Known geometric motion family')
                        path=rest_path(state,option,mean,cfg)
                    if option['kind']=='acceleration':v19.profile_motion_reference(path,cfg['dt'])
                    else:
                        for a,b in zip(path,path[1:]):cubic.audit_cubic_segment(a,b,cfg['dt'])
                    reconstructed.append(path)
                statuses=v14.pending_tasks_reference(decision,meta,cfg,raw[round(decision['t']/cfg['dt'])],True)
                wait_confirmed=[]
                for mode in modes:
                    status=deepcopy(decision['tracking'])
                    for at,detection in zip(decision['wait_prediction_times'],decision['wait_prediction_detections']):
                        status=scalar._tracking_reference(status,bool(detection[mode]),at,cfg)
                        if status['recovered']:
                            wait_confirmed.append(mode);break
                if 'pending_confirmed_modes' in before:
                    equal(before['pending_confirmed_modes'],wait_confirmed,'Pending confirmations remain per-hypothesis predictions')
                else:wait_confirmed=[] # First development technical revision, before this field existed.
                end=int(np.searchsorted(times,cfg['episode_s']+1e-8,side='right'))
                for option in before['options']:
                    bank=option['bank_id'];path=reconstructed[bank]
                    equal(option['prefix_id'],250+bank,'New candidate prefix identity')
                    equal(option['tail_id'],2500+bank,'New candidate tail identity')
                    same(option['states'],path,'Independent projected acceleration/rest-cubic and yaw')
                    evidence=np.asarray([v20.scalar_camera(path[:end],times[:end],k,meta) for k in modes]).T
                    equal(option['detections'],evidence.tolist(),'Every support-mode scalar camera observation')
                    profiles=[tracking_profile(evidence[:,j],times[:end],statuses[k],cfg,k in wait_confirmed) for j,k in enumerate(modes)]
                    equal(option['tracking_profiles'],profiles,'Independent predicted first/later loss automata')
                    for j in range(len(path)-1):
                        for k in modes:assert physical.chord_clearance_reference(meta,cfg,path[j],path[j+1],times[j],times[j+1],k)
                        cubic.audit_committed_cubic_safety(meta,cfg,path[j],path[j+1],times[j],times[j+1],decision['mask'])
                    counts['before_recovery_options']+=1
                if before['selected']:
                    option=next(o for o in before['options'] if o['tail_id']==tail and o['prefix_id']==info['prefix_id'])
                    path=reconstructed[option['bank_id']]
                    same(decision['template_states'],path,'Selected new candidate provenance')
                    controls=before['controls'][option['bank_id']]
                    same(branches[0]['anchor'],path[controls['steps'],:2],'New candidate observation/arrival anchor')
                    counts['selected_before_recovery']+=1
                counts['reconstructed_before_recovery_paths']+=len(reconstructed)
        if ant.get('attempted'):
            steps=round((ant['probe_end_t']-decision['planned_t'])/cfg['dt'])
            paths=[v20.path_reference(state,c,steps,mean,cfg) for c in ant['controls']]
            for option in ant['options']:
                same(option['states'],paths[option['bank_id']],'Frozen V20 scalar acceleration/yaw path')
            counts['reconstructed_v20_paths']+=len(paths)
        for key,lower,upper in (('before_recovery',250,2500),('anticipation',230,2300)):
            obj=info.get(key) or {}
            if obj.get('selected'):
                # V20's inherited >= threshold also labels V21's higher IDs.
                # The actual generator owner is the disjoint tail-ID range.
                if key=='anticipation' and tail is not None and tail>=2500:
                    assert before is not None and before['selected']
                    counts['v20_broad_threshold_aliases']+=1
                    continue
                assert info['prefix_id']>=lower and tail is not None and tail>=upper
                option=next(o for o in obj['options'] if o['prefix_id']==info['prefix_id'] and o['tail_id']==tail)
                same(decision['template_states'],option['states'],'Selected path is a logged generator witness')
        if ant.get('reason')=='certified_blind_run':
            from experiments.verify_blind_certificate_v20 import verify_blind_run
            proof=verify_blind_run(state,decision['planned_t'],decision['mask'],ant['blind_run'],meta,
                amax=1.5,dt=cfg['dt'],required=cfg['loss_frames'],horizon_end_t=times[min(
                    len(times)-1,round(3./cfg['dt']),math.floor((cfg['episode_s']-decision['planned_t'])/cfg['dt']+1e-8))])
            counts['blind_certificates']+=1
    return dict(counts)


def verify_episode_v21(data,checkpoint,source,meta,cfg,*,quota=24,score_every=1):
    ref=verify_checkpoint(checkpoint,source,meta,cfg)
    metrics,resume=data['metrics'],data['resume'];method=metrics['connector']
    assert method in METHODS and metrics['arm']==method and metrics['transport_ms']==200
    for key,value in (('checkpoint_id',checkpoint['checkpoint_id']),('anchor_t',ref['anchor_t']),
        ('anchor_sensor_index',ref['anchor_sensor_index']),('issued_request_id',ref['request_id']),
        ('source_phase',ref['phase']),('transport_ms',200),('compute_slot_ms',100),('work_quota',quota)):
        equal(resume[key],value,'Shared anchor/clock '+key)
    equal(resume['source_recovery_event'],ref['source_recovery_event'],'Original future event remains metadata')
    inherited=ref['request_id']+1;equal(resume['inherited_requests'],inherited,'Just-open source request excluded')
    equal(data['sensors'][:len(ref['prefix_sensors'])],ref['prefix_sensors'],'Immutable actual sensor prefix')
    # Locked anchors are natural committed boundaries; no inherited future step.
    assert ref['phase']=='committed'
    equal(data['decisions'][:inherited],ref['prefix_decisions'],'Every already-issued transaction remains unchanged')
    inherited_request=ref['prefix_decisions'][-1]
    expected_end=inherited_request['release_t']+inherited_request['committed_steps']*cfg['dt']
    equal(expected_end,ref['anchor_t'],'Original commit ends exactly at the natural request boundary')
    bridge=resume['bridge'];equal(bridge['end_t'],expected_end,'Common immutable physical bridge endpoint')
    equal(bridge['added_sensor_frames'],0,'No future source actual observation copied')
    for key,rkey in (('state','state'),('mask','mask'),('history_key','history_key'),('tracking','tracking'),('raw_miss_count','raw_miss_count')):
        equal(bridge[key],ref[rkey],'No artificial reset at bridge '+key)
    equal(bridge['observed_continuation_until_t'],None,'No source future recovery activation')
    fresh=data['decisions'][inherited:];equal(resume['new_requests'],len(fresh),'Fresh request count')
    equal(resume['first_new_request_t'],fresh[0]['t'] if fresh else None,'First fresh request identity')
    if fresh:equal(fresh[0]['t'],ref['anchor_t'],'First action slot is common across arms')
    for decision in fresh:
        elapsed=decision['external_total_ms'];assert math.isfinite(elapsed) and elapsed>=0
        equal(decision['modeled_compute_ms'],100,'Explicit modeled compute allocation')
        equal(decision['compute_slot_exceeded'],elapsed>100,'True external latency overrun')
        equal(decision['wait_steps'],3,'Common release lattice')
        equal(decision['reserved_steps'],3,'Common prediction interval')
        equal(decision['release_t'],decision['t']+.3,'Fixed300ms release independent of measured wall time')
        equal(decision['continuous_arrival_t'],decision['t']+.3,'Modeled continuous arrival')
        equal(decision['quantization_ms'],0.,'Sensor-aligned modeled slot')
        if decision['solver_error'] is None:assert 0<=decision['info']['wall_ms']<=elapsed+1e-5
    measured=[d['external_total_ms'] for d in fresh]
    equal(metrics['external_p95_ms'],float(np.percentile(measured,95)) if measured else None,'Fresh-only caller latency P95')
    work=v19.audit_work(fresh,quota)
    mapped=[]
    for i,decision in enumerate(data['decisions']):
        if i<inherited:mapped.append(decision);continue
        info=dict(decision['info'])
        if 'wall_ms' in info:info['wall_ms']=min(info['wall_ms'],100.)
        mapped.append(dict(decision,external_total_ms=100.,info=info))
    mapped_metrics={k:v for k,v in metrics.items() if k!='connector'}
    mapped_metrics['external_p95_ms']=float(np.percentile([d['external_total_ms'] for d in mapped],95))
    with patch.dict(v14.ARM_SPECS,{method:v16.COMMON}):
        result=v14.verify_episode_v14(dict(data,decisions=mapped,metrics=mapped_metrics),meta,cfg,score_every)
    result.update(metrics=metrics,quota_counts=work,actual_event_counts=actual_events(data,cfg),
        bank_counts=audit_banks(data,meta,cfg),new_requests=len(fresh))
    return result


def audit_inventory(root,plan,project,source_root=None):
    manifest=read(root/plan['checkpoint_manifest_file']);coverage=read(root/plan['coverage_file'])
    for name,key in ((plan['checkpoint_manifest_file'],'checkpoint_manifest_sha256'),
        (plan['coverage_file'],'coverage_sha256'),(plan['parent_manifest_file'],'parent_manifest_sha256'),
        (plan['parent_coverage_file'],'parent_coverage_sha256')):
        equal(sha(root/name),plan[key],'Checkpoint provenance bytes '+name)
    assert manifest['schema']==coverage['schema']=='before_first_recovery_checkpoints_v21'
    parent=read(root/plan['parent_manifest_file']);parent_coverage=read(root/plan['parent_coverage_file'])
    equal(parent['schema'],'first_actual_confirmation_checkpoints_v19','Frozen original parent eligibility schema')
    equal(manifest['parent_manifest_sha256'],plan['parent_manifest_sha256'],'Parent binding')
    equal(manifest['parent_coverage_sha256'],plan['parent_coverage_sha256'],'Parent coverage binding')
    equal(parent['coverage_sha256'],plan['parent_coverage_sha256'],'Parent manifest binds coverage')
    equal(manifest['config'],plan['config'],'Same physical task parameters')
    equal(manifest['source_batches'],plan['source_batches'],'Same original dense source batches')
    equal(manifest['geometries'],plan['geometries'],'Original24 maps including no-recovery maps')
    equal(manifest['geometries'],parent['geometries'],'No map modification at earlier intervention')
    equal(manifest['preloss_lead_s'],2.4,'Fixed pre-loss lead')
    assert manifest['source_future_event_metadata_only'] and not manifest['new_treatment_outcomes_used_for_selection']
    sources=v19.resolve_source_batches(manifest,project,source_root)
    parent_dense={r['checkpoint_id']:r for r in parent['checkpoints'] if r['source_arm']=='dense'}
    roster={r['checkpoint_id']:r for r in manifest['checkpoints']}
    assert len(roster)==len(manifest['checkpoints'])==len(parent_dense)==40
    assert set(roster)==set(parent_dense)==set(manifest['parent_checkpoint_ids'])
    original_dense=[r for r in parent_coverage['rows'] if r['source_arm']=='dense']
    equal([{k:v for k,v in r.items() if k!='preloss_checkpoint'} for r in coverage['rows']],original_dense,
        'Original144 dense source coverage and exclusions unchanged')
    assert len(coverage['rows'])==144 and sum(r['eligible'] for r in coverage['rows'])==40
    stats=Counter()
    for row in coverage['rows']:
        split,gid,mode=row['split'],row['geometry_id'],row['source_mode'];src=sources[split]
        path=src['root']/gid/f'dense_d200_mode{mode}.json';relative=f'{gid}/dense_d200_mode{mode}.json'
        equal(sha(path),row['source_episode_sha256'],'Original source raw bytes')
        equal(sha(path),src['verified'][relative],'Source belongs to prior passed independent audit')
        source=read(path)
        first=next((i for i,s in enumerate(source['sensors']) if s['reset_after_recovery']),None)
        equal(row['eligible'],first is not None,'Original actual first-confirmation eligibility only')
        stats['source_tasks']+=1
        if first is None:
            assert row['preloss_checkpoint'] is None;stats['excluded_no_original_confirmation']+=1;continue
        entry=roster[row['checkpoint_id']]
        equal(row['preloss_checkpoint'],entry,'Eligible source coverage binds new causal checkpoint')
        ref=checkpoint_reference(source,read(src['root']/gid/'world.json'),plan['config'])
        values=dict(ref,checkpoint_id=row['checkpoint_id'])
        equal(entry['input_sha256'],v19.digest({k:values[k] for k in FIELDS}),'Independently reconstructed engine input')
        equal(entry['world_sha256'],sha(src['root']/gid/'world.json'),'Same actual source geometry')
        for key in ('anchor_t','anchor_sensor_index','source_first_miss_t','source_first_confirmation_t','request_id','phase'):
            equal(entry[key],ref[key],'Locked source anchor roster '+key)
        equal(entry['parent_checkpoint_sha256'],parent_dense[row['checkpoint_id']]['checkpoint_sha256'],'Original parent checkpoint hash retained')
        stats['eligible']+=1;stats[split+'_eligible']+=1
    eligible_for_run={k for k,r in roster.items() if plan['split']=='both' or r['split']==plan['split']}
    selected={r['checkpoint_id']:r for r in plan['checkpoints']}
    assert len(selected)==len(plan['checkpoints']) and set(selected)<=eligible_for_run
    if not plan['technical']:assert set(selected)==eligible_for_run
    for key,entry in selected.items():
        equal({k:v for k,v in entry.items() if k!='input_checkpoint_file'},roster[key],'Unchanged selected source roster')
        equal(sha(root/entry['input_checkpoint_file']),entry['checkpoint_sha256'],'Copied causal checkpoint bytes')
        equal(sha(root/entry['world_file']),entry['world_sha256'],'Copied source geometry bytes')
    return sources,dict(stats)


def _audit_job(job):
    root,entry,files,cfg,source_root,quota,score=job
    root=Path(root);source_root=Path(source_root)
    source=read(source_root/entry['geometry_id']/f"dense_d200_mode{entry['source_mode']}.json")
    cp=read(root/entry['input_checkpoint_file']);meta=read(root/entry['world_file']);results=[]
    for record in files:
        path=root/record['file'];data=read(path)
        equal(data['metrics']['connector'],record['method'],'Declared resumed arm')
        equal(data['metrics']['mode'],entry['source_mode'],'Same actual environment mode')
        result=verify_episode_v21(data,cp,source,meta,cfg,quota=quota,score_every=score)
        results.append(dict(record=record,sha256=sha(path),**result))
    # Match exact physical/automaton input, rather than merely map/task labels.
    assert len({v19.digest(read(root/r['record']['file'])['sensors'][:cp['anchor_sensor_index']+1]) for r in results})==1
    first=[read(root/r['record']['file'])['decisions'][cp['request_id']+1] for r in results if r['new_requests']]
    for decision in first[1:]:
        for key in ('t','state','mask','tracking','history_key','planned_t','planned_state','pending_start_t','pending_buffer','waiting_states'):
            equal(decision[key],first[0][key],'Matched first fresh input '+key)
    return entry,results


def verify_root(root,*,workers=1,score_every=1,source_root=None,source_archive=None,
                allow_technical_source_drift=False,receipt_name='independent_verification.json'):
    root=Path(root);project=Path(__file__).resolve().parents[1];plan=read(root/'plan.json')
    assert plan['revision']==plan['schema']=='matched_recovery_resume_v21'
    assert plan['cohort']=='dense' and plan['primary'] and plan['workers']==1
    assert plan['split'] in ('development','heldout','both') and 1<=workers<=8 and score_every>=1
    assert plan['work_quota']==24 and plan['repeats']==1
    assert plan['methods'] and len(set(plan['methods']))==len(plan['methods']) and set(plan['methods'])<=set(METHODS)
    if not plan['technical']:assert set(plan['methods'])==set(METHODS)
    for key,value in (('preloss_lead_s',2.4),('work_quota',24),('transport_ms',200),('compute_slot_ms',100),('task_end_absolute_s',10.)):
        equal(plan[key],value,'Shared formal experiment allocation '+key)
    for key,value in (('method','before_recovery'),('work_quota',24),('nominal_bank_charge',9),('prefix_first',250),('tail_first',2500)):
        equal(plan['experiment_contract'][key],value,'Locked new method contract '+key)
    manifest=plan['source_sha256'];required={'experiments/run_recovery_resume_v21.py','experiments/extract_recovery_checkpoints_v21.py',
        'ravp/execution_recovery_resume_v21.py','ravp/planner_recovery_resume_v21.py','ravp/planner_recovery_resume_v20.py',
        'ravp/planner_recovery_resume_v19.py'}
    assert required<=set(manifest)
    archive=None
    if source_archive:
        with zipfile.ZipFile(source_archive) as z:
            assert set(manifest)<=set(z.namelist());archive={name:z.read(name) for name in manifest}
    mismatches=[]
    for name,value in manifest.items():
        actual=sha(project/name) if archive is None else hashlib.sha256(archive[name]).hexdigest()
        if actual!=value:mismatches.append(name)
    if mismatches:assert plan['technical'] and allow_technical_source_drift and archive is None,'Frozen source mismatch: '+repr(mismatches)
    text=lambda name:(project/name).read_text(encoding='utf-8') if archive is None else archive[name].decode('utf-8')
    v19.audit_engine_source(text('ravp/execution_recovery_resume_v21.py'),text('ravp/planner_recovery_resume_v19.py'))
    tree=ast.parse(text('ravp/execution_recovery_resume_v21.py'))
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='restore_confirmation' for n in ast.walk(tree)), 'Pre-loss engine inserts a synthetic confirmation'
    equal(sha(root/'protocol.md'),plan['protocol_sha256'],'Locked written protocol')
    sources,coverage=audit_inventory(root,plan,project,source_root)
    entries={r['checkpoint_id']:r for r in plan['checkpoints']};files=plan['episode_files']
    keys=[(r['checkpoint_id'],r['method'],r['repeat']) for r in files]
    assert len(keys)==len(set(keys))==len(entries)*len(plan['methods'])
    assert set(keys)=={(k,m,0) for k in entries for m in plan['methods']}
    equal(plan['expected_episodes'],len(files),'Full matched episode denominator')
    equal(plan['matched_checkpoints'],len(entries),'Matched checkpoint denominator')
    equal(keys,[(r['checkpoint_id'],m,r['repeat']) for r in plan['case_method_orders'] for m in r['methods']],'Locked balanced serial order')
    jobs=[(str(root),entry,[r for r in files if r['checkpoint_id']==key],plan['config'],
        str(sources[entry['split']]['root']),24,score_every) for key,entry in entries.items()]
    if workers==1:batches=[_audit_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:batches=list(pool.map(_audit_job,jobs))
    totals={k:Counter() for k in ('counts','window_counts','quota_counts','actual_event_counts','bank_counts')};outputs={}
    for entry,results in batches:
        for result in results:
            record=result['record'];key=(record['checkpoint_id'],record['method'],0)
            for name in totals:totals[name].update(result[name])
            metric=dict(checkpoint_id=entry['checkpoint_id'],split=entry['split'],geometry_id=entry['geometry_id'],
                family=entry['family'],source_arm='dense',source_mode=entry['source_mode'],anchor_t=entry['anchor_t'],
                source_first_miss_t=entry['source_first_miss_t'],source_first_confirmation_t=entry['source_first_confirmation_t'],
                weight=entry['mode_prior'],repeat=0,work_quota=24,**result['metrics'])
            outputs[key]=dict(record,sha256=result['sha256'],metrics=metric,result=result)
    summary,complete=read(root/'summary.json'),read(root/'complete.json')
    assert summary['status']==complete['status']=='completed' and complete['frozen_sources_unchanged']
    assert summary['episodes']==complete['episodes']==len(files)
    equal(summary['rows'],[outputs[k]['metrics'] for k in keys],'Independent complete metrics summary')
    journal=[json.loads(line) for line in (root/'metrics.jsonl').read_text().splitlines()]
    equal(journal,[{k:outputs[key][k] for k in ('checkpoint_id','method','repeat','file','sha256','metrics')} for key in keys],'Committed episode journal hashes and metrics')
    ledger=read(root/'checkpoint.json')
    equal(ledger['completed_files'],[{k:r[k] for k in ('checkpoint_id','method','repeat','file','sha256')} for r in journal],'Final completion checkpoint ledger')
    report=dict(status='passed',revision=plan['revision'],technical=plan['technical'],matched_checkpoints=len(entries),episodes=len(files),
        methods=plan['methods'],work_quota=24,coverage_counts=coverage,**{k:dict(v) for k,v in totals.items()},
        audited_sensor_frames=sum(o['result']['sensor_frames'] for o in outputs.values()),
        audited_requests=sum(o['result']['decisions'] for o in outputs.values()),fresh_requests=sum(o['result']['new_requests'] for o in outputs.values()),
        same_exact_anchor_and_first_fresh_input_checked=True,actual_first_and_later_events_reconstructed=True,
        original144_coverage_and_all40_anchor_selection_checked=True,raw_physics_full_nominal_scores_and_quota_checked=True,
        real_wall_timing_separate_from_fixed_release=True,raw_files_modified=False,source_mismatches_technical_only=mismatches,
        verifier_sha256=sha(__file__),source_archive_sha256=sha(source_archive) if source_archive else None,
        helper_sha256={Path(m.__file__).name:sha(m.__file__) for m in (v20,v19,v18,v16,v14,physical,scalar,cubic)},
        prediction_hashes=[{k:outputs[key][k] for k in ('checkpoint_id','method','repeat','file','sha256')} for key in keys],
        input_receipt_sha256={n:sha(root/n) for n in ('plan.json','protocol.md',plan['checkpoint_manifest_file'],plan['coverage_file'],
            plan['parent_manifest_file'],plan['parent_coverage_file'],'summary.json','complete.json','metrics.jsonl','checkpoint.json')})
    assert Path(receipt_name).name==receipt_name
    with (root/receipt_name).open('x',encoding='utf-8') as stream:json.dump(report,stream,ensure_ascii=False,indent=2)
    return {k:v for k,v in report.items() if k not in ('prediction_hashes','input_receipt_sha256','helper_sha256')}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    parser.add_argument('--workers',type=int,default=1);parser.add_argument('--score-every',type=int,default=1)
    parser.add_argument('--source-root',type=Path);parser.add_argument('--source-archive',type=Path)
    parser.add_argument('--allow-technical-source-drift',action='store_true');parser.add_argument('--receipt-name',default='independent_verification.json')
    args=parser.parse_args()
    print(json.dumps(verify_root(args.root,workers=args.workers,score_every=args.score_every,source_root=args.source_root,
        source_archive=args.source_archive,allow_technical_source_drift=args.allow_technical_source_drift,receipt_name=args.receipt_name),ensure_ascii=False))


if __name__=='__main__':main()
