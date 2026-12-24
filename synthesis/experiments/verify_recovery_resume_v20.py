"""Independent V20 anticipation plus unchanged V19 physical/clock/work audit.

Only legacy connector/continuation callbacks receive in-memory label shadows.
Actual sensors, scoring paths, quota ledgers and checkpoint clocks always enter
the frozen V19 verifier unchanged. No V20 planner/generator is imported.
"""
from __future__ import annotations

import argparse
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
from experiments import verify_recovery_resume_v19 as v19

v18,v16,v14=v19.v18,v19.v16,v19.v14
physical,scalar,cubic=v19.physical,v19.scalar,v19.cubic
read,sha,equal,same=v19.read,v19.sha,v19.equal,v19.same
METHODS=('dense','interval_view','continuation_full','anticipatory_view')
OFFLINE_FIVE=('development/dense/static_corner_1023/mode1','development/dense/mixed_gate_1023/mode1',
    'development/dense/hard_1023/mode0','heldout/dense/mixed_gate_1025/mode1','heldout/dense/hard_1025/mode0')
OLD_EPISODE=v19.verify_episode_v19
OLD_CONTINUATIONS=v19.audit_fresh_continuations
OLD_CONNECTORS=v18.ORIGINAL_CONNECTOR_AUDIT


def first_loss(values,count=3):
    for start in range(1,len(values)-count+1):
        if not any(values[start:start+count]):
            return start
    return None


def forecasts(meta,times,mask):
    modes=[k for k in range(6) if mask&(1<<k)]
    weights=np.asarray([meta['weights'][k] for k in modes],float)
    weights/=weights.sum()
    targets,buses,mean=[],[],[]
    for t in times:
        target,bus,_=scalar.predict_world_scalar(meta,float(t))
        targets.append(target);buses.append(bus)
        mean.append(np.asarray(target)[modes,:2].T@weights)
    return np.asarray(targets),np.asarray(buses),np.asarray(mean)


def path_reference(state,control,steps,mean,cfg):
    """Scalar piecewise-constant acceleration, brake/coast and bounded yaw."""
    dt=cfg['dt']
    ax,ay,brake=map(float,control)
    assert math.isfinite(ax) and math.isfinite(ay) and brake in (0.,1.)
    assert math.hypot(ax,ay)<=1.5*.98+1e-8
    path=[np.asarray(state,float).copy()]
    for j in range(1,len(mean)):
        old=path[-1]
        velocity=old[2:4].copy()
        if j<=steps:
            new=velocity+dt*np.array([ax,ay])
        elif brake:
            new=velocity+v18.cap_reference(-velocity,.9*1.5*dt)
        else:
            new=velocity
        position=old[:2]+.5*dt*(velocity+new)
        yaw=v16.yaw_reference(old[4],mean[j],position,dt)
        path.append(np.array([*position,*new,yaw]))
    return np.asarray(path)


def nominal_clear(path,times,mode,meta,cfg):
    return all(physical.chord_clearance_reference(meta,cfg,a,b,times[j],times[j+1],mode)
        for j,(a,b) in enumerate(zip(path,path[1:])))


def scalar_camera(path,times,mode,meta):
    observed=[]
    for state,t in zip(path,times):
        targets,buses,_=scalar.predict_world_scalar(meta,float(t))
        observed.append(bool(scalar.visible_scalar(state,targets[mode],meta['static'],
            [buses[mode]],meta['bus_half'],meta['altitude'])))
    return observed


def audit_anticipation(data,meta,cfg,continuation_contract,new_contract):
    counts=Counter()
    inherited=data['resume']['inherited_requests']
    until=data['resume']['confirmation_t']+continuation_contract['observed_continuation_s']
    previous_lost=False
    raw_counts={0:0};run=0
    for sensor in data['sensors']:
        run=0 if sensor['target_detection'] else run+1
        raw_counts[round(sensor['t']/cfg['dt'])]=run
    for decision in data['decisions'][inherited:]:
        if previous_lost and not decision['tracking']['lost'] and not decision['tracking']['failed']:
            until=decision['planned_t']+continuation_contract['observed_continuation_s']
        previous_lost=decision['tracking']['lost']
        if decision['solver_error'] is not None:
            continue
        info=decision['info'];ant=info['anticipation'];cont=info['continuation']
        counts['anticipation_logs']+=1
        if 'elapsed_ms' in ant:
            assert 0.<=ant['elapsed_ms']<=info['wall_ms']+1e-5
        equal(cont['observed_until_t'],until,'Observed confirmation activation remains causal')
        branches=(info['evaluated_policy'] or {}).get('branches',[])
        tail=branches[0]['tail_id'] if branches else None
        selected=info['prefix_id']>=230 and tail is not None and tail>=2300
        retained=info['prefix_id']==100 and tail is not None and tail>=2300
        equal(ant['selected'],selected,'Actual anticipation selection')
        equal(ant['retained'],retained,'Actual anticipation retention')
        equal(ant['selected_tail'],tail,'Anticipation tail label')
        counts['retained_anticipatory_paths']+=retained
        statuses=v14.pending_tasks_reference(decision,meta,cfg,raw_counts[round(decision['t']/cfg['dt'])],True)
        modes=[k for k in range(6) if decision['mask']&(1<<k)]
        gate=(decision['planned_t']>until+1e-8 or decision['tracking']['lost'] or
            any(statuses[k]['lost'] or statuses[k]['failed'] or statuses[k]['misses'] for k in modes))
        count=round(cfg['horizon_s']/cfg['dt'])+1
        relative=np.arange(count)*cfg['dt']
        times=decision['planned_t']+relative
        horizon=min(count-1,round(new_contract['lookahead_s']/cfg['dt']),
            math.floor((cfg['episode_s']-decision['planned_t'])/cfg['dt']+1e-8))
        if gate or horizon<cfg['loss_frames']:
            assert not ant['preview'] and not ant['attempted'] and not ant['options']
            continue
        assert ant['preview']
        equal(ant['preview_frame_count'],horizon+1,'Preview stops at task endpoint/lookahead')
        targets,buses,mean=forecasts(meta,times,decision['mask'])
        state=np.asarray(decision['planned_state'],float)
        if info['retention_available']:
            offset=round((decision['planned_t']-decision['pending_start_t'])/cfg['dt'])
            suffix=np.asarray(decision['pending_buffer'],float)[offset:]
            assert len(suffix)>=round(cfg['prefix_s']/cfg['dt'])+1
            same(suffix[0],state,'Preview issued suffix starts at compensated state')
            reference=v14.padded_seed_reference(suffix,decision['planned_t'],decision['mask'],meta,cfg)
            equal(ant['reference'],'issued_seed','No oracle preview reference')
        else:
            reference=path_reference(state,(0.,0.,0.),0,mean,cfg)
            equal(ant['reference'],'coast','No hidden reference without policy memory')
        evidence={k:scalar_camera(reference[:horizon+1],times[:horizon+1],k,meta) for k in modes}
        threats=[(first_loss(evidence[k],cfg['loss_frames']),k) for k in modes if evidence[k][0]
            and first_loss(evidence[k],cfg['loss_frames']) is not None]
        counts['scalar_preview_frames']+=(horizon+1)*len(modes)
        if not threats:
            assert not ant['attempted'] and not ant['options'] and ant['reason']=='reference_no_near_loss'
            continue
        first,nominal=min(threats,key=lambda row:(row[0],-meta['weights'][row[1]],row[1]))
        last=min(horizon,first+new_contract['window_samples']-1)
        equal(ant['threat_mode'],nominal,'Earliest visible possible-mode threat, prior tie break')
        equal(ant['first_miss_t'],times[first],'Absolute predicted first-miss clock')
        equal(ant['probe_end_t'],times[last],'Absolute projected observation probe')
        equal(ant['reference_detection'],evidence[nominal],'Scalar prior-reference observation sequence')
        if ant['reason']=='certified_blind_run':
            from experiments.verify_blind_certificate_v20 import verify_blind_run
            assert len(modes)==1 and not ant['attempted'] and not ant['options']
            proof=verify_blind_run(state,decision['planned_t'],decision['mask'],ant['blind_run'],meta,
                amax=1.5,dt=cfg['dt'],required=cfg['loss_frames'],horizon_end_t=times[horizon])
            counts['verified_blind_certificates']+=1
            counts['certified_blind_frames']+=len(ant['blind_run'])
            continue
        controls=ant.get('controls',[])
        if not controls:
            assert ant['reason']=='no_projected_window' and not ant['attempted'] and not ant['options']
            continue
        assert ant['attempted'] and ant['reason']=='screened_maneuver_bank'
        assert 1<=len(controls)<=new_contract['nominal_bank_charge']
        equal(cont['source'],'anticipatory_view','New bank substitutes for legacy continuation')
        equal(cont['reason'],'anticipatory_bank_instead_of_v18','New bank charge classification')
        paths=[path_reference(state,control,last,mean,cfg) for control in controls]
        safe=[];features={};end=int(np.searchsorted(times,cfg['episode_s']+1e-8,side='right'))
        for bank,path in enumerate(paths):
            v19.profile_motion_reference(path,cfg['dt'])
            if not nominal_clear(path,times,nominal,meta,cfg):
                continue
            safe.append(bank)
            for j in range(len(path)-1):
                cubic.audit_committed_cubic_safety(meta,cfg,path[j],path[j+1],times[j],times[j+1],1<<nominal)
            observed=scalar_camera(path[:end],times[:end],nominal,meta)
            loss=first_loss(observed,cfg['loss_frames'])
            features[bank]=dict(observed=observed,loss=loss,
                key=(loss is not None,not observed[-1],sum(not v for v in observed),-(loss or 0),
                    math.hypot(controls[bank][0],controls[bank][1]),bank))
        equal(ant['nominal_safe_ids'],safe,'Independent full-horizon swept nominal admission')
        options=ant['options'];ids=[o['bank_id'] for o in options]
        assert len(ids)==len(set(ids))==min(2,len(safe)) and set(ids)<=set(safe)
        for chosen in ids:
            for omitted in set(safe)-set(ids):
                assert not v19.significantly_less(features[omitted]['key'],features[chosen]['key'])
        for option in options:
            bank=option['bank_id'];path=paths[bank]
            equal(option['prefix_id'],230+bank,'Anticipation prefix identity')
            equal(option['tail_id'],2300+bank,'Anticipation tail identity')
            same(option['states'],path,'Independent acceleration/brake/coast and bounded-yaw trajectory')
            equal(option['nominal_detection'],features[bank]['observed'],'Scalar nominal candidate observations')
            equal(option['predicted_loss_first_index'],features[bank]['loss'],'Scalar candidate re-loss feature')
        if selected:
            option=next(o for o in options if o['tail_id']==tail and o['prefix_id']==info['prefix_id'])
            path=paths[option['bank_id']]
            same(decision['template_states'],path,'Selected anticipation equals logged bank path')
            same(branches[0]['anchor'],path[last,:2],'Selected projected observation anchor')
            for j in range(len(path)-1):
                for k in modes:
                    assert physical.chord_clearance_reference(meta,cfg,path[j],path[j+1],times[j],times[j+1],k)
                cubic.audit_committed_cubic_safety(meta,cfg,path[j],path[j+1],times[j],times[j+1],decision['mask'])
            counts['selected_anticipatory_paths']+=1
        elif info['prefix_id']>=230:
            assert info['evaluated_policy'] is None
            option=next(o for o in options if o['prefix_id']==info['prefix_id'])
            same(decision['template_states'],np.asarray(option['states'])[:round(cfg['prefix_s']/cfg['dt'])+1],
                'Safe fallback anticipation prefix')
        counts['attempted_anticipatory_banks']+=1
        counts['independently_reconstructed_anticipatory_paths']+=len(paths)
    return dict(counts)


def legacy_connector_shadow(data,meta,cfg):
    if data['metrics']['connector']!='anticipatory_view':
        return OLD_CONNECTORS(data,meta,cfg)
    shadow=deepcopy(data)
    shadow['metrics']['connector']='interval_view'
    for decision in shadow['decisions']:
        if decision['solver_error'] is None:
            decision['info']['connector']['method']='interval_view'
    return OLD_CONNECTORS(shadow,meta,cfg)


def legacy_continuation_shadow(data,meta,cfg,contract,confirmation):
    if data['metrics']['connector']!='anticipatory_view':
        return OLD_CONTINUATIONS(data,meta,cfg,contract,confirmation)
    shadow=deepcopy(data)
    shadow['metrics']['connector']='continuation_full'
    for decision in shadow['decisions']:
        if decision['solver_error'] is not None:
            continue
        info=decision['info'];info['connector']['method']='continuation_full'
        if (info.get('anticipation') or {}).get('attempted'):
            # Original callback updates consecutive snapshot activation before
            # skipping; all bank-only claims are checked independently above.
            decision['solver_error']='V20 bank independently verified, legacy generator absent'
            continue
        branches=(info['evaluated_policy'] or {}).get('branches',[])
        tail=branches[0]['tail_id'] if branches else None
        if tail is not None and tail>=2300:
            branches[0]['tail_id']=1000
            info['continuation'].update(selected=False,retained=False,selected_tail=1000)
            if info['prefix_id']>=230:
                info['prefix_id']=0
    return OLD_CONTINUATIONS(shadow,meta,cfg,contract,confirmation)


def verify_episode_v20(data,checkpoint,source,meta,cfg,continuation_contract,new_contract,*,quota=24,score_every=1):
    assert quota==24 and data['metrics']['connector'] in METHODS
    novel={}
    if data['metrics']['connector']=='anticipatory_view':
        novel=audit_anticipation(data,meta,cfg,continuation_contract,new_contract)
    with patch.object(v19,'METHODS',METHODS),patch.object(v19,'audit_fresh_continuations',legacy_continuation_shadow),\
            patch.object(v18,'ORIGINAL_CONNECTOR_AUDIT',legacy_connector_shadow):
        result=OLD_EPISODE(data,checkpoint,source,meta,cfg,continuation_contract,quota=quota,score_every=score_every)
    result['anticipation_counts']=novel
    return result


def _audit_job(job):
    root,entry,files,cfg,old_contract,new_contract,source_root,score=job
    root,source_root=Path(root),Path(source_root)
    checkpoint=read(root/entry['input_checkpoint_file'])
    source=read(source_root/entry['geometry_id']/f"{entry['source_arm']}_d200_mode{entry['source_mode']}.json")
    meta=read(root/entry['world_file']);results=[]
    for record in files:
        path=root/record['file'];data=read(path)
        equal(data['metrics']['connector'],record['method'],'Declared V20 arm')
        result=verify_episode_v20(data,checkpoint,source,meta,cfg,old_contract,new_contract,score_every=score)
        results.append(dict(record=record,metrics=result['metrics'],sha256=sha(path),
            **{k:result[k] for k in ('counts','window_counts','quota_counts','fresh_connector_counts',
                'fresh_continuation_counts','anticipation_counts','sensor_frames','decisions','new_requests')}))
    return entry,results


def verify_root(root,*,workers=1,score_every=1,source_root=None,source_archive=None,
                receipt_name='independent_verification.json'):
    root=Path(root);project=Path(__file__).resolve().parents[1];plan=read(root/'plan.json')
    assert plan['revision']==plan['schema']=='matched_recovery_resume_v20'
    assert plan['cohort']=='dense' and plan['primary'] and plan['work_quota']==24 and plan['repeats']==1
    assert plan['workers']==1 and 1<=workers<=8 and score_every>=1
    assert set(plan['methods'])<=set(METHODS) and len(plan['methods'])==len(set(plan['methods']))
    if not plan['technical']:
        assert set(plan['methods'])==set(METHODS) and len(plan['checkpoints'])==40 and plan['stage']=='formal'
    if plan['offline_five']:
        equal(plan['offline_five_ids'],OFFLINE_FIVE,'Predeclared five diagnostic source checkpoints')
        assert {r['checkpoint_id'] for r in plan['checkpoints']}==set(OFFLINE_FIVE)
    for key,value in (('work_quota',24),('transport_ms',200),('compute_slot_ms',100),('task_end_absolute_s',10.)):
        equal(plan[key],value,'Shared V20 control contract '+key)
    contract=plan['experiment_contract']
    for key,value in (('method','anticipatory_view'),('work_quota',24),('nominal_bank_charge',9),
        ('lookahead_s',3.),('window_samples',5),('ax_samples',13),('prefix_first',230),('tail_first',2300)):
        equal(contract[key],value,'Locked anticipation constant '+key)
    manifest=plan['source_sha256']
    required={'experiments/run_recovery_resume_v20.py','experiments/run_recovery_resume_v19.py',
        'ravp/planner_recovery_resume_v20.py','ravp/planner_recovery_resume_v19.py',
        'ravp/execution_recovery_resume_v19.py','ravp/visibility_reachability_v20.py'}
    assert required<=set(manifest)
    archive=None
    if source_archive:
        with zipfile.ZipFile(source_archive) as z:
            assert set(manifest)<=set(z.namelist())
            archive={name:z.read(name) for name in manifest}
    for name,value in manifest.items():
        equal(sha(project/name) if archive is None else hashlib.sha256(archive[name]).hexdigest(),value,'Frozen V20 source '+name)
    text=lambda name:(project/name).read_text(encoding='utf-8') if archive is None else archive[name].decode('utf-8')
    v19.audit_engine_source(text('ravp/execution_recovery_resume_v19.py'),text('ravp/planner_recovery_resume_v19.py'))
    equal(sha(root/'protocol.md'),plan['protocol_sha256'],'V20 protocol bytes')
    sources,coverage=v19.audit_checkpoint_inventory(root,plan,project,source_root)
    entries={r['checkpoint_id']:r for r in plan['checkpoints']};files=plan['episode_files']
    keys=[(r['checkpoint_id'],r['method'],r['repeat']) for r in files]
    assert len(keys)==len(set(keys))==len(entries)*len(plan['methods'])
    assert set(keys)=={(key,method,0) for key in entries for method in plan['methods']}
    equal(plan['expected_episodes'],len(files),'V20 episode denominator')
    equal(plan['matched_checkpoints'],len(entries),'V20 matched checkpoint denominator')
    equal(keys,[(r['checkpoint_id'],m,r['repeat']) for r in plan['case_method_orders'] for m in r['methods']],
        'Prespecified V20 execution order')
    jobs=[(str(root),entry,[r for r in files if r['checkpoint_id']==key],plan['config'],
        sources[entry['split']]['plan']['experiment_contract'],contract,str(sources[entry['split']]['root']),score_every)
        for key,entry in entries.items()]
    if workers==1:
        batches=[_audit_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            batches=list(pool.map(_audit_job,jobs))
    outputs={};totals={k:Counter() for k in ('counts','window_counts','quota_counts','fresh_connector_counts','fresh_continuation_counts','anticipation_counts')}
    for entry,results in batches:
        for result in results:
            record=result['record'];key=(record['checkpoint_id'],record['method'],0)
            for name in totals:totals[name].update(result[name])
            metric=dict(checkpoint_id=entry['checkpoint_id'],split=entry['split'],geometry_id=entry['geometry_id'],
                family=entry['family'],source_arm='dense',source_mode=entry['source_mode'],confirmation_t=entry['confirmation_t'],
                weight=entry['mode_prior'],repeat=0,work_quota=24,**result['metrics'])
            outputs[key]=dict(record,sha256=result['sha256'],metrics=metric,result=result)
    summary,complete=read(root/'summary.json'),read(root/'complete.json')
    assert summary['status']==complete['status']=='completed' and complete['frozen_sources_unchanged']
    assert summary['episodes']==complete['episodes']==len(files)
    equal(summary['rows'],[outputs[key]['metrics'] for key in keys],'All V20 actual-execution summary rows')
    journal=[json.loads(line) for line in (root/'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    equal(journal,[{k:outputs[key][k] for k in ('checkpoint_id','method','repeat','file','sha256','metrics')} for key in keys],
        'V20 committed raw hashes and metrics journal')
    ledger=read(root/'checkpoint.json')
    equal(ledger['completed_files'],[{k:r[k] for k in ('checkpoint_id','method','repeat','file','sha256')} for r in journal],
        'Final V20 checkpoint completion ledger')
    report=dict(status='passed',revision=plan['revision'],stage=plan['stage'],technical=plan['technical'],
        matched_checkpoints=len(entries),episodes=len(files),methods=plan['methods'],work_quota=24,
        coverage_counts=coverage,**{k:dict(v) for k,v in totals.items()},
        audited_sensor_frames=sum(o['result']['sensor_frames'] for o in outputs.values()),
        audited_requests=sum(o['result']['decisions'] for o in outputs.values()),
        fresh_requests=sum(o['result']['new_requests'] for o in outputs.values()),
        raw_physics_clock_work_ledger_and_actual_scores_checked_without_shadow=True,
        legacy_shadows_only_for_connector_labels_and_inapplicable_v18_generator_callback=True,
        projected_controls_reintegrated_with_independent_scalar_yaw=True,
        nominal_scalar_camera_full_swept_admission_and_selected_all_mode_paths_checked=True,
        prior_reference_and_mode_selection_recomputed=True,raw_files_modified=False,
        verifier_sha256=sha(__file__),helper_sha256={Path(m.__file__).name:sha(m.__file__) for m in
            (v19,v18,v16,v14,physical,scalar,cubic)},
        blind_certificate_verifier_sha256=sha(Path(__file__).with_name('verify_blind_certificate_v20.py')),
        source_archive_sha256=sha(source_archive) if source_archive else None,
        prediction_hashes=[{k:outputs[key][k] for k in ('checkpoint_id','method','repeat','file','sha256')} for key in keys],
        input_receipt_sha256={n:sha(root/n) for n in ('plan.json','protocol.md',plan['checkpoint_manifest_file'],
            plan['coverage_file'],'summary.json','complete.json','metrics.jsonl','checkpoint.json')})
    assert Path(receipt_name).name==receipt_name
    with (root/receipt_name).open('x',encoding='utf-8') as stream:json.dump(report,stream,ensure_ascii=False,indent=2)
    return {k:v for k,v in report.items() if k!='prediction_hashes'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--score-every',type=int,default=1)
    parser.add_argument('--source-root',type=Path)
    parser.add_argument('--source-archive',type=Path)
    parser.add_argument('--receipt-name',default='independent_verification.json')
    args=parser.parse_args()
    print(json.dumps(verify_root(args.root,workers=args.workers,score_every=args.score_every,
        source_root=args.source_root,source_archive=args.source_archive,receipt_name=args.receipt_name),ensure_ascii=False))


if __name__=='__main__':
    main()
