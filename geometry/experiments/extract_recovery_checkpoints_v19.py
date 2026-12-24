"""Lock common first-actual-confirmation checkpoints from V18 source traces.

Primary eligibility is determined only by dense baseline histories. Every map
and mode is represented in coverage, including no-recovery exclusions and
checkpoints with no remaining task time. Optional interval_view sensitivity is
a separate cohort and never changes the primary roster.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ravp.planner_v2 import Tracking

SCHEMA='first_actual_confirmation_checkpoints_v19'
ENGINE_FIELDS=('checkpoint_id','source_mode','confirmation_sensor_index','confirmation_t','state',
    'mask','history_key','phase','request_id','prefix_sensors','prefix_decisions','source_recovery_event')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def write(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def roots_from(path):
    path=Path(path)
    if (path/'plan.json').is_file():
        return [path]
    roots=[path/split for split in ('development','heldout') if (path/split/'plan.json').is_file()]
    if not roots:
        raise FileNotFoundError('No V18 source split plan under '+str(path))
    return roots


def scheduler_context(decision,sensor,cfg):
    """Diagnostic ledger only; the resume engine consumes original prefixes."""
    dt=cfg['dt']
    tick=round(sensor['t']/dt)
    release_tick=round(decision['release_t']/dt)
    phase=sensor['phase']
    if phase=='waiting':
        active=decision['pending_buffer']
        active_start=decision['pending_start_t']
        remaining_wait=max(0,release_tick-tick)
        template=decision.get('template_states')
        commit=0 if template is None else min(round(cfg['prefix_s']/dt),
            max(0,len(template)-1-decision['reserved_steps']))
        next_tick=release_tick+commit
        remaining_commit=commit
    elif phase=='committed':
        active=decision['execution_states']
        active_start=decision['release_t']
        remaining_wait=0
        commit=decision['committed_steps']
        next_tick=release_tick+commit
        remaining_commit=max(0,next_tick-tick)
    else:
        raise ValueError('Unknown source scheduler phase')
    if active is None:
        raise ValueError('Source checkpoint has no causal active command buffer')
    offset=tick-round(active_start/dt)
    if offset<0:
        raise ValueError('Checkpoint precedes active buffer')
    if offset<len(active):
        if not np.allclose(active[offset],sensor['state'],rtol=0,atol=1e-8):
            raise ValueError('Checkpoint physical state differs from active command buffer')
    return dict(tick=tick,active_buffer_start_t=active_start,active_buffer=active,
        active_buffer_offset_steps=offset,pending_release_t=decision['release_t'] if phase=='waiting' else None,
        pending_response_available_t=decision['continuous_arrival_t'] if phase=='waiting' else None,
        remaining_wait_steps=remaining_wait,remaining_committed_steps=remaining_commit,
        next_request_trigger_t=next_tick*dt,next_request_at_checkpoint=next_tick==tick,
        source_request_t=decision['t'],source_snapshot_lost=decision['tracking']['lost'],
        pending_template_from_source_past_snapshot=phase=='waiting',
        last_decision_actual_release_fields_available=phase=='committed',
        last_decision_fields_engine_must_not_read_if_waiting=[
            'release_state','release_mask','release_tracking','execution_states',
            'issued_seed_dynamics_valid','committed_steps','pending_coverage_steps'] if phase=='waiting' else [])


def extract_checkpoint(data,*,checkpoint_id,source_mode,source_arm,source_path,source_plan,world_file,cfg):
    index=next((i for i,s in enumerate(data['sensors']) if s.get('reset_after_recovery')),None)
    if index is None:
        return None
    sensor=data['sensors'][index]
    request_id=int(sensor['request_id'])
    prefix_decisions=copy.deepcopy(data['decisions'][:request_id+1])
    prefix_sensors=copy.deepcopy(data['sensors'][:index+1])
    if len(prefix_decisions)!=request_id+1 or prefix_decisions[-1]['request_id']!=request_id:
        raise ValueError('Source decisions must be chronological contiguous IDs')
    if any(d['t']>=sensor['t']-1e-8 for d in prefix_decisions):
        raise ValueError('Cannot include a new request initiated after the confirmation sample')
    if any(not s['safe'] or not s['dynamics']['valid'] for s in prefix_sensors):
        raise ValueError('Source confirmation prefix is physically invalid')
    event=next((e for e in data['recovery_events'] if abs(e['recovered_at']-sensor['t'])<=1e-8),None)
    if event is None or data['recovery_events'][0]!=event:
        raise ValueError('First source sensor confirmation differs from first actual event')
    checkpoint=dict(checkpoint_id=checkpoint_id,source_mode=int(source_mode),source_arm=source_arm,
        confirmation_sensor_index=index,confirmation_t=sensor['t'],state=sensor['state'],
        mask=sensor['mask_after'],history_key=sensor['history_key'],phase=sensor['phase'],request_id=request_id,
        tracking=asdict(Tracking()),raw_miss_count=0,raw_miss_age=0.,
        prefix_sensors=prefix_sensors,prefix_decisions=prefix_decisions,source_recovery_event=copy.deepcopy(event),
        source_episode_path=str(Path(source_path).resolve()),source_episode_sha256=sha(source_path),
        source_plan_path=str(Path(source_plan).resolve()),source_plan_sha256=sha(source_plan),
        world_file=world_file,remaining_task_s=max(0.,cfg['episode_s']-sensor['t']),
        scheduler=scheduler_context(prefix_decisions[-1],sensor,cfg),
        causal_field_ledger=dict(cut='Immediately after real confirmation sensor and Tracking reset; before subsequent release/commit work or next request',
            actual_sensors='Only chronological samples through confirmation inclusive',
            decisions='Original records 0..confirmation sensor.request_id inclusive; later source requests excluded even if request.t equals confirmation.t',
            model_predictions='Previously computed template/info may describe future forecasts, not future measured observations',
            in_flight_response='Keep the common source response until its scheduled release; engine recomputes physical replay and does not read future actual release fields'))
    checkpoint['input_sha256']=digest({field:checkpoint[field] for field in ENGINE_FIELDS})
    checkpoint['causal_state_sha256']=digest({key:checkpoint[key] for key in (
        'confirmation_t','state','mask','history_key','tracking','raw_miss_count','phase','request_id')})
    return checkpoint


def extract(source_root,out,*,sensitivity_v17=False):
    source_root,out=Path(source_root),Path(out)
    out.mkdir(parents=True,exist_ok=False)
    cohorts=('dense','interval_view') if sensitivity_v17 else ('dense',)
    roster=[]
    coverage=[]
    worlds=[]
    source_batches=[]
    config=None
    for source in roots_from(source_root):
        plan=read(source/'plan.json')
        if plan['revision']!='connector_closed_loop_v18' or plan['technical'] or plan['transport_ms']!=[200]:
            raise ValueError('Primary extraction requires the complete formal V18 200ms source')
        if not (source/'complete.json').is_file():
            raise ValueError('V18 source split is incomplete')
        if config is not None and config!=plan['config']:
            raise ValueError('Source split configurations differ')
        config=plan['config']
        split=plan['split']
        source_batches.append(dict(split=split,path=str(source.resolve()),plan_sha256=sha(source/'plan.json'),
            summary_sha256=sha(source/'summary.json'),complete_sha256=sha(source/'complete.json')))
        for geometry in plan['geometries']:
            gid=geometry['geometry_id']
            source_world=source/gid/'world.json'
            world_rel=Path('worlds')/split/gid/'world.json'
            (out/world_rel).parent.mkdir(parents=True,exist_ok=True)
            (out/world_rel).write_bytes(source_world.read_bytes())
            scene=source/gid/'scene_manifest.json'
            if scene.is_file():
                (out/world_rel.parent/'scene_manifest.json').write_bytes(scene.read_bytes())
            meta=read(source_world)
            worlds.append(dict(geometry,split=split,world_file=world_rel.as_posix(),world_sha256=sha(source_world)))
            for arm in cohorts:
                for mode in plan['modes']:
                    path=source/gid/f'{arm}_d200_mode{mode}.json'
                    data=read(path)
                    identity=f'{split}/{arm}/{gid}/mode{mode}'
                    row=dict(checkpoint_id=identity,split=split,source_arm=arm,primary=arm=='dense',
                        geometry_id=gid,family=geometry['family'],index=geometry['index'],seed=geometry['seed'],
                        source_mode=mode,mode_prior=float(meta['weights'][mode]),
                        source_episode_path=str(path.resolve()),source_episode_sha256=sha(path),
                        source_task_success=data['metrics']['mission_success'])
                    cp=extract_checkpoint(data,checkpoint_id=identity,source_mode=mode,source_arm=arm,
                        source_path=path,source_plan=source/'plan.json',world_file=world_rel.as_posix(),cfg=config)
                    if cp is None:
                        coverage.append(dict(row,eligible=False,exclusion='no_actual_first_confirmation',
                            source_had_loss=bool(data['metrics']['lost']),source_deadline_failed=data['metrics']['deadline_failed']))
                        continue
                    cp_rel=Path('checkpoints')/split/arm/f'{gid}_mode{mode}.json'
                    write(out/cp_rel,cp)
                    item=dict(row,checkpoint_file=cp_rel.as_posix(),checkpoint_sha256=sha(out/cp_rel),
                        input_sha256=cp['input_sha256'],causal_state_sha256=cp['causal_state_sha256'],
                        world_file=world_rel.as_posix(),world_sha256=sha(source_world),
                        confirmation_t=cp['confirmation_t'],confirmation_sensor_index=cp['confirmation_sensor_index'],
                        phase=cp['phase'],request_id=cp['request_id'],remaining_task_s=cp['remaining_task_s'])
                    roster.append(item)
                    coverage.append(dict(item,eligible=True,exclusion=None,
                        zero_remaining_task=cp['remaining_task_s']<=1e-8,
                        less_than_three_seconds_remaining=cp['remaining_task_s']<3.-1e-8))
    coverage_summary={}
    for split in sorted({r['split'] for r in coverage}):
        coverage_summary[split]={}
        for arm in cohorts:
            rows=[r for r in coverage if r['split']==split and r['source_arm']==arm]
            coverage_summary[split][arm]=dict(tasks=len(rows),eligible=sum(r['eligible'] for r in rows),
                excluded_no_first_confirmation=sum(not r['eligible'] for r in rows),
                eligible_source_tasks_ending_failed=sum(r['eligible'] and not r['source_task_success'] for r in rows),
                zero_remaining=sum(r.get('zero_remaining_task',False) for r in rows),
                shorter_than_three_seconds=sum(r.get('less_than_three_seconds_remaining',False) for r in rows))
    write(out/'coverage.json',dict(schema=SCHEMA,summary=coverage_summary,rows=coverage))
    manifest=dict(schema=SCHEMA,primary_source_arm='dense',cohorts=list(cohorts),config=config,
        transport_ms=200,source_batches=source_batches,geometries=worlds,checkpoints=roster,
        coverage_summary=coverage_summary,coverage_sha256=sha(out/'coverage.json'),
        extractor_sha256=sha(__file__),selection='All first actual sensor.reset_after_recovery in the fixed source arm; never condition on resumed-arm outcomes or source final success',
        zero_remaining_policy='Retained, with no requirement for a fresh planning call',
        engine_input_fields=list(ENGINE_FIELDS),source_after_confirmation_actual_sensors_copied=False)
    write(out/'manifest.json',manifest)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,default=ROOT/'results/connector_loop_v18_server')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--sensitivity-v17',action='store_true')
    args=parser.parse_args()
    manifest=extract(args.source_root,args.out,sensitivity_v17=args.sensitivity_v17)
    print(json.dumps(dict(output=str(args.out),coverage=manifest['coverage_summary'],checkpoints=len(manifest['checkpoints'])),ensure_ascii=False))


if __name__=='__main__':
    main()
