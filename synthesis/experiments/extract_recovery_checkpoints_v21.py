"""Move the fixed40 dense-source tasks to a prespecified pre-loss boundary.

The cut is the latest original request snapshot <= source first_miss-2.4s.
Its just-open source request is excluded; original issued controls remain.
Future source first-loss/recovery times are alignment metadata only.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.extract_recovery_checkpoints_v19 import read,sha,digest,write,scheduler_context

SCHEMA='before_first_recovery_checkpoints_v21'
PRELOSS_LEAD_S=2.4
ENGINE_FIELDS=('checkpoint_id','source_mode','anchor_t','anchor_sensor_index','request_id','phase',
    'state','mask','history_key','tracking','raw_miss_count','prefix_sensors','prefix_decisions','source_recovery_event')


def extract(parent_root,out):
    parent_root,out=Path(parent_root),Path(out)
    parent=read(parent_root/'manifest.json')
    if parent['schema']!='first_actual_confirmation_checkpoints_v19':
        raise ValueError('Require exact V19 parent checkpoint collection')
    if sha(parent_root/'coverage.json')!=parent['coverage_sha256']:
        raise ValueError('Parent coverage differs')
    parents=[r for r in parent['checkpoints'] if r['source_arm']=='dense']
    if len(parents)!=40 or len({r['checkpoint_id'] for r in parents})!=40:
        raise ValueError('V21 preserves the original40 dense-source task IDs')
    out.mkdir(parents=True,exist_ok=False)
    (out/'parent_manifest.json').write_bytes((parent_root/'manifest.json').read_bytes())
    (out/'parent_coverage.json').write_bytes((parent_root/'coverage.json').read_bytes())
    geometries=[]
    for g in parent['geometries']:
        source=parent_root/g['world_file']
        if sha(source)!=g['world_sha256']:
            raise ValueError('Parent original world differs')
        dst=out/g['world_file'];dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_bytes(source.read_bytes())
        scene=source.parent/'scene_manifest.json'
        if scene.is_file():
            (dst.parent/'scene_manifest.json').write_bytes(scene.read_bytes())
        geometries.append(copy.deepcopy(g))
    roster=[]
    for row in parents:
        old_path=parent_root/row['checkpoint_file']
        if sha(old_path)!=row['checkpoint_sha256']:
            raise ValueError('Parent first-confirmation checkpoint differs')
        old=read(old_path)
        first_miss=old['source_recovery_event']['first_miss']
        eligible=[d for d in old['prefix_decisions'] if d['t']<=first_miss-PRELOSS_LEAD_S+1e-8]
        if not eligible:
            raise ValueError('No prespecified pre-loss source request; no task may be dropped')
        opening=eligible[-1]
        anchor=float(opening['t'])
        if anchor<=0.:
            raise ValueError('Locked40 design expects a real pre-loss sensor,not t0 fallback')
        index=round(anchor/parent['config']['dt'])-1
        sensor=old['prefix_sensors'][index]
        if abs(sensor['t']-anchor)>1e-8 or sensor['reset_after_recovery']:
            raise ValueError('Pre-loss anchor is not the intended actual sensor')
        request_id=sensor['request_id']
        decisions=copy.deepcopy(old['prefix_decisions'][:request_id+1])
        sensors=copy.deepcopy(old['prefix_sensors'][:index+1])
        if opening['request_id']!=request_id+1 or not all(d['t']<anchor-1e-8 for d in decisions):
            raise ValueError('New source request at anchor was not excluded')
        for expected,actual,label in ((opening['state'],sensor['state'],'state'),
            (opening['mask'],sensor['mask_after'],'mask'),(opening['history_key'],sensor['history_key'],'history'),
            (opening['tracking'],sensor['tracking'],'Tracking')):
            if label=='state':
                if not np.allclose(expected,actual,rtol=0,atol=1e-9):raise ValueError('Anchor snapshot state differs')
            elif expected!=actual:
                raise ValueError('Anchor snapshot '+label+' differs')
        run=0
        for s in sensors:
            run=0 if s['target_detection'] else run+1
        context=scheduler_context(decisions[-1],sensor,parent['config'])
        if abs(context['next_request_trigger_t']-anchor)>1e-8:
            raise ValueError('Cut must be a natural source request boundary')
        checkpoint=dict(checkpoint_id=row['checkpoint_id'],parent_checkpoint_id=row['checkpoint_id'],
            source_mode=row['source_mode'],source_arm='dense',anchor_t=anchor,anchor_sensor_index=index,
            request_id=request_id,phase=sensor['phase'],state=sensor['state'],mask=sensor['mask_after'],
            history_key=sensor['history_key'],tracking=sensor['tracking'],raw_miss_count=run,
            raw_miss_age=run*parent['config']['dt'],prefix_sensors=sensors,prefix_decisions=decisions,
            source_recovery_event=copy.deepcopy(old['source_recovery_event']),
            source_recovery_event_metadata_only=True,source_first_miss_t=first_miss,
            source_first_confirmation_t=old['confirmation_t'],preloss_lead_s=PRELOSS_LEAD_S,
            scheduler=context,source_request_at_anchor={key:opening[key] for key in (
                'request_id','t','state','mask','history_key','tracking')},
            first_fresh_request_t=anchor,first_fresh_release_t=anchor+.3,
            remaining_task_s=max(0.,parent['config']['episode_s']-anchor),
            parent_checkpoint_file=row['checkpoint_file'],parent_checkpoint_sha256=row['checkpoint_sha256'],
            source_episode_path=old['source_episode_path'],source_episode_sha256=old['source_episode_sha256'],
            source_plan_path=old['source_plan_path'],source_plan_sha256=old['source_plan_sha256'],
            world_file=row['world_file'],
            causal_field_ledger=dict(cut='Sensor at natural request boundary,after actual update,before its just-open source request',
                no_new_source_response='prefix_decisions excludes the source request whose snapshot_t equals anchor_t',
                preserved='Earlier actual state,mask,history,Tracking/raw misses and already issued control buffer',
                future_source_event='Metadata for retrospective phase alignment only; never an already occurred recovery or planner input'))
        checkpoint['input_sha256']=digest({key:checkpoint[key] for key in ENGINE_FIELDS})
        checkpoint['causal_state_sha256']=digest({key:checkpoint[key] for key in (
            'anchor_t','state','mask','history_key','tracking','raw_miss_count','phase','request_id')})
        cp_file=Path('checkpoints')/row['split']/f'{row["geometry_id"]}_mode{row["source_mode"]}.json'
        write(out/cp_file,checkpoint)
        record={key:value for key,value in row.items() if key not in (
            'checkpoint_file','checkpoint_sha256','input_sha256','causal_state_sha256',
            'confirmation_t','confirmation_sensor_index','phase','request_id','remaining_task_s')}
        roster.append(dict(record,parent_checkpoint_id=row['checkpoint_id'],
            parent_checkpoint_file=row['checkpoint_file'],parent_checkpoint_sha256=row['checkpoint_sha256'],
            checkpoint_file=cp_file.as_posix(),checkpoint_sha256=sha(out/cp_file),
            input_sha256=checkpoint['input_sha256'],causal_state_sha256=checkpoint['causal_state_sha256'],
            anchor_t=anchor,anchor_sensor_index=index,source_first_miss_t=first_miss,
            source_first_confirmation_t=old['confirmation_t'],phase=sensor['phase'],request_id=request_id,
            first_fresh_request_t=anchor,first_fresh_release_t=anchor+.3,
            remaining_task_s=checkpoint['remaining_task_s']))
    by_id={r['checkpoint_id']:r for r in roster}
    original=read(parent_root/'coverage.json')
    coverage=[]
    for row in original['rows']:
        if row['source_arm']!='dense':continue
        coverage.append(dict(row,preloss_checkpoint=by_id.get(row['checkpoint_id']) if row['eligible'] else None))
    if len(coverage)!=144 or sum(r['eligible'] for r in coverage)!=40:
        raise ValueError('Original primary144-task eligibility/coverage changed')
    summary={split:dict(source_tasks=sum(r['split']==split for r in coverage),
        selected=sum(r['split']==split for r in roster),
        no_source_first_confirmation=sum(r['split']==split and not r['eligible'] for r in coverage))
        for split in ('development','heldout')}
    write(out/'coverage.json',dict(schema=SCHEMA,summary=summary,rows=coverage))
    manifest=dict(schema=SCHEMA,primary_source_arm='dense',config=parent['config'],transport_ms=200,
        preloss_lead_s=PRELOSS_LEAD_S,anchor_rule='Latest original dense source request snapshot t <= original first_miss-2.4s; exclude the just-open source request',
        parent_manifest_sha256=sha(parent_root/'manifest.json'),parent_coverage_sha256=sha(parent_root/'coverage.json'),
        parent_root=str(parent_root.resolve()),parent_manifest_file='parent_manifest.json',parent_coverage_file='parent_coverage.json',
        parent_checkpoint_ids=[r['checkpoint_id'] for r in parents],checkpoints=roster,geometries=geometries,
        coverage_summary=summary,coverage_sha256=sha(out/'coverage.json'),source_batches=parent['source_batches'],
        extractor_sha256=sha(__file__),engine_input_fields=list(ENGINE_FIELDS),
        source_future_event_metadata_only=True,new_treatment_outcomes_used_for_selection=False)
    write(out/'manifest.json',manifest)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    result=extract(args.parent_root,args.out)
    print(json.dumps(dict(output=str(args.out),checkpoints=len(result['checkpoints']),coverage=result['coverage_summary'],
        anchor_min=min(r['anchor_t'] for r in result['checkpoints']),anchor_max=max(r['anchor_t'] for r in result['checkpoints'])),ensure_ascii=False))


if __name__=='__main__':main()
