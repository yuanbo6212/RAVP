"""Freeze every V32 dense episode's actual .8 s prefix without future filtering."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.extract_recovery_checkpoints_v19 import digest,read,scheduler_context,sha,write
from experiments.extract_recovery_checkpoints_v21 import ENGINE_FIELDS,SCHEMA
from experiments.extract_uniform_early_checkpoints_v22 import ANCHOR_RULE,_request0_facts
from experiments.prepare_holdout_v32 import ANCHOR,INDICES,Q24,dense,independent,source_matches_lock
from experiments import run_reposition_v25 as engine_contract

COHORT = 'all_modes_v32'
REVISION = 'preregistered_all_mode_prefix_v32'
SPLIT = 'heldout'
CAUSE_FIELDS = ('anchor_t','state','mask','history_key','tracking','raw_miss_count','phase','request_id')
SNAPSHOT_FIELDS = ('request_id','t','state','mask','history_key','tracking')


def registered(source_lock_path):
    lock = read(source_lock_path)
    source = lock['source_inventory']
    assert len(source) == len({(row['geometry_id'],row['mode']) for row in source}) == 144
    assert tuple(lock['indices']) == INDICES and lock['anchor'] == ANCHOR
    return dict(revision=REVISION,cohort=COHORT,source_inventory=source,geometry_inventory=lock['geometry_inventory'],
        anchor=ANCHOR,comparison_budget_units=Q24,dense_lock_sha256=sha(source_lock_path),
        extractor_sha256=sha(Path(__file__)),transport_ms=lock['transport_ms'],compute_slot_ms=lock['compute_slot_ms'],
        admission='All registered map and true mode pairs. Dense future status never selects or changes a prefix.',
        source_future_event_fields=None,treatment_outcomes_used=False)


def prefix(payload,entry,cfg):
    """Copy causal sensors and request zero and keep request one's opening evidence."""
    dt = cfg['dt']
    count = round(ANCHOR['anchor_t']/dt)
    samples = payload['sensors'][:count]
    inherited = payload['decisions'][:1]
    if len(samples)!=count or not inherited or len(payload['decisions'])<2:
        raise ValueError('Dense rollout does not reach the original .8s boundary')
    sensor,issued,opening = samples[-1],inherited[0],payload['decisions'][1]
    reset_times = [sample['t'] for sample in samples if sample['reset_after_recovery']]
    if reset_times:
        raise ValueError(f"{entry['checkpoint_id']} has an actual confirmation in its prefix at {reset_times}")
    assert all(sample['safe'] and sample['dynamics']['valid'] for sample in samples)
    assert all(abs(sample['t']-(index+1)*dt)<1e-8 for index,sample in enumerate(samples))
    assert sensor['phase']=='committed' and sensor['request_id']==issued['request_id']==0
    assert issued['solver_error'] is None and issued['committed_steps']==round(cfg['prefix_s']/dt)==5
    assert abs(issued['t'])<1e-8 and abs(issued['release_t']-.3)<1e-8
    assert issued['reserved_steps']==issued['wait_steps']==3
    assert abs(issued['release_t']+issued['committed_steps']*dt-.8)<1e-8
    assert abs(opening['t']-.8)<1e-8 and opening['request_id']==1
    assert opening['state']==sensor['state'] and opening['mask']==sensor['mask_after']
    assert opening['history_key']==sensor['history_key'] and opening['tracking']==sensor['tracking']
    assert not sensor['tracking']['recovered'] and not sensor['tracking']['failed']
    run = 0
    for sample in samples:
        run = 0 if sample['target_detection'] else run+1
    scheduler = scheduler_context(issued,sensor,cfg)
    assert abs(scheduler['next_request_trigger_t']-.8)<1e-8
    assert scheduler['remaining_wait_steps']==scheduler['remaining_committed_steps']==0
    cp = dict(checkpoint_id=entry['checkpoint_id'],parent_checkpoint_id=entry['checkpoint_id'],
        source_mode=entry['source_mode'],source_arm='dense',anchor_t=.8,anchor_sensor_index=count-1,
        request_id=0,phase='committed',state=sensor['state'],mask=sensor['mask_after'],history_key=sensor['history_key'],
        tracking=sensor['tracking'],raw_miss_count=run,raw_miss_age=run*dt,prefix_sensors=samples,
        prefix_decisions=inherited,source_recovery_event=None,source_first_miss_t=None,source_first_confirmation_t=None,
        source_recovery_event_metadata_only=True,preloss_lead_s=None,source_future_outcomes_used=False,
        scheduler=scheduler,source_request_at_anchor={key:opening[key] for key in SNAPSHOT_FIELDS},
        first_fresh_request_t=.8,first_fresh_release_t=1.1,remaining_task_s=cfg['episode_s']-.8,
        source_episode_path=entry['source_episode_path'],source_episode_sha256=entry['source_episode_sha256'],
        world_file=entry['world_file'],anchor_policy_revision=ANCHOR['revision'],anchor_rule_v22=ANCHOR_RULE)
    cp['input_sha256']=digest({key:cp[key] for key in ENGINE_FIELDS})
    cp['causal_state_sha256']=digest({key:cp[key] for key in CAUSE_FIELDS})
    return cp


def extract(source,output,source_lock,all_lock):
    locked = read(source_lock)
    preregistration = read(all_lock)
    if registered(source_lock)!=preregistration:
        raise ValueError('The all-mode input registration or extraction code differs')
    source_matches_lock(source,locked)
    plan_path, summary_path = source/'plan.json',source/'summary.json'
    cfg = locked['config']
    complete = read(source/'complete.json')
    assert complete['episodes']==144 and complete['plan_sha256']==sha(plan_path)
    assert complete['summary_sha256']==sha(summary_path)
    raw = read(summary_path)['rows']
    receipts = {(row['geometry_id'],row['mode']):row for row in raw}
    assert len(receipts)==len(raw)==144
    assert receipts.keys()=={(row['geometry_id'],row['mode']) for row in preregistration['source_inventory']}

    reservations = []
    geometries = []
    early_flags = []
    for geom in locked['geometry_inventory']:
        identity = geom['geometry_id']
        recorded_world = source/identity/'world.json'
        meta = read(recorded_world)
        world = (Path('worlds')/SPLIT/identity/'world.json').as_posix()
        geo = dict(geom,split=SPLIT,world_file=world,world_sha256=sha(recorded_world))
        geometries.append(geo)
        for mode in dense.MODES:
            receipt = receipts[identity,mode]
            path = source/receipt['file']
            assert sha(path)==receipt['sha256']
            data = read(path)
            row = dict(geo,checkpoint_id=f'{SPLIT}/dense/{identity}/mode{mode}',source_arm='dense',primary=True,
                source_mode=mode,mode_prior=float(meta['weights'][mode]),source_episode_path=receipt['file'],
                source_episode_sha256=receipt['sha256'])
            flags = [sample['t'] for sample in data['sensors'][:8] if sample['reset_after_recovery']]
            if flags:
                early_flags.append(dict(checkpoint_id=row['checkpoint_id'],confirmations=flags))
                continue
            cp = prefix(data,row,cfg)
            independent.verify_prefix(data,meta,cfg,mode)
            assert cp['input_sha256']==independent.canonical_digest({key:cp[key] for key in ENGINE_FIELDS})
            assert cp['prefix_sensors']==data['sensors'][:8] and cp['prefix_decisions']==data['decisions'][:1]
            reservations.append((row,cp,_request0_facts(cp,cfg)))
    if early_flags:
        raise ValueError('Earlier actual confirmations in preregistered prefixes: '+json.dumps(early_flags))
    assert len(reservations)==144

    output.mkdir(parents=True,exist_ok=False)
    for geom in geometries:
        target=output/geom['world_file']
        target.parent.mkdir(parents=True,exist_ok=False)
        for file in ('world.json','scene_manifest.json'):
            shutil.copyfile(source/geom['geometry_id']/file,target.parent/file)
        assert sha(target)==geom['world_sha256']
    tasks = []
    request_stats = []
    for row,cp,facts in reservations:
        id_file = f"{row['geometry_id']}_mode{row['source_mode']}.json"
        filename = (Path('checkpoints')/SPLIT/id_file).as_posix()
        write(output/filename,cp)
        assert read(output/filename)==cp
        fields = ('input_sha256','causal_state_sha256','anchor_t','anchor_sensor_index','request_id','phase',
                  'first_fresh_request_t','first_fresh_release_t','remaining_task_s','anchor_policy_revision',
                  'source_first_confirmation_t','source_first_miss_t')
        tasks.append(dict(row,parent_checkpoint_id=row['checkpoint_id'],checkpoint_file=filename,
            checkpoint_sha256=sha(output/filename),**{key:cp[key] for key in fields}))
        request_stats.append(facts)
    anchor = dict(ANCHOR,rule=ANCHOR_RULE,original_tasks=144,original_coverage=144,cold_start=False,
        no_tracking_or_physical_clock_reset=True,chosen_without_source_future_events=True)
    coverage_summary={SPLIT:dict(source_tasks=144,selected=144,excluded_sources=0)}
    coverage_rows=[dict(row,eligible=True,eligibility='registered_all_modes',exclusion=None,preloss_checkpoint=row) for row in tasks]
    write(output/'coverage.json',dict(schema=SCHEMA,summary=coverage_summary,rows=coverage_rows))
    write(output/'anchor_rule_v22.json',anchor)
    write(output/'request0_feasibility_v22.json',dict(status='offline_facts_only',task_count=len(tasks),tasks=request_stats))
    manifest = dict(schema=SCHEMA,cohort=COHORT,source_revision=REVISION,primary_source_arm='dense',
        transport_ms=locked['transport_ms'],compute_slot_ms=locked['compute_slot_ms'],config=cfg,cold_start=False,
        anchor_rule=ANCHOR_RULE,anchor_rule_v22=anchor,parent_checkpoint_ids=[row['checkpoint_id'] for row in tasks],
        checkpoints=tasks,geometries=geometries,coverage_summary=coverage_summary,
        coverage_sha256=sha(output/'coverage.json'),engine_input_fields=list(ENGINE_FIELDS),
        source_plan_sha256=sha(plan_path),source_summary_sha256=sha(summary_path),holdout_lock_sha256=sha(source_lock),
        all_mode_registration_sha256=sha(all_lock),registered_comparison_budget_units=Q24,
        prior_manifest_sha256=locked['prior_manifest_sha256'],enrollment_uses_dense_future_outcomes=False,
        source_future_event_metadata_only=True,new_treatment_outcomes_used_for_selection=False,extractor_sha256=sha(Path(__file__)))
    for field,name in (('anchor_rule_v22','anchor_rule_v22.json'),('request0_feasibility','request0_feasibility_v22.json')):
        manifest.update({f'{field}_file':name,f'{field}_sha256':sha(output/name)})
    write(output/'manifest.json',manifest)
    with patch.object(engine_contract,'FRESH_SEEDS',{1000+i for i in INDICES}):
        verified = engine_contract.validate_fresh(output,manifest)
    verified.update(revision=REVISION,all_mode_registration_sha256=sha(all_lock),
        prior_geometries=locked['prior_map_count'],new_geometries=len(geometries),
        checked_inherited_sensors=8*len(tasks),checked_inherited_requests=len(tasks),
        early_actual_confirmations=early_flags,original_release_t=.3,first_fresh_release_t=1.1,
        anchor_status_counts=dict(Counter('already_lost' if cp['tracking']['lost'] else 'tracking' for _,cp,_ in reservations)),
        enrolled_by_family=dict(Counter(task['family'] for task in tasks)),extractor_sha256=sha(Path(__file__)))
    return verified


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-lock',type=Path,required=True)
    parser.add_argument('--all-lock',type=Path,required=True)
    parser.add_argument('--register-only',action='store_true')
    parser.add_argument('--source',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--receipt',type=Path)
    parser.add_argument('--archive',type=Path)
    args=parser.parse_args()
    if args.register_only:
        lock=registered(args.source_lock)
        write(args.all_lock,lock)
        print(f"Preregistered all {len(lock['source_inventory'])} prefixes: {sha(args.all_lock)}",flush=True)
        return
    if None in (args.source,args.out,args.receipt,args.archive):
        parser.error('Supply dense source, checkpoint, independent receipt and archive paths')
    receipt=extract(args.source,args.out,args.source_lock,args.all_lock)
    write(args.receipt,receipt)
    dense.pack(args.out,args.archive)
    print(json.dumps({key:value for key,value in receipt.items() if key!='checkpoints'}),flush=True)


if __name__=='__main__':
    main()
