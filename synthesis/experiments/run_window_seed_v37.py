"""Replay frozen V36 and observation-window-seeded V37 on the mixed fork suite."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_preserve_windows_v36 as v36


READ,SHA=v36.v35.READ,v36.v35.SHA
SCHEMA='matched_window_seed_mixed_v37'
REGISTRATION_SCHEMA='window_seed_v37_mixed_registration'
V36_MIXED_PLAN_SHA='3116f5acd20fb0ef2047ab5aa901ff7decc623ab80cb8a17754ad80731e1ee4c'
MIXED_LOCK_SHA='370e513cd244476e029addffab40d63a23ee5ee8e8009b73b8a2e7de45afb6e3'
MIXED_RECEIPT_SHA='edc2c9803d9e06152779b4997a863d140c374a5639dae6a3d7d8d5e18f57bbc8'
MIXED_MANIFEST_SHA='cbed52900c72365d60bf6987890fa0a536cb35dece863c86fcc2020b2de6fcc6'
MIXED_COVERAGE_SHA='ef449f104617852b6333df0fe958696ade84ba3b8ab01c58630074cae66aaf86'
PILOT_MAPS=('hard_3214','hard_3215','mixed_gate_3200','mixed_gate_3201')
ARMS=dict(preserve_v36=v36.ARMS['preserve_v36'],
    window_seed_v37=dict(module='ravp.planner_window_seed_v37',planner_class='Planner',
                         role='v37_observation_window_seeded_planner'))
SELECTIONS=('pilot','pilot-even','pilot-odd','full','full-even','full-odd')
PROTOCOL='''V37 mixed-occlusion observation-window seeded planning.
The reference is the exact V36 preservation planner with its frozen fast V35
bank. The V37 arm adds observation-window-based proposals. Both use the same
0.8 s checkpoint with actual observations and pending controls, the original
200 ms transport and 100 ms modeled compute slot, 24 physical candidate
evaluations per request, and the unchanged 10 s endpoint. Only observations
available at request time inform motion decisions. All six conditions per
map are retained. The technical pilot covers the two inspected failure maps
and their mirror counterparts. The full run uses all 144 frozen V36 mixed
conditions, including every baseline failure. Each shard uses one pinned
serial worker and balances method order across cases.
'''


def inventory(manifest_path,coverage_path,receipt_path,physical_path):
    actual=tuple(SHA(path) for path in (manifest_path,coverage_path,receipt_path,physical_path))
    expected=(MIXED_MANIFEST_SHA,MIXED_COVERAGE_SHA,MIXED_RECEIPT_SHA,MIXED_LOCK_SHA)
    if actual!=expected:
        raise ValueError('Mixed V36 frozen input or verification hashes differ')
    manifest,receipt,physical=map(READ,(manifest_path,receipt_path,physical_path))
    pairs={(r['geometry_id'],r['mode']) for r in physical['source_inventory']}
    seeds={r['seed'] for r in physical['geometry_inventory']}
    entries={(r['geometry_id'],r['source_mode']):r for r in manifest['checkpoints']}
    geometry=sorted({geo for geo,_ in pairs})
    assert len(pairs)==len(entries)==144 and entries.keys()==pairs and len(geometry)==len(seeds)==24
    assert pairs=={(geo,mode) for geo in geometry for mode in range(6)}
    assert receipt['status']=='passed' and receipt['eligible_sources']==144 and receipt['excluded_sources']==0
    assert receipt['manifest_sha256']==MIXED_MANIFEST_SHA
    assert manifest['config']==physical['config'] and manifest['holdout_lock_sha256']==MIXED_LOCK_SHA
    assert manifest['coverage_sha256']==receipt['coverage_sha256']==MIXED_COVERAGE_SHA
    assert not manifest['enrollment_uses_dense_future_outcomes']
    assert not manifest['new_treatment_outcomes_used_for_selection']
    assert (manifest['transport_ms'],manifest['compute_slot_ms'],manifest['config']['episode_s'],
            manifest['registered_comparison_budget_units'])==(200,100,10,24)
    assert set(PILOT_MAPS)<=set(geometry)
    return entries,geometry,seeds


def register(entries,geometry):
    pilots=[geo for geo in geometry if geo in PILOT_MAPS]
    selections=dict(pilot=pilots,full=geometry,**{'pilot-even':pilots[::2],'pilot-odd':pilots[1::2],
            'full-even':geometry[::2],'full-odd':geometry[1::2]})
    summary={key:v36.v35.selection_rows(entries,value) for key,value in selections.items()}
    assert [len(summary[x]) for x in SELECTIONS]==[24,12,12,144,72,72]
    return dict(schema=REGISTRATION_SCHEMA,wrapper_sha256=SHA(__file__),v36_prior_plan=V36_MIXED_PLAN_SHA,
                v36_mixed_map_lock=MIXED_LOCK_SHA,v36_checkpoints=MIXED_MANIFEST_SHA,
                v36_all_mode_receipt=MIXED_RECEIPT_SHA,v36_coverage=MIXED_COVERAGE_SHA,
                bindings=ARMS,protocol=PROTOCOL,pilot_mirrored_pairs=[['hard_3214','hard_3215'],
                    ['mixed_gate_3200','mixed_gate_3201']],registration_use='No V37 trial outcome',
                public_contract=dict(anchor_s=.8,compute_ms=100,transport_ms=200,budget=24,end_s=10),
                roster_by_selection=summary)


def hashes(reference,extras):
    if SHA(reference)!=V36_MIXED_PLAN_SHA:
        raise ValueError('Expected the exact V36 mixed-even reference plan')
    files=READ(reference)['source_sha256']
    if len(files)!=87:
        raise ValueError('Expected the full sealed V36 mixed-fork runtime')
    differences=[key for key,value in files.items()
                 if not (ROOT/key).is_file() or SHA(ROOT/key)!=value]
    if differences:
        raise ValueError(f'V36 archived runtime bytes differ: {differences}')
    added=('experiments/run_window_seed_v37.py','ravp/planner_window_seed_v37.py',*extras)
    return dict(files,**{filename:SHA(ROOT/filename) for filename in added})


def run(a):
    manifest=a.checkpoint_root/'manifest.json'
    coverage=a.checkpoint_root/'coverage.json'
    entries,geometry,seeds=inventory(manifest,coverage,a.receipt,a.mixed_registration)
    lock=READ(a.registration)
    if lock!=register(entries,geometry):
        raise ValueError('V37 case or wrapper registration differs')
    selected=lock['roster_by_selection'][a.selection]
    ids=None if a.selection=='full' else [r['checkpoint_id'] for r in selected]
    files=hashes(a.reference,a.source)
    engine=v36.v35.ENGINE
    ordinary_episode=engine.execute_episode
    types={method:getattr(importlib.import_module(binding['module']),binding['planner_class'])
           for method,binding in ARMS.items()}
    from ravp import planner_natural_window_v35 as legacy
    from ravp.natural_window_bank_fast_v35 import build_bank

    def execute(runtime,_default,method,world,config,checkpoint):
        payload=ordinary_episode(runtime,types[method],method,world,config,checkpoint)
        for key in ('metrics','resume'):
            payload[key]['actual_planner_class']=ARMS[method]['planner_class']
        return payload

    protocol=PROTOCOL+f'\nV37 registration SHA-256 {SHA(a.registration)}, selected {a.selection}.\n'
    config=dict(METHODS=tuple(ARMS),ARM_BINDINGS=ARMS,SCHEMA=SCHEMA,
                FRESH_MANIFEST_SHA256=MIXED_MANIFEST_SHA,FRESH_SEEDS=seeds,PROTOCOL=protocol,
                execute_episode=execute)
    with (patch.object(legacy,'build_bank',build_bank),patch.multiple(engine,**config),
          patch.object(engine.shared,'source_hashes',lambda:dict(files))):
        result=engine.run(a.checkpoint_root,a.out,cohort='fresh',checkpoint_ids=ids,cpu=a.cpu,
                          dry_run=a.dry_run)
    (a.out/'mixed_registration_v36.json').write_bytes(a.mixed_registration.read_bytes())
    (a.out/'registration_v37.json').write_bytes(a.registration.read_bytes())
    v36.json_new(a.out/'roster_v37.json',dict(schema='window_seed_v37_roster_receipt',selection=a.selection,
                registration_sha256=SHA(a.registration),plan_sha256=SHA(a.out/'plan.json'),selected=selected))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='operation',required=True)
    p=sub.add_parser('register')
    for key in ('manifest','coverage','receipt','mixed-registration','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p=sub.add_parser('run')
    for key in ('checkpoint-root','receipt','reference','mixed-registration','registration','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--selection',choices=SELECTIONS,required=True)
    p.add_argument('--cpu',type=int)
    p.add_argument('--source',nargs='*',default=())
    p.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    if args.operation=='register':
        entries,geometry,_=inventory(args.manifest,args.coverage,args.receipt,args.mixed_registration)
        v36.json_new(args.out,register(entries,geometry))
        print(f'{args.out}  {SHA(args.out)}')
    else:
        print(json.dumps(run(args)),flush=True)
