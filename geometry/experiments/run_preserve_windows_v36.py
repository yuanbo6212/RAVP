"""Compare fresh rolling and preservation of a predicted observational suffix."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_natural_windows_v35 as v35


SCHEMA = 'matched_preserve_window_policy_v36'
REGISTRATION_SCHEMA = 'preserve_windows_v36_registration'
V35_FAST_PLAN_SHA = 'c6725e89cccc798a1845af39c33d182e7eafa68e25f19734334964fd134349a3'
V35_DISPATCH_SHA = 'ab3bf04401a0e6a8daf5ed4e6b2338b4988788760834ea6b8556a223f3b312c9'
PILOT_MAPS = {
    'v32': ('hard_1061', 'mixed_gate_1062', 'hard_1063'),
    'facade': ('mixed_gate_1071', 'static_corner_1074', 'static_corner_1072'),
}
CHANGED_MAPS = {'hard_1061', 'mixed_gate_1062', 'mixed_gate_1071', 'static_corner_1074'}
ARMS = {
    'rolling_v35': dict(module='ravp.planner_preserve_window_v36',planner_class='RollingPlanner',
                        role='v35_window_conditioned_fresh_rolling'),
    'preserve_v36': dict(module='ravp.planner_preserve_window_v36',planner_class='Planner',
                         role='v36_preserve_observation_continuation'),
}
SELECTIONS = ('pilot','full-even','full-odd','full')
PROTOCOL = '''V36 paired release-state continuation preservation.
The fast V35 construction, common starting checkpoint, release scheduler,
candidate quota and terminal horizon are fixed in both arms. The rolling arm
uses a fresh plan at each observation. The preservation arm can reuse or
reconnect the predicted observation-contingent suffix under the same Q24 cap.
Only observations available to the request may select a continuation.
Every case resumes the same real 0.8 s checkpoint and uses 100 ms modeled
compute, 200 ms transport and a 10 s deadline. Actual wall time is recorded.
The technical pilots cover four release-state mismatch maps, one matching
release-state map and one natural tracking-failure control. Every map includes
all six motion conditions. Full cohorts comprise all 144 conditions, retaining
all failures and avoiding a filter on the baseline's future observations.
'''


def json_new(path, value):
    with path.open('x',encoding='utf8',newline='\n') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def selections(cases, cohort):
    full = v35.selection_rows(cases)
    geometry = sorted({row['geometry_id'] for row in full})
    if len(geometry)!=24 or len(full)!=144:
        raise ValueError('V36 requires 24 whole six-mode maps in each complete cohort')
    roster = {
        'pilot': v35.selection_rows(cases,PILOT_MAPS[cohort]),
        'full-even': v35.selection_rows(cases,geometry[::2]),
        'full-odd': v35.selection_rows(cases,geometry[1::2]),
        'full': full,
    }
    assert [len(roster[key]) for key in SELECTIONS]==[18,72,72,144]
    return roster


def register(v32, v32_receipt, facade, facade_receipt, dispatch):
    if v35.SHA(dispatch)!=V35_DISPATCH_SHA:
        raise ValueError('V35 dispatch-gap archive differs')
    reference = v35.READ(dispatch)
    changed = {row['checkpoint'].split('/')[-2] for row in reference['rows']
               if row['stage']=='release_state_changed'}
    matching = any('static_corner_1072' in row['checkpoint'] and row['stage']=='same_state_and_observation_group'
                   for row in reference['rows'])
    if changed!=CHANGED_MAPS or not matching:
        raise ValueError('The pilot geometry provenance differs from the frozen V35 dispatch analysis')
    cases = dict(v32=v35.load_inventory('v32',v32,v32_receipt),
                 facade=v35.load_inventory('facade',facade,facade_receipt))
    return dict(schema=REGISTRATION_SCHEMA,wrapper_sha256=v35.SHA(__file__),
                frozen_fast_source_plan_sha256=V35_FAST_PLAN_SHA,dispatch_analysis_sha256=V35_DISPATCH_SHA,
                protocol=PROTOCOL,bindings=ARMS,public_contract=dict(anchor_s=.8,compute_ms=100,
                    transport_ms=200,work_units=24,end_s=10),pilot_maps=PILOT_MAPS,
                included_known_behaviour={'release_state_changed':sorted(changed),
                    'same_state_and_observation_group':['static_corner_1072'],
                    'natural_failure_control':['hard_1063']},
                selected_rosters={cohort:selections(data,cohort) for cohort,data in cases.items()})


def source_hashes(reference, extras=()):
    if v35.SHA(reference)!=V35_FAST_PLAN_SHA:
        raise ValueError('The archived fast V35 source plan differs')
    frozen = v35.READ(reference)['source_sha256']
    if len(frozen)!=84:
        raise ValueError('Expected the 84 sealed fast V35 sources')
    mismatches = [key for key,value in frozen.items()
                  if not (ROOT/key).is_file() or v35.SHA(ROOT/key)!=value]
    if mismatches:
        raise ValueError(f'Frozen fast V35 source bytes differ: {mismatches}')
    files = ('experiments/run_preserve_windows_v36.py','ravp/planner_preserve_window_v36.py',*extras)
    return dict(frozen,**{name:v35.SHA(ROOT/name) for name in files})


def run(a):
    lock = v35.READ(a.registration)
    if lock['schema']!=REGISTRATION_SCHEMA or lock['wrapper_sha256']!=v35.SHA(__file__):
        raise ValueError('Registration belongs to a different wrapper version')
    cases = v35.load_inventory(a.cohort,a.checkpoint_root,a.receipt)
    roster = selections(cases,a.cohort)[a.selection]
    if roster!=lock['selected_rosters'][a.cohort][a.selection]:
        raise ValueError('Selected roster differs from its frozen registration')
    checkpoint_ids = None if a.selection=='full' else [row['checkpoint_id'] for row in roster]
    files = source_hashes(a.reference,a.source)
    engine, ordinary_episode = v35.ENGINE, v35.ENGINE.execute_episode
    planner_types = {method:getattr(importlib.import_module(info['module']),info['planner_class'])
                     for method,info in ARMS.items()}
    from ravp import planner_natural_window_v35 as legacy
    from ravp.natural_window_bank_fast_v35 import build_bank

    def execute(runtime, _default_planner, method, world, config, checkpoint):
        result = ordinary_episode(runtime,planner_types[method],method,world,config,checkpoint)
        result['metrics']['actual_planner_class'] = ARMS[method]['planner_class']
        result['resume']['actual_planner_class'] = ARMS[method]['planner_class']
        return result

    spec = v35.COHORTS[a.cohort]
    contract = PROTOCOL+f'\nRegistration SHA-256 {v35.SHA(a.registration)}. {a.cohort}, {a.selection}.\n'
    overrides = dict(METHODS=tuple(ARMS),ARM_BINDINGS=ARMS,SCHEMA=SCHEMA,
                     FRESH_MANIFEST_SHA256=spec['manifest'],FRESH_SEEDS=set(spec['seeds']),
                     PROTOCOL=contract,execute_episode=execute)
    with (patch.object(legacy,'build_bank',build_bank),patch.multiple(engine,**overrides),
          patch.object(engine.shared,'source_hashes',lambda:dict(files))):
        result = engine.run(a.checkpoint_root,a.out,cohort='fresh',checkpoint_ids=checkpoint_ids,
                            cpu=a.cpu,dry_run=a.dry_run)
    (a.out/'registration_v36.json').write_bytes(a.registration.read_bytes())
    receipt = dict(schema='preserve_windows_v36_roster_receipt',cohort=a.cohort,selection=a.selection,
                   complete_registration_sha256=v35.SHA(a.registration),plan_sha256=v35.SHA(a.out/'plan.json'),
                   selected_conditions=roster)
    json_new(a.out/'roster_v36.json',receipt)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='operation',required=True)
    p = sub.add_parser('register')
    for label in ('v32','v32-receipt','facade','facade-receipt','dispatch','out'):
        p.add_argument('--'+label,type=Path,required=True)
    p = sub.add_parser('run')
    for label in ('checkpoint-root','out','receipt','reference','registration'):
        p.add_argument('--'+label,type=Path,required=True)
    p.add_argument('--cohort',choices=tuple(v35.COHORTS),required=True)
    p.add_argument('--selection',choices=SELECTIONS,default='full')
    p.add_argument('--cpu',type=int)
    p.add_argument('--source',nargs='*',default=(),help='Additional runtime source paths relative to checkout')
    p.add_argument('--dry-run',action='store_true')
    args = parser.parse_args()
    if args.operation=='register':
        value = register(args.v32,args.v32_receipt,args.facade,args.facade_receipt,args.dispatch)
        json_new(args.out,value)
        print(f'{args.out}  {v35.SHA(args.out)}')
    else:
        print(json.dumps(run(args)),flush=True)
