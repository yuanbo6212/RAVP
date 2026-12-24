"""Run same-budget V35 planners on immutable natural-map checkpoints."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import run_window_policy_v32 as baseline


ENGINE = baseline.BASE.engine
READ = ENGINE.shared.read
SHA = ENGINE.shared.sha
SCHEMA = 'matched_natural_window_policy_v35'
REFERENCE_SHA = '5eb99069a2450f0efd89d633163484f905b03a9103a767ac8191323a818bd79f'
NEW_SOURCES = ('ravp/planner_natural_window_v35.py', 'ravp/natural_window_bank_v35.py')
COHORTS = {
    'v32': dict(seeds=tuple(range(1061, 1065)),
                manifest='bb673d52727501c7d4ada53025189a03cbbf0e063b8c750624d7985d634aee1c',
                coverage='21b1565054d167537b090f293d40f12b6322b56daa1b4776cddd9ccc71b8763b',
                receipt='9600fc97dbb0159c5d918b171f84b4525e2b7cf2dd6267244d95e1a928e1eecf'),
    'facade': dict(seeds=tuple(range(1071, 1079)),
                   manifest='375e8c9aaea2b00611bf802f4858939abbf65e8005bf4f4c1689e88a285de9ed',
                   coverage='eeb792cf1cbbc8b14c163ef01281b6c2ca00aeda72586aaafe33c0e40ed957d0',
                   receipt='ceaa9ca22e59eb23a8dcc29dbee18f0e33be040d6af883724bc008fd94f94b91'),
}
PILOT_MAPS = {
    'pilot-a': ('static_corner_1061', 'mixed_gate_1063', 'easy_1063'),
    'pilot-b': ('hard_1062', 'hard_1063', 'dynamic_crossing_1063'),
}
REGRESSION_SENTINELS = {
    'static_corner_1061': 1, 'hard_1062': 1, 'mixed_gate_1063': 5, 'hard_1063': 1,
}
ARMS = {
    'frozen_v32': dict(module='ravp.planner_window_policy_v32', planner_class='Planner',
                       role='frozen_v32_conditional'),
    'single_bank': dict(module='ravp.planner_natural_window_v35', planner_class='SingleBankPlanner',
                        role='v35_single_path_common_bank'),
    'window_state': dict(module='ravp.planner_natural_window_v35', planner_class='Planner',
                         role='v35_observation_conditioned_common_bank'),
}
PROTOCOL = '''V35 natural-map common-trajectory planning.
Each arm starts at exactly the same archived .8s checkpoint, containing real
in-flight controls, sensor history and tracking automaton. The V21 executor
resumes at 200 ms transport, 100 ms modeled compute, Q24 and a 10 s mission
endpoint. External timing does not modify the release schedule. Each run has
one serial worker, one repeat and balanced arm order within selected cases.
The frozen V32 conditional arm is the reference. V35 single_bank and
window_state use the same V35 construction from identical public inputs.
V35 forecasts future observation splits and compares common approach paths.
Only observations available to the current request may affect applied controls.
All full cohorts retain every map and all six independent motion conditions.
Technical pilots cover all modes of four inspected failure maps and two
fixed quality-control maps. Technical pilot estimates remain separate from
the frozen, complete cohorts. No closed-loop V35 outcome enters registration.
'''


def load_inventory(name, input_root, receipt_path):
    spec = COHORTS[name]
    manifest_path = input_root/'manifest.json'
    if (SHA(manifest_path), SHA(input_root/'coverage.json'), SHA(receipt_path)) != (
            spec['manifest'], spec['coverage'], spec['receipt']):
        raise ValueError(f'{name} input bytes differ from the verified registration')
    manifest, receipt = READ(manifest_path), READ(receipt_path)
    world_ids = {row['geometry_id'] for row in manifest['geometries']}
    cases = {(row['geometry_id'], row['source_mode']):row for row in manifest['checkpoints']}
    if (receipt['status'] != 'passed' or receipt['manifest_sha256'] != spec['manifest']
            or receipt['coverage_sha256'] != spec['coverage'] or receipt['excluded_sources']
            or receipt['eligible_sources'] != 144 or manifest['enrollment_uses_dense_future_outcomes']
            or manifest['new_treatment_outcomes_used_for_selection']
            or len(world_ids) != 24 or len(manifest['checkpoints']) != 144
            or cases.keys() != {(geo, mode) for geo in world_ids for mode in range(6)}
            or tuple(sorted({r['seed'] for r in manifest['geometries']})) != spec['seeds']):
        raise ValueError(f'{name} is not the complete all-mode inventory')
    if (manifest['transport_ms'], manifest['compute_slot_ms'], manifest['config']['episode_s'],
            manifest['registered_comparison_budget_units']) != (200, 100, 10, 24):
        raise ValueError(f'{name} has a different experimental clock or work quota')
    return cases


def selection_rows(cases, maps=None):
    if maps is not None and not set(maps) <= {geo for geo, _ in cases}:
        raise ValueError('A pilot map is absent from the source')
    selected = (entry for (geo, _),entry in sorted(cases.items()) if maps is None or geo in maps)
    fields = ('geometry_id', 'source_mode', 'checkpoint_id', 'checkpoint_sha256', 'world_sha256')
    return [{key:entry[key] for key in fields} for entry in selected]


def registration(v32, v32_receipt, facade, facade_receipt):
    inventories = dict(v32=load_inventory('v32', v32, v32_receipt),
                       facade=load_inventory('facade', facade, facade_receipt))
    pilots = {name:selection_rows(inventories['v32'], maps) for name, maps in PILOT_MAPS.items()}
    checks = set(row['geometry_id'] for rows in pilots.values() for row in rows)
    assert len(checks)==6 and len(pilots['pilot-a'])==len(pilots['pilot-b'])==18
    return dict(schema='natural_windows_v35_registration', wrapper_sha256=SHA(__file__),
                frozen_v32_reference_plan_sha256=REFERENCE_SHA, cohorts=COHORTS,
                protocol=PROTOCOL, methods=list(ARMS), bindings=ARMS,
                public_contract=dict(anchor_s=.8, compute_ms=100, transport_ms=200, work_units=24, end_s=10),
                stage_selection='The V32 failures were inspected before defining technical pilots. '
                    'Their evaluation is exploratory; no V35 outcomes determine enrollment.',
                pilot_maps=PILOT_MAPS, pilot_known_failure_modes=REGRESSION_SENTINELS,
                pilot_rows=pilots, full_rows={name:selection_rows(cases) for name,cases in inventories.items()})


def hashes(reference):
    if SHA(reference) != REFERENCE_SHA:
        raise ValueError('The V32 frozen reference plan differs')
    frozen = READ(reference)['source_sha256']
    differing = [name for name,digest in frozen.items()
                 if not (ROOT/name).is_file() or SHA(ROOT/name)!=digest]
    if differing:
        raise ValueError(f'Frozen V32 source bytes differ: {differing}')
    local = (Path(__file__).relative_to(ROOT).as_posix(), *NEW_SOURCES)
    return dict(frozen, **{name:SHA(ROOT/name) for name in local})


def run(root, out, name, select, registration_path, receipt_path, reference, cpu, dry_run):
    cases = load_inventory(name, root, receipt_path)
    roster = READ(registration_path)
    if roster['schema']!='natural_windows_v35_registration' or roster['wrapper_sha256']!=SHA(__file__):
        raise ValueError('Registration belongs to a different wrapper version')
    if select=='full':
        rows = selection_rows(cases)
        if rows!=roster['full_rows'][name]:
            raise ValueError('Full roster bytes differ from registration')
        ids = None
    else:
        if name!='v32':
            raise ValueError('The inspected pilot uses the V32 initial cohort')
        rows = selection_rows(cases,PILOT_MAPS[select])
        if rows!=roster['pilot_rows'][select]:
            raise ValueError('Pilot roster differs from registration')
        ids = [row['checkpoint_id'] for row in rows]
    frozen = hashes(reference)
    original_episode = ENGINE.execute_episode
    planner_types = {method:getattr(importlib.import_module(info['module']), info['planner_class'])
                     for method,info in ARMS.items()}

    def execute(engine, _default_planner, method, world, config, checkpoint):
        result = original_episode(engine,planner_types[method],method,world,config,checkpoint)
        result['metrics']['actual_planner_class'] = ARMS[method]['planner_class']
        result['resume']['actual_planner_class'] = ARMS[method]['planner_class']
        return result

    contract = PROTOCOL+f'\nRoster SHA-256 {SHA(registration_path)}. Selection {select} on {name}.\n'
    spec = COHORTS[name]
    overrides = dict(METHODS=tuple(ARMS), ARM_BINDINGS=ARMS, SCHEMA=SCHEMA,
                     FRESH_MANIFEST_SHA256=spec['manifest'], FRESH_SEEDS=set(spec['seeds']),
                     PROTOCOL=contract, execute_episode=execute)
    with patch.multiple(ENGINE,**overrides), patch.object(ENGINE.shared,'source_hashes',lambda:dict(frozen)):
        result = ENGINE.run(root,out,cohort='fresh',checkpoint_ids=ids,cpu=cpu,dry_run=dry_run)
    (out/'registration_v35.json').write_bytes(registration_path.read_bytes())
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='operation',required=True)
    enroll = sub.add_parser('register')
    for label in ('v32','v32-receipt','facade','facade-receipt','out'):
        enroll.add_argument('--'+label,type=Path,required=True)
    trial = sub.add_parser('run')
    for label in ('checkpoint-root','out','receipt','reference','registration'):
        trial.add_argument('--'+label,type=Path,required=True)
    trial.add_argument('--cohort',choices=tuple(COHORTS),required=True)
    trial.add_argument('--selection',choices=('full',*PILOT_MAPS),default='full')
    trial.add_argument('--cpu',type=int)
    trial.add_argument('--dry-run',action='store_true')
    a = p.parse_args()
    if a.operation=='register':
        result = registration(a.v32,a.v32_receipt,a.facade,a.facade_receipt)
        with a.out.open('x',encoding='utf-8') as stream:
            json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
        print(f'{a.out}  {SHA(a.out)}')
    else:
        print(json.dumps(run(a.checkpoint_root,a.out,a.cohort,a.selection,a.registration,a.receipt,
                             a.reference,a.cpu,a.dry_run)),flush=True)
