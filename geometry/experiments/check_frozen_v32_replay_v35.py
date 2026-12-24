"""Check the V35 frozen arm against earlier V32 physical commands and sensing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.run_natural_windows_v35 import READ, SHA


EVIDENCE = ('t','state','mask','tracking','history_key','planned_t','planned_state',
            'planned_mode_tracking','reserved_steps','transport_ms','release_t','wait_steps',
            'pending_start_t','pending_buffer','waiting_states','template_states',
            'selected_branch','execution_states','release_state','release_mask',
            'release_tracking','committed_steps','solver_error')


def index(folder,method):
    plan = READ(folder/'plan.json')
    complete = READ(folder/'complete.json')
    if complete['status']!='completed' or len(complete['completed_files'])!=plan['expected_episodes']:
        raise ValueError(f'Incomplete cohort at {folder}')
    rows = {row['checkpoint_id']:row for row in plan['checkpoints']}
    outputs = {row['checkpoint_id']:row for row in complete['completed_files'] if row['method']==method}
    if rows.keys()!=outputs.keys():
        raise ValueError(f'Missing {method} arm cases at {folder}')
    return rows, outputs


def verify(source,folders):
    old_cases, old_files = index(source,'conditional_window')
    results = []
    identities = set()
    for subset in folders:
        cases, files = index(subset,'frozen_v32')
        for case, current in cases.items():
            if case not in old_cases or case in identities:
                raise ValueError(f'Missing or repeated frozen condition {case}')
            identities.add(case)
            old = old_cases[case]
            for key in ('input_sha256','world_sha256','checkpoint_sha256','source_mode'):
                assert current[key]==old[key], (case,key)
            current_path = subset/files[case]['file']
            old_path = source/old_files[case]['file']
            assert SHA(current_path)==files[case]['sha256'] and SHA(old_path)==old_files[case]['sha256']
            actual,previous = READ(current_path),READ(old_path)
            for key in ('sensors','final_tracking','recovery_events'):
                assert actual[key]==previous[key], (case,key)
            assert len(actual['decisions'])==len(previous['decisions'])
            for a,b in zip(actual['decisions'],previous['decisions']):
                for key in EVIDENCE:
                    assert a.get(key)==b.get(key),(case,a['request_id'],key)
            for key in ('mission_success','end_time','execution_failure','dynamics_violations',
                        'clearance_violations','path_m'):
                assert actual['metrics'][key]==previous['metrics'][key], (case,key)
            results.append(dict(checkpoint=case,actual_sha256=files[case]['sha256'],
                archived_sha256=old_files[case]['sha256'], sensor_frames=len(actual['sensors']),
                requests=len(actual['decisions'])))
    return dict(schema='frozen_v32_physical_replay_v35', status='passed',source_plan=SHA(source/'plan.json'),
                 compared_cases=len(results), archived_cases=len(old_cases),
                 covered_archive=identities==set(old_cases),sensor_frames=sum(x['sensor_frames'] for x in results),
                 requests=sum(x['requests'] for x in results),rows=results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--folders',type=Path,nargs='+',required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    receipt=verify(a.source,a.folders)
    with a.out.open('x',encoding='utf8') as stream:
        json.dump(receipt,stream,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps({key:value for key,value in receipt.items() if key!='rows'}))
