"""Compare V36 fresh-rolling controls with archived V35 window-state runs."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.check_frozen_v32_replay_v35 import EVIDENCE, index
from experiments.run_natural_windows_v35 import READ, SHA
from experiments.run_preserve_windows_v36 import json_new


def collect(folders,arm):
    roster={}
    for folder in folders:
        cases, files=index(folder,arm)
        for case,current in cases.items():
            if case in roster:
                raise ValueError(f'Duplicate {arm} case {case}')
            trace=files[case]
            path=folder/trace['file']
            if SHA(path)!=trace['sha256']:
                raise ValueError(f'Unexpected archived trace bytes at {path}')
            roster[case]=(current,path)
    return roster


def verify(original,rolling):
    reference=collect(original,'window_state')
    current=collect(rolling,'rolling_v35')
    if not current.keys()<=reference.keys():
        raise ValueError('V36 rolling includes cases without their original V35 comparator')
    results=[]
    for case,(row,path) in current.items():
        old_row,old_path=reference[case]
        for key in ('input_sha256','world_sha256','checkpoint_sha256','source_mode'):
            assert row[key]==old_row[key],(case,key)
        actual,old=READ(path),READ(old_path)
        assert actual['metrics']['actual_planner_class']=='RollingPlanner'
        banks=0
        changed=None
        for a,b in zip(actual['decisions'],old['decisions']):
            fields=[key for key in EVIDENCE if a.get(key)!=b.get(key)]
            left,right=(r['info'].get('natural_window',{}) for r in (a,b))
            if left.get('bank_sha256')!=right.get('bank_sha256'):
                fields.append('natural_window.bank_sha256')
            if fields:
                proof=a['info'].get('window_preservation',{})
                changed=dict(request_t=a['t'],fields=fields,revalidation_charge=proof.get('charge',0),
                             revalidation_stage=proof.get('stage'))
                break
            banks+=int(bool(left.get('bank_sha256')))
        equal_sensor_history=all(actual[k]==old[k] for k in ('sensors','final_tracking','recovery_events'))
        results.append(dict(checkpoint=case,frames=len(actual['sensors']),
            requests=len(actual['decisions']),matching_initial_banks=banks,
            exact_requests=changed is None and len(actual['decisions'])==len(old['decisions']),
            exact_sensor_history=equal_sensor_history,first_divergence=changed,
            completion=[old['metrics']['mission_success'],actual['metrics']['mission_success']]))
    return dict(schema='v36_rolling_against_v35_window_state',status='passed',
                compared_cases=len(results),archived_cases=len(reference),
                sensor_frames=sum(x['frames'] for x in results),
                physical_requests=sum(x['requests'] for x in results),
                matching_initial_natural_banks=sum(x['matching_initial_banks'] for x in results),
                exact_camera_histories=sum(x['exact_sensor_history'] for x in results),
                exact_physical_requests=sum(x['exact_requests'] for x in results),
                first_divergence_at_charged_request=sum(bool(x['first_divergence']
                    and x['first_divergence']['revalidation_charge']) for x in results),
                rows=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v35',type=Path,nargs='+',required=True)
    p.add_argument('--v36',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    output=verify(a.v35,a.v36)
    json_new(a.out,output)
    print({k:v for k,v in output.items() if k!='rows'})
