"""Audit paired V45 first-dispatch inputs, decisions and caller timing."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.analyze_corridor_v40 import check_baseline
from experiments.analyze_early_window_v39 import early_trace, outcome_pair
from experiments.analyze_window_seed_v37 import audit_episode, percentile, summarize
from experiments.check_rolling_replay_v36 import collect
from experiments.run_first_dispatch_v45 import SCHEMA,V44,V45,harness
from experiments.run_recovery_resume_v21 import load_world
from experiments.verify_window_margin_v28 import validate_files
from ravp.dynamics_v2 import DynamicsConfig
from ravp.first_dispatch_v45 import lane_class
from ravp.planner_v2 import Config


def route(world_file,cfg,request):
    times = np.arange(round(request['planned_t']/cfg.dt),round(cfg.episode_s/cfg.dt)+1)*cfg.dt
    scenarios = [i for i in range(6) if request['mask']&(1<<i)]
    return lane_class(load_world(world_file),np.asarray(request['planned_state']),times,
                      np.asarray(request['waiting_states']),scenarios,cfg,DynamicsConfig(dt=cfg.dt))


def analyze(folders, previous):
    read,sha = harness.base.READ,harness.base.SHA
    archived = collect(previous,V44)
    rows,receipts,differences = {},{},[]
    cohort,design = None,None
    for folder in folders:
        plan,finish,receipt,lock = (read(folder/f'{name}.json')
                                    for name in ('plan','complete','roster_v42','map_lock_v42'))
        assert plan['schema']==receipt['schema']==SCHEMA
        assert plan['methods']==[V44,V45]
        assert (plan['compute_slot_ms'],plan['transport_ms'],plan['work_quota'])==(100,200,24)
        assert finish['status']=='completed' and finish['frozen_sources_unchanged']
        assert (receipt['plan_sha256'],receipt['map_lock_sha256'])==(
            sha(folder/'plan.json'),sha(folder/'map_lock_v42.json'))
        assert plan['config']==lock['config'] and plan['checkpoint_manifest_sha256']==receipt['manifest_sha256']
        validate_files(folder,plan)
        if cohort is None:
            cohort = receipt['cohort']
            design = {g['geometry_id']:(g['family'],g['fork_time_s'],g['bus_lane_phase_s'])
                      for g in lock['geometry_inventory']}
        assert cohort==receipt['cohort']
        index = {(r['checkpoint_id'],r['method']):r for r in finish['completed_files']}
        assert len(index)==finish['episodes']==plan['expected_episodes']==2*len(plan['checkpoints'])
        assert {c['checkpoint_id'] for c in plan['checkpoints']}=={x['checkpoint_id'] for x in receipt['selected']}
        cfg = Config(**plan['config'])
        for entry in plan['checkpoints']:
            key = entry['checkpoint_id']
            assert key not in rows
            row = dict(checkpoint=key,geometry=entry['geometry_id'],mode=entry['source_mode'])
            raw = {}
            anchor = read(folder/entry['input_checkpoint_file'])
            for arm in (V44,V45):
                record = index[key,arm]
                trace_path = folder/record['file']
                assert sha(trace_path)==record['sha256']
                data = raw[arm] = read(trace_path)
                assert data['sensors'][:8]==anchor['prefix_sensors']
                assert data['decisions'][:1]==anchor['prefix_decisions']
                profile = row[arm] = audit_episode(data)
                profile['early'],counts = early_trace(data)
                trace = data['decisions'][1]['info']['early_window']
                assert trace['charge']<=7
                meta = trace.get('corridor',{})
                online = meta.get('v45_dispatch') if arm==V45 else meta.get('online_builder')
                profile['counts'].update(counts,online_bank=int(bool(online)),
                                         online_issued=int(bool(online) and trace['issued']))
                profile['initial_geometry'] = meta
            old,old_file = archived[key]
            assert all(old[k]==entry[k] for k in ('input_sha256','world_sha256','checkpoint_sha256'))
            check_baseline(raw[V44],read(old_file))
            row['dispatch'] = route(read(folder/entry['world_file']),cfg,raw[V44]['decisions'][1])
            if row['dispatch']!='template':
                try:
                    check_baseline(raw[V45],raw[V44])
                except AssertionError as exc:
                    differences.append(dict(checkpoint=key,dispatch=row['dispatch'],first_error=str(exc)))
            rows[key] = row
        receipts[folder.name] = sha(folder/'complete.json')
    data = list(rows.values())
    assert len(data)==144==len(archived)
    aggregate = {}
    for arm in (V44,V45):
        initial = [r[arm]['timing_ms'][0] for r in data]
        issued = [r[arm]['timing_ms'][0] for r in data if r[arm]['counts']['online_issued']]
        aggregate[arm] = dict(metrics=summarize(data,arm),first_p95_ms=percentile(initial),
            first_over_100=sum(v>100 for v in initial),issued_p95_ms=percentile(issued),
            issued_over_100=sum(v>100 for v in issued))
    grouping = Counter(r['dispatch'] for r in data)
    first_by_route = {key:{arm:percentile([r[arm]['timing_ms'][0] for r in data if r['dispatch']==key])
                          for arm in (V44,V45)} for key in grouping}
    return dict(schema='v45_first_dispatch_analysis',cohort=cohort,conditions=len(data),routes=grouping,
                first_ms_by_route=first_by_route,retained_action_differences=differences,receipts=receipts,
                summary=aggregate,paired=outcome_pair(data,(V44,V45),design,active=V45,
                                                     activation='online_issued'),rows=data)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folders',nargs=2,type=Path,required=True)
    p.add_argument('--previous',nargs=2,type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    data=analyze(args.folders,args.previous)
    harness.base.v36.json_new(args.out,data)
    print(json.dumps({k:v for k,v in data.items() if k not in ('rows','paired')},ensure_ascii=False))
