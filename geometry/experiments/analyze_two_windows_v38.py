"""Verify paired V38 files and summarize observable tracking outcomes."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.analyze_window_seed_v37 import audit_episode, percentile, summarize
from experiments.check_frozen_v32_replay_v35 import EVIDENCE
from experiments.check_rolling_replay_v36 import collect
from experiments.run_two_windows_v38 import ARMS, READ, SCHEMA, SHA, v36
from experiments.verify_window_margin_v28 import validate_files
from experiments.verify_windows_v2 import _equal


def bank_activity(raw):
    counts = Counter()
    selections = []
    for q in raw['decisions'][raw['resume']['inherited_requests']:]:
        log = q['info']['natural_window']
        labels = log.get('metadata',{}).get('candidate_labels',[])
        new = [i for i,label in enumerate(labels) if label.startswith('two_window_')]
        counts['two_window_requests'] += bool(new)
        counts['two_window_paths'] += len(new)
        counts['two_window_roots'] += labels.count('two_window_approach')
        if log['selected'] and log['alternatives'][1] in new:
            counts['two_window_selected'] += 1
            selections.append(dict(request=q['t'],release=q['release_t'],mask=q['mask'],
                                   assignment=log['alternatives'][2],split=log['alternatives'][3]))
    return counts,selections


def check_v37(current, archived):
    for k in ('sensors','recovery_events','final_tracking'):
        _equal(current[k],archived[k],k,tolerance=1e-9)
    for one,two in zip(current['decisions'],archived['decisions'],strict=True):
        fields = [key for key in EVIDENCE if one.get(key)!=two.get(key)]
        for key in fields:
            _equal(one.get(key),two.get(key),key,tolerance=1e-9)
        for k in ('natural_window','window_seed','candidate_work','window_preservation'):
            a,b = (q['info'].get(k) for q in (one,two))
            if a==b:
                continue
            if k in ('natural_window','window_preservation'):
                # Each stored digest was validated against the corresponding
                # episode; floating low-bit differences change the bank digest.
                a,b = ({key:v for key,v in row.items() if key!='bank_sha256'} for row in (a,b))
            _equal(a,b,k,tolerance=1e-9)


def analyze(folders, archive=None):
    archived = collect(archive,'evidence_v37') if archive else {}
    left,right = ARMS
    rows, receipts, design, cohort = [], {}, {}, None
    checked = 0
    for folder in folders:
        plan,done,receipt = (READ(folder/f'{name}.json') for name in ('plan','complete','roster_v38'))
        lock_path = folder/'map_lock_v38.json'
        lock = READ(lock_path)
        assert SHA(lock_path)==receipt['map_lock_sha256'] and plan['config']==lock['config']
        assert plan['schema']==SCHEMA and tuple(plan['methods'])==tuple(ARMS)
        assert plan['source_sha256']=={f:SHA(ROOT/f) for f in plan['source_sha256']}
        assert SHA(folder/'plan.json')==receipt['plan_sha256']
        assert done['status']=='completed' and done['frozen_sources_unchanged']
        assert plan['checkpoint_manifest_sha256']==receipt['input_manifest_sha256']
        assert (plan['compute_slot_ms'],plan['transport_ms'],plan['work_quota'])==(100,200,24)
        validate_files(folder,plan)
        if cohort is None:
            cohort = receipt['cohort']
            design = {r['geometry_id']:(r['family'],r['fork_time_s'],r['bus_lane_phase_s'])
                      for r in lock['geometry_inventory']}
        assert receipt['cohort']==cohort
        entries = {p['checkpoint_id']:p for p in plan['checkpoints']}
        assert set(entries)=={p['checkpoint_id'] for p in receipt['selected']}
        files = {(p['checkpoint_id'],p['method']):p for p in done['completed_files']}
        assert set(files)=={(case,arm) for case in entries for arm in ARMS}
        assert len(files)==plan['expected_episodes']==done['episodes']
        for key,entry in entries.items():
            anchor = READ(folder/entry['input_checkpoint_file'])
            row = dict(checkpoint=key,geometry=entry['geometry_id'],mode=entry['source_mode'])
            for arm in ARMS:
                file = files[key,arm]
                path = folder/file['file']
                assert SHA(path)==file['sha256']
                raw = READ(path)
                assert raw['sensors'][:8]==anchor['prefix_sensors']
                assert raw['decisions'][:1]==anchor['prefix_decisions']
                row[arm] = audit_episode(raw)
                counts,selected = bank_activity(raw)
                assert arm!=left or not selected and counts['two_window_paths']==0
                row[arm]['counts'].update(counts)
                row[arm]['selected_two_windows'] = selected
                if arm==left and archived:
                    original_info, original_raw = archived[key]
                    assert all(entry[k]==original_info[k] for k in ('checkpoint_sha256','world_sha256','input_sha256'))
                    check_v37(raw,READ(original_raw))
                    checked += 1
            rows.append(row)
        receipts[folder.name]=SHA(folder/'complete.json')
    assert len(rows)==len(set(r['checkpoint'] for r in rows))==144
    cells = defaultdict(list)
    common, changes = [], []
    for r in rows:
        a,b = r[left],r[right]
        count_metrics = [int(b[k])-int(a[k]) for k in ('success','uninterrupted','secondary','secondary_3s')]
        cells[design[r['geometry']]].append([*(100*v for v in count_metrics),
            .1*(b['missed_frames']-a['missed_frames']),b['path_m']-a['path_m']])
        if any(count_metrics):
            changes.append(dict(case=r['checkpoint'],change=count_metrics))
        if a['first'] and b['first']:
            common.append([a['first']['recovery_time_s'],b['first']['recovery_time_s']])
    assert len(cells)==12 and all(len(v)==12 for v in cells.values())
    effect = np.stack([np.mean(x,axis=0) for x in cells.values()])
    rng = np.random.default_rng(20261124)
    sample = effect[rng.integers(len(effect),size=(10000,len(effect)))].mean(axis=1)
    metrics = ('completion_pp','uninterrupted_pp','secondary_pp','secondary_3s_pp','mean_missed_s','mean_path_m')
    paired = {k:dict(delta=float(x),ci95=ci.tolist()) for k,x,ci in
              zip(metrics,effect.mean(axis=0),np.percentile(sample,[2.5,97.5],axis=0).T)}
    return dict(schema='paired_two_window_analysis_v38',cohort=cohort,receipts=receipts,
                verified_original_v37_cases=checked, arms=list(ARMS),
                summary={arm:summarize(rows,arm) for arm in ARMS},paired=paired,
                paired_confirmations=dict(cases=len(common),p95_s=[percentile(x) for x in zip(*common)]),
                changed_outcomes=changes,rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folders',type=Path,nargs=2,required=True)
    p.add_argument('--archive',type=Path,nargs=2)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    result=analyze(a.folders,a.archive)
    v36.json_new(a.out,result)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},ensure_ascii=False))
