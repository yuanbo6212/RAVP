"""Compare corridor-enabled rollouts against equal-work and V39 controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.analyze_early_window_v39 import early_trace, outcome_pair
from experiments.analyze_two_windows_v38 import check_v37
from experiments.analyze_window_seed_v37 import audit_episode, summarize
from experiments.check_rolling_replay_v36 import collect
from experiments.run_corridor_v40 import METHODS, SCHEMA, base
from experiments.verify_window_margin_v28 import validate_files
from experiments.verify_windows_v2 import _equal


REFERENCE,SHADOW,TREATMENT = METHODS


def check_baseline(current,archived):
    check_v37(current,archived)
    for a,b in zip(current['decisions'],archived['decisions'],strict=True):
        _equal(a['info'].get('early_window'),b['info'].get('early_window'),
               'same baseline early path and scoring',tolerance=1e-9)


def analyze(folders,archive):
    read,sha = base.READ,base.SHA
    archive = collect(archive,REFERENCE)
    rows,receipts = [],{}
    roster = None
    seen = set()
    for folder in folders:
        plan,done,receipt,lock = (read(folder/f'{name}.json') for name in
                                  ('plan','complete','roster_v40','map_lock_v40'))
        lock_sha = sha(folder/'map_lock_v40.json')
        assert (lock_sha,sha(folder/'plan.json'))==(receipt['map_lock_sha256'],receipt['plan_sha256'])
        assert (plan['checkpoint_manifest_sha256'],plan['config'])==(receipt['manifest_sha256'],lock['config'])
        assert plan['schema']==SCHEMA and plan['methods']==list(METHODS)
        assert plan['source_sha256']=={name:sha(ROOT/name) for name in plan['source_sha256']}
        assert (plan['transport_ms'],plan['compute_slot_ms'],plan['work_quota'])==(200,100,24)
        assert done['status']=='completed' and done['frozen_sources_unchanged']
        validate_files(folder,plan)
        if roster is None:
            roster = receipt['cohort']
            design = {geo['geometry_id']:(geo['family'],geo['fork_time_s'],geo['bus_lane_phase_s'])
                      for geo in lock['geometry_inventory']}
        assert roster==receipt['cohort']
        files = {(r['checkpoint_id'],r['method']):r for r in done['completed_files']}
        selected = {r['checkpoint_id'] for r in receipt['selected']}
        assert len(files)==done['episodes']==plan['expected_episodes']==3*len(selected)
        assert selected=={r['checkpoint_id'] for r in plan['checkpoints']}
        for entry in plan['checkpoints']:
            key = entry['checkpoint_id']
            assert key in archive and key not in seen
            seen.add(key)
            row = dict(checkpoint=key,geometry=entry['geometry_id'],mode=entry['source_mode'])
            anchor = read(folder/entry['input_checkpoint_file'])
            raw = {}
            for arm in METHODS:
                rec = files[key,arm]
                src = folder/rec['file']
                assert sha(src)==rec['sha256']
                raw[arm] = read(src)
                assert raw[arm]['sensors'][:8]==anchor['prefix_sensors']
                assert raw[arm]['decisions'][:1]==anchor['prefix_decisions']
                row[arm] = audit_episode(raw[arm])
                events,counts = early_trace(raw[arm])
                first = raw[arm]['decisions'][1]['info']['early_window']
                assert first['charge']<=7
                metadata = first.get('corridor')
                row[arm]['counts'].update(counts,corridor_bank=int(metadata is not None),
                                          corridor_issued=int(metadata is not None and first['issued']))
                row[arm]['early'] = events
                row[arm]['corridor'] = None if metadata is None else dict(
                    geometry=metadata,selection=first['selection'],groups=first['blocks'][0]['groups'],
                    issued=first['issued'],charge=first['charge'])
            prior,prior_path = archive[key]
            assert all(entry[k]==prior[k] for k in ('input_sha256','checkpoint_sha256','world_sha256'))
            check_baseline(raw[REFERENCE],read(prior_path))
            a,b = (raw[arm]['decisions'][1]['info']['early_window'] for arm in (SHADOW,TREATMENT))
            assert {k:v for k,v in a.items() if k not in ('issued','issued_path')}=={
                k:v for k,v in b.items() if k not in ('issued','issued_path')}
            adopted = row[TREATMENT]['counts']['corridor_issued']
            if not adopted:
                check_baseline(raw[TREATMENT],raw[SHADOW])
                if row[TREATMENT]['corridor'] is None:
                    check_baseline(raw[TREATMENT],raw[REFERENCE])
            rows.append(row)
        receipts[folder.name] = sha(folder/'complete.json')
    assert len(seen) in (36,144)
    adopted = [row for row in rows if row[TREATMENT]['counts']['corridor_issued']]
    corridor_times = [r[TREATMENT]['timing_ms'][0] for r in rows if r[TREATMENT]['corridor'] is not None]
    comparisons = {f'{b}_over_{a}':outcome_pair(rows,(a,b),design,active=TREATMENT,activation='corridor_issued')
                   for a,b in ((REFERENCE,TREATMENT),(SHADOW,TREATMENT),(REFERENCE,SHADOW))}
    return dict(schema='corridor_analysis_v40',cohort=roster,conditions=len(rows),receipts=receipts,
                exact_baseline_replays=len(rows),paired_banks=len(rows),
                summary={a:summarize(rows,a) for a in METHODS},comparisons=comparisons,
                selected_corridors=[r['checkpoint'] for r in adopted],
                corridor_initial_p95_ms=None if not corridor_times else float(np.percentile(corridor_times,95)),
                rows=rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folders',type=Path,nargs='+',required=True)
    p.add_argument('--archive',type=Path,nargs=2,required=True)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    result = analyze(a.folders,a.archive)
    base.v36.json_new(a.out,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','comparisons')},ensure_ascii=False))
