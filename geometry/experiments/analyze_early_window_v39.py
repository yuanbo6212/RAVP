"""Summarize baseline, charged shadow, and first-release V39 replay."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.analyze_two_windows_v38 import check_v37
from experiments.analyze_window_seed_v37 import audit_episode, percentile, summarize
from experiments.check_rolling_replay_v36 import collect
from experiments.run_early_window_v39 import METHODS, SCHEMA, base
from experiments.verify_window_margin_v28 import validate_files


BASE,SHADOW,EARLY = METHODS
METRICS = ('success','uninterrupted','secondary','secondary_3s','secondary_confirmed')


def early_trace(raw):
    records = []
    counts = Counter()
    for d in raw['decisions'][raw['resume']['inherited_requests']:]:
        proof = d['info'].get('early_window',{})
        if not proof:
            continue
        stage = proof['stage']
        charge = proof['charge']
        assert charge==d['info']['candidate_work']['early_window_charge']
        assert charge==len(proof.get('paths',[]))
        if stage=='idle':
            continue
        rec = dict(stage=stage,request=d['t'],release=d['release_t'],mask=d['mask'],
                   charge=charge,issued=proof['issued'],ms=d['external_total_ms'])
        if stage=='initial':
            assert len(proof['blocks'])<=2 and charge<=14
            rec['selection'] = proof['selection']
            rec['groups'] = [block['groups'] for block in proof['blocks']]
            rec['cuts'] = [block['release_step'] for block in proof['blocks']]
            counts['qualified_initial'] += proof['selection'] is not None
        counts['early_units'] += charge
        counts[stage+'_requests'] += 1
        counts[stage+'_issued'] += proof['issued']
        records.append(rec)
    return records,dict(counts)


def outcome_pair(rows,comparison,design,*,active=EARLY,activation='initial_issued'):
    left,right = comparison
    cells = defaultdict(list)
    changes, delay = [],[]
    for case in rows:
        a,b = case[left],case[right]
        effects = [100*(int(b[key])-int(a[key])) for key in METRICS]
        cells[design[case['geometry']]].append([*effects,.1*(b['missed_frames']-a['missed_frames']),
                                              b['path_m']-a['path_m']])
        if any(effects):
            changes.append(dict(checkpoint=case['checkpoint'],effects_pp=effects,
                                early_issued=bool(case[active]['counts'].get(activation))))
        if a['first'] and b['first']:
            delay.append([a['first']['recovery_time_s'],b['first']['recovery_time_s']])
    assert all(len(g)==12 for g in cells.values())
    units = np.stack([np.mean(g,axis=0) for g in cells.values()])
    rng = np.random.default_rng(20261124)
    sample = units[rng.integers(len(units),size=(10000,len(units)))].mean(axis=1)
    columns = tuple(f'{key}_pp' for key in METRICS)+('mean_missed_s','path_m')
    intervals = {name:dict(delta=float(mu),ci95=span.tolist())
                 for name,mu,span in zip(columns,units.mean(0),np.percentile(sample,[2.5,97.5],axis=0).T)}
    return dict(cells=len(cells),intervals=intervals,changes=changes,
                matched_confirmation=dict(count=len(delay),p95_s=[percentile(x) for x in zip(*delay)]))


def analyze(folders,archive):
    read,sha = base.READ,base.SHA
    history = collect(archive,BASE)
    rows, hash_receipts = [],{}
    keys = set()
    roster=None
    for folder in folders:
        plan,finish,receipt = (read(folder/f'{name}.json') for name in ('plan','complete','roster_v39'))
        lock = read(folder/'map_lock_v39.json')
        assert sha(folder/'map_lock_v39.json')==receipt['map_lock_sha256']
        assert sha(folder/'plan.json')==receipt['plan_sha256']
        assert (plan['checkpoint_manifest_sha256'],plan['config'])==(receipt['manifest_sha256'],lock['config'])
        assert plan['schema']==SCHEMA and plan['methods']==list(METHODS)
        assert plan['source_sha256']=={name:sha(ROOT/name) for name in plan['source_sha256']}
        assert (plan['transport_ms'],plan['compute_slot_ms'],plan['work_quota'])==(200,100,24)
        assert finish['status']=='completed' and finish['frozen_sources_unchanged']
        validate_files(folder,plan)
        design = {geo['geometry_id']:(geo['family'],geo['fork_time_s'],geo['bus_lane_phase_s'])
                  for geo in lock['geometry_inventory']}
        roster=receipt['cohort']
        files = {(r['checkpoint_id'],r['method']):r for r in finish['completed_files']}
        selected = {r['checkpoint_id'] for r in receipt['selected']}
        assert len(files)==finish['episodes']==plan['expected_episodes']==3*len(selected)
        assert selected=={r['checkpoint_id'] for r in plan['checkpoints']}
        for entry in plan['checkpoints']:
            key = entry['checkpoint_id']
            assert key not in keys and key in history
            keys.add(key)
            anchor = read(folder/entry['input_checkpoint_file'])
            row = dict(checkpoint=key,geometry=entry['geometry_id'],mode=entry['source_mode'])
            raw = {}
            for method in METHODS:
                blob = files[key,method]
                src = folder/blob['file']
                assert sha(src)==blob['sha256']
                raw[method] = read(src)
                assert raw[method]['sensors'][:8]==anchor['prefix_sensors']
                assert raw[method]['decisions'][:1]==anchor['prefix_decisions']
                row[method] = audit_episode(raw[method])
                events,counts = early_trace(raw[method])
                row[method]['early'] = events
                row[method]['counts'].update(counts)
            prior,filename = history[key]
            assert all(entry[k]==prior[k] for k in ('input_sha256','checkpoint_sha256','world_sha256'))
            check_v37(raw[BASE],read(filename))
            sh,e = (raw[arm]['decisions'][1]['info']['early_window'] for arm in (SHADOW,EARLY))
            assert {k:v for k,v in sh.items() if k!='issued'}=={k:v for k,v in e.items()
                                                               if k not in ('issued','issued_path')}
            if not e['issued']:
                check_v37(raw[EARLY],raw[SHADOW])
            rows.append(row)
        hash_receipts[folder.name] = sha(folder/'complete.json')
    assert len(rows) in (36,144)
    adopted = [r for r in rows if r[EARLY]['counts'].get('initial_issued')]
    return dict(schema='early_window_analysis_v39',cohort=roster,conditions=len(rows),
        archived_baseline_reproduced=len(rows),initial_banks_identical_to_shadow=len(rows),
        unchanged_when_no_policy=len(rows)-len(adopted),receipts=hash_receipts,
        summary={arm:summarize(rows,arm) for arm in METHODS},
        comparisons={f'{b}_over_{a}':outcome_pair(rows,(a,b),design)
                     for a,b in ((BASE,EARLY),(SHADOW,EARLY),(BASE,SHADOW))},
        adopted=[r['checkpoint'] for r in adopted],rows=rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folders',type=Path,nargs='+',required=True)
    p.add_argument('--archive',type=Path,nargs=2,required=True)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    result = analyze(a.folders,a.archive)
    base.v36.json_new(a.out,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','comparisons')},ensure_ascii=False))
