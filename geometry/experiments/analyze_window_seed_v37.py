"""Summarize all modes and causal changes in a sealed V37 comparison."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.run_window_seed_v37 import READ,SHA


def audit_episode(raw):
    outcomes=raw['metrics']
    assert outcomes['execution_failure'] is None
    assert outcomes['clearance_violations']==outcomes['dynamics_violations']==0
    losses=[row['t'] for row in raw['sensors'] if row['tracking']['loss_trigger']==row['t']]
    events=raw['recovery_events']
    calls=raw['decisions'][raw['resume']['inherited_requests']:]
    counts=Counter()
    first_route=None
    activities=[]
    for q in calls:
        info=q['info']
        work=info['candidate_work']
        assert q['solver_error'] is None
        assert work['exact_evaluated']==len(work['units'])
        assert work['total']==work['exact_evaluated']+sum(v for k,v in work.items() if k.endswith('_charge'))
        assert work['total']<=work['cap']==24
        assert q['transport_ms']==200 and q['modeled_compute_ms']==100 and q['wait_steps']==3
        assert abs(q['release_t']-q['t']-.3)<1e-8
        trace=info.get('window_seed',{})
        natural=info.get('natural_window',{})
        assert trace.get('charge',0)==work.get('window_seed_charge',0)
        counts['ledgers']+=1
        counts['seed_candidates']+=trace.get('charge',0)
        counts['seed_requests']+=bool(trace.get('charge'))
        counts['seed_selected']+=trace.get('selected',False)
        counts['seed_retained']+=trace.get('retained',False)
        metadata=natural.get('metadata',{})
        evidence=any(label.startswith('evidence_') for label in metadata.get('candidate_labels',[]))
        counts['evidence_bank']+=evidence
        if evidence and natural.get('selected'):
            index=natural['alternatives'][1]
            counts['evidence_selected']+=metadata['candidate_labels'][index].startswith('evidence_')
        if not first_route and len({mode//2 for mode in range(6) if q['mask']&(1<<mode)})==1:
            first_route=q['t']
        if trace.get('selected') or natural.get('selected'):
            activities.append(dict(t=q['t'],release=q['release_t'],mask=q['mask'],
                window_seed=trace.get('selected',False),natural_root=natural.get('selected',False),
                evidence=evidence and bool(natural.get('selected'))))
    return dict(success=outcomes['mission_success'],uninterrupted=not losses,
        first_lost=bool(losses),first=events[0] if events else None,secondary=len(losses)>1,
        secondary_3s=len(losses)>1 and losses[1]<=events[0]['recovered_at']+3.+1e-8,
        secondary_confirmed=len(events)>1,missed_frames=sum(not s['target_detection'] for s in raw['sensors']),
        path_m=outcomes['path_m'],sensors=len(raw['sensors']),
        first_distinguished_request=first_route,timing_ms=[q['external_total_ms'] for q in calls],
        counts=dict(counts),activities=activities)


def percentile(values):
    return None if not values else float(np.percentile(values,95))


def summarize(rows,arm):
    selected=[r[arm] for r in rows]
    timing=[v for r in selected for v in r['timing_ms']]
    first=[r['first']['recovery_time_s'] for r in selected if r['first']]
    counts=Counter()
    for part in selected:
        counts.update(part['counts'])
    return dict(tasks=len(selected),completed=sum(r['success'] for r in selected),
        uninterrupted=sum(r['uninterrupted'] for r in selected),first_losses=sum(r['first_lost'] for r in selected),
        first_confirmed=len(first),first_p95_s=percentile(first),
        secondaries=sum(r['secondary'] for r in selected),secondary_3s=sum(r['secondary_3s'] for r in selected),
        secondary_confirmed=sum(r['secondary_confirmed'] for r in selected),
        planning_p95_ms=percentile(timing),calls=len(timing),above_100=sum(v>100 for v in timing),
        path_mean_m=float(np.mean([r['path_m'] for r in selected])),
        mean_missed_s=float(np.mean([r['missed_frames']*.1 for r in selected])),counts=dict(counts))


def analyze(folders,register,mixed):
    frozen=READ(register)
    set_of_cases={r['checkpoint_id']:r for r in frozen['roster_by_selection']['full']}
    geometries={row['geometry_id']:row for row in READ(mixed)['geometry_inventory']}
    per_case=defaultdict(dict)
    selections=[]
    receipts={}
    arms=None
    for folder in folders:
        plan,done=READ(folder/'plan.json'),READ(folder/'complete.json')
        assert done['status']=='completed' and done['frozen_sources_unchanged']
        assert plan['source_sha256']=={f:SHA(ROOT/f) for f in plan['source_sha256']}
        assert (plan['compute_slot_ms'],plan['transport_ms'],plan['work_quota'])==(100,200,24)
        assert SHA(folder/'mixed_registration_v36.json')==SHA(mixed)
        assert SHA(folder/'registration_v37.json')==SHA(register)
        receipt=READ(folder/'roster_v37.json')
        assert receipt['plan_sha256']==SHA(folder/'plan.json')
        selection=receipt['selection']
        assert receipt['selected']==frozen['roster_by_selection'][selection]
        selections.append(selection)
        assert len(done['completed_files'])==plan['expected_episodes']
        if arms is None:
            arms=plan['methods']
        assert arms==plan['methods'] and len(arms)==2
        checkpoints={r['checkpoint_id']:r for r in plan['checkpoints']}
        hashes={(r['checkpoint_id'],r['method']):r['sha256'] for r in done['completed_files']}
        assert set(checkpoints)=={r['checkpoint_id'] for r in receipt['selected']}
        for f in plan['episode_files']:
            case,arm=f['checkpoint_id'],f['method']
            raw_path=folder/f['file']
            assert SHA(raw_path)==hashes[case,arm] and arm not in per_case[case]
            raw=READ(raw_path)
            anchor=READ(folder/checkpoints[case]['input_checkpoint_file'])
            assert raw['sensors'][:8]==anchor['prefix_sensors'] and raw['decisions'][:1]==anchor['prefix_decisions']
            per_case[case][arm]=audit_episode(raw)
        receipts[folder.name]=SHA(folder/'complete.json')
    expected={r['checkpoint_id'] for name in selections for r in frozen['roster_by_selection'][name]}
    assert set(per_case)==expected and all(set(x)==set(arms) for x in per_case.values())
    rows=[dict(checkpoint=case,geometry=set_of_cases[case]['geometry_id'],
               mode=set_of_cases[case]['source_mode'],**values) for case,values in sorted(per_case.items())]
    cells=defaultdict(list)
    changes=[]
    common=[]
    for row in rows:
        a,b=(row[k] for k in arms)
        design=geometries[row['geometry']]
        cell=design['family'],design['fork_time_s'],design['bus_lane_phase_s']
        effects=[int(b[k])-int(a[k]) for k in ('success','uninterrupted','secondary')]
        cells[cell].append([100*v for v in effects]+[.1*(b['missed_frames']-a['missed_frames']),b['path_m']-a['path_m']])
        if any(effects):
            changes.append(dict(checkpoint=row['checkpoint'],completed=effects[0],uninterrupted=effects[1],secondaries=effects[2]))
        if a['first'] and b['first']:
            common.append([a['first']['recovery_time_s'],b['first']['recovery_time_s']])
    assert all(len(v)==12 for v in cells.values())
    effects=np.stack([np.mean(values,axis=0) for values in cells.values()])
    rng=np.random.default_rng(20261124)
    draws=effects[rng.integers(len(effects),size=(10000,len(effects)))].mean(axis=1)
    keys=('completion_pp','uninterrupted_pp','secondary_pp','mean_missed_s','mean_path_m')
    ci={k:dict(delta=float(x),ci95=range_.tolist()) for k,x,range_ in zip(keys,effects.mean(axis=0),
                                                        np.percentile(draws,[2.5,97.5],axis=0).T)}
    nonpilot=[row for row in rows if row['geometry'] not in {c['geometry_id'] for c in frozen['roster_by_selection']['pilot']}]
    return dict(schema='window_seed_causal_analysis_v37',roster=len(rows),receipts=receipts,arms=arms,
        summary={arm:summarize(rows,arm) for arm in arms},paired=ci,changes=changes,
        common_first_confirmations=dict(count=len(common),p95_s=None if not common else np.percentile(common,95,axis=0).tolist()),
        excluding_development_pilot_maps={arm:summarize(nonpilot,arm) for arm in arms} if nonpilot else None,
        rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folders',nargs='+',type=Path,required=True)
    p.add_argument('--registration',type=Path,required=True)
    p.add_argument('--mixed',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    result=analyze(a.folders,a.registration,a.mixed)
    with a.out.open('x',encoding='utf8') as stream:
        json.dump(result,stream,ensure_ascii=False,allow_nan=False,indent=2)
    print(json.dumps({k:result[k] for k in ('summary','paired','changes','common_first_confirmations',
                                            'excluding_development_pilot_maps')},ensure_ascii=False))
