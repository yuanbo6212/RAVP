"""Independently verify the V37 early-evidence bank and retention comparisons."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import verify_preserve_windows_v36 as preservation
from experiments.verify_far_side_v31 import intent_reference
from experiments.verify_natural_window_v35 import bank_audit
from experiments.verify_reposition_physics_v25 import clean, read, same, sha
from experiments.verify_window_margin_v28 import validate_files
from experiments.verify_window_seed_v37 import audit_extensions
from experiments.verify_windows_v2 import _equal, predict_world_scalar


EPS=1e-8
ARMS={
    'bank':('window_seed_v37','evidence_v37'),
    'retention':('evidence_rolling','evidence_v37'),
}
ROOT_LABEL='evidence_road_approach'
SUFFIX_LABEL='evidence_window_suffix'


def evidence_candidate_audit(decision,trace,meta,cfg):
    labels=trace['metadata']['candidate_labels']
    if ROOT_LABEL not in labels:
        assert SUFFIX_LABEL not in labels
        return Counter()
    assert labels.count(ROOT_LABEL)==1
    index=labels.index(ROOT_LABEL)
    assert all(name==SUFFIX_LABEL for name in labels[index+1:])
    modes=trace['modes']
    paths=np.asarray(trace['paths'])
    dt=cfg['dt']
    clock=(round(decision['planned_t']/dt)+np.arange(paths.shape[1]))*dt
    model=[predict_world_scalar(meta,float(t)) for t in clock]
    targets=np.asarray([v[0] for v in model])
    buses=np.asarray([v[1] for v in model])
    probs=np.asarray(meta['weights'])
    mean=np.average(targets[:,modes,:2],axis=1,weights=probs[modes])
    quantized=np.rint(targets[:,modes,:2]/.25).astype(int)
    distinct=np.flatnonzero(np.any(quantized!=quantized[:,:1],axis=(1,2)))
    assert len(distinct)
    fork=distinct[0]
    wait=decision['wait_steps']
    cycle=wait+round(cfg['prefix_s']/dt)
    first=int(np.ceil((fork+wait)/cycle))*cycle
    assert 3*cycle<=first<=6*cycle and first<len(clock)-cfg['reid_frames']
    approach=np.asarray([predict_world_scalar(meta,t)[0] for t in (0.,.8)])[:,:,:2]
    road=np.average(approach[1,modes]-approach[0,modes],axis=0,weights=probs[modes])
    road/=np.linalg.norm(road)
    lateral=np.array([-road[1],road[0]])
    initial=np.asarray(meta['initial'])[:2]
    outward=lateral*(np.sign((initial-approach[0,modes[0]])@lateral) or 1.)
    diff=np.max(np.abs(buses[:,modes]-buses[:,modes[:1]]))
    assert diff<=EPS
    local=slice(max(0,fork-cycle),min(len(clock),fork+cycle+1))
    bus=buses[local,modes[0],:2]
    bus_offset=(bus-mean[local])@outward
    bus_turn=(bus[-1]-bus[0])@outward
    assert np.min(abs(bus_offset))<meta['bus_half'][0][1]+1. and abs(bus_turn)>.3
    follow=1.5*road
    initial_velocity=3.*(.8*road-outward/3.)
    root=intent_reference(decision['planned_state'],clock,[initial_velocity,follow],[first+1],mean)
    same(paths[index],root,'independently inferred pre-fork road approach')
    block=next((b for b in trace['blocks'] if b['rows'][0]==index),None)
    if block is not None:
        cut=block['release_step']
        assert block['rows']==list(range(index,len(paths))) and len(block['groups'])==len(paths)-index-1
        for row,group in zip(block['rows'][1:],block['groups'],strict=True):
            future=np.average(targets[cut:,group,:2],axis=1,weights=probs[group])
            offset=(future[min(cycle,len(future)-1)]-future[0])@outward
            v=road+outward/4. if offset<-.2 else follow
            expected=intent_reference(root[cut],clock[cut:],[v],[],future)
            same(paths[row],np.vstack((root[:cut],expected)),'branch intent after the causal split')
    else:
        assert index==len(paths)-1
    return Counter(evidence_roots_reconstructed=1,evidence_suffixes_reconstructed=len(paths)-index-1)


def audit_pair(job):
    folder,case,items,cfg,comparison=job
    source=read(folder/case['input_checkpoint_file'])
    meta=read(folder/case['world_file'])
    paired={}
    inputs={}
    counts=Counter()
    raw={}
    for arm in ARMS[comparison]:
        item=items[arm]
        path=folder/item['file']
        assert sha(path)==item['sha256']
        raw[arm]=read(path)
        assert raw[arm]['metrics']['planner_display_name']==arm
        assert raw[arm]['metrics']['mode']==case['source_mode']
        # Both versions include the existing post-observation seed; only the
        # early bank or permission to issue the retained prefix differs.
        normalized,local,seeds=audit_extensions(raw[arm],'window_seed_v37',meta,cfg)
        counts.update(local)
        effective='rolling_v35' if arm=='evidence_rolling' else 'preserve_v36'
        normalized['metrics']['planner_display_name']=effective
        def audit_bank(decision,trace,world,config):
            checked=evidence_candidate_audit(decision,trace,world,config)
            if arm=='window_seed_v37':
                assert not checked
            counts.update(checked)
            block_roots=[x['rows'][0] for x in trace['blocks']]
            outside=set(trace['metadata']['roots'])-set(block_roots)
            assert all(trace['metadata']['candidate_labels'][i]==ROOT_LABEL for i in outside)
            trace=dict(trace,metadata=dict(trace['metadata'],roots=block_roots))
            return bank_audit(decision,trace,world,config)
        with patch.object(preservation,'bank_audit',audit_bank):
            metrics,local,inputs[arm],_=preservation.audit_arm(normalized,effective,source,meta,cfg)
        counts.update(local)
        native=[d for d in raw[arm]['decisions'][raw[arm]['resume']['inherited_requests']:]
                if len({m//2 for m in range(6) if d['mask']&(1<<m)})==1]
        selected=[]
        for d in raw[arm]['decisions'][raw[arm]['resume']['inherited_requests']:]:
            trace=d['info']['natural_window']
            if not trace['selected']:
                continue
            _,row,assignment,cut=trace['alternatives']
            if trace['metadata']['candidate_labels'][row]==ROOT_LABEL:
                counts['selected_evidence_roots']+=1
                selected.append(dict(request=d['t'],release=d['release_t'],mask=d['mask'],assignment=assignment,
                                     projected_split=None if cut is None else d['release_t']+cut*cfg['dt']))
        paired[arm]=dict(metrics,seeds=seeds,selected_evidence=selected,first_route=None if not native
                         else dict(request=native[0]['t'],release=native[0]['release_t']))
    left,right=ARMS[comparison]
    assert inputs[left][0]['key']==inputs[right][0]['key']
    for a,b in zip(inputs[left],inputs[right]):
        if a['key']!=b['key']:
            break
        _equal(a['proof'],b['proof'],'equal causal input and source contract imply same continuation proof')
        counts['common_public_inputs']+=1
        if comparison=='retention':
            assert a['bank']==b['bank']
            if not b['applied']:
                same(a['issued'],b['issued'],'same inputs and no increased retention must agree')
        else:
            counts['same_bank_at_matched_input']+=int(a['bank']==b['bank'])
    first=next((b['t'] for a,b in zip(raw[left]['sensors'],raw[right]['sensors'])
                if not np.allclose(a['state'],b['state'],rtol=0,atol=EPS)),None)
    return dict(case=case['checkpoint_id'],geometry=case['geometry_id'],mode=case['source_mode'],
                first_physical_divergence=first,arms=paired,counts=dict(counts))


def audit(folder,workers):
    plan=read(folder/'plan.json')
    finish=read(folder/'complete.json')
    registered=folder/'registration_v37.json'
    lock=read(registered)
    receipt=read(folder/'roster_v37.json')
    comparison=receipt['comparison']
    arms=ARMS[comparison]
    assert plan['schema']=='matched_evidence_mixed_v37' and tuple(plan['methods'])==arms
    assert (plan['compute_slot_ms'],plan['transport_ms'],plan['work_quota'])==(100,200,24)
    validate_files(folder,plan)
    assert receipt['registration_sha256']==sha(registered)
    assert receipt['plan_sha256']==sha(folder/'plan.json')
    assert sha(folder/'mixed_registration_v36.json')==lock['v36_mixed_map_lock']
    assert plan['checkpoint_manifest_sha256']==lock['v36_checkpoints']
    assert receipt['selected']==lock['roster_by_selection'][receipt['selection']]
    assert finish['status']=='completed' and finish['frozen_sources_unchanged']
    selected={v['checkpoint_id']:v for v in plan['checkpoints']}
    assert selected.keys()=={v['checkpoint_id'] for v in receipt['selected']}
    raw={(v['checkpoint_id'],v['method']):v for v in finish['completed_files']}
    assert raw.keys()=={(case,arm) for case in selected for arm in arms}
    assert len(raw)==plan['expected_episodes']==finish['episodes']
    jobs=[(folder,v,{arm:raw[key,arm] for arm in arms},plan['config'],comparison) for key,v in selected.items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(audit_pair,jobs))
    counts=Counter()
    for row in rows:
        counts.update(row['counts'])
    return dict(schema='evidence_v37_independent_scalar_audit',status='passed',
                comparison=comparison,selection=receipt['selection'],episodes=len(raw),
                plan_sha256=receipt['plan_sha256'],registration_sha256=receipt['registration_sha256'],
                counts=dict(counts),rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    result=clean(audit(a.folder,a.workers))
    with a.out.open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
