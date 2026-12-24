"""Independently replay live execution and observation-conditioned branch paths."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.verify_reposition_physics_v25 import case, chamber, clean, read, same, sha
from experiments.verify_windows_v2 import canonical_key, observation_tokens_scalar


def audit_tree(option,decision,meta,cfg):
    """Calculate the observed partition on the shared states at request time."""
    dt=cfg['dt']
    start=option['start_t']
    trunk=np.asarray(option['states'])
    clock=start+np.arange(len(trunk))*dt
    histories,_,_=observation_tokens_scalar(meta,trunk.tolist(),clock.tolist())
    modes=option['modes']
    initial=decision['planned_mode_tracking']
    paths={m:trunk for m in modes}
    for child in option['children']:
        release=child['release_step']
        request=child['request_step']
        assert release%8==0 and release-request==3
        same(clock[request],child['request_t'],'Forecast request clock')
        same(clock[release],child['release_t'],'Forecast release clock')
        key=canonical_key(histories[child['modes'][0]][:request+1])
        group=[m for m in modes if canonical_key(histories[m][:request+1])==key]
        assert group==child['modes'] and option['preferred'] not in group
        child_path=np.asarray(child['states'])
        same(child_path[0],trunk[release],'Continuous branch state')
        for m in group:
            paths[m]=np.vstack((trunk[:release],child_path[:len(trunk)-release]))
    end=cfg['episode_s']
    results={}
    for m,path in paths.items():
        _,triggers,events,status,already=chamber(meta,cfg,path,start,m,end=end,task=initial[m])
        assert len(triggers)+already<=1 and not status['lost'] and not status['failed'] and not status['misses']
        actual=events[0]['recovered_at'] if events else None
        expected=option['outcomes'][modes.index(m)]['first']
        if actual is None:assert expected is None
        else:same(actual,expected,'Independent predicted first confirmation')
        results[m]=actual
    return results


def verify(root):
    plan=read(root/'plan.json')
    cfg=plan['config']
    cp={r['checkpoint_id']:r for r in plan['checkpoints']}
    counts=Counter()
    groups=defaultdict(list)
    trees=[]
    actual_branches=[]
    for e in plan['episode_files']:
        key=e['checkpoint_id']
        raw=read(root/e['file'])
        entry=cp[key]
        meta=read(root/entry['world_file'])
        skip=raw['resume']['inherited_requests']
        decisions=list(raw['decisions'][:skip])
        inherited=json.dumps([d['execution_states'] for d in decisions],sort_keys=True)
        prior_children=[]
        for d in raw['decisions'][skip:]:
            info=d['info']
            trace=info.get('bridged_windows',{})
            ledger=dict(info['candidate_work'])
            bridge=ledger.pop('bridged_windows_charge',0)
            assert bridge==trace.get('charge',0)
            ledger['nominal_bank_charge']+=bridge+ledger.pop('shared_windows_charge',0)
            if trace.get('attempted'):
                assert bridge==1+len(trace['child_attempts'])
            if trace.get('selected'):
                opt=next(o for o in info['joint_trunk']['options'] if o['prefix_id']==297)
                pred=audit_tree(opt,d,meta,cfg)
                same(opt['states'][0],d['planned_state'],'Applied trunk state')
                same(d['execution_states'][:6],opt['states'][:6],'Applied trunk controls')
                trees.append(dict(task=key,release=d['release_t'],modes=opt['modes'],pred=pred))
                counts['selected_trunks']+=1
            if trace.get('retained'):
                assert info['joint_trunk']['retained'] and info['prefix_id']==100
                counts['retained_trunks']+=1
            tr=info.get('branch_translation') or {}
            child=tr.get('used_child')
            if child is not None and child.get('profile')=='early_bridge_stop' and tr.get('selected_branch'):
                assert child in prior_children and d['mask']&child['mask']==d['mask']
                same(d['planned_state'],child['states'][0],'Applied child state')
                same(d['release_t'],child['release_t'],'Applied child release clock')
                same(d['execution_states'][:6],child['states'][:6],'Applied child controls')
                actual_branches.append(dict(task=key,request=d['t'],release=d['release_t'],mask=d['mask']))
                counts['applied_branches']+=1
            prior_children.extend(tr.get('selected_policy_children',[]))
            counts['bridge_candidate_units']+=bridge
            decisions.append(dict(d,info=dict(info,candidate_work=ledger)))
        result,histories=case(dict(raw,decisions=decisions),meta,cfg,'early_reposition')
        counts.update(result['counts'])
        counts['episodes']+=1
        for d in raw['decisions'][skip:]:
            tick=round(d['t']/cfg['dt'])
            group=(e['method'],entry['geometry_id'],inherited,tick,tuple(map(repr,histories[:tick+1])))
            groups[group].append(d)
    for values in groups.values():
        for d in values[1:]:
            same(d['execution_states'],values[0]['execution_states'],'Same history and same source controls')
            counts['live_equal_history_pairs']+=1
    assert counts['episodes']==plan['expected_episodes']
    return dict(passed=True,counts=dict(counts),trees=trees,actual_branches=actual_branches,
                plan_sha256=sha(root/'plan.json'),verifier_sha256=sha(__file__))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    result=verify(a.root)
    with a.out.open('x',encoding='utf8') as f:json.dump(clean(result),f,indent=2)
    print(result['counts'])
