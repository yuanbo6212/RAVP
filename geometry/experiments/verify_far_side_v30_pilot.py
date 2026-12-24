"""Audit a far-side pilot pair using scalar sensing and continuous motion."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.verify_joint_runtime_v24 import audit_delayed_policy
from experiments.verify_reposition_physics_v25 import case, chamber, clean, read, same, sha
from experiments.verify_window_margin_v28 import audit_execution


def fold_work(decision):
    info = decision['info']
    ledger = dict(info['candidate_work'])
    trace = info.get('far_side') or {}
    far = ledger.pop('far_side_charge',0)
    assert far == trace.get('charge',0) == int(trace.get('attempted',False))+len(trace.get('children',()))
    assert 0 <= far <= 3
    for key in ('static_approach_charge','first_window_charge','window_margin_charge',
                'bridged_windows_charge','shared_windows_charge'):
        ledger['nominal_bank_charge'] += ledger.pop(key,0)
    ledger['nominal_bank_charge'] += far
    return dict(decision,info=dict(info,candidate_work=ledger))


def audit_tree(option,decision,trace,meta,cfg):
    dt = cfg['dt']
    root = np.asarray(option['states'])
    start = option['start_t']
    modes,preferred = option['modes'],option['preferred']
    assert len(modes)==3 and preferred==trace['preferred']
    assert sum(1<<m for m in modes)==trace['root_mask']==decision['mask']
    same(root[0],decision['planned_state'],'Full trunk starts at compensated state')
    same(start,decision['planned_t'],'Full trunk starts at fixed release')
    paths = {mode:root.copy() for mode in modes}
    inherited_children = set()
    children = option['children']
    assert len(children)==len(trace['children'])
    for child,entry in zip(children,trace['children']):
        step = child['release_step']
        group = child['modes']
        assert entry['safe'] and group==entry['modes'] and child['far_side']
        assert child['mask']==sum(1<<m for m in group)
        assert preferred not in group and not inherited_children.intersection(group)
        same(root[step],child['states'][0],'Child shares root position, velocity and yaw at release')
        same(root[step],entry['release_state'],'Logged child release state')
        same(start+step*dt,entry['release_t'],'Delayed child release clock')
        same(start+child['request_step']*dt,entry['request_t'],'Child request snapshot clock')
        inherited_children.update(group)
        for mode in group:
            paths[mode][step:] = child['states']
    assert inherited_children==set(modes)-{preferred}
    proof = audit_delayed_policy(decision,paths,meta,cfg)
    same(proof['detections'].astype(int),np.asarray(option['detections'],dtype=int),
         'Full conditional observation trace')
    for child in children:
        partition = next(row for row in proof['releases'] if row['release_step']==child['release_step'])
        assert child['mask'] in partition['partition'] and child['request_step']==partition['request_step']
    results = []
    for mode,outcome in zip(modes,option['outcomes']):
        _,triggers,events,status,already = chamber(meta,cfg,paths[mode],start,mode,
            end=cfg['episode_s'],task=decision['planned_mode_tracking'][mode])
        assert int(already)+len(triggers)==outcome['episodes']<=1
        assert not status['failed'] and not status['lost'] and not status['misses']
        assert not outcome['failed'] and not outcome['terminal_unconfirmed']
        first = events[0]['recovered_at'] if events else None
        if first is None:
            assert outcome['first'] is None
        else:
            same(outcome['first'],first,'First actual identity confirmation in scalar rehearsal')
            same(outcome['first_delay'],events[0]['recovery_time_s'],'First confirmation delay')
        results.append(dict(mode=mode,first=first,total_losses=len(triggers)+int(already)))
    return dict(request=decision['t'],release=start,preferred=preferred,children=trace['children'],
                outcomes=results,counts=proof['counts'])


def compare_sensors(reference,current):
    """Compare cross-host pose and dynamics with scalar machine tolerance."""
    assert len(reference)==len(current)
    for left,right in zip(reference,current):
        same(left['state'],right['state'],'Same sensor state across hosts',tol=1e-10)
        for name in left['dynamics']:
            same(left['dynamics'][name],right['dynamics'][name],'Same sensed motion',tol=1e-10)
        assert {k:v for k,v in left.items() if k not in ('state','dynamics')} == {
            k:v for k,v in right.items() if k not in ('state','dynamics')}


def verify(root,baseline,pilot,geometry,mode,*,anchor_mode=None):
    plan = read(root/'plan.json')
    anchor_mode = mode if anchor_mode is None else anchor_mode
    cp = next(row for row in plan['checkpoints']
              if row['geometry_id']==geometry and row['source_mode']==anchor_mode)
    cfg = plan['config']
    world_file = root/cp['world_file']
    meta = read(world_file)
    base,candidate = read(baseline),read(pilot)
    assert base['metrics']['mode']==candidate['metrics']['mode']==mode
    n = candidate['resume']['inherited_requests']
    assert base['resume']['inherited_requests']==n
    assert base['decisions'][:n]==candidate['decisions'][:n]
    counts = Counter()
    observations = {}
    for arm,raw in (('v30',base),('far_side',candidate)):
        decisions = raw['decisions'][:n]+[fold_work(d) for d in raw['decisions'][n:]]
        replay,_ = case(dict(raw,decisions=decisions),meta,cfg,'early_reposition')
        counts.update(replay['counts'])
        counts.update(audit_execution(raw,meta,cfg))
        observations[arm] = dict(events=replay['events'],loss_triggers=replay['triggers'],
                                 mission_success=raw['metrics']['mission_success'])
    active = None
    active_child = None
    receipts = []
    for decision in candidate['decisions'][n:]:
        info = decision['info']
        trace = info['far_side']
        if trace['selected']:
            opts = [opt for opt in info['joint_trunk']['options'] if opt.get('far_side')]
            assert len(opts)==1 and info['prefix_id']==298
            active = opts[0]
            receipts.append(audit_tree(active,decision,trace,meta,cfg))
            command = decision['execution_states']
            same(command,active['states'][:len(command)],'Applied root matches independently checked plan')
            base_until_release = [s for s in base['sensors'] if s['t']<=decision['release_t']]
            compare_sensors(base_until_release,candidate['sensors'][:len(base_until_release)])
        elif trace['retained']:
            assert active is not None and info['joint_trunk']['retained']
            offset = round((decision['release_t']-active['start_t'])/cfg['dt'])
            covered = min(len(decision['execution_states']),
                          round((cfg['episode_s']-decision['release_t'])/cfg['dt'])+1)
            same(decision['execution_states'][:covered],active['states'][offset:offset+covered],
                 'Retained trunk follows the checked plan through task end')
            counts['retained_root_releases'] += 1
        elif trace.get('child_selected'):
            child = info['branch_translation']['used_child']
            assert active is not None and child in active['children']
            assert info['prefix_id']==290 and decision['mask']==child['mask']
            same(decision['release_t'],child['release_t'],'Observed branch effective release')
            same(decision['t'],child['request_t'],'Observed branch request')
            same(decision['release_state'],child['states'][0],'Observed branch starts at common root state')
            command = decision['execution_states']
            same(command,child['states'][:len(command)],'Applied observation branch matches certified child')
            active_child = child
            counts['applied_children'] += 1
        elif trace.get('child_retained'):
            assert active_child is not None and info['joint_trunk']['retained']
            offset = round((decision['release_t']-active_child['release_t'])/cfg['dt'])
            covered = min(len(decision['execution_states']),
                          round((cfg['episode_s']-decision['release_t'])/cfg['dt'])+1)
            same(decision['execution_states'][:covered],active_child['states'][offset:offset+covered],
                 'After an observation split, retained motion follows the checked child')
            counts['retained_child_releases'] += 1
    if not receipts:
        assert not any(d['info']['far_side']['attempted'] for d in candidate['decisions'][n:])
        compare_sensors(base['sensors'],candidate['sensors'])
        assert len(base['decisions'])==len(candidate['decisions'])
        for left,right in zip(base['decisions'][n:],candidate['decisions'][n:]):
            same(left['execution_states'],right['execution_states'],'Same entire issued action',tol=1e-10)
    return dict(schema='independent_far_side_v30_pilot',passed=True,
                checkpoint=cp['checkpoint_id'],evaluated_world_mode=mode,world_sha256=sha(world_file),
                v30_raw_sha256=sha(baseline),pilot_raw_sha256=sha(pilot),observations=observations,
                unchanged_full_replay=not receipts,counts=dict(counts),selected_trees=receipts)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--pilot',type=Path,required=True)
    parser.add_argument('--geometry',default='hard_1042')
    parser.add_argument('--mode',type=int,required=True)
    parser.add_argument('--anchor-mode',type=int)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    receipt = verify(args.reference,args.baseline,args.pilot,args.geometry,args.mode,anchor_mode=args.anchor_mode)
    with args.out.open('x',encoding='utf8') as stream:
        json.dump(clean(receipt),stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(receipt['counts']))
