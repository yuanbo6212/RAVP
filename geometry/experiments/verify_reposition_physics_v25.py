"""Reconstruct executed and proposed V25 motion, sensing, events and Q24 ledgers."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.latest_intervention_v21 import clean, read
from experiments.verify_execution_delay_v12 import chord_clearance_reference, dynamics_reference, same, sha
from experiments.verify_windows_v2 import (
    _fresh_tracking, _mask_update, _tracking_reference, observation_tokens_scalar, predict_world_scalar, visible_scalar,
)
from experiments.verify_windows_v4 import audit_committed_cubic_safety


ATOL=1e-8


def chamber(meta, cfg, states, start, mode, *, end=None, task=None):
    """State-continuous scalar sensor replay from known state and task snapshot."""
    dt=cfg['dt']
    results=[]; triggers=[]; events=[]
    status=_fresh_tracking() if task is None else dict(task)
    source_loss=bool(status['lost'])
    terminal_time=(start+(len(states)-1)*dt) if end is None else end
    for step,(prev,current) in enumerate(zip(states,states[1:]),start=1):
        now=start+step*dt
        assert dynamics_reference(prev,current,dt)['valid']
        assert chord_clearance_reference(meta,cfg,prev,current,now-dt,now,mode)
        audit_committed_cubic_safety(meta,cfg,prev,current,now-dt,now,1<<mode)
        if now>terminal_time+ATOL:
            continue
        target,buses,_=predict_world_scalar(meta,now)
        seen=visible_scalar(current,target[mode],meta['static'],[buses[mode]],meta['bus_half'],meta['altitude'])
        before=status
        status=_tracking_reference(before,seen,now,cfg)
        results.append((now,seen,status))
        if status['lost'] and not before['lost']:
            triggers.append(dict(trigger=now,first_miss=status['first_miss'],deadline=status['deadline']))
        if status['recovered']:
            events.append(dict(trigger=status['loss_trigger'],first_miss=status['first_miss'],
                deadline=status['deadline'],recovered_at=now,recovery_time_s=now-status['first_miss']))
            status=_fresh_tracking()
    return results,triggers,events,status,source_loss


def case(raw,meta,cfg,method):
    mode=raw['metrics']['mode']
    sensor=raw['sensors']
    states=[meta['initial'],*[f['state'] for f in sensor]]
    replay,triggers,events,status,_=chamber(meta,cfg,states,0.,mode)
    assert len(replay)==len(sensor)
    times=[0.,*[f['t'] for f in sensor]]
    histories,_,bus_seen=observation_tokens_scalar(meta,states,times)
    mask=_mask_update([h[0] for h in histories],(1<<len(histories))-1,mode)
    belief_by_tick={0:mask}
    for i,((now,seen,reconstructed),frame) in enumerate(zip(replay,sensor),start=1):
        same(now,frame['t'],'sensor clock')
        assert bool(seen)==bool(frame['target_detection'])
        assert bool(bus_seen[i][mode])==bool(frame['bus_detection'])
        assert frame['mask_before']==mask
        key=[h[i] for h in histories]
        mask=_mask_update(key,mask,mode)
        assert frame['mask_after']==mask
        assert clean(key[mode])==frame['observation']
        belief_by_tick[i]=mask
        assert bool(reconstructed['recovered'])==bool(frame['reset_after_recovery'])
        for name,value in reconstructed.items():
            if value is None or isinstance(value,bool):
                assert value==frame['tracking'][name]
            else:
                same(value,frame['tracking'][name],f'scalar tracking field {name}')
    actual=raw['recovery_events']
    assert len(events)==len(actual)
    for new,original in zip(events,actual):
        for key in new:
            same(new[key],original[key],f'event {key}')
    assert bool(status['failed'])==bool(raw['metrics']['deadline_failed'])
    counts=Counter(sensor_intervals=len(replay),independently_rebuilt_scalar_beliefs=len(sensor),verified_events=len(events),
                   first_loss=int(bool(triggers)),secondary_loss=int(len(triggers)>1))
    selected=[]
    last=None
    fresh=raw['decisions'][raw['resume']['inherited_requests']:]
    for d in fresh:
        trace=d['info'].get('early_reposition') or {}
        assert d['mask']==belief_by_tick[round(d['t']/cfg['dt'])]
        work=d['info']['candidate_work']
        costs=('nominal_bank_charge','branch_charge','joint_trunk_charge','joint_child_charge',
               'early_reposition_charge','exact_evaluated')
        assert work['total']==sum(work.get(key,0) for key in costs) and work['total']<=work['cap']==24
        assert work.get('early_reposition_charge',0)==trace.get('charge',0)==len(trace.get('specs',[]))
        same(d['planned_t'],d['t']+.3,'fixed compute+transport slot')
        same(d['release_t'],d['planned_t'],'effective request release')
        counts['fresh_ledgers']+=1
        if trace.get('attempted'):
            assert d['mask'].bit_count()==1 and trace['source_mask']==d['mask']
            counts['early_attempts']+=1
            counts['early_charged_options']+=trace['charge']
        opt=trace.get('option')
        if opt is not None:
            m=opt['mode']; path=opt['states']
            assert trace['source_mask']==d['mask']==1<<m and m==mode
            same(d['release_state'],path[0],'proposal start equals release state')
            same(opt['start_t'],d['planned_t'],'proposal start equals release time')
            assert opt['bank_id'] in trace['eligible'] and opt['bank_id'] in trace['admitted']
            extra,missing,recovered,final,already_lost=chamber(meta,cfg,path,opt['start_t'],m,
                end=cfg['episode_s'],task=d['planned_mode_tracking'][m])
            found=None if not recovered else recovered[0]['recovered_at']
            if found is None:
                assert opt['profile']['first'] is None
            else:
                same(found,opt['profile']['first'],'candidate first confirmation time')
                same(recovered[0]['recovery_time_s'],opt['profile']['first_delay'],'candidate confirmation delay')
                assert found<=opt['first_window_end']+ATOL
            assert int(already_lost)+len(missing)==opt['profile']['episodes']<=1
            assert not final['failed'] and not final['lost'] and not final['misses']
            counts['independent_early_options']+=1
            counts['early_continuous_intervals_with_padding']+=len(path)-1
            counts['early_task_detections']+=len(extra)
        if trace.get('selected'):
            assert method=='early_reposition' and opt is not None
            assert d['info']['prefix_id']==295
            same(d['execution_states'],opt['states'][:len(d['execution_states'])],'selected command and verified prefix')
            last=opt
            selected.append(dict(request_t=d['t'],release_t=d['release_t'],mode=mode,bank_id=opt['bank_id'],
                                 predicted_first=opt['profile']['first'],first_window_end=opt['first_window_end']))
            counts['selected_early_options']+=1
        elif trace.get('retained'):
            assert last is not None
            off=round((d['release_t']-last['start_t'])/cfg['dt'])
            covered=min(len(d['execution_states']),round((cfg['episode_s']-d['release_t'])/cfg['dt'])+1)
            same(d['execution_states'][:covered],last['states'][off:off+covered],
                 'retained command follows previously selected path through task end')
            counts['retained_early_options']+=1
        else:
            last=None
    return dict(counts=dict(counts),events=events,triggers=triggers,selected=selected),histories[mode]


def verify(root):
    plan=read(root/'plan.json'); cfg=plan['config']
    assert plan['work_quota']==24 and plan['transport_ms']==200 and plan['compute_slot_ms']==100
    grouped=defaultdict(lambda:defaultdict(list)); anchors=defaultdict(list); counts=Counter(); rows=[]
    for entry in plan['episode_files']:
        checkpoint=next(c for c in plan['checkpoints'] if c['checkpoint_id']==entry['checkpoint_id'])
        src=root/entry['file']; raw=read(src); world_file=root/checkpoint['world_file']; meta=read(world_file)
        result,actual_history=case(raw,meta,cfg,entry['method']);counts.update(result['counts'])
        rows.append(dict(checkpoint_id=entry['checkpoint_id'],arm=entry['method'],raw_sha256=sha(src),
                         world_sha256=sha(world_file),**result))
        inherited=raw['resume']['inherited_requests']; seed=raw['decisions'][:inherited]
        command=tuple(json.dumps(dict(t=d['t'],release_t=d['release_t'],states=d['execution_states'],
                       policy=d['info']['evaluated_policy']),sort_keys=True) for d in seed)
        anchor=raw['decisions'][inherited]
        anchors[entry['checkpoint_id']].append((command,anchor))
        for decision in raw['decisions'][inherited:]:
            tick=round(decision['t']/cfg['dt'])
            key=entry['method'],checkpoint['geometry_id'],tick,actual_history[:tick+1]
            grouped[key][command].append((entry['checkpoint_id'],decision))
    for name,group in anchors.items():
        assert len(group)==len(plan['methods'])
        initial,anchor=group[0]
        for states,current in group[1:]:
            assert states==initial,name
            for field in ('mask','state','tracking','planned_state','pending_start_t','pending_buffer','waiting_states'):
                assert anchor[field]==current[field],(name,field)
            counts['identical_input_pairs']+=1
    different=[]
    for key,commands in grouped.items():
        if len(commands)>1:
            counts['equal_token_groups_with_distinct_inherited_control']+=1
            different.append(dict(method=key[0],map=key[1],request_t=key[2]*cfg['dt'],
                distinct_initial_control_groups=[[episode for episode,_ in group] for group in commands.values()]))
        for group in commands.values():
            left=group[0][1]
            for _,right in group[1:]:
                assert left['mask']==right['mask']
                same(left['planned_state'],right['planned_state'],'same observed history and inherited control, planned release state')
                same(left['execution_states'],right['execution_states'],'same observed history and inherited control, actual future action')
                counts['equal_history_action_pairs']+=1
    assert len(rows)==plan['expected_episodes']
    return dict(schema='independent_reposition_physics_v25',passed=True,stage=plan['stage'],
        plan_sha256=sha(root/'plan.json'),verifier_sha256=sha(Path(__file__)),counts=dict(counts),
        different_inherited_control=different,episodes=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    result=verify(args.root)
    with args.out.open('x',encoding='utf8') as stream:
        json.dump(clean(result),stream,ensure_ascii=False,allow_nan=False,indent=2)
    print(json.dumps(result['counts']))
