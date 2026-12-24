"""Verify V37 mixed-map candidates, retained controls, ancestry and metrics."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.verify_execution_delay_v12 import pending_reference
from experiments.verify_far_side_v31 import intent_reference
from experiments.verify_natural_window_v35 import risk
from experiments.verify_preserve_windows_v36 import audit_arm
from experiments.verify_reposition_physics_v25 import chord_clearance_reference, clean, read, same, sha
from experiments.verify_window_margin_v28 import validate_files
from experiments.verify_window_policy_v32 import first_and_task
from experiments.verify_windows_v2 import _equal, predict_world_scalar, visible_scalar


ARMS=('preserve_v36','window_seed_v37')
EPS=1e-8
PREFIX=396


def optical(meta,pose,t,mode):
    target,bus,_=predict_world_scalar(meta,float(t))
    return visible_scalar(pose,target[mode],meta['static'],[bus[mode]],meta['bus_half'],meta['altitude'])


def audit_seed(decision,trace,meta,cfg):
    """Replay every charged seed using independent scalar intent and geometry."""
    mode=trace['mode']
    status=decision['planned_mode_tracking'][mode]
    assert decision['mask']==1<<mode and status['lost'] and not status['failed']
    deadline=min(status['deadline'],cfg['episode_s'])
    dt=cfg['dt']
    start=decision['planned_t']
    assert deadline-start>=.899999
    state=np.asarray(decision['planned_state'])
    paths=np.asarray(trace['paths'])
    count=len(paths[0])
    end=round((cfg['episode_s']-start)/dt)+1
    clock=(round(start/dt)+np.arange(count))*dt
    target=np.array([predict_world_scalar(meta,float(t))[0][mode][:2] for t in clock])
    preview=trace['preview']
    steps=[x['confirm_step'] for x in preview['windows']]
    stop=round((deadline-start)/dt)
    assert len(steps)==len(set(steps)) and sorted(steps,reverse=True)==steps
    assert all(k>=9 and stop-k in (0,2,4,7) for k in steps)
    for window in preview['windows']:
        k=window['confirm_step']
        elapsed=clock[k]-start
        pos=np.asarray(window['point'])
        assert np.linalg.norm(pos-state[:2])<=3.*elapsed+EPS
        assert np.linalg.norm(pos-state[:2]-elapsed*state[2:4])<=.75*elapsed**2+EPS
        assert window['pose_count']>=1
        for tick in (k-1,k):
            delta=target[tick]-pos
            desired=math.atan2(delta[1],delta[0])-state[4]
            error=math.atan2(math.sin(desired),math.cos(desired))
            limit=(clock[tick]-start)*math.pi/3
            pose=[*pos,0.,0.,state[4]+np.clip(error,-limit,limit)]
            assert optical(meta,pose,clock[tick],mode),'Logged optical window must provide both frames'
    incumbent=pending_reference(decision['pending_buffer'],round(decision['pending_start_t']/dt),
                                round(start/dt),end-1,dt)
    prior,_failure,_missed=first_and_task([optical(meta,p,t,mode) for p,t in zip(incumbent,clock[:end],strict=True)],
                                         clock[:end],status,cfg)
    _equal(trace['before'],prior,'issued continuation risk at old pending release')
    assert risk(prior)
    road=np.asarray(predict_world_scalar(meta,.8)[0][mode][:2])-predict_world_scalar(meta,0.)[0][mode][:2]
    axis=int(np.argmax(abs(road)))
    safe,profiles,misses=[],[],[]
    assert len(paths)==trace['charge']==len(preview['switch_steps'])==len(preview['velocity_intents'])
    for path,switch,velocities in zip(paths,preview['switch_steps'],preview['velocity_intents'],strict=True):
        rebuilt=intent_reference(state,clock,velocities,[switch],target,brake_after=end-1,brake_axis=axis)
        same(path,rebuilt,'independent bounded two-phase motion and slew')
        safe.append(all(chord_clearance_reference(meta,cfg,a,b,float(t0),float(t1),mode)
                        for a,b,t0,t1 in zip(path,path[1:],clock,clock[1:])))
        sight=[optical(meta,p,t,mode) for p,t in zip(path[:end],clock[:end],strict=True)]
        profile,_,_=first_and_task(sight,clock[:end],status,cfg)
        profiles.append(profile)
        misses.append(sum(not s for s in sight))
    _equal(trace['safe'],safe,'candidate swept admissibility')
    _equal(trace['profiles'],profiles,'scalar candidate forecast')
    valid=[i for i,p in enumerate(profiles) if safe[i] and p['first'] is not None and not risk(p)]
    assert trace['eligible']==valid
    winner=min(valid,key=lambda j:(profiles[j]['first'],misses[j],j),default=None)
    assert trace.get('chosen')==winner
    return Counter(seed_profiles=len(paths),seed_feasible=len(valid),seed_preview_windows=len(steps),
                   seed_scalar_camera_frames=(len(paths)+1)*end+2*len(steps))


def audit_extensions(raw,arm,meta,cfg):
    normalized=dict(raw,metrics=dict(raw['metrics'],planner_display_name='preserve_v36'),decisions=[])
    counts=Counter()
    events=[]
    retained=None
    first=raw['resume']['inherited_requests']
    for i,decision in enumerate(raw['decisions']):
        if i<first:
            normalized['decisions'].append(decision)
            continue
        info=decision['info']
        work=dict(info['candidate_work'])
        proof=info.get('window_seed',{})
        charge=work.pop('window_seed_charge',0)
        if arm==ARMS[0]:
            assert not proof and not charge
        else:
            assert proof and proof['charge']==charge and 0<=charge<=6
        if charge:
            counts.update(audit_seed(decision,proof,meta,cfg))
            counts['seed_requests']+=1
        if proof.get('selected'):
            assert info['prefix_id']==PREFIX and charge>0 and proof['chosen'] in proof['eligible']
            retained=(decision['release_t'],np.asarray(proof['paths'][proof['chosen']]))
            states=decision['execution_states']
            same(states,retained[1][:len(states)],'selected seed matches actually issued states')
            events.append(dict(request=decision['t'],release=decision['release_t'],
                               forecast_confirmation=proof['profiles'][proof['chosen']]['first'],
                               mask=decision['mask']))
            counts['seed_selected']+=1
        elif proof.get('retained'):
            assert retained is not None and info['prefix_id']==100
            begin=round((decision['release_t']-retained[0])/cfg['dt'])
            size=min(len(decision['execution_states']),round((cfg['episode_s']-decision['release_t'])/cfg['dt'])+1)
            same(decision['execution_states'][:size],retained[1][begin:begin+size],'seed remains physically retained')
            counts['seed_retained']+=1
        else:
            retained=None
        work['nominal_bank_charge']+=charge
        normalized['decisions'].append(dict(decision,info=dict(info,candidate_work=work)))
    return normalized,counts,events


def audit_pair(job):
    folder,entry,paths,cfg = job
    cp=read(folder/entry['input_checkpoint_file'])
    world=read(folder/entry['world_file'])
    stats=Counter()
    results,commands,inputs,raws={},{},{},{}
    for arm,path in paths.items():
        file=folder/path['file']
        assert sha(file)==path['sha256']
        raw=read(file)
        raws[arm]=raw
        assert raw['metrics']['planner_display_name']==arm
        assert raw['metrics']['mode']==entry['source_mode'] and raw['metrics']['method']==arm+'_d200'
        normalized,counts,events=audit_extensions(raw,arm,world,cfg)
        stats.update(counts)
        results[arm],counts,inputs[arm],commands[arm]=audit_arm(normalized,'preserve_v36',cp,world,cfg)
        stats.update(counts)
        results[arm]['seeds']=events
    assert inputs[ARMS[0]][0]['key']==inputs[ARMS[1]][0]['key']
    for i,(a,b) in enumerate(zip(inputs[ARMS[0]],inputs[ARMS[1]]),start=1):
        if a['key']!=b['key']:
            break
        _equal(a['proof'],b['proof'],'same state and contract have same prior V36 proof')
        assert a['bank']==b['bank']
        stats['paired_pre_divergence_requests']+=1
        d=raws[ARMS[1]]['decisions'][i]
        if not d['info']['window_seed']['charge']:
            same(a['issued'],b['issued'],'no new charge or physical candidate gives identical command')
    frames=[raws[arm]['sensors'] for arm in ARMS]
    first=next((b['t'] for a,b in zip(*frames) if not np.allclose(a['state'],b['state'],rtol=0,atol=EPS)),None)
    return dict(checkpoint_id=entry['checkpoint_id'],geometry_id=entry['geometry_id'],
                mode=entry['source_mode'],arms=results,counts=dict(stats),commands=commands,
                first_physical_divergence=first)


def verify(folder,workers):
    plan=read(folder/'plan.json')
    complete=read(folder/'complete.json')
    assert plan['schema']=='matched_window_seed_mixed_v37' and tuple(plan['methods'])==ARMS
    assert (plan['work_quota'],plan['compute_slot_ms'],plan['transport_ms'])==(24,100,200)
    assert complete['status']=='completed' and complete['frozen_sources_unchanged']
    cfg=plan['config']
    assert cfg['dt']==.1 and cfg['prefix_s']==.5 and cfg['episode_s']==10
    validate_files(folder,plan)
    lock_path=folder/'registration_v37.json'
    lock=read(lock_path)
    receipt=read(folder/'roster_v37.json')
    assert lock['bindings']==plan['arm_bindings']
    assert lock['wrapper_sha256']==plan['source_sha256']['experiments/run_window_seed_v37.py']
    assert sha(folder/'mixed_registration_v36.json')==lock['v36_mixed_map_lock']
    assert plan['checkpoint_manifest_sha256']==lock['v36_checkpoints'] and plan['coverage_sha256']==lock['v36_coverage']
    assert receipt['registration_sha256']==sha(lock_path)
    assert receipt['plan_sha256']==sha(folder/'plan.json')
    assert plan['protocol_sha256']==sha(folder/'protocol.md')
    assert receipt['selected']==lock['roster_by_selection'][receipt['selection']]
    entries={e['checkpoint_id']:e for e in plan['checkpoints']}
    assert entries.keys()=={e['checkpoint_id'] for e in receipt['selected']}
    files={(e['checkpoint_id'],e['method']):e for e in complete['completed_files']}
    assert files.keys()=={(c,arm) for c in entries for arm in ARMS}
    assert len(files)==plan['expected_episodes']==complete['episodes']
    jobs=[(folder,row,{arm:files[c,arm] for arm in ARMS},cfg) for c,row in entries.items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(audit_pair,jobs))
    checked={}
    totals=Counter()
    for row in rows:
        totals.update(row['counts'])
        for arm,commands in row.pop('commands').items():
            for key,issued in commands:
                idx=(row['geometry_id'],arm,key)
                if idx in checked:
                    assert checked[idx]==issued
                    totals['same_sensor_history_same_command']+=1
                else:
                    checked[idx]=issued
    return dict(schema='window_seed_v37_independent_scalar_audit',status='passed',
                selection=receipt['selection'],plan_sha256=sha(folder/'plan.json'),
                registration_sha256=sha(lock_path),episodes=len(files),counts=dict(totals),records=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    result=clean(verify(a.folder,a.workers))
    with a.out.open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps(result['counts'],indent=2))
