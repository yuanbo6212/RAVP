"""Independent audit for the explicitly exploratory V21 phase-switch bank.

The frozen V21 physical/clock/score/quota audit is unchanged. Its old bank-only
callback gets a local label shadow for new shapes; this module reintegrates
every phase profile and checks its scalar observation and selected provenance.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import verify_recovery_resume_v21 as base

read,sha,same,equal=base.read,base.sha,base.same,base.equal
ORIGINAL_BANK_AUDIT=base.audit_banks
COUNTS=Counter()
PROFILES=((.25,.80,.70),(.25,.87,.85),(.25,.80,.85))


def phase_reference(state,mean,spec,dt):
    """Scalar velocity projection, physical integration and bounded body yaw."""
    forward=np.asarray(spec['forward']);lateral=np.asarray(spec['lateral'])
    same(np.linalg.norm(forward),1.,'Unit forward direction')
    same(np.linalg.norm(lateral),1.,'Unit lateral direction')
    same(forward@lateral,0.,'Orthogonal physical acceleration axes')
    out=[np.asarray(state,float).copy()]
    for step in range(1,len(mean)):
        old=out[-1];velocity=old[2:4]
        if step<=spec['turn_step']:
            acceleration=1.5*(.70*forward+.55*lateral)
        elif step<=spec['brake_step']:
            acceleration=1.5*(-.30*forward+spec['across']*lateral)
        else:
            vf=min(max(float(velocity@forward),0.)/dt,.89*1.5)
            vl=min(max(float(velocity@lateral),0.)/dt,.40*1.5)
            acceleration=-vf*forward-vl*lateral
        new=velocity+acceleration*dt
        speed=math.hypot(*new)
        if speed>3.:new=new*(3./speed)
        pos=old[:2]+.5*dt*(velocity+new)
        yaw=base.v16.yaw_reference(old[4],mean[step],pos,dt)
        out.append([*pos,*new,yaw])
    return np.asarray(out)


def audit_phase(data,meta,cfg):
    counts=Counter();run=0;raw={0:0}
    for sensor in data['sensors']:
        run=0 if sensor['target_detection'] else run+1;raw[round(sensor['t']/cfg['dt'])]=run
    for decision in data['decisions'][data['resume']['inherited_requests']:]:
        if decision['solver_error'] is not None:continue
        info=decision['info'];phase=info.get('phase_switch')
        if data['metrics']['connector']=='anticipatory_view':
            assert phase is None
            continue
        assert phase is not None
        before=info['before_recovery'];branches=(info['evaluated_policy'] or {}).get('branches',[])
        tail=branches[0]['tail_id'] if branches else None
        selected=tail in {o['tail_id'] for o in phase['options']} and before['selected']
        equal(phase['selected'],selected,'Exploratory shape actual selection')
        if not phase['attempted']:
            assert not phase['options'];continue
        assert decision['mask'].bit_count()==1 and before['attempted'] and before['reference_index']==0
        assert before['actual_first_confirmation_t'] is None and len(before['options'])<2
        mode=decision['mask'].bit_length()-1
        equal(mode,before['threat_mode'],'Singleton observed support, never actual-mode access')
        times=decision['planned_t']+np.arange(round(cfg['horizon_s']/cfg['dt'])+1)*cfg['dt']
        _,_,mean=base.v20.forecasts(meta,times,decision['mask'])
        state=np.asarray(decision['planned_state'],float);speed=math.hypot(*state[2:4])
        assert speed>=.8
        used=len(before['controls']);assert used<9
        statuses=base.v14.pending_tasks_reference(decision,meta,cfg,raw[round(decision['t']/cfg['dt'])],True)
        if info['retention_available']:
            offset=round((decision['planned_t']-decision['pending_start_t'])/cfg['dt'])
            suffix=np.asarray(decision['pending_buffer'])[offset:]
            reference=base.v14.padded_seed_reference(suffix,decision['planned_t'],decision['mask'],meta,cfg)
        else:reference=base.v20.path_reference(state,(0.,0.,0.),0,mean,cfg)
        end=int(np.searchsorted(times,cfg['episode_s']+1e-8,side='right'))
        refseen=base.v20.scalar_camera(reference[:end],times[:end],mode,meta)
        pending_confirmed=mode in before.get('pending_confirmed_modes',[])
        profile=base.tracking_profile(refseen,times[:end],statuses[mode],cfg,pending_confirmed)
        equal(before['reference_signature'],[profile],'Independent original issued first/later observation windows')
        first=profile['first'];assert first is not None and first>=8
        equal(phase['reference_first_index'],first,'Reference confirmation boundary')
        forward=state[2:4]/speed;perpendicular=np.array([-forward[1],forward[0]])
        side=float((mean[first]-state[:2])@perpendicular);assert abs(side)>=.1
        lateral=perpendicular*np.sign(side)
        expected=[dict(kind='phase_switch',forward=forward.tolist(),lateral=lateral.tolist(),
            turn_step=round(first*turn),brake_step=round(first*brake),across=across)
            for turn,brake,across in PROFILES[:9-used]]
        equal(phase['controls'],expected,'Predeclared spare-bank shapes and phase boundaries')
        equal(phase['control_count'],len(expected),'No hidden extra candidates')
        equal(phase['bank_units'],used+len(expected),'Spare slots stay within the same nine-unit bank')
        assert phase['bank_units']<=9 and 0<=phase['elapsed_ms']<=info['wall_ms']+1e-5
        paths=[phase_reference(state,mean,s,cfg['dt']) for s in expected]
        good=[];evidence={}
        for i,path in enumerate(paths):
            base.v19.profile_motion_reference(path,cfg['dt'])
            # Admission is the frozen inflated chord criterion; also check the
            # true cubic curve for each admitted candidate independently.
            safe=all(base.physical.chord_clearance_reference(meta,cfg,a,b,times[j],times[j+1],mode)
                for j,(a,b) in enumerate(zip(path,path[1:])))
            if not safe:continue
            for j in range(len(path)-1):
                base.cubic.audit_committed_cubic_safety(meta,cfg,path[j],path[j+1],times[j],times[j+1],1<<mode)
            seen=base.v20.scalar_camera(path[:end],times[:end],mode,meta)
            # Variant's phase-bank admission deliberately uses the final pending
            # automaton; its separate reference can mark a pending confirmation.
            p=base.tracking_profile(seen,times[:end],statuses[mode],cfg)
            evidence[i]=(seen,p)
            if not p['first_unresolved'] and p['second'] is None and (p['first'] is None or p['first']<=first+2):
                good.append((sum(not x for x in seen),i))
        expected_ids=[used+i for _,i in sorted(good)[:2-len(before['options'])]]
        equal([o['bank_id'] for o in phase['options']],expected_ids,'Independent scalar admission and exact candidate ranking')
        head=round(cfg['prefix_s']/cfg['dt'])
        for option in phase['options']:
            i=option['bank_id']-used;path=paths[i];seen,p=evidence[i]
            equal(option['prefix_id'],250+option['bank_id'],'Exploratory candidate prefix ID')
            equal(option['tail_id'],2500+option['bank_id'],'Exploratory candidate tail ID')
            same(option['states'],path,'Independent full phase-switch integration/yaw')
            equal(option['detections'],seen,'Scalar actual geometry camera sequence')
            equal(option['tracking_profiles'],[p],'Independent first/secondary task profile')
        if selected:
            option=next(o for o in phase['options'] if o['tail_id']==tail and o['prefix_id']==info['prefix_id'])
            i=option['bank_id']-used
            same(decision['template_states'],paths[i],'Actually selected exploratory path')
            same(branches[0]['anchor'],paths[i][expected[i]['brake_step'],:2],'Selected braking-phase anchor')
            counts['selected_phase_switch_paths']+=1
        counts['phase_switch_banks']+=1;counts['phase_switch_paths']+=len(paths)
        counts['phase_switch_admitted_options']+=len(phase['options'])
    return dict(counts)


def bank_hook(data,meta,cfg):
    counts=Counter(audit_phase(data,meta,cfg));shadow=deepcopy(data)
    for decision in shadow['decisions'][shadow['resume']['inherited_requests']:]:
        if decision['solver_error'] is not None:continue
        info=decision['info'];phase=info.get('phase_switch') or {}
        if phase.get('selected'):
            # Bank-only compatibility: raw physics, quota and nominal scoring
            # elsewhere retain the actual candidate IDs and actual full states.
            info['prefix_id']=0;info['before_recovery']['selected']=False
            counts['bank_callback_label_shadows']+=1
    counts.update(ORIGINAL_BANK_AUDIT(shadow,meta,cfg))
    COUNTS.update(counts)
    return dict(counts)


def verify_root(root,*,source_root=None,source_archive=None,receipt_name='independent_verification.json'):
    root=Path(root);plan=read(root/'plan.json');contract=plan['experiment_contract']
    assert plan['technical'] and contract['exploratory'] and contract['variant']=='phase_switch_spare_bank'
    assert plan['split']=='both' and len(plan['checkpoints'])==40 and plan['expected_episodes']==80
    assert set(plan['methods'])==set(base.METHODS)
    equal(contract['profiles'],[list(p) for p in PROFILES],'Locked phase-switch controls')
    assert {'ravp/planner_phase_switch_v21.py','experiments/run_recovery_phase_switch_v21.py'}<=set(plan['source_sha256'])
    COUNTS.clear()
    with patch.object(base,'audit_banks',bank_hook):
        base.verify_root(root,workers=1,score_every=1,source_root=source_root,source_archive=source_archive,
            receipt_name='base_v21_independent_verification.json')
    report=read(root/'base_v21_independent_verification.json')
    report.update(exploratory=True,variant=contract['variant'],frozen_v21_primary_results_replaced=False,
        base_verifier_sha256=report['verifier_sha256'],verifier_sha256=sha(__file__),
        base_receipt_sha256=sha(root/'base_v21_independent_verification.json'),phase_switch_counts=dict(COUNTS),
        selected_phase_controls_independently_reintegrated=True,scalar_camera_and_swept_geometry_checked=True,
        bank_callback_shadow_only_raw_physics_score_and_quota_unchanged=True)
    assert Path(receipt_name).name==receipt_name
    with (root/receipt_name).open('x',encoding='utf-8') as stream:json.dump(report,stream,ensure_ascii=False,indent=2)
    return {k:v for k,v in report.items() if k not in ('prediction_hashes','input_receipt_sha256','helper_sha256')}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    parser.add_argument('--source-root',type=Path);parser.add_argument('--source-archive',type=Path)
    parser.add_argument('--receipt-name',default='independent_verification.json');args=parser.parse_args()
    print(json.dumps(verify_root(args.root,source_root=args.source_root,source_archive=args.source_archive,
        receipt_name=args.receipt_name),ensure_ascii=False))


if __name__=='__main__':main()
