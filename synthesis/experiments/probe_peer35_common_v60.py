"""Find a runnable common command for the unresolved mode-3/mode-5 pair."""
from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments.audit_branch_observation_gap_v59 import input_worlds
from experiments.audit_late_replan_release_v55 import episode, fresh
from experiments.extract_recovery_checkpoints_v19 import write
from experiments.replay_branch_observations_v59 import boundary
from experiments.run_recovery_resume_v21 import load_world
from experiments.verify_reposition_physics_v25 import chamber,clean,read,sha
from experiments.probe_release_slack_v56 import verify_intervals
from ravp.dynamics_v2 import DynamicsConfig
from ravp.flow_candidates_v6 import track_yaw_batch


PEERS=(3,5)


def common_path(bank, rows, target, clock, d, mixing, gaze):
    """The blend uses the same physical path and yaw in both possible worlds."""
    a,b=(bank[rows[m]] for m in PEERS)
    path=mixing*a+(1.-mixing)*b
    aim=gaze[:,None]*target[:,PEERS[0],:2]+(1.-gaze[:,None])*target[:,PEERS[1],:2]
    track_yaw_batch(path,aim,d)
    return path


def plans(clock):
    whole=(0.,.25,.5,.75,1.)
    for mix,gaze in product(whole,whole):
        yield dict(interpolation=mix,gaze=gaze),mix,np.full(len(clock),gaze)
    for mix,switch in product(whole,(8.2,8.4,8.6,8.8,9.,9.2)):
        yield dict(interpolation=mix,yaw_switch_s=switch),mix,(clock<switch).astype(float)


def audit_path(path,clock,meta,cfg,tracking):
    findings=[]
    for mode in PEERS:
        try:
            verify_intervals(path,clock,meta,cfg,1<<mode)
        except AssertionError as error:
            findings.append(dict(mode=mode,valid=False,reason=str(error)))
            continue
        try:
            views,loss,confirm,status,prior=chamber(meta,cfg,path,clock[0],mode,task=tracking)
        except AssertionError as error:
            findings.append(dict(mode=mode,valid=False,reason=str(error) or 'native_physics'))
            continue
        good=(len(confirm)==len(loss)+int(prior)<=1 and views[-1][1]
              and not any(status[k] for k in ('misses','failed','lost')))
        findings.append(dict(mode=mode,valid=bool(good),
            first_visibility_s=next((time for time,seen,_ in views if seen),None),
            loss_s=[v['trigger'] for v in loss],first_miss_to_confirmation_s=[v['recovery_time_s'] for v in confirm],
            confirmation_s=[v['recovered_at'] for v in confirm],visible_end=views[-1][1]))
    return findings


def job(spec):
    context, reference_root, perturbed_root, source_row, test_row = spec
    meta,cfg=context
    raw=episode(reference_root,source_row['staggered_v58'])
    trial=episode(perturbed_root,test_row['release_selection'])
    _,tree=boundary(raw,cfg)
    cut=fresh(trial)[0]
    d=DynamicsConfig(dt=cfg['dt'])
    tick=round(cut['release_t']/d.dt)
    assert tick==70 and cut['release_mask']==40
    paths=tree['bank'][:,tick-tree['origin']:]
    state=np.asarray(cut['release_state'])
    for m in PEERS:
        np.testing.assert_allclose(paths[tree['rows'][m],0],state,atol=1.e-9,rtol=0.)
        assert cut['planned_mode_tracking'][m]==cut['release_tracking']
    clock=(tick+np.arange(paths.shape[1]))*d.dt
    world=load_world(meta)
    target,traffic=world.predict(clock)
    tested=[]
    for profile,mix,gaze in plans(clock):
        path=common_path(paths,tree['rows'],target,clock,d,mix,gaze)
        predicted=world.camera(path[:,None],target[:,PEERS,:],traffic[:,PEERS])
        if not predicted[-1].all():
            tested.append(dict(plan=profile,reason='terminal_view_missing'))
            continue
        result=audit_path(path,clock,meta,cfg,cut['release_tracking'])
        passed=all(m['valid'] for m in result)
        entry=dict(plan=profile,valid=passed,result=result)
        if passed:
            entry['path']=path
        tested.append(entry)
    winners=[r for r in tested if r.get('valid')]
    print(test_row['geometry'],test_row['source_condition'],test_row['channel'],
          [(r['plan'],r['result']) for r in winners[:2]],len(winners),flush=True)
    return dict(geometry=test_row['geometry'],source_condition=test_row['source_condition'],
        channel=test_row['channel'],source_trial_sha256=test_row['release_selection']['sha256'],pose=state,
        observed_tracking=cut['release_tracking'],peer_support=cut['release_mask'],
        total_variants=len(tested),valid_variants=len(winners),winners=winners,attempts=tested)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folders',nargs=2,type=Path)
    cli.add_argument('--reference',required=True,type=Path)
    cli.add_argument('--perturbed',required=True,type=Path)
    cli.add_argument('--out',required=True,type=Path)
    args=cli.parse_args()
    contexts=input_worlds(args.folders)
    index={(r['geometry'],r['mode'],r['condition']):r for r in read(args.reference/'summary.json')['rows']}
    source=read(args.perturbed/'summary.json')
    cases=[]
    for row in source['rows']:
        if row['mode']==5 and row['channel'] in ('tolerant_clean','false_negative_6p8'):
            key=(row['geometry'],5,row['source_condition'])
            cases.append((contexts[key[0]],args.reference,args.perturbed,index[key],row))
    assert len(cases)==8
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(job,cases))
    write(args.out,clean(dict(schema='v60_common_peer35_path_reachability',source_sha256=sha(__file__),
          scenario_receipt=sha(args.perturbed/'summary.json'),rows=rows)))
