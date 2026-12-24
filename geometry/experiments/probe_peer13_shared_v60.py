"""Search a common peer-pair suffix from the actual V59 release state."""
from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments.audit_branch_observation_gap_v59 import input_worlds
from experiments.audit_late_replan_release_v55 import episode, fresh
from experiments.benchmark_axis_slabs_v37 import axis_slabs
from experiments.extract_recovery_checkpoints_v19 import write
from experiments.probe_release_slack_v56 import verify_intervals
from experiments.replay_branch_observations_v59 import boundary
from experiments.run_recovery_resume_v21 import load_world
from experiments.verify_reposition_physics_v25 import chamber,clean,read,sha
from ravp import windows_v2
from ravp.dynamics_v2 import DynamicsConfig
from ravp.flow_candidates_v6 import track_yaw_batch


PEERS = (1,3)


def evaluate(path,times,meta,cfg,tracking,*,physical=True):
    records = []
    for mode in PEERS:
        try:
            if physical:
                verify_intervals(path,times,meta,cfg,1<<mode)
            trace,loss,events,status,prior = chamber(meta,cfg,path,times[0],mode,task=tracking[mode])
        except AssertionError as error:
            records.append(dict(mode=mode,passed=False,physical=False,error=str(error)))
            continue
        passes = len(events)==len(loss)+int(prior)<=1 and trace[-1][1] and not any(
            status[k] for k in ('lost','failed','misses'))
        records.append(dict(mode=mode,passed=bool(passes),physical=True,visible_times=[x[0] for x in trace if x[1]],
                            confirmation=events[0]['recovered_at'] if events else None,loss_times=[r['trigger'] for r in loss]))
    return records


def inspect(archived,perturbed,meta,cfg):
    _,policy = boundary(archived,cfg)
    q = fresh(perturbed)[0]
    assert q['release_mask']==10
    dt = cfg['dt']
    start = round(q['release_t']/dt)
    assert start==policy['events']['peer_release']==71
    offset = start-policy['origin']
    u,v = (policy['bank'][policy['rows'][m],offset:] for m in PEERS)
    assert np.array_equal(u[0],v[0])
    np.testing.assert_allclose(q['release_state'],u[0],atol=1.e-9,rtol=0.)
    world,d = load_world(meta),DynamicsConfig(dt=dt)
    times = (start+np.arange(len(u)))*dt
    goal,_ = world.predict(times)
    tasks = q['planned_mode_tracking']
    actual = perturbed['metrics']['mode']
    assert all(all(tasks[m][k]==v or (isinstance(v,float) and np.isclose(tasks[m][k],v,atol=1.e-9,rtol=0.))
                   for k,v in q['release_tracking'].items()) for m in PEERS)
    candidates = []
    for alpha in np.linspace(0,1,21):
        for yaw in ('blend','mid','one','three'):
            path = (1.-alpha)*u+alpha*v
            path[0] = u[0]
            if yaw!='blend':
                aim = goal[:,PEERS,:2].mean(axis=1) if yaw=='mid' else goal[:,1 if yaw=='one' else 3,:2]
                track_yaw_batch(path[None],aim,d)
            receipts = evaluate(path,times,meta,cfg,tasks)
            candidates.append(dict(alpha=alpha,yaw=yaw,profiles=receipts))
            if all(r['passed'] for r in receipts):
                print('PEER13 FOUND',actual,alpha,yaw,[(r['mode'],r['confirmation']) for r in receipts],flush=True)
                return dict(candidates=candidates,commands=path,start=q['release_state'],end_times=times.tolist())
    visibility = {m:max(sum(len(r.get('visible_times',())) for r in c['profiles'] if r['mode']==m) for c in candidates)
                  for m in PEERS}
    print('peer13 blends failed',dict(max_frames=visibility,paired_physical=sum(all(r['physical'] for r in c['profiles']) for c in candidates)),flush=True)
    return dict(candidates=candidates,commands=None,start=q['release_state'],end_times=times.tolist())


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('folders',nargs=2,type=Path)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--perturbed',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    worlds = input_worlds(args.folders)
    originals = read(args.archive/'summary.json')['rows']
    noisy = read(args.perturbed/'summary.json')['rows']
    rows = []
    with patch.object(windows_v2,'segment_aabb_intersects',axis_slabs):
        for r in noisy:
            if r['mode']!=1 or r['channel']!='false_negative_6p8':
                continue
            name,condition = r['geometry'],r['source_condition']
            source = next(x for x in originals if x['geometry']==name and x['condition']==condition and x['mode']==1)
            a,b = episode(args.archive,source['staggered_v58']),episode(args.perturbed,r['release_selection'])
            rows.append(dict(geometry=name,condition=condition,**inspect(a,b,*worlds[name])))
    write(args.out,clean(dict(schema='v60_peer13_blend_probe',source_sha256=sha(__file__),rows=rows)))
