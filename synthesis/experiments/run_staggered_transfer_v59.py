"""Freeze nearby unseen street layouts and run matched Q24 wall-clock controls."""
from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
from inspect import getsource
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments import extract_all_holdout_v32 as inputs
from experiments import replay_first_rebuild_v58 as timing
from experiments import replay_late_replan_v55 as old
from experiments import replay_staggered_policy_v58 as stag
from experiments.extract_recovery_checkpoints_v19 import write
from experiments.prepare_fresh_checkpoints_v25 import SourceClock
from experiments.run_generalization_v8 import physical_signature
from experiments.run_recovery_resume_v21 import load_world
from experiments.verify_fresh_checkpoints_v25 import verify_prefix
from experiments.verify_reposition_physics_v25 import clean,read,sha
from ravp import execution_window_v14 as initial, single_release_span_v58 as single
from ravp.planner_connector_v18 import Planner as PrefixPlanner
from ravp.planner_recovery_resume_v19 import Planner as DensePlanner
from ravp.planner_v2 import Config
from ravp.windows_v2 import collision_free


ARMS=('dense_q24','single_span','staggered_v58')
DESIGN=(('vehicle_early','bus_offset',-.055*1.25),('vehicle_late','bus_offset',.055*1.25),
        ('short_wing','wing_far',-.12),('long_wing','wing_far',.12),
        ('target_turn_early','fork_s',-.045),('target_turn_late','fork_s',.045))
FILES=('experiments/run_staggered_transfer_v59.py','experiments/replay_staggered_policy_v58.py',
       'experiments/staggered_execution_v58.py','ravp/single_release_span_v58.py',
       'ravp/planner_recovery_resume_v19.py','ravp/execution_window_v14.py',
       'experiments/replay_wall_clock_release_v51.py','experiments/profile_direct_staggered_v58.py')


def register(folders,out):
    cases=[]
    signatures=set()
    for branch,folder in enumerate(folders):
        plan=read(folder/'plan.json')
        name=f'hard_{5612+branch}'
        source=folder/next(x['world_file'] for x in plan['checkpoints'] if x['geometry_id']==name)
        base=read(source)
        original=physical_signature(load_world(base),plan['config'])
        for i,(label,key,bump) in enumerate(DESIGN):
            meta=deepcopy(base)
            meta['seed']=5900+2*i+branch
            if key=='wing_far':
                meta['static'][2][1][0]+=bump
            elif key=='fork_s':
                meta['fork_x']+=bump*meta['speed']
            else:
                meta[key]+=bump
            world=load_world(meta)
            xyz=np.pad(world.anchors,((0,0),(0,3)))
            keep=collision_free(xyz,world.static,altitude=world.altitude,margin=.35)
            meta['anchors']=world.anchors[keep].tolist()
            signature=physical_signature(load_world(meta),plan['config'])
            assert signature!=original and signature not in signatures
            signatures.add(signature)
            cases.append(dict(geometry=f'hard_{meta["seed"]}',physical_sha256=signature,world=meta,
                              source_world_sha256=sha(source),group=label,modes=list(range(6))))
    payload=dict(schema='v59_frozen_staggered_local_transfer',cases=cases,config=plan['config'],
                 source_hashes={name:sha(ROOT/name) for name in FILES},candidate_unit_cap=24,
                 transport_ms=200,minimum_slot_ms=100,method_order='cyclic by mode and mirror',
                 scope='Six frozen local perturbations of the method-development street, each in both mirrors.',
                 no_outcome_filter=True,arms=ARMS)
    write(out,clean(payload))
    print(len(cases),'maps frozen',sha(out),flush=True)


def cut_source():
    source=getsource(initial.episode)
    marker='while tick < total_ticks and not status.failed and not failure:'
    assert source.count(marker)==1
    source=source.replace(marker,'while tick < round(.9/c.dt) and not status.failed and not failure:')
    bindings=dict(vars(initial))
    exec(compile(source,__file__,'exec'),bindings)
    return bindings['episode']


def measured_dense():
    wall=old.retention.prior.wall
    with patch.object(old.runtime,'V20Planner',DensePlanner):
        loop=wall.adapted_runtime('wall_clock',0.)

    def evaluator(world,cfg,method,anchor,*,work_quota):
        return loop(world,cfg,'dense',anchor,work_quota=work_quota)
    return evaluator


def run_case(job):
    case,mode,cfg,out=job
    meta=case['world']
    name=case['geometry']
    sources=out/'sources'
    path=out/'episodes'
    timer=SourceClock()
    raw=cut_source()(PrefixPlanner(load_world(meta),Config(**cfg),connector='dense'),
                     'visibility_100',200,mode,clock=timer)
    for decision,elapsed in zip(raw['decisions'],timer.measured_ms,strict=True):
        decision['source_measured_external_ms']=elapsed
        decision['source_modeled_compute_ms']=100
    payload=clean(raw)
    prefix_file=sources/f'{name}_{mode}_source.json'
    write(prefix_file,payload)
    verify_prefix(payload,meta,cfg,mode)
    fields=dict(checkpoint_id=f'transfer_v59/{name}/mode{mode}',source_mode=mode,
                source_episode_path=prefix_file.name,source_episode_sha256=sha(prefix_file),world_file=name)
    anchor=inputs.prefix(payload,fields,cfg)
    write(sources/f'{name}_{mode}_anchor.json',anchor)
    loops=(measured_dense(),timing.measured_runtime(single.prepare_existing,single.SingleSpanPlanner)(0.,0.),
           stag.measured_runtime(True)(0.,0.))
    counter=(mode+int(meta['mirror']>0))%len(ARMS)
    order=ARMS[counter:]+ARMS[:counter]
    outcomes={}
    for arm in order:
        k=ARMS.index(arm)
        with patch.object(old.runtime,'resume_episode',loops[k]):
            run=clean(old.execute(single.build_corridor,meta,cfg,anchor))
        closure=old.retention.prior.wall.audit(old.normalize(run),meta,anchor,cfg,'wall_clock')
        first=run['decisions'][run['resume']['inherited_requests']]
        next_decisions=run['decisions'][run['resume']['inherited_requests']+1:]
        call2=next_decisions[0] if next_decisions else {}
        memo=call2.get('info',{}).get('traffic_turn',{})
        info=first['info'].get('early_window',{})
        stage=bool(memo.get('used') and 'events' in memo)
        if stage:
            exact=stag.inspect_tree(run,meta,cfg,mode)
            assert exact['used']
        file=path/f'{name}_{mode}_{arm}.json.gz'
        with gzip.open(file,'wt',encoding='utf8') as stream:
            json.dump(run,stream,separators=(',',':'),allow_nan=False)
        outcomes[arm]=dict(success=closure['success'],secondary=closure['secondary'],
            uninterrupted=closure['uninterrupted'],physical=closure['physical_execution_failure'],
            cubic_errors=len(closure['cubic_failures']),miss_to_confirmation=closure['first_confirmation_delay_s'],
            confirmation=closure['first_confirm_s'],longest_miss_s=run['metrics']['max_no_detection_s'],
            first_ms=closure['requests'][0]['counted_wall_ms'],
            calls_ms=[q['counted_wall_ms'] for q in closure['requests']],
            q_peak=max(q['candidate_units'] for q in closure['requests'] if q['candidate_units'] is not None),
            first_single=bool(info.get('corridor',{}).get('single_span') and info.get('issued')),
            second_mask=call2.get('mask'),tree_used=stage,tree_status=memo.get('reason'),file=file.name,sha256=sha(file))
    print(name,mode,[(k,v['success'],v['tree_used'],v['tree_status']) for k,v in outcomes.items()],flush=True)
    return dict(geometry=name,group=case['group'],mode=mode,order=order,anchor_sha256=anchor['input_sha256'],**outcomes)


def summary(rows):
    figures={}
    for arm in ARMS:
        records=[row[arm] for row in rows]
        hits=[r['miss_to_confirmation'] for r in records if r['miss_to_confirmation'] is not None]
        figures[arm]=dict(tasks=len(records),complete=sum(r['success'] for r in records),
                          uninterrupted=sum(r['uninterrupted'] for r in records),
                          secondary=sum(r['secondary'] for r in records),
                          physical=sum(bool(r['physical']) for r in records),cubic=sum(r['cubic_errors'] for r in records),
                          q_peak=max(r['q_peak'] for r in records),first_span=sum(r['first_single'] for r in records),
                          staggered=sum(r['tree_used'] for r in records),
                          first_p95_ms=np.quantile([r['first_ms'] for r in records],.95),
                          all_p95_ms=np.quantile([s for r in records for s in r['calls_ms']],.95),
                          longest_missing_p95_s=np.quantile([r['longest_miss_s'] for r in records],.95),
                          n_with_confirmation=len(hits),confirmation_p95_s=np.quantile(hits,.95) if hits else None)
    blocks=[[row for row in rows if row['group']==group] for group,_,_ in DESIGN]
    rng=np.random.default_rng(20261126)
    pairs={}
    for arm in ARMS[:-1]:
        a,b='staggered_v58',arm
        delta=[np.mean([int(r[a]['success'])-int(r[b]['success']) for r in block]) for block in blocks]
        paired=rng.choice(delta,size=(10_000,len(delta)),replace=True).mean(axis=1)
        pairs[arm]=dict(design_blocks=len(blocks),completion_delta=np.mean(delta),ci95=np.quantile(paired,(.025,.975)),
                        gains=sum(r[a]['success'] and not r[b]['success'] for r in rows),
                        losses=sum(r[b]['success'] and not r[a]['success'] for r in rows))
    return dict(arms=figures,completed_pairs=pairs)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    subs=cli.add_subparsers(dest='stage',required=True)
    freeze=subs.add_parser('register')
    freeze.add_argument('folders',nargs=2,type=Path)
    freeze.add_argument('--out',type=Path,required=True)
    test=subs.add_parser('run')
    test.add_argument('--lock',type=Path,required=True)
    test.add_argument('--out',type=Path,required=True)
    test.add_argument('--workers',type=int,default=2)
    args=cli.parse_args()
    if args.stage=='register':
        register(args.folders,args.out)
    else:
        lock=read(args.lock)
        assert lock['source_hashes']=={name:sha(ROOT/name) for name in FILES}
        args.out.mkdir()
        (args.out/'sources').mkdir()
        (args.out/'episodes').mkdir()
        work=[(c,m,lock['config'],args.out) for c in lock['cases'] for m in c['modes']]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows=list(pool.map(run_case,work))
        write(args.out/'summary.json',clean(dict(schema='v59_independent_local_transfer',lock_sha256=sha(args.lock),
             rows=rows,summary=summary(rows))))
        print(clean(summary(rows)),flush=True)
