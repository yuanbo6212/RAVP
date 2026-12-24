"""Evaluate time-varying separation schedules on frozen V41 public checkpoints."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.run_recovery_resume_v21 import load_world
from experiments.verify_early_window_v39 import task_failure, part_at_cut
from experiments.verify_reposition_physics_v25 import chord_clearance_reference, clean, dynamics_reference, read, sha
from experiments.verify_window_policy_v32 import first_and_task
from experiments.verify_windows_v2 import predict_world_scalar, visible_scalar
from ravp.dynamics_v2 import DynamicsConfig
from ravp.planner_v2 import Config
from ravp.timed_traffic_v42 import candidate_banks, repair_singleton


MODES = list(range(6))
WIDE = tuple(product(('rear','early','late','open'),(.03,.18),(-.15,0.,.15)))


def evaluate(paths, block, times, first, meta, cfg):
    groups = part_at_cut(first, paths[0], times, block['release_step'], MODES, meta, cfg)
    assert groups == sorted(tuple(g) for g in block['groups'])
    for path in paths:
        assert all(dynamics_reference(a,b,cfg['dt'])['valid'] for a,b in zip(path,path[1:]))
        np.testing.assert_allclose(path[:block['release_step']+1], paths[0,:block['release_step']+1],
                                   atol=1e-9,rtol=0.)
    profiles, safe = [], []
    forecast = [predict_world_scalar(meta,t) for t in times]
    for path in paths:
        row, flags = [], []
        for mode in MODES:
            seen = [visible_scalar(state,x[0][mode],meta['static'],[x[1][mode]],
                                   meta['bus_half'],meta['altitude']) for state,x in zip(path,forecast)]
            tracking, _, _ = first_and_task(seen,times,first['planned_mode_tracking'][mode],cfg)
            row.append(tracking)
            flags.append(all(chord_clearance_reference(meta,cfg,a,b,t0,t1,mode)
                             for a,b,t0,t1 in zip(path,path[1:],times,times[1:])))
        profiles.append(row)
        safe.append(flags)
    assignments = {}
    for group in groups:
        admissible = [k for k,row in enumerate(profiles)
                      if all(safe[k][m] and not task_failure(row[m]) for m in group)]
        if admissible:
            assignments[str(group)] = min(admissible,key=lambda k:max(profiles[k][m]['first_delay'] for m in group))
    return dict(groups=groups, assignments=assignments, all_groups_pass=len(assignments)==len(groups),
                max_modes_any_row=max(sum(s and not task_failure(p) for s,p in zip(safe_row,row))
                                      for safe_row,row in zip(safe,profiles)), safe=safe, profiles=profiles)


def probe_case(job):
    geometry, cfg, world_meta, first, wide, optics, anchored, timed_static, repair = job
    world = load_world(world_meta)
    settings = Config(**cfg)
    dyn = DynamicsConfig(dt=settings.dt)
    start = round(first['planned_t']/settings.dt)
    times = np.arange(start,round(settings.episode_s/settings.dt)+1)*settings.dt
    pending,state = np.asarray(first['waiting_states']),np.asarray(first['planned_state'])
    assert first['mask']==63
    diagnostics, candidates, repairs = [], [], []
    kwargs = dict(attempts=WIDE) if wide else {}
    if optics:
        kwargs['terminal_turns'] = tuple(product((-1,1),(0,-1,1)))
    kwargs['anchored'] = anchored
    kwargs['timed_static'] = timed_static
    began = perf_counter()
    iterator = candidate_banks(world,state,times,pending,MODES,settings,dyn,
                               diagnostics=diagnostics,**kwargs)
    generator_ms = 0.
    for paths,block,meta in iterator:
        generator_ms += 1000*(perf_counter()-began)
        audit = evaluate(paths,block,times,first,world_meta,cfg)
        candidates.append(dict(**audit, bank=meta, count=len(paths),
                               **(dict(paths=paths) if audit['all_groups_pass'] else {})))
        if audit['all_groups_pass']:
            break
        missing = [g for g in audit['groups'] if str(g) not in audit['assignments']]
        if repair and len(missing)==1 and missing[0] in ((1,), (5,)):
            mode = missing[0][0]
            index = block['groups'].index([mode])+1
            receipt = dict(mode=mode,source=meta,solves=[],checks=[])
            repairs.append(receipt)
            for row,note in repair_singleton(world,times,paths,block,meta,mode,int(mode==5),
                                             settings,dyn,diagnostics=receipt['solves']):
                amended = paths.copy()
                amended[index] = row
                result = evaluate(amended,block,times,first,world_meta,cfg)
                receipt['checks'].append(dict(**result,candidate=note))
                if result['all_groups_pass']:
                    candidates.append(dict(**result,bank=dict(meta,replacement=note),
                                           count=len(amended),paths=amended))
                    break
            if candidates[-1]['all_groups_pass']:
                break
        began = perf_counter()
    else:
        generator_ms += 1000*(perf_counter()-began)
    return dict(geometry=geometry, generator_ms=generator_ms, attempts=diagnostics, repairs=repairs,
                candidate_banks=candidates, all_groups_pass=any(row['all_groups_pass'] for row in candidates))


def probe(folders,workers,wide,optics,anchored,timed_static,repair):
    jobs, observed, plans = {}, {}, {}
    for folder in folders:
        plan = read(folder/'plan.json')
        done = read(folder/'complete.json')
        plans[folder.name] = sha(folder/'plan.json')
        files = {entry['checkpoint_id']:entry for entry in done['completed_files'] if entry['method']=='corridor_v40'}
        for entry in plan['checkpoints']:
            if entry['family']!='hard':
                continue
            ref = files[entry['checkpoint_id']]
            path = folder/ref['file']
            assert sha(path)==ref['sha256']
            raw = read(path)
            first = raw['decisions'][raw['resume']['inherited_requests']]
            geo = entry['geometry_id']
            fields = ('planned_t','planned_state','waiting_states','mask','planned_mode_tracking')
            inputs = tuple(first[k] for k in fields)
            if geo in observed:
                assert observed[geo]==inputs
            else:
                observed[geo]=inputs
                jobs[geo]=(geo,plan['config'],read(folder/entry['world_file']),first,wide,optics,anchored,timed_static,repair)
    assert len(jobs)==12
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(probe_case,jobs.values()))
    return dict(schema='v42_timed_traffic_offline', plan_sha256=plans, maps=len(rows),
                method_sha256=sha(ROOT/'ravp/timed_traffic_v42.py'), probe_sha256=sha(__file__), rows=rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',nargs='+',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--wide',action='store_true')
    parser.add_argument('--optics',action='store_true')
    parser.add_argument('--anchored',action='store_true')
    parser.add_argument('--timed-static',action='store_true')
    parser.add_argument('--repair',action='store_true')
    args = parser.parse_args()
    data = probe(args.folders,args.workers,args.wide,args.optics,args.anchored,args.timed_static,args.repair)
    with args.out.open('x',encoding='utf8') as stream:
        json.dump(clean(data),stream,indent=2,allow_nan=False)
    for row in data['rows']:
        print(row['geometry'],sum(a['feasible'] for a in row['attempts']),
              len(row['candidate_banks']),row['all_groups_pass'],round(row['generator_ms'],1))
