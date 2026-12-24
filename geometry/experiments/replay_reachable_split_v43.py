"""Replay two cutoff-selected offline witness banks with the native scheduler."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.analyze_corridor_v40 import check_baseline
from experiments.analyze_window_seed_v37 import audit_episode
from experiments.benchmark_axis_slabs_v37 import axis_slabs
from experiments.reachability_reloss_v20 import world_from
from experiments.verify_reposition_physics_v25 import clean, read, sha
from experiments.verify_window_margin_v28 import audit_execution
from ravp import early_trunk_v39, execution_recovery_resume_v21 as runtime
from ravp import planner_budget_v7, planner_corridor_v40, planner_early_window_v39
from ravp import planner_natural_window_v35, planner_search_v8, window_chain_fast_v22, windows_v2
from ravp.corridor_traffic_margin_v43 import build_corridor as padded
from ravp.joint_window_margin_v42 import build_corridor as nominal
from ravp.planner_v2 import Config
from ravp.two_window_bank_v38 import MAX_PATHS, build_bank


WITNESS_SHA = '4898a9e7c8dbc242e965ee3228b770ae87c0bd9163be721e0e286d8389aa72ab'
MAPS = ('hard_3613','hard_3618')
GROUPS = [[m] for m in range(6)]


def reference_inputs(folders, name):
    matches = {}
    for root in folders:
        plan,complete = read(root/'plan.json'),read(root/'complete.json')
        references = {(r['checkpoint_id'],r['method']):r for r in complete['completed_files']}
        assert (plan['transport_ms'],plan['compute_slot_ms'],plan['work_quota'])==(200,100,24)
        for entry in plan['checkpoints']:
            if entry['geometry_id']!=name:
                continue
            mode = entry['source_mode']
            paths = [root/entry[k] for k in ('input_checkpoint_file','world_file')]
            assert [sha(path) for path in paths]==[entry[k] for k in ('checkpoint_sha256','world_sha256')]
            checkpoint, world = map(read,paths)
            baselines = {}
            for arm in ('joint_v42','traffic_margin_v43'):
                ref = references[entry['checkpoint_id'],arm]
                path = root/ref['file']
                assert sha(path)==ref['sha256']
                baselines[arm] = (ref['sha256'],read(path))
            assert mode not in matches
            matches[mode] = (entry,checkpoint,world,plan['config'],baselines)
    assert set(matches)==set(range(6))
    return matches


def fixed_builder(report, case, template):
    if sha(report)!=WITNESS_SHA:
        raise ValueError('Unexpected precomputed witness file')
    row = next(r for r in read(report)['rows'] if r['geometry']==case)
    bank = next(b for bundle in row['warm'] for b in bundle['certified'] if b['all_groups_pass'])
    paths = np.asarray(bank['certified_rows'])
    cut = round((row['release_s']-template['planned_t'])/.1)
    assert bank['groups']==GROUPS and cut==64 and len(paths)<=7
    assert all(np.array_equal(p[:cut+1],paths[0,:cut+1]) for p in paths)

    def build(_world, state, times, pending, modes, cfg, d):
        assert modes==list(range(6))
        assert np.array_equal(state,paths[0,0])
        assert np.array_equal(pending,np.asarray(template['waiting_states']))
        assert len(times)==paths.shape[1] and abs(times[cut]-7.5)<1e-8
        block = dict(rows=list(range(len(paths))),release_step=cut,groups=GROUPS)
        proof = dict(frozen_split=True,source_sha256=WITNESS_SHA,split_release_s=times[cut],
                     split_request_s=times[cut]-3*d.dt,split_state=paths[0,cut])
        return paths.copy(),block,proof

    return build


def execute(builder, world, cfg, checkpoint):
    with ExitStack() as stack:
        stack.enter_context(patch.object(runtime,'V21Planner',planner_corridor_v40.Planner))
        stack.enter_context(patch.object(planner_corridor_v40,'build_corridor',builder))
        stack.enter_context(patch.object(early_trunk_v39,'HEADING_DEGREES',early_trunk_v39.HEADING_DEGREES[:1]))
        stack.enter_context(patch.object(planner_early_window_v39,'MAX_EARLY_UNITS',7))
        stack.enter_context(patch.multiple(planner_natural_window_v35,build_bank=build_bank,MAX_PATHS=MAX_PATHS))
        for geometry in (windows_v2,planner_budget_v7,planner_search_v8,window_chain_fast_v22):
            stack.enter_context(patch.object(geometry,'segment_aabb_intersects',axis_slabs))
        return runtime.resume_episode(world_from(world),Config(**cfg),runtime.METHOD,checkpoint,work_quota=24)


def run(args):
    seeds = reference_inputs(args.folders,args.case)
    template = seeds[0][-1]['joint_v42'][1]['decisions'][1]
    methods = {'joint_v42':nominal,'traffic_margin_v43':padded,
               'fixed_split_v43':fixed_builder(args.witness,args.case,template)}
    rows = []
    args.out.mkdir(parents=True,exist_ok=False)
    for mode,(entry,checkpoint,world,cfg,refs) in sorted(seeds.items()):
        prior = refs['joint_v42'][1]['decisions'][1]
        for key in ('planned_state','planned_t','waiting_states','mask','planned_mode_tracking'):
            assert prior[key]==template[key]
        order = list(methods)
        order = order[mode%3:]+order[:mode%3]
        for arm in order:
            raw = clean(execute(methods[arm],world,cfg,checkpoint))
            if arm in refs:
                check_baseline(raw,refs[arm][1])
            profile = audit_episode(raw)
            requests = raw['decisions'][1:]
            proof = requests[0]['info']['early_window']
            split = next(r for r in requests if abs(r['release_t']-7.5)<1e-8)
            if arm=='fixed_split_v43':
                assert proof['issued'] and proof['charge']<=7 and split['mask']==1<<mode
                assert split['info']['early_window']['stage']=='suffix'
            path = args.out/f'{arm}_mode{mode}.json.gz'
            with gzip.open(path,'wt',encoding='utf-8') as output:
                json.dump(raw,output,ensure_ascii=False,allow_nan=False,separators=(',',':'))
            rows.append(dict(geometry=args.case,mode=mode,arm=arm,file=path.name,
                raw_sha256=sha(path),checkpoint_sha256=entry['checkpoint_sha256'],
                world_sha256=entry['world_sha256'],runtime_check=audit_execution(raw,world,cfg),
                first_rows=proof['charge'],split_mask=split['mask'],**profile))
            print(args.case,mode,arm,profile['success'],profile['uninterrupted'],split['mask'],flush=True)
    with (args.out/'summary.json').open('x',encoding='utf-8') as output:
        json.dump(clean(dict(schema='v43_precomputed_split_native_replay',rows=rows,witness_sha256=WITNESS_SHA,
            runner_sha256=sha(__file__),scope='Offline witness generation excluded from measured latency.')),
            output,indent=2,ensure_ascii=False,allow_nan=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',nargs=2,type=Path)
    parser.add_argument('--witness',type=Path,required=True)
    parser.add_argument('--case',choices=MAPS,required=True)
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args())
