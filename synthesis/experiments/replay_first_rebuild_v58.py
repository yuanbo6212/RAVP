"""Pair first-release rebuilds while preserving the V57 observed-turn runtime."""
from __future__ import annotations

from argparse import ArgumentParser
from inspect import getsource
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments import replay_observed_turn_v57 as replay
from experiments.extract_recovery_checkpoints_v19 import write
from ravp import late_rebuild_v58 as faster


ARMS = ('stock_v57','cached16_v58')


def timed_span(directions=16):
    source = getsource(replay.span.prepare_span)
    substitutions = {
        "    recipe = LateSurveyReplan.prepare(planner,info['early_window'],nominal_pending,t,modes)":
            "    recipe,components = RECIPE(planner,info['early_window'],nominal_pending,t,modes)\n"
            "    note.update(components)",
        '    candidate,attempt = recipe.solve(planner,pending,mask,tracking,raw_misses,ledger[\'cap\']-ledger[\'total\'])':
            "    started = perf_counter()\n"
            "    candidate,attempt = REBUILD(recipe,planner,pending,mask,tracking,raw_misses,ledger['cap']-ledger['total'])\n"
            "    note['build_wall_ms'] = (perf_counter()-started)*1000.",
    }
    for old,new in substitutions.items():
        assert source.count(old)==1
        source = source.replace(old,new)
    bindings = dict(vars(sys.modules[replay.span.prepare_span.__module__]),RECIPE=faster.rebuilt_recipe,
                    REBUILD=faster.solve_with_directions(directions),perf_counter=faster.perf_counter)
    exec(compile(source,__file__,'exec'),bindings)
    return bindings['prepare_span']


def measured_runtime(prepare,planner):
    source = getsource(replay.measured_runtime)
    start = source.index('    # Reuse a recipe')
    end = source.index("    exec(compile(source,__file__,'exec'),bindings)",start)
    wrapper = '''    base = 'bindings = dict(vars(prior),prepare_span=prepare_span,prepare_turn=prepare_turn)'
    assert source.count(base)==1
    source = source.replace(base,base[:-1]+',Planner=CORRIDOR_PLANNER)')
    bindings = dict(vars(span),prepare_span=NEW_PREPARE,prepare_turn=prepare_turn,CORRIDOR_PLANNER=NEW_PLANNER)
'''
    bindings = dict(vars(replay),NEW_PREPARE=prepare,NEW_PLANNER=planner)
    exec(compile(source[:start]+wrapper+source[end:],__file__,'exec'),bindings)
    return bindings['measured_runtime']()


def audit_first(raw,meta,cfg):
    checked = replay.prior.verify_rebuild(raw,meta,cfg)
    q = raw['decisions'][raw['resume']['inherited_requests']]
    note = q['info'].get('late_replan',{})
    offsets = {name:note.get(name) for name in ('recipe_hit','recipe_wall_ms','build_wall_ms')}
    dt = cfg['dt']
    if checked['used']:
        issued = note['issued_hold_states']
        first,last = [round(t/dt) for t in note['certified_release_frames_s']]
        np.testing.assert_allclose([raw['sensors'][tick-1]['state'] for tick in (first,last)],issued,atol=1.e-9,rtol=0.)
    return dict(checked,**offsets,measured_nominal_ms=q['planner_only_ms'],external_total_ms=q['external_total_ms'],
                imposed_ms=q.get('extra_initial_ms',0.),actual_release_s=q['release_t'])


def stage_pair(source_builder,planner_type,prepare):
    source = getsource(replay.pair)
    substitutions = {
        "arms = {'observed_v56':observed.observed_runtime(True)(*setting),'observed_v57':measured_runtime()(*setting)}":
            "arms = {'stock_v57':measured_runtime()(*setting),'cached16_v58':NEW_CLOCK(*setting)}",
        "patch.object(prior.planner_corridor_v40,'Planner',prior.Planner)):":
            "patch.object(prior.planner_corridor_v40,'Planner',PLANNER if name=='cached16_v58' else prior.Planner)):",
        'raw = prior.clean(prior.execute(shared_prescreen_v55.build_corridor,meta,cfg,anchor))':
            "builder = SOURCE_BUILDER if name=='cached16_v58' else shared_prescreen_v55.build_corridor\n"
            "                raw = prior.clean(prior.execute(builder,meta,cfg,anchor))",
        "timing = audit_fast_turn(raw,meta,cfg,mode) if name=='observed_v57' else observed.audit_turn(raw,meta,cfg,mode)":
            'timing = audit_fast_turn(raw,meta,cfg,mode)',
        'row[name] = dict(measured,turn=timing,file=file.name,sha256=prior.sha(file))':
            'row[name] = dict(measured,turn=timing,first_rebuild=AUDIT_FIRST(raw,meta,cfg),file=file.name,sha256=prior.sha(file))',
    }
    for old,new in substitutions.items():
        assert source.count(old)==1,old
        source = source.replace(old,new)
    bindings = dict(vars(replay),ARMS=ARMS,NEW_CLOCK=measured_runtime(prepare,planner_type),SOURCE_BUILDER=source_builder,
                    PLANNER=planner_type,AUDIT_FIRST=audit_first)
    exec(compile(source,__file__,'exec'),bindings)
    return bindings['pair']


def summarize_components(rows):
    summary = {}
    for condition in sorted({r['condition'] for r in rows}):
        by_arm = summary[condition] = {}
        for arm in ARMS:
            observations = [r[arm]['first_rebuild'] for r in rows if r['condition']==condition]
            rebuilt = [q for q in observations if q['attempts']]
            def q95(key):
                values = [p[key] for p in observations if p[key] is not None]
                return float(np.quantile(values,.95)) if values else None
            lp = [q['attempts'][-1]['lp_ms'] for q in rebuilt if 'lp_ms' in q['attempts'][-1]]
            by_arm[arm] = dict(nominal_p95_ms=q95('measured_nominal_ms'),
                complete_p95_ms=q95('external_total_ms'), recipe_p95_ms=q95('recipe_wall_ms'),
                rebuild_p95_ms=q95('build_wall_ms'), lp_p95_ms=float(np.quantile(lp,.95)) if lp else None,
                observed_actual_releases=[round(q['actual_release_s'],1) for q in observations],
                rebuilds_used=sum(q['used'] for q in observations),recipe_hits=sum(q['recipe_hit'] is True for q in observations))
    return summary


def run(args):
    replay.ARMS = ARMS
    replay.pair = stage_pair(faster.build_corridor,faster.RecipePlanner,timed_span())
    replay.run(args)
    path = args.out/'summary.json'
    sample = replay.prior.read(path)
    components = summarize_components(sample['rows'])
    write(args.out/'attribution.json',dict(schema='v58_first_call_components',source_sha256=replay.prior.sha(__file__),
        planner_sha256=replay.prior.sha(ROOT/'ravp/late_rebuild_v58.py'),summary_sha256=replay.prior.sha(path),
        directions=16,components=components))
    print(components,flush=True)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('folders',nargs=2,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--conditions',nargs='+',choices=replay.CONDITIONS,default=tuple(replay.CONDITIONS))
    p.add_argument('--worker-cpus',nargs=2,type=int,default=(22,23))
    p.add_argument('--contention-cpus',nargs='*',type=int,default=(6,7))
    run(p.parse_args())
