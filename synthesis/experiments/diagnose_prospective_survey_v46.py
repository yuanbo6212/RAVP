"""Attribute frozen prospective V46 results and probe later survey frames."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.analyze_integrated_v46 import ANCHOR_FIELDS, V45, V46, first_request
from experiments.benchmark_axis_slabs_v37 import axis_slabs
from experiments.probe_timed_traffic_v42 import evaluate
from experiments.run_recovery_resume_v21 import load_world
from experiments.verify_reposition_physics_v25 import clean, read, sha
from ravp import fast_convex_v44, late_single_lp_v45 as single, windows_v2
from ravp.dynamics_v2 import DynamicsConfig
from ravp.first_dispatch_v45 import lane_class
from ravp.planner_natural_window_v35 import task_risk
from ravp.planner_v2 import Config


def inputs(meta, cfg, request):
    world, config = load_world(meta), Config(**cfg)
    d = DynamicsConfig(dt=config.dt)
    start = round(request['planned_t']/d.dt)
    times = np.arange(start, round(config.episode_s/d.dt)+1)*d.dt
    modes = [i for i in range(6) if request['mask'] & (1 << i)]
    return (world, np.asarray(request['planned_state']), times, np.asarray(request['waiting_states']),
            modes, config, d)


def inspect_build(args, request, meta, cfg, survey_tick=None):
    record = {}
    original_survey = single.prepare_survey
    original_rays = single.SurveyRays.rows
    original_terminals = single.terminal_nodes
    original_launch = fast_convex_v44.linprog
    original_solve = fast_convex_v44.Program.solve

    def survey(world, basis, clock, index):
        actual = survey_tick if survey_tick is not None else index
        view = original_survey(world, basis, clock, actual)
        target, _ = world.predict(clock[actual:actual+1])
        near = single.supported_near(world, clock[-1], basis)
        bins = np.rint(target[0, near, :2]/.25).astype(int)
        record.update(survey_s=clock[actual], survey_candidates_distinguish=view is not None,
                      near_target_bins=bins, near_target_bin_count=len({tuple(x) for x in bins}))
        return view

    def optics(self, index, modes, pose):
        actual = survey_tick if survey_tick is not None else index
        rows = original_rays(self, actual, modes, pose)
        record['survey_rows'] = None if rows is None else len(rows)
        return rows

    def terminals(*args, **kwargs):
        found = original_terminals(*args, **kwargs)
        record.setdefault('terminal_nodes', []).append(len(found))
        return found

    def linprog(*args, **kwargs):
        result = original_launch(*args, **kwargs)
        record['solver_status'] = int(result.status)
        return result

    def solve(self, *args, **kwargs):
        record['lp_attempted'] = True
        record['lp_bound_conflict'] = bool(np.any(self.bounds[:,0]>self.bounds[:,1]))
        found = original_solve(self, *args, **kwargs)
        record['lp_feasible'] = found is not None
        return found

    original_rows = single.add_survey

    def rows(terminal_optics, index, data):
        return original_rows(terminal_optics, survey_tick if survey_tick is not None else index, data)

    start = perf_counter()
    with ExitStack() as stack:
        for owner, attribute, new in ((single,'prepare_survey',survey), (single.SurveyRays,'rows',optics),
                (single,'terminal_nodes',terminals), (fast_convex_v44.Program,'solve',solve),
                (fast_convex_v44,'linprog',linprog), (single,'add_survey',rows)):
            stack.enter_context(patch.object(owner, attribute, new))
        bank = single.build_corridor(*args)
    record['diagnostic_builder_ms'] = 1000*(perf_counter()-start)
    if bank is None:
        if not record.get('survey_candidates_distinguish', False):
            category='no_discriminating_survey_view'
        elif record.get('survey_rows') is None:
            category='no_survey_optical_rows'
        elif not record.get('lp_attempted'):
            category='no_terminal_or_schedule_constraints'
        else:
            category='lp_infeasible'
        return dict(record, category=category, generated=False)

    paths, block, _ = bank
    report = evaluate(paths, block, args[2], request, meta, cfg)
    groups = report['groups']
    singleton = len(groups)==len(args[4]) and all(len(g)==1 for g in groups)
    category='issued' if singleton and report['all_groups_pass'] else (
        'native_validation_rejected' if singleton else 'forecast_output_groups_merged')
    return dict(record, category=category, generated=True, groups=groups, bank_rows=len(paths),
                passed_native=report['all_groups_pass'], admitted_groups=[
                    g for g in groups if str(g) in report['assignments']],
                safe_by_mode=np.any(report['safe'],axis=0),
                task_and_sweep_valid_by_mode=np.any(np.asarray(report['safe']) & np.array([
                    [not task_risk(p) for p in row] for row in report['profiles']]),axis=0))


def collect(folders):
    cases, receipts = {}, {}
    for folder in folders:
        plan, complete, roster = (read(folder/f'{name}.json')
                                  for name in ('plan','complete','roster_v42'))
        assert complete['status']=='completed' and complete['frozen_sources_unchanged']
        assert roster['plan_sha256']==sha(folder/'plan.json')
        assert roster['cohort']=='prospective' and plan['methods']==[V45,V46]
        assert (plan['transport_ms'],plan['compute_slot_ms'],plan['work_quota'])==(200,100,24)
        inventory = {(r['checkpoint_id'],r['method']):r for r in complete['completed_files']}
        assert len(inventory)==2*len(plan['checkpoints'])==144
        for entry in plan['checkpoints']:
            path = folder/entry['world_file']
            assert sha(path)==entry['world_sha256']
            traces = {}
            outcomes = {}
            for arm in (V45,V46):
                row = inventory[entry['checkpoint_id'],arm]
                assert sha(folder/row['file'])==row['sha256']
                raw = read(folder/row['file'])
                request = traces[arm] = first_request(raw)
                trace = request['info']['early_window']
                survey_bank = trace.get('corridor',{}).get('v46_dispatch')=='online_survey'
                outcomes[arm] = dict(caller_ms=request['external_total_ms'], survey_bank=survey_bank,
                    survey_issued=survey_bank and trace['issued'], success=raw['metrics']['mission_success'],
                    groups=trace.get('blocks'), charge=trace['charge'])
            assert all(traces[V45][k]==traces[V46][k] for k in ANCHOR_FIELDS)
            cases.setdefault(entry['geometry_id'], []).append((entry['source_mode'], read(path),
                plan['config'],traces[V46],outcomes))
        receipts[folder.name] = sha(folder/'complete.json')
    assert len(cases)==24 and all({r[0] for r in rows}==set(range(6)) for rows in cases.values())
    for case, rows in sorted(cases.items()):
        mode, meta, cfg, request, _ = sorted(rows, key=lambda r:r[0])[0]
        assert mode==0
        outcomes = [dict(mode=row[0], **row[-1]) for row in rows]
        yield case, meta, cfg, request, [row[3] for row in rows], outcomes, receipts


def run(folders, output):
    rows = []
    with patch.object(windows_v2, 'segment_aabb_intersects', axis_slabs):
        for case, meta, cfg, request, mode_requests, live, receipts in collect(folders):
            args = inputs(meta, cfg, request)
            route = lane_class(*args)
            assert all(lane_class(*inputs(meta, cfg, q))==route for q in mode_requests)
            world, _, times, pending, _, config, d = args
            result = dict(geometry=case, route=route, fork_s=(world.fork_x+2.)/world.speed, live=live)
            if route=='ordinary':
                assert all(all(q[k]==request[k] for k in ANCHOR_FIELDS) for q in mode_requests)
                result['frozen_builder'] = probe = inspect_build(args, request, meta, cfg)
                issued = sum(row[V46]['survey_issued'] for row in live)
                considered = sum(row[V46]['survey_bank'] for row in live)
                assert issued == 6*(probe['category']=='issued'), (case, probe['category'], issued)
                assert considered == 6*(probe['category'] in ('issued','native_validation_rejected'))
                geo = single.corridor_geometry(*args)
                request_tick = geo['cut']-(len(pending)-1)
                frozen_tick = request_tick-round(.4/d.dt)
                if not issued:
                    result['later_survey_probes'] = [inspect_build(args, request, meta, cfg, survey_tick=j)
                        for j in range(frozen_tick+1,request_tick+1)]
            rows.append(result)
    routes = Counter(row['route'] for row in rows)
    reasons = Counter(row['frozen_builder']['category'] for row in rows if row['route']=='ordinary')
    payload = dict(schema='posthoc_prospective_survey_attribution_v46',posthoc=True,
        checker_sha256=sha(__file__), actual_run_receipts=receipts, maps_by_route=routes,
        high_gap_maps_by_attribution=reasons, rows=rows)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(clean(payload), stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(clean(dict(routes=routes,reasons=reasons)),ensure_ascii=False))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folders',type=Path,nargs=2)
    cli.add_argument('--out',type=Path,required=True)
    opts=cli.parse_args()
    run(opts.folders, opts.out)
