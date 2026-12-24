"""Assess later native split clocks under the unchanged V66 work limits."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import os
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import audit_v69_release_recertification_v81 as audit
from experiments import run_frozen_topology_v76 as native
from experiments.run_recovery_resume_v21 import load_world
from ravp import feasible_handover_v66 as handover, planner_corridor_v40
from ravp.dynamics_v2 import DynamicsConfig
from ravp.execution_schedule_v13 import buffer_slice
from ravp.execution_window_v14 import predict_wait_tracking
from ravp.fallback_process_v67 import TransferableForecast
from ravp.planner_natural_window_v35 import task_risk
from ravp.planner_recovery_resume_v21 import METHOD
from ravp.planner_v2 import Config, Tracking


IO = audit.IO
TREATMENT = native.TREATMENT
LATE_TICKS = (72,73,74,75)
STOCK_RANKER = handover.ranked_candidates
LIMITS = handover.Limits(max_lp=2, max_recipes=72, wall_ms=np.inf)


def forced_ranker(release_tick, receipt):
    """Prioritize stock candidates already on this clock, then admissible reindexings."""
    def rank(search, primary, expanded):
        dt = search.d.dt
        cut = release_tick-round(search.times[0]/dt)
        cadence = search.wait+round(search.cfg.prefix_s/dt)
        if cut>=len(search.times)-2 or not (cut%cadence==0 or cut%cadence>search.wait):
            receipt['cut_status'] = 'invalid_native_cadence'
            return
        natural,rescheduled = {},{}
        for candidate in STOCK_RANKER(search,primary,expanded):
            if candidate.step+search.wait>cut:
                continue
            replaced = replace(candidate,cut=cut)
            target = natural if candidate.cut==cut else rescheduled
            target.setdefault(replaced,None)
        receipt.update(cut_status='native_clock_valid', literal_candidates=len(natural),
                       reindexed_candidates=len(rescheduled.keys()-natural.keys()))
        for item in natural:
            receipt['literal_yielded'] += 1
            yield item
        for item in rescheduled:
            if item not in natural:
                receipt['reindexed_yielded'] += 1
                yield item
    return rank


def fixture(lock, source):
    registration = IO.read(source/'registration.json')
    summary = IO.read(source/'summary.json')
    raw = IO.read(source/'raw_summary.json')
    assert registration['lock_sha256'] == IO.sha(lock)
    assert summary['registration_sha256'] == IO.sha(source/'registration.json') == raw['registration_sha256']
    assert summary['raw_summary_sha256'] == IO.sha(source/'raw_summary.json')
    controller_rows = defaultdict(list)
    for row in raw['rows']:
        controller_rows[row['geometry']].append(row)
    frozen = IO.read(lock)
    jobs, positive = [],[]
    for case in frozen['cases']:
        name = case['geometry']
        entries = controller_rows[name]
        support = [row['mode'] for row in entries if row[TREATMENT]['selection']=='structured']
        if support:
            positive.append(name)
        digests = {row[TREATMENT]['first_input_sha256'] for row in entries}
        assert len(digests)==1 and len(entries)==6
        mode0, = [row[TREATMENT] for row in entries if row['mode']==0]
        saved = audit.native.audit.read_replay(source,mode0)
        req = IO.boundary.fresh(saved)[0]
        assert next(iter(digests)) == native.controls.input_digest(req)
        jobs.append(dict(geometry=name,world=case['world'],historical_positive=bool(support),
            historical_issued_modes=support,req=req,cfg=frozen['config'],archived_mode0_sha256=mode0['sha256']))
    assert len(jobs)==8 and len(positive)==5
    return jobs,positive


def native_selector(world,cfg,d,req,inherited,generated):
    paths,block,proof,_ = generated
    planner_type = native.treatment.base.base.thread.prior.planner_class()
    planner = planner_type(world,cfg,connector=METHOD,work_quota=24)
    planner.d = d
    planner.reset_episode()
    planner._static_tail = req['t'],inherited
    current = Tracking(**req['tracking'])
    pending = np.asarray(req['forecast_waiting_states'])
    planner.wait_tracking,_ = predict_wait_tracking(planner.w,cfg,pending,req['t'],req['mask'],current,current.misses)
    with patch.object(planner_corridor_v40,'build_corridor',return_value=(paths,block,proof)):
        stats,contract = planner._start_early(req['planned_t'],pending[-1],req['mask'])
    return stats,contract


def audit_selected(packed,req,geometry,cfg,d,world):
    trace, contract = packed
    if contract is None:
        return dict(passed=False,reason='native_selector_declined_bank'),None
    path,assoc = contract['bank'],contract['rows']
    root,cut = contract['root'],contract['cut']
    waiting = np.asarray(req['forecast_waiting_states'])
    times = audit.horizon(req['planned_t'],len(path[root]),d.dt)
    hold = audit.horizon(req['t'],len(waiting),d.dt)
    assert all(np.array_equal(path[row,:cut+1],path[root,:cut+1]) for row in assoc.values())
    request_index = cut-len(waiting)+1
    groups,six_modes,causal = audit.native_partition(path,waiting,world,hold,times,root,request_index,assoc)
    reasons = audit.continuous_verification(path,world,geometry,times,root,cut,assoc)
    profiles = audit.profiles_of(world,cfg,req['tracking'],waiting,hold,path,times,assoc)
    native_failures = [mode for mode,(_,p) in profiles.items() if task_risk(p)]
    last_detections = {mode:series[-cfg.reid_frames:].tolist() for mode,(series,_) in profiles.items()}
    terminal_invalid = [mode for mode,seen in last_detections.items() if not all(seen)]
    valid = six_modes and causal and not reasons and not terminal_invalid and not native_failures
    result = dict(passed=valid,reason='passed' if valid else 'independent_native_scalar_declined',
        split_release_s=float(times[cut]),split_request_s=float(times[request_index]),split_observation_groups=groups,
        native_six_way=six_modes,nonanticipative=causal,first_scalar_physical_failure=reasons,
        terminal_window_s=times[-cfg.reid_frames:].tolist(),terminal_detections_by_mode=last_detections,
        terminal_invalid_modes=terminal_invalid,native_task_risk_modes=native_failures,
        first_confirmation_s={mode:values[1]['first'] for mode,values in profiles.items()},
        bank_sha256=audit.native.fingerprint(path))
    return result,dict(paths=path,assignment=assoc,root=root,cut=cut,native_trace=trace)


def evaluate(job):
    item,core,out = job
    os.sched_setaffinity(0,{core})
    req,metadata,geometry = item['req'],item['world'],item['cfg']
    cfg = Config(**geometry)
    d = DynamicsConfig(dt=cfg.dt)
    t = round(req['t']/d.dt)
    wait = np.asarray(req['forecast_waiting_states'])
    start = round(req['pending_start_t']/d.dt)
    inherited = buffer_slice(req['pending_buffer'],start,t,5,d.dt)
    np.testing.assert_array_equal(inherited[:4],wait)
    end = round(cfg.episode_s/d.dt)
    clock = np.arange(t+3,end+1)*d.dt
    world = load_world(metadata)
    transaction = TransferableForecast(world),wait[-1],clock,wait,list(range(6)),cfg,d
    outputs = []
    for tick in (None,*LATE_TICKS):
        label = 'stock' if tick is None else f'split_{tick}'
        timing_trace = dict(literal_yielded=0,reindexed_yielded=0)
        rank = STOCK_RANKER if tick is None else forced_ranker(tick,timing_trace)
        with (native.treatment.base.base.thread.optimized_motion(),
              patch.object(handover,'ranked_candidates',rank)):
            generated, stats = handover.solve_request(transaction,inherited,limits=LIMITS)
            answer,pack = (dict(passed=False,reason='generator_did_not_finish_bank'),None)
            if generated is not None:
                selected = native_selector(world,cfg,d,req,inherited,generated)
                answer,pack = audit_selected(selected,req,geometry,cfg,d,metadata)
        assert stats['recipes']<=LIMITS.max_recipes and stats['lp']<=LIMITS.max_lp
        if tick is not None and 'split_release_s' in answer:
            assert round(answer['split_release_s']/d.dt)==tick
        raw_receipt = None
        if pack is not None:
            prefix = f"{item['geometry']}_{label}_bank.json.gz"
            raw_receipt = IO.store(out/prefix,IO.clean(native.RUNTIME.json_keys(pack)))
        outputs.append(dict(label=label,requested_release_s=tick*d.dt if tick is not None else None,
                            offline_search=stats,clock_ranking=timing_trace,verification=answer,raw_bank=raw_receipt))
    print(item['geometry'],[(x['label'],x['offline_search']['status'],x['verification']['passed']) for x in outputs],flush=True)
    return dict(geometry=item['geometry'],historical_positive=item['historical_positive'],
        historical_issued_modes=item['historical_issued_modes'],archived_mode0_sha256=item['archived_mode0_sha256'], rows=outputs)


def batch(jobs):
    return [evaluate(job) for job in jobs]


def aggregate(rows):
    result = {}
    for label in ('stock',*(f'split_{tick}' for tick in LATE_TICKS)):
        tested = [dict(row,geometry=item['geometry']) for item in rows for row in item['rows'] if row['label']==label]
        passes = [r['geometry'] for r in tested if r['verification']['passed']]
        result[label] = dict(tested=len(tested),scalar_certified=len(passes),passed_geometries=passes,
            generated=sum(r['offline_search']['status']=='bank' for r in tested),
            lp_feasible=sum(r['offline_search']['lp_feasible'] for r in tested),
            statuses=Counter(r['offline_search']['status'] for r in tested),
            rejection_reasons=Counter(r['verification']['reason'] for r in tested if not r['verification']['passed']),
            screens=Counter({key:sum(r['offline_search']['screens'].get(key,0) for r in tested)
                for key in {key for r in tested for key in r['offline_search']['screens']}}))
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('lock','source','out'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    parser.add_argument('--cores',nargs='+',type=int,default=(20,22,24,25))
    args = parser.parse_args()
    assert 1<=len(args.cores)<=4 and len(set(args.cores))==len(args.cores) and set(args.cores)<=os.sched_getaffinity(0)
    items, positive = fixture(args.lock,args.source)
    args.out.mkdir(parents=True)
    registration = args.out/'registration.json'
    IO.write(registration,IO.clean(dict(schema='v87_native_fixed_budget_late_split_registration',
        lock_sha256=IO.sha(args.lock),archive_sha256=IO.sha(args.source/'raw_summary.json'),
        original_certified_geometries=positive, clocks_s=[tick/10 for tick in LATE_TICKS],
        cores=args.cores,max_lp=LIMITS.max_lp,max_recipes=LIMITS.max_recipes,
        original_wait_s=.3,terminal_camera_window_s=[9.9,10.],
        selection='Mode 0 archive representative of every unique first-input geometry. No post-lock omission.',
        ordering='Stock order first at literal cut, then original clock-valid ranked candidate shapes reindexed to requested split.',
        scope='Offline with original V69 geometry, window, acceleration/speed, and causal observation validation. No timing claims.',
        source_sha256={p:IO.sha(ROOT/p) for p in ('experiments/audit_native_late_split_v87.py',
             'experiments/audit_v69_release_recertification_v81.py','ravp/feasible_handover_v66.py')})))
    data = [(item,args.cores[i%len(args.cores)],args.out) for i,item in enumerate(items)]
    with ProcessPoolExecutor(max_workers=len(args.cores)) as executor:
        rows = [row for group in executor.map(batch,[data[i::len(args.cores)] for i in range(len(args.cores))]) for row in group]
    rows.sort(key=lambda row:row['geometry'])
    overview = aggregate(rows)
    IO.write(args.out/'summary.json',IO.clean(dict(schema='v87_native_fixed_budget_late_split',
        registration_sha256=IO.sha(registration),historical_positive=positive,
        stock_control_matches=overview['stock']['passed_geometries']==positive,overview=overview,rows=rows)))
    print(IO.clean(overview),flush=True)


if __name__=='__main__':
    main()
