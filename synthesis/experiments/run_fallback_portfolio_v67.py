"""Measure V66 versus a single-budget, two-worker first-release portfolio."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments import run_feasible_closed_v66 as prior
from experiments.run_first_timing_v64 import optimized_motion
from ravp import fallback_portfolio_v67 as portfolio, feasible_handover_v66


IO,RUNTIME,CONTROL = prior.IO,prior.RUNTIME,prior.control
ARMS = ('feasible_v66','portfolio_v67')
PROBES = ('fallback_only_q17','fallback_only_q24')
FOCUS = {('hard_6508',4),('hard_6509',4),('hard_6510',3),('hard_6511',3)}


def episode(case,mode,cfg,anchor,out,channel,arm,executor,worker_core):
    standard = IO.guide.adaptive(IO.stages.direct,IO.guide.compiler())
    ledger = Counter()
    compiler = CONTROL.PAIRED.cached_compiler(standard,ledger)
    sensor = IO.boundary.Sensor(IO.boundary.CHANNELS[channel])
    base = prior.planner_class()
    pending = []
    if arm=='portfolio_v67':
        controller = portfolio.parallel_portfolio(base,executor,worker_core,pending)
        builder = portfolio.portfolio_builder
    elif arm in PROBES:
        controller = portfolio.partitioned_fallback(base) if arm==PROBES[0] else base
        builder = portfolio.retained_fallback
    else:
        controller = base
        builder = feasible_handover_v66.build_corridor
    engine = prior.NATIVE_RUNTIME(sensor,controller)
    with (optimized_motion(),patch.object(IO.stages,'direct',compiler),
          patch.object(IO.roster.old.runtime,'resume_episode',engine)):
        raw = IO.clean(IO.roster.old.execute(builder,case['world'],cfg,anchor))
        completed = [worker.result()[1] for worker in pending]
    assert len(completed)==int(arm=='portfolio_v67')
    result = RUNTIME.audit(raw,cfg,case['world'],anchor,sensor)
    requests = IO.boundary.fresh(raw)
    rec = requests[0]
    info = rec['info']
    union = info['candidate_work']
    coordinator = info.get('v67_portfolio',{})
    search = info.get('v66_first_search') or {}
    if completed:
        completed, = completed
        raw['v67_completed_worker'] = completed
        assert completed['charge']+coordinator['fallback']['charge']<=24
        assert union['total']>=completed['charge']+coordinator['fallback']['charge']
        assert rec['external_total_ms']>=coordinator['decide_ms']
        if coordinator['selection']=='structured':
            assert completed['certified'] and completed['ready_ms']<=portfolio.DECIDE_DEADLINE_MS
        search = completed['search']
    if arm==PROBES[0]:
        assert union['total']<=17
    if search:
        assert search['lp']<=2 and search['banks']<=1 and search['recipes']<=72
    flags = CONTROL.history.audit_shared(raw,requests,cfg['dt'])
    raw['sensor_delivery'] = IO.clean(sensor.log)
    name = case['geometry']
    receipt = IO.store(out/f'{name}_{mode}_{channel}_{arm}.json.gz',RUNTIME.json_keys(raw))
    data = dict(result,**flags,**receipt,selection=coordinator.get('selection','native'),first_search=search,
        portfolio=coordinator,worker_completed=completed,first_total_q=union['total'],
        second_plan_ms=requests[1]['external_total_ms'] if len(requests)>1 else None)
    return IO.clean(data),tuple(rec[key] for key in RUNTIME.FIRST_INPUTS)


def batch(spec):
    jobs, arms, channels, out, main_core, search_core = spec
    os.sched_setaffinity(0,{main_core})
    rows = []
    context = ThreadPoolExecutor(max_workers=1) if ARMS[1] in arms else nullcontext()
    with context as executor:
        if executor is not None:
            executor.submit(os.sched_setaffinity,0,{search_core}).result()
        for case,mode,cfg,anchor in jobs:
            for position,channel in enumerate(channels):
                row = dict(geometry=case['geometry'],mode=mode,group=case['group'],channel=channel,
                           input_sha256=anchor['input_sha256'])
                order = arms if (mode+case['mirror']+position)%2==0 else arms[::-1]
                pinned = []
                for arm in order:
                    row[arm],inputs = episode(case,mode,cfg,anchor,out,channel,arm,executor,search_core)
                    pinned.append(inputs)
                assert all(values==pinned[0] for values in pinned[1:])
                row['actual_first_inputs'] = pinned[0]
                IO.write(out/f'{case["geometry"]}_{mode}_{channel}_{arms[0]}_receipt.json',IO.clean(row))
                rows.append(row)
            print(case['geometry'],mode,arms,[(r['channel'],[(r[a]['success'],r[a]['first_release_s'],
                  round(r[a]['first_plan_ms'],1),r[a]['selection']) for a in arms]) for r in rows[-len(channels):]],
                  flush=True)
    return rows


def merge(batches):
    joined = {}
    for rows in batches:
        for row in rows:
            key = tuple(row[k] for k in ('geometry','mode','channel'))
            if key not in joined:
                joined[key] = row
                continue
            old = joined[key]
            assert old['actual_first_inputs']==row['actual_first_inputs'] and old['input_sha256']==row['input_sha256']
            old.update(row)
    return list(joined.values())


def aggregate(rows,arms,channels):
    summary = {}
    for channel in channels:
        group = [r for r in rows if r['channel']==channel]
        figures = {}
        for arm in arms:
            samples = [r[arm] for r in group]
            first = [v['first_plan_ms'] for v in samples]
            fallback = [v['portfolio']['fallback'] for v in samples if v['portfolio']]
            search = [v['worker_completed'] for v in samples if v['worker_completed']]
            totals = ('success','first_confirmation_on_time','secondary','uninterrupted','first_issued')
            figures[arm] = dict(tasks=len(samples),**{metric:sum(v[metric] for v in samples) for metric in totals},
                first_plan_p95_ms=IO.percentile(first),first_over_100=sum(t>100 for t in first),
                first_release=Counter(f"{v['first_release_s']:.1f}" for v in samples),
                second_plan_p95_ms=IO.percentile([v['second_plan_ms'] for v in samples]),
                all_plan_p95_ms=IO.percentile([t for v in samples for t in v['all_plan_ms']]),
                longest_miss_p95_s=IO.percentile([v['longest_miss_s'] for v in samples]),
                first_confirm_delay_p95_s=IO.percentile([v['first_confirm_delay_s'] for v in samples]),
                peak_q=max(v['peak_q'] for v in samples),first_peak_q=max(v['first_total_q'] for v in samples),
                selection=Counter(v['selection'] for v in samples),first_lp=sum(v['first_search'].get('lp',0) for v in samples),
                first_recipes=sum(v['first_search'].get('recipes',0) for v in samples),
                first_fallback_ready_p95_ms=IO.percentile([v['ready_ms'] for v in fallback]),
                first_fallback_cpu_p95_ms=IO.percentile([v['cpu_ms'] for v in fallback]),
                first_structured_ready_p95_ms=IO.percentile([v['ready_ms'] for v in search]),
                first_structured_cpu_p95_ms=IO.percentile([v['cpu_ms'] for v in search]),
                first_background_late=sum(v['portfolio'].get('reserved_if_running',0)>0 for v in samples))
        figures['paired'] = {arm:dict(wins=sum(r[arm]['success'] and not r[ARMS[0]]['success'] for r in group),
            reversals=sum(r[ARMS[0]]['success'] and not r[arm]['success'] for r in group),
            earlier_release=sum(r[arm]['first_release_s']<r[ARMS[0]]['first_release_s'] for r in group),
            later_release=sum(r[arm]['first_release_s']>r[ARMS[0]]['first_release_s'] for r in group))
            for arm in arms if arm!=ARMS[0]}
        summary[channel] = figures
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('lock','prior','out'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    parser.add_argument('--focus',action='store_true')
    parser.add_argument('--serial',action='store_true')
    parser.add_argument('--channels',choices=CONTROL.CHANNELS,nargs='+',default=CONTROL.CHANNELS)
    parser.add_argument('--cores',nargs=3,type=int,default=(26,27,28))
    args = parser.parse_args()
    main_core,search_core,serial_core = args.cores
    assert len(set(args.cores))==3 and set(args.cores).issubset(os.sched_getaffinity(0))
    channels = tuple(args.channels)
    arms = (*ARMS,*PROBES) if args.focus else ARMS
    lock,prior_source = IO.read(args.lock),IO.read(args.prior/'summary.json')
    assert prior_source['lock_sha256']==IO.sha(args.lock)
    expected = {(r['geometry'],r['mode']):r['source']['anchor_sha256'] for r in prior_source['rows']}
    jobs,pins = [],[]
    for case in lock['cases']:
        name = case['geometry']
        for mode in case['modes']:
            if args.focus and (name,mode) not in FOCUS:
                continue
            source = args.prior/'sources'/f'{name}_{mode}_anchor.json'
            digest = IO.sha(source)
            assert digest==expected[name,mode]
            jobs.append((case,mode,lock['config'],IO.read(source)))
            pins.append(dict(geometry=name,mode=mode,anchor_sha256=digest))
    assert len(jobs)==(4 if args.focus else 72)
    jobs.sort(key=lambda job:((job[0]['geometry'],job[1]) not in FOCUS,job[0]['geometry'],job[1]))
    args.out.mkdir(parents=True)
    registry = args.out/'registration.json'
    sources = (*CONTROL.FILES,'experiments/run_feasible_closed_v66.py','ravp/feasible_handover_v66.py',
                'ravp/fallback_portfolio_v67.py','experiments/run_fallback_portfolio_v67.py')
    serial = args.focus or args.serial
    IO.write(registry,IO.clean(dict(schema='v67_fallback_portfolio_registration',arms=arms,channels=channels,
        lock_sha256=IO.sha(args.lock),prior_sha256=IO.sha(args.prior/'summary.json'),anchors=pins,
        solver_clock=CONTROL.PAIRED.CLOCK,candidate_cap=24,structured_q=7,fallback_q=17,
        decide_deadline_ms=portfolio.DECIDE_DEADLINE_MS,
        cpu_allocation=dict(portfolio_main=main_core,portfolio_search=search_core,baseline=main_core if serial else serial_core),
        batch_schedule='ordered on same caller core' if serial else 'simultaneous per-arm core-isolated batches',
        start_utc=datetime.now(timezone.utc).isoformat(),source_sha256={p:IO.sha(ROOT/p) for p in sources})))
    if serial:
        rows = merge([batch((jobs,arms,channels,args.out,main_core,search_core))])
    else:
        inputs = [(jobs,(a,),channels,args.out,c,search_core) for a,c in zip(arms,(serial_core,main_core),strict=True)]
        with ProcessPoolExecutor(max_workers=2) as pool:
            rows = merge(list(pool.map(batch,inputs)))
    assert len(rows)==len(jobs)*len(channels)
    summary = aggregate(rows,arms,channels)
    IO.write(args.out/'summary.json',IO.clean(dict(schema='v67_fallback_portfolio',summary=summary,
         registration_sha256=IO.sha(registry),rows=rows)))
    print(summary,flush=True)


if __name__=='__main__':
    main()
