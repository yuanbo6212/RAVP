"""Measure the fallback portfolio with first-bank generation in its own process."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments import run_fallback_portfolio_v67 as thread
from ravp import fallback_process_v67 as process


IO,RUNTIME,CONTROL = thread.IO,thread.RUNTIME,thread.CONTROL
ARMS = ('feasible_v66','process_v67')
OLD_EPISODE = thread.episode
WORKER_MOTION = None


def worker_setup():
    global WORKER_MOTION
    WORKER_MOTION = thread.optimized_motion()
    WORKER_MOTION.__enter__()


def process_pool(*,max_workers):
    return ProcessPoolExecutor(max_workers=max_workers,initializer=worker_setup)


def episode(case,mode,cfg,anchor,out,channel,arm,executor,worker_core):
    if arm!=ARMS[1]:
        return OLD_EPISODE(case,mode,cfg,anchor,out,channel,arm,executor,worker_core)
    standard = IO.guide.adaptive(IO.stages.direct,IO.guide.compiler())
    compiler = CONTROL.PAIRED.cached_compiler(standard,Counter())
    sensor = IO.boundary.Sensor(IO.boundary.CHANNELS[channel])
    pending = []
    planner = process.process_portfolio(thread.prior.planner_class(),executor,worker_core,pending)
    engine = thread.prior.NATIVE_RUNTIME(sensor,planner)
    with (thread.optimized_motion(),patch.object(IO.stages,'direct',compiler),
          patch.object(IO.roster.old.runtime,'resume_episode',engine)):
        raw = IO.clean(IO.roster.old.execute(process.prepared_builder,case['world'],cfg,anchor))
        worker, = pending
        _,completed = worker.result()
    result = RUNTIME.audit(raw,cfg,case['world'],anchor,sensor)
    requests = IO.boundary.fresh(raw)
    q = requests[0]
    union = q['info']['candidate_work']
    coordinator = q['info']['v67_portfolio']
    search = completed['search']
    assert search['lp']<=2 and search['banks']<=1 and search['recipes']<=72
    assert completed['charge']+coordinator['fallback']['charge']<=union['total']<=24
    assert q['external_total_ms']>=coordinator['decide_ms']
    if coordinator['selection']=='structured':
        assert completed['generated'] and coordinator['certified_ready_ms']<=process.shared.DECIDE_DEADLINE_MS
    flags = CONTROL.history.audit_shared(raw,requests,cfg['dt'])
    raw['sensor_delivery'] = IO.clean(sensor.log)
    raw['v67_completed_worker'] = completed
    name = case['geometry']
    receipt = IO.store(out/f'{name}_{mode}_{channel}_{arm}.json.gz',RUNTIME.json_keys(raw))
    data = dict(result,**flags,**receipt,selection=coordinator['selection'],first_search=search,
        portfolio=coordinator,worker_completed=completed,first_total_q=union['total'],
        second_plan_ms=requests[1]['external_total_ms'] if len(requests)>1 else None)
    return IO.clean(data),tuple(q[key] for key in RUNTIME.FIRST_INPUTS)


def batch(spec):
    with patch.multiple(thread,ARMS=ARMS,episode=episode,ThreadPoolExecutor=process_pool):
        return thread.batch(spec)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('lock','prior','out'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    parser.add_argument('--focus',action='store_true')
    parser.add_argument('--bank-smoke',action='store_true')
    parser.add_argument('--channels',choices=CONTROL.CHANNELS,nargs='+',default=CONTROL.CHANNELS)
    parser.add_argument('--cores',nargs=3,type=int,default=(26,27,28))
    args = parser.parse_args()
    caller,search,baseline = args.cores
    assert len(set(args.cores))==3 and set(args.cores).issubset(os.sched_getaffinity(0))
    channels = tuple(args.channels)
    lock,source = IO.read(args.lock),IO.read(args.prior/'summary.json')
    assert source['lock_sha256']==IO.sha(args.lock)
    expected = {(r['geometry'],r['mode']):r['source']['anchor_sha256'] for r in source['rows']}
    jobs,pins = [],[]
    for case in lock['cases']:
        name = case['geometry']
        for mode in case['modes']:
            if args.bank_smoke and (name,mode)!=('hard_6500',0):
                continue
            if args.focus and (name,mode) not in thread.FOCUS:
                continue
            archive = args.prior/'sources'/f'{name}_{mode}_anchor.json'
            digest = IO.sha(archive)
            assert expected[name,mode]==digest
            jobs.append((case,mode,lock['config'],IO.read(archive)))
            pins.append(dict(geometry=name,mode=mode,anchor_sha256=digest))
    assert len(jobs)==(1 if args.bank_smoke else 4 if args.focus else 72)
    jobs.sort(key=lambda job:((job[0]['geometry'],job[1]) not in thread.FOCUS,job[0]['geometry'],job[1]))
    args.out.mkdir(parents=True)
    registration = args.out/'registration.json'
    sources = (*CONTROL.FILES,'experiments/run_feasible_closed_v66.py','ravp/feasible_handover_v66.py',
               'ravp/fallback_portfolio_v67.py','experiments/run_fallback_portfolio_v67.py',
               'ravp/fallback_process_v67.py','experiments/run_fallback_process_v67.py')
    IO.write(registration,IO.clean(dict(schema='v67_process_portfolio_registration',arms=ARMS,channels=channels,
        lock_sha256=IO.sha(args.lock),prior_sha256=IO.sha(args.prior/'summary.json'),anchors=pins,
        solver_clock=CONTROL.PAIRED.CLOCK,candidate_cap=24,structured_q=7,fallback_q=17,
        decide_deadline_ms=process.shared.DECIDE_DEADLINE_MS,validation_reserve_ms=process.VALIDATION_RESERVE_MS,
        cpu_allocation=dict(portfolio_main=caller,portfolio_search=search,
                            baseline=caller if args.focus or args.bank_smoke else baseline),
        worker='resident separate process',start_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256={name:IO.sha(ROOT/name) for name in sources})))
    if args.focus or args.bank_smoke:
        rows = batch((jobs,ARMS,channels,args.out,caller,search))
    else:
        specs = [(jobs,(arm,),channels,args.out,core,search) for arm,core in zip(ARMS,(baseline,caller),strict=True)]
        with ProcessPoolExecutor(max_workers=2) as pool:
            rows = thread.merge(list(pool.map(batch,specs)))
    summary = thread.aggregate(rows,ARMS,channels)
    IO.write(args.out/'summary.json',IO.clean(dict(schema='v67_process_portfolio',summary=summary,
        registration_sha256=IO.sha(registration),rows=rows)))
    print(summary,flush=True)


if __name__=='__main__':
    main()
