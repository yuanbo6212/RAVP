"""Evaluate a later receipt gate while retaining native task certification."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments import run_staged_fallback_v68 as base


IO,RUNTIME,CONTROL = base.IO,base.RUNTIME,base.CONTROL
ARMS = ('staged_v68','late_gate_v69')
FOCUS = {('hard_6500',0),('hard_6501',0),('hard_6507',0)}
POLICY = {ARMS[0]:(82.,90.),ARMS[1]:(88.,98.)}
LATE_COORDINATOR = base.staged.coordinator()
LATE_COORDINATOR.__globals__['VALIDATION_RESERVE_MS'] = POLICY[ARMS[1]][1]-POLICY[ARMS[1]][0]


def first_stages(row,arm):
    p = row['portfolio']
    worker = row['worker_completed']
    observed = p['structured']
    entry,stop = POLICY[arm]
    assert p['absolute_selection_deadline_ms']==stop
    did_validate = bool(observed is not None and observed['generated'] and p['received_ms']<=entry)
    certified = p['certified_ready_ms']
    if p['selection']=='structured':
        assert did_validate and certified is not None and certified<=stop
        disposition = 'issued'
    elif not worker['generated']:
        disposition = 'no_bank'
    elif observed is None:
        disposition = 'receipt_deadline'
    elif not did_validate:
        disposition = 'receipt_after_gate'
    elif certified is None:
        disposition = 'native_validation_declined'
    else:
        assert certified>stop
        disposition = 'certified_after_gate'
    return dict(did_validate=did_validate,disposition=disposition,worker_ready_ms=worker['ready_ms'],
        receipt_ms=p['received_ms'] if observed is not None else None,
        read_or_timeout_ms=p['received_ms'],validate_wall_ms=p['decide_ms']-p['received_ms'] if did_validate else None,
        certified_ready_ms=certified,caller_overhead_ms=row['first_plan_ms']-p['decide_ms'])


def episode(case,mode,cfg,anchor,out,channel,arm,executor,worker_core):
    coordinator = base.COORDINATE if arm==ARMS[0] else LATE_COORDINATOR
    with (patch.multiple(base,ARMS=(None,arm),COORDINATE=coordinator),
          patch.object(base.base.process.shared,'DECIDE_DEADLINE_MS',POLICY[arm][1])):
        result,inputs = base.episode(case,mode,cfg,anchor,out,channel,arm,executor,worker_core)
    result['stages_v69'] = first_stages(result,arm)
    return result,inputs


def summarize(rows):
    thread = base.base.thread
    with patch.object(thread,'ARMS',ARMS):
        output = base.STOCK_AGGREGATE(rows,ARMS,CONTROL.CHANNELS)
    for channel,group in output.items():
        for arm in ARMS:
            items = [x[arm] for x in rows if x['channel']==channel]
            stage = [i['stages_v69'] for i in items]
            group[arm].update(
                dispositions=Counter(i['disposition'] for i in stage),
                topups=sum(bool(i['portfolio']['credit']['granted']) for i in items),
                validation_p95_ms=IO.percentile([i['validate_wall_ms'] for i in stage]),
                caller_overhead_p95_ms=IO.percentile([i['caller_overhead_ms'] for i in stage]),
                ipc_p95_ms=IO.percentile([i['receipt_ms']-i['worker_ready_ms'] for i in stage
                                          if i['receipt_ms'] is not None]))
    return output


def calibration(path):
    archived = IO.read(path)
    cases = [r[ARMS[0]] for r in archived['rows']]
    accepted = [r['portfolio'] for r in cases if r['portfolio']['certified_ready_ms'] is not None]
    return dict(summary_sha256=IO.sha(path),certification_samples=len(accepted),
        native_validation_p95_ms=IO.percentile([p['certified_ready_ms']-p['received_ms'] for p in accepted]),
        outer_caller_p95_ms=IO.percentile([r['first_plan_ms']-r['portfolio']['decide_ms'] for r in cases]))


def run(args):
    caller,search = args.cores
    assert len(set(args.cores))==2 and set(args.cores).issubset(os.sched_getaffinity(0))
    lock,source = IO.read(args.lock),IO.read(args.prior/'summary.json')
    assert source['lock_sha256']==IO.sha(args.lock)
    anchors = {(r['geometry'],r['mode']):r['source']['anchor_sha256'] for r in source['rows']}
    jobs,pins = [],[]
    for case in lock['cases']:
        name = case['geometry']
        for mode in case['modes']:
            if args.focus and (name,mode) not in FOCUS:
                continue
            path = args.prior/'sources'/f'{name}_{mode}_anchor.json'
            digest = IO.sha(path)
            assert digest==anchors[name,mode]
            jobs.append((case,mode,lock['config'],IO.read(path)))
            pins.append(dict(geometry=name,mode=mode,anchor_sha256=digest))
    assert len(jobs)==(3 if args.focus else 72)
    cycles = args.focus_repetitions if args.focus else 1
    args.out.mkdir(parents=True)
    registration = args.out/'registration.json'
    files = (*CONTROL.FILES,'experiments/run_feasible_closed_v66.py','ravp/feasible_handover_v66.py',
             'ravp/fallback_portfolio_v67.py','experiments/run_fallback_portfolio_v67.py','ravp/fallback_process_v67.py',
             'experiments/run_fallback_process_v67.py','ravp/planner_recovery_resume_v19.py',
             'ravp/staged_fallback_v68.py','experiments/run_staged_fallback_v68.py','experiments/run_late_certification_v69.py')
    IO.write(registration,IO.clean(dict(schema='v69_late_certification_registration',arms=ARMS,
        anchors=pins,channels=CONTROL.CHANNELS,measured_only=True,candidate_cap=24,
        transport_ms=200,solver_clock=CONTROL.PAIRED.CLOCK,cores=dict(caller=caller,search=search),
        decision_policy={a:dict(receipt_gate_ms=e,certification_gate_ms=d) for a,(e,d) in POLICY.items()},
        native_certification=True,extension_wait_bound_ms=base.staged.WAIT_LIMIT_MS,
        focus_repetitions=cycles,historical_cases_diagnostic=args.focus,calibration=calibration(args.calibration),
        lock_sha256=IO.sha(args.lock),prior_sha256=IO.sha(args.prior/'summary.json'),
        start_utc=datetime.now(timezone.utc).isoformat(),source_sha256={f:IO.sha(ROOT/f) for f in files})))
    rows = []
    thread = base.base.thread
    for cycle in range(cycles):
        output = args.out/f'repeat_{cycle}' if args.focus else args.out
        output.mkdir(exist_ok=True)
        order = ARMS if cycle%2==0 else ARMS[::-1]
        with patch.multiple(thread,ARMS=ARMS,episode=episode,ThreadPoolExecutor=base.base.process_pool):
            group = thread.batch((jobs,order,CONTROL.CHANNELS,output,caller,search))
        for row in group:
            if args.focus:
                for arm in ARMS:
                    row[arm]['file'] = f'{output.name}/{row[arm]["file"]}'
            row['repeat'] = cycle
        rows.extend(group)
    assert len(rows)==len(jobs)*len(CONTROL.CHANNELS)*cycles
    summary = summarize(rows)
    IO.write(args.out/'summary.json',IO.clean(dict(schema='v69_late_certification_measured',summary=summary,
        registration_sha256=IO.sha(registration),rows=rows)))
    print(summary,flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    for field in ('lock','prior','out','calibration'):
        parser.add_argument(f'--{field}',type=Path,required=True)
    parser.add_argument('--focus',action='store_true')
    parser.add_argument('--focus-repetitions',type=int,default=3)
    parser.add_argument('--cores',nargs=2,type=int,default=(26,27))
    run(parser.parse_args())
