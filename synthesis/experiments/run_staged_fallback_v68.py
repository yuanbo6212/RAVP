"""Pair the frozen process portfolio with a single-search quota extension."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments import run_fallback_process_v67 as base
from ravp import staged_fallback_v68 as staged


IO,CONTROL,RUNTIME = base.IO,base.CONTROL,base.RUNTIME
ARMS = ('process_v67','staged_v68')
LOSS_OF_QUOTA = {('hard_6508',1),('hard_6509',1)}
DEADLINE_CASES = {('hard_6500',0),('hard_6507',0)}
SCORE = staged.native_scorer()
COORDINATE = staged.coordinator()
STOCK_AGGREGATE = base.thread.aggregate


def episode(case,mode,cfg,anchor,out,channel,arm,executor,worker_core):
    if arm==ARMS[0]:
        return base.episode(case,mode,cfg,anchor,out,channel,arm,executor,worker_core)
    with (patch.object(base,'ARMS',(ARMS[0],arm)),
          patch.object(base.process,'process_portfolio',COORDINATE),
          patch.object(staged.scoring._WorkLimitedPlanner,'decide',SCORE)):
        result,inputs = base.episode(case,mode,cfg,anchor,out,channel,arm,executor,worker_core)
    credit = result['portfolio']['credit']
    if credit['granted']:
        assert credit['granted']==7 and result['worker_completed']['charge']==0
        assert not result['worker_completed']['generated'] and result['selection']=='fallback'
        assert result['first_total_q']<=24 and credit['receipt_ms']<=staged.WAIT_LIMIT_MS
    else:
        assert result['portfolio']['fallback']['charge']<=17
    return result,inputs


def first_request(output,result):
    path = output/result['file']
    assert IO.sha(path)==result['sha256']
    with gzip.open(path,'rt',encoding='utf8') as stream:
        raw = json.load(stream)
    return IO.boundary.fresh(raw)[0]


def comparison(rows,out,prior):
    previous = IO.read(prior/'summary.json')
    known = {(r['geometry'],r['mode'],r['channel']):r for r in previous['rows']}
    reports = []
    for row in rows:
        key = row['geometry'],row['mode'],row['channel']
        if key not in known:
            continue
        old = known[key]
        assert old['actual_first_inputs']==IO.clean(row['actual_first_inputs'])
        x = first_request(prior,old['fallback_only_q24'])
        y = first_request(out,row[ARMS[1]])
        unit_keys = ('prefix_id','tail_id','stage','admitted')
        order = [[tuple(u[k] for k in unit_keys) for u in q['info']['candidate_work']['units']] for q in (x,y)]
        reports.append(dict(geometry=row['geometry'],mode=row['mode'],channel=row['channel'],
            credit=row[ARMS[1]]['portfolio']['credit'],v67_complete=row[ARMS[0]]['success'],
            v68_complete=row[ARMS[1]]['success'],q24_only_complete=old['fallback_only_q24']['success'],
            same_scored_order=order[0]==order[1],scored_counts=[len(o) for o in order],
            same_nominal_template=x['template_states']==y['template_states'],
            releases=[x['release_t'],y['release_t']]))
    return reports


def run(args):
    caller,search = args.cores
    assert len(set(args.cores))==2 and set(args.cores).issubset(os.sched_getaffinity(0))
    source,lock = IO.read(args.prior/'summary.json'),IO.read(args.lock)
    assert source['lock_sha256']==IO.sha(args.lock)
    expected = {(r['geometry'],r['mode']):r['source']['anchor_sha256'] for r in source['rows']}
    jobs,pins = [],[]
    for case in lock['cases']:
        name = case['geometry']
        for mode in case['modes']:
            if args.focus and (name,mode) not in LOSS_OF_QUOTA | DEADLINE_CASES:
                continue
            path = args.prior/'sources'/f'{name}_{mode}_anchor.json'
            sha = IO.sha(path)
            assert sha==expected[name,mode]
            jobs.append((case,mode,lock['config'],IO.read(path)))
            pins.append(dict(geometry=name,mode=mode,anchor_sha256=sha))
    assert len(jobs)==(4 if args.focus else 72)
    jobs.sort(key=lambda j:((j[0]['geometry'],j[1]) not in LOSS_OF_QUOTA,j[0]['geometry'],j[1]))
    args.out.mkdir(parents=True)
    registration = args.out/'registration.json'
    files = (*CONTROL.FILES,'experiments/run_feasible_closed_v66.py','ravp/feasible_handover_v66.py',
             'ravp/fallback_portfolio_v67.py','experiments/run_fallback_portfolio_v67.py','ravp/fallback_process_v67.py',
             'experiments/run_fallback_process_v67.py','ravp/planner_recovery_resume_v19.py',
             'ravp/staged_fallback_v68.py','experiments/run_staged_fallback_v68.py')
    IO.write(registration,IO.clean(dict(schema='v68_staged_fallback_registration',candidate_cap=24,
        initial_fallback_cap=17,extension_wait_bound_ms=staged.WAIT_LIMIT_MS,anchors=pins,arms=ARMS,
        channels=CONTROL.CHANNELS,cpu_allocation=dict(caller=caller,search=search),
        batch_schedule='alternating arms on the same separate resident worker and caller cores',
        solver_clock=CONTROL.PAIRED.CLOCK,lock_sha256=IO.sha(args.lock),prior_sha256=IO.sha(args.prior/'summary.json'),
        q24_only_sha256=IO.sha(args.q24/'summary.json') if args.q24 else None,
        start_utc=datetime.now(timezone.utc).isoformat(),source_sha256={f:IO.sha(ROOT/f) for f in files})))
    with patch.multiple(base.thread,ARMS=ARMS,episode=episode,ThreadPoolExecutor=base.process_pool):
        rows = base.thread.batch((jobs,ARMS,CONTROL.CHANNELS,args.out,caller,search))
        summary = STOCK_AGGREGATE(rows,ARMS,CONTROL.CHANNELS)
    for channel,metrics in summary.items():
        trials = [r[ARMS[1]] for r in rows if r['channel']==channel]
        credits = [r['portfolio']['credit'] for r in trials]
        metrics[ARMS[1]].update(extended=sum(c['granted']>0 for c in credits),
            extension_reasons=Counter(c['reason'] for c in credits),
            receipt_given_extension_p95_ms=IO.percentile([c['receipt_ms'] for c in credits if c['granted']]),
            fallback_q24=sum(r['portfolio']['fallback']['charge']==24 for r in trials))
    q24 = comparison(rows,args.out,args.q24) if args.q24 else []
    IO.write(args.out/'summary.json',IO.clean(dict(schema='v68_staged_fallback_measured',summary=summary,
        registration_sha256=IO.sha(registration),q24_only_checks=q24,rows=rows)))
    print(summary,flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('lock','prior','out'):
        parser.add_argument(f'--{key}',type=Path,required=True)
    parser.add_argument('--q24',type=Path)
    parser.add_argument('--focus',action='store_true')
    parser.add_argument('--cores',nargs=2,type=int,default=(26,27))
    run(parser.parse_args())
