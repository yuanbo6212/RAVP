"""Cross first-release frames on the frozen policies and the frozen V65 starts."""
from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments import diagnose_release_crossover_v65 as prior, run_combined_v64 as control


IO = control.IO
RUNTIME = control.RUNTIME
COMPUTE = (100,120)
CHANNELS = control.CHANNELS


def observed_span(source):
    source = prior_initial_span(source)
    marker = '        release_t = (tick+actual_wait)*c.dt\n'
    assert source.count(marker)==1
    return source.replace(marker,'        observed_request_ms = (time.perf_counter()-started)*1000\n'+marker)


def observed_rebuild(source):
    source = prior_initial_rebuild(source)
    marker = '            planner_only_ms=caller_only_ms,compute_wall_used_ms=spent,extra_initial_ms=imposed_ms,\n'
    assert source.count(marker)==1
    return source.replace(marker,marker+'            observed_request_ms=observed_request_ms,\n')


prior_initial_span = prior.STOCK_STAGE_SPAN
prior_initial_rebuild = prior.STOCK_STAGE_REBUILD


def observed_crossover(compute):
    crossed = prior.crossed_runtime(compute)

    def build(sensor,planner):
        with patch.multiple(prior,STOCK_STAGE_SPAN=observed_span,STOCK_STAGE_REBUILD=observed_rebuild):
            return crossed(sensor,planner)
    return build


def evaluate(job):
    case,mode,cfg,anchor,out = job
    order = COMPUTE if (mode+case['mirror'])%2==0 else COMPUTE[::-1]
    records = {}
    keys = {}
    for value in order:
        location = out/f'fixed_{value}'
        with patch.object(RUNTIME,'live_runtime',observed_crossover(value)):
            rows = control.evaluate((case,mode,cfg,anchor,location))
        for row in rows:
            channel = row['channel']
            for arm in control.ARMS:
                data = row[arm]
                path = location/data['file']
                with gzip.open(path,'rt',encoding='utf8') as stream:
                    raw = json.load(stream)
                first,*later = IO.boundary.fresh(raw)
                assert first['compute_wall_used_ms']==value
                assert first['wait_steps']==(3 if value==100 else 4) and first['observed_request_ms']>0
                assert all(q['compute_wall_used_ms']>=100 for q in later)
                read = tuple(first[k] for k in RUNTIME.FIRST_INPUTS)
                if (channel,arm) in keys:
                    assert keys[channel,arm]==read
                else:
                    keys[channel,arm]=read
                data.update(first_plan_ms=first['observed_request_ms'],intervened_spent_ms=value,
                    first_release_wait_steps=first['wait_steps'], raw_external_total_ms=first['external_total_ms'],
                    all_plan_ms=[first['observed_request_ms'],*data['all_plan_ms'][1:]],
                    file=f'{location.name}/{data["file"]}')
        records[value] = rows
    return records


def summarize(rows):
    levels = {value:control.summarize(rows[value]) for value in COMPUTE}
    comparison = {}
    for channel in CHANNELS:
        early = {(r['geometry'],r['mode']):r for r in rows[100] if r['channel']==channel}
        late = {(r['geometry'],r['mode']):r for r in rows[120] if r['channel']==channel}
        assert early.keys()==late.keys()
        change = comparison[channel] = {}
        for arm in control.ARMS:
            pairs = [(early[k][arm],late[k][arm]) for k in early]
            change[arm] = {key:dict(late_wins=sum(b[key] and not a[key] for a,b in pairs),
                                   late_losses=sum(a[key] and not b[key] for a,b in pairs))
                           for key in ('success','first_confirmation_on_time','uninterrupted')}
    return levels,comparison


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ('lock','prior','out'):
        parser.add_argument(f'--{field}',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    lock,prior_receipt = IO.read(args.lock),IO.read(args.prior/'summary.json')
    assert prior_receipt['lock_sha256']==IO.sha(args.lock)
    anchors = {(r['geometry'],r['mode']):r['source']['anchor_sha256'] for r in prior_receipt['rows']}
    jobs,pins = [],[]
    for case in lock['cases']:
        for mode in case['modes']:
            name = case['geometry']
            source = args.prior/'sources'/f'{name}_{mode}_anchor.json'
            sha = IO.sha(source)
            assert sha==anchors[name,mode]
            pins.append(dict(geometry=name,mode=mode,anchor_sha256=sha))
            jobs.append((case,mode,lock['config'],IO.read(source),args.out))
    assert len(jobs)==72
    if args.smoke:
        jobs,pins = jobs[:1],pins[:1]
    for value in COMPUTE:
        (args.out/f'fixed_{value}').mkdir(parents=True)
    files = (*control.FILES,'experiments/diagnose_release_crossover_v65.py','experiments/run_timing_factorial_v66.py')
    registration = args.out/'registration.json'
    IO.write(registration,IO.clean(dict(schema='v66_first_release_factorial_registration',
        lock_sha256=IO.sha(args.lock),prior_sha256=IO.sha(args.prior/'summary.json'),anchors=pins,
        arms=control.ARMS,channels=CHANNELS,first_compute_ms=COMPUTE,later_compute='measured',candidate_cap=24,
        transport_ms=200,workers=args.workers,cpu_affinity=sorted(os.sched_getaffinity(0)),
        start_utc=datetime.now(timezone.utc).isoformat(),sources={p:IO.sha(ROOT/p) for p in files})))
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        episodes = list(executor.map(evaluate,jobs))
    rows = {tag:[row for batch in episodes for row in batch[tag]] for tag in COMPUTE}
    assert all(len(items)==len(jobs)*len(CHANNELS) for items in rows.values())
    levels,comparison = summarize(rows)
    target = args.out/'summary.json'
    IO.write(target,RUNTIME.json_keys(IO.clean(dict(schema='v66_first_release_factorial',
        registration_sha256=IO.sha(registration),forced_levels=levels,late_minus_early=comparison,rows=rows))))
    print(comparison,flush=True)


if __name__=='__main__':
    main()
