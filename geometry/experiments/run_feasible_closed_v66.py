"""Evaluate the feasibility-first builder at measured and controlled first release."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from math import isclose
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments import run_combined_v64 as control
from experiments import run_timing_factorial_v66 as clocked
from experiments.run_first_timing_v64 import optimized_motion
from ravp import fast_convex_v44, feasible_handover_v66


IO = control.IO
RUNTIME = control.RUNTIME
ARMS = ('combined_v64', 'feasible_v66')
NATIVE_RUNTIME = RUNTIME.live_runtime
ALL_TIMINGS = {'measured':None,'fixed_100':100,'fixed_120':120}


def planner_class():
    pinned = control.history.with_release_history(control.shared_yaw_v64.with_shared_yaw(RUNTIME.planner_type(True)))

    class SearchLogged(pinned):
        def decide(self,*args,**kwargs):
            self._v66_first_search = None
            result,info = super().decide(*args,**kwargs)
            if self._v66_first_search is not None:
                info['v66_first_search'] = self._v66_first_search
            return result,info

    return SearchLogged


def inspect(arm,raw,requests,config,ledger,lp):
    q = requests[0]
    proof = q['info']['early_window'].get('corridor',{})
    data = q['info'].get('v66_first_search') or {}
    turn = next((req for req in requests if 'traffic_turn' in req['info']),None)
    note = {} if turn is None else turn['info']['traffic_turn']
    if arm==ARMS[1]:
        limits = feasible_handover_v66.Limits()
        assert lp['calls']<=limits.max_lp and data.get('lp',0)==lp['calls']
        assert data.get('recipes',0)<=limits.max_recipes and data.get('banks',0)<=limits.banks
    else:
        assert lp['calls']<=1
    return dict(control.history.audit_shared(raw,requests,config['dt']),
        first_lp_calls=lp['calls'],first_lp_solved=lp['solved'],first_candidate=bool(proof.get('single_span')),
        joint_first=proof.get('v63_joint_completion',False),first_solver_ms=proof.get('solver_ms'),
        first_search=data,search_recipes=data.get('recipes',0),search_banks=data.get('banks',0),
        search_wall_ms=data.get('wall_ms'),search_outcome=data.get('status','inactive'),
        wing_first_issued=False,alternate_attempts=ledger['alternate_attempt'],
        alternate_feasible=ledger['alternate_lp_feasible'],
        second_plan_ms=requests[1]['external_total_ms'] if len(requests)>1 else None,
        turn_plan_ms=note.get('turn_wall_ms'),turn_release_s=turn['release_t'] if turn is not None else None,
        turn_too_late=note.get('reason')=='missed_turn_release_span')


def evaluate(job):
    case,mode,config,anchor,out,timings,channels = job
    name,world = case['geometry'],case['world']
    standard = IO.guide.adaptive(IO.stages.direct,IO.guide.compiler())
    planner = planner_class()
    timing_order = timings if (mode+case['mirror'])%2==0 else timings[::-1]
    rows = []
    reference = {}
    for timing in timing_order:
        outdir = out/timing
        forced = ALL_TIMINGS[timing]
        runtime = NATIVE_RUNTIME if forced is None else clocked.observed_crossover(forced)
        for index,channel in enumerate(channels):
            row = dict(geometry=name,mode=mode,group=case['group'],channel=channel,timing=timing,
                       input_sha256=anchor['input_sha256'])
            order = ARMS if (mode+case['mirror']+index+int(forced is not None))%2==0 else ARMS[::-1]
            for arm in order:
                ledger,lp = Counter(),Counter()
                compiler = control.PAIRED.cached_compiler(standard,ledger)
                sensor = IO.boundary.Sensor(IO.boundary.CHANNELS[channel])
                engine = runtime(sensor,planner)
                source = control.wing_builder if arm==ARMS[0] else feasible_handover_v66.build_corridor
                solve_original = fast_convex_v44.Program.solve

                def record_solve(program,*args,**kwargs):
                    lp['calls'] += 1
                    result = solve_original(program,*args,**kwargs)
                    lp['solved'] += result is not None
                    return result

                def builder(*args):
                    with patch.object(fast_convex_v44.Program,'solve',record_solve):
                        return source(*args)

                with (optimized_motion(),patch.object(IO.stages,'direct',compiler),
                      patch.object(IO.roster.old.runtime,'resume_episode',engine)):
                    raw = IO.clean(IO.roster.old.execute(builder,world,config,anchor))
                audited = RUNTIME.audit(raw,config,world,anchor,sensor)
                requests = IO.boundary.fresh(raw)
                first = requests[0]
                request_input = tuple(first[k] for k in RUNTIME.FIRST_INPUTS)
                if channel in reference:
                    assert reference[channel]==request_input
                else:
                    reference[channel] = request_input
                details = inspect(arm,raw,requests,config,ledger,lp)
                if forced is not None:
                    assert first['compute_wall_used_ms']==forced
                    assert isclose(first['release_t'],1.1 if forced==100 else 1.2)
                    assert first['observed_request_ms']>0
                    audited.update(first_plan_ms=first['observed_request_ms'],
                        all_plan_ms=[first['observed_request_ms'],*audited['all_plan_ms'][1:]])
                raw['sensor_delivery'] = IO.clean(sensor.log)
                receipt = IO.store(outdir/f'{name}_{mode}_{channel}_{arm}.json.gz',RUNTIME.json_keys(raw))
                receipt['file'] = f'{outdir.name}/{receipt["file"]}'
                row[arm] = dict(audited,**details,**receipt,
                    alternate_installed=bool(audited['staged'] and ledger['alternate_lp_feasible']))
            IO.write(outdir/f'{name}_{mode}_{channel}_paired.json',IO.clean(row))
            rows.append(row)
    print(name,mode,[(r['timing'],r['channel'],tuple(r[a]['success'] for a in ARMS),
                     r[ARMS[1]]['search_outcome']) for r in rows],flush=True)
    return rows


def summarize(rows, channels):
    with patch.multiple(control,ARMS=ARMS,CHANNELS=channels),patch.object(control.full,'CHANNELS',channels):
        stats = control.summarize(rows)
    for channel,summary in stats.items():
        selected = [r[ARMS[1]] for r in rows if r['channel']==channel]
        summary[ARMS[1]].update(recipes_p95=IO.percentile([v['search_recipes'] for v in selected]),
            recipes_total=sum(v['search_recipes'] for v in selected),banks_total=sum(v['search_banks'] for v in selected),
            search_wall_p95_ms=IO.percentile([v['search_wall_ms'] for v in selected]),
            search_status=Counter(v['search_outcome'] for v in selected),
            screen_reasons=dict(sum((Counter(v['first_search'].get('screens',{})) for v in selected),Counter())))
    return stats


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('lock','prior','out'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    parser.add_argument('--timings',nargs='+',choices=tuple(ALL_TIMINGS),default=('measured','fixed_100'))
    parser.add_argument('--channels',nargs='+',choices=control.CHANNELS,default=control.CHANNELS)
    parser.add_argument('--case',nargs='+')
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    timings,channels = tuple(args.timings),tuple(args.channels)
    lock,prior = IO.read(args.lock),IO.read(args.prior/'summary.json')
    assert prior['lock_sha256']==IO.sha(args.lock)
    anchors = {(r['geometry'],r['mode']):r['source']['anchor_sha256'] if 'source' in r else r['anchor_sha256']
               for r in prior['rows'] if r.get('channel','archived_exact')=='archived_exact'}
    jobs,pins = [],[]
    for case in lock['cases']:
        name = case['geometry']
        if args.case and name not in args.case:
            continue
        for mode in case['modes']:
            source = args.prior/'sources'/f'{name}_{mode}_anchor.json'
            sha = IO.sha(source)
            assert sha==anchors[name,mode]
            pins.append(dict(geometry=name,mode=mode,anchor_sha256=sha))
            jobs.append((case,mode,lock['config'],IO.read(source),args.out,timings,channels))
    assert jobs and (not args.case or set(args.case)=={p['geometry'] for p in pins})
    for timing in timings:
        (args.out/timing).mkdir(parents=True)
    registry = args.out/'registration.json'
    files = (*control.FILES,'experiments/diagnose_release_crossover_v65.py','experiments/run_timing_factorial_v66.py',
             'experiments/run_feasible_closed_v66.py','ravp/feasible_handover_v66.py')
    IO.write(registry,IO.clean(dict(schema='v66_feasibility_closed_registration',arms=ARMS,
        timings=timings,channels=channels,anchors=pins,candidate_cap=24,clock=control.PAIRED.CLOCK,
        lock_sha256=IO.sha(args.lock),prior_sha256=IO.sha(args.prior/'summary.json'),
        cpu_affinity=sorted(os.sched_getaffinity(0)),workers=args.workers,start_utc=datetime.now(timezone.utc).isoformat(),
        sources={name:IO.sha(ROOT/name) for name in files})))
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        rows = [r for batch in executor.map(evaluate,jobs) for r in batch]
    assert len(rows)==len(jobs)*len(timings)*len(channels)
    figures = {t:summarize([r for r in rows if r['timing']==t],channels) for t in timings}
    IO.write(args.out/'summary.json',IO.clean(dict(schema='v66_feasibility_closed',summary=figures,
         registration_sha256=IO.sha(registry),rows=rows)))
    print(figures,flush=True)


if __name__=='__main__':
    main()
