"""Pair the pinned shared-yaw planner with the combined V64 planner."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import run_integrated_full_v63 as full, run_release_history_yaw_v64 as history
from experiments import run_shared_yaw_v64 as shared
from experiments.run_first_timing_v64 import optimized_motion
from experiments.run_wing_connection_v64 import wing_builder
from ravp import fast_convex_v44, shared_yaw_v64


PAIRED = full.paired
IO = full.IO
RUNTIME = full.CONTINUOUS
ARMS = ('shared_yaw_v64', 'combined_v64')
CHANNELS = full.CHANNELS
FILES = tuple(sorted(set((*PAIRED.FILES, *shared.FILES, 'experiments/run_combined_v64.py',
    'experiments/run_wing_connection_v64.py', 'experiments/run_release_history_yaw_v64.py',
    'ravp/shared_yaw_release_history_v64.py', 'experiments/run_first_timing_v64.py',
    'ravp/first_timing_v64.py', 'experiments/run_first_suffix_v63.py'))))
LONG_WING = 'vehicle_early_long_wing'


def evaluate(job):
    case, mode, config, anchor, output = job
    name,world = case['geometry'],case['world']
    standard = IO.guide.adaptive(IO.stages.direct,IO.guide.compiler())
    stock = shared_yaw_v64.with_shared_yaw(RUNTIME.planner_type(True))
    controllers = (stock, history.with_release_history(stock))
    rows = []
    for index,channel in enumerate(CHANNELS):
        row = dict(geometry=name,mode=mode,group=case['group'],channel=channel,
                   input_sha256=anchor['input_sha256'])
        order = (0,1) if (mode+case['mirror']+index)%2==0 else (1,0)
        inputs = []
        for position in order:
            arm = ARMS[position]
            second_calls = Counter()
            first_calls = Counter()
            compiler = PAIRED.cached_compiler(standard,second_calls)
            sensor = IO.boundary.Sensor(IO.boundary.CHANNELS[channel])
            runtime = RUNTIME.live_runtime(sensor,controllers[position])
            source = (full.build_first,wing_builder)[position]
            native_solve = fast_convex_v44.Program.solve

            def record_solve(program,*args,**kwargs):
                first_calls['calls'] += 1
                candidate = native_solve(program,*args,**kwargs)
                first_calls['returned'] += candidate is not None
                return candidate

            def builder(*args):
                with patch.object(fast_convex_v44.Program,'solve',record_solve):
                    return source(*args)

            motion = optimized_motion() if position else nullcontext()
            with (motion, patch.object(IO.roster.old.runtime,'resume_episode',runtime),
                  patch.object(IO.stages,'direct',compiler)):
                raw = IO.clean(IO.roster.old.execute(builder,world,config,anchor))
            outcome = RUNTIME.audit(raw,config,world,anchor,sensor)
            requests = IO.boundary.fresh(raw)
            first = requests[0]
            inputs.append(tuple(first[key] for key in RUNTIME.FIRST_INPUTS))
            audited = history.audit_shared(raw,requests,config['dt'])
            proof = first['info']['early_window'].get('corridor',{})
            turn = next((q for q in requests if 'traffic_turn' in q['info']),None)
            note = {} if turn is None else turn['info']['traffic_turn']
            raw['sensor_delivery'] = IO.clean(sensor.log)
            receipt = IO.store(output/f'{name}_{mode}_{channel}_{arm}.json.gz',RUNTIME.json_keys(raw))
            row[arm] = dict(outcome,**audited,**receipt,
                first_lp_calls=first_calls['calls'],first_lp_solved=first_calls['returned'],
                first_candidate=proof.get('v63_first_candidate',False),
                joint_first=proof.get('v63_joint_completion',False),first_solver_ms=proof.get('solver_ms'),
                wing_first_issued=bool(case['group']==LONG_WING and proof.get('wing_recipe_option')
                                       and outcome['first_issued']),
                alternate_attempts=second_calls['alternate_attempt'],
                alternate_feasible=second_calls['alternate_lp_feasible'],
                alternate_installed=bool(outcome['staged'] and second_calls['alternate_lp_feasible']),
                second_plan_ms=requests[1]['external_total_ms'] if len(requests)>1 else None,
                turn_plan_ms=note.get('turn_wall_ms'),turn_release_s=turn['release_t'] if turn else None,
                turn_too_late=note.get('reason')=='missed_turn_release_span')
            assert first_calls['calls'] <= 1
        assert inputs[0]==inputs[1]
        rows.append(row)
        IO.write(output/f'{name}_{mode}_{channel}_paired.json',IO.clean(row))
    print(name,mode,[(r['channel'],[(r[a]['success'],r[a]['first_lp_calls'],r[a]['shared_yaw_issued'],
                                      r[a]['checked_release_history']) for a in ARMS]) for r in rows],flush=True)
    return rows


def summarize(rows):
    with patch.multiple(PAIRED,ARMS=ARMS,CHANNELS=CHANNELS),patch.object(full,'ARMS',ARMS):
        result = full.summarize(rows)
    counts = ('first_confirmation_on_time','first_loss','shared_yaw_generated','shared_yaw_issued',
              'checked_release_history','first_lp_calls','first_lp_solved','wing_first_issued')
    for channel,group in result.items():
        cases = [r for r in rows if r['channel']==channel]
        for arm in ARMS:
            items = [r[arm] for r in cases]
            group[arm].update({key:sum(v[key] for v in items) for key in counts})
            group[arm].update(first_over_100=sum(v['first_plan_ms']>100. for v in items),
                second_over_100=sum(v['second_plan_ms'] is not None and v['second_plan_ms']>100. for v in items),
                all_over_100=sum(t>100. for v in items for t in v['all_plan_ms']),
                all_plan_count=sum(len(v['all_plan_ms']) for v in items),
                checked_release_p95_ms=IO.percentile([t for v in items for t in v['checked_release_ms']]))
        group['paired']['first_on_time_wins'] = sum(r[ARMS[1]]['first_confirmation_on_time'] and
                                                    not r[ARMS[0]]['first_confirmation_on_time'] for r in cases)
        group['paired']['first_on_time_reversals'] = sum(r[ARMS[0]]['first_confirmation_on_time'] and
                                                         not r[ARMS[1]]['first_confirmation_on_time'] for r in cases)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--lock',type=Path,required=True)
    parser.add_argument('--prior',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    lock = IO.read(args.lock)
    prior = IO.read(args.prior/'summary.json')
    assert prior['lock_sha256']==IO.sha(args.lock)
    assert all(IO.sha(ROOT/p)==value for p,value in lock['sources'].items())
    anchors = {(r['geometry'],r['mode']):r['source']['anchor_sha256'] for r in prior['rows']
               if r['channel']=='archived_exact'}
    args.out.mkdir(parents=True)
    jobs,pins = [],[]
    for case in sorted(lock['cases'],key=lambda r:(r['group']!=LONG_WING,r['geometry'])):
        name = case['geometry']
        for mode in sorted(case['modes'],key=lambda m:(m not in (4,5),m)):
            source = args.prior/'sources'/f'{name}_{mode}_anchor.json'
            sha = anchors[name,mode]
            assert IO.sha(source)==sha
            pins.append(dict(geometry=name,mode=mode,anchor_sha256=sha))
            jobs.append((case,mode,lock['config'],IO.read(source),args.out))
    assert len(jobs)==72
    registration = args.out/'registration.json'
    IO.write(registration,IO.clean(dict(schema='v64_combined_paired_registration',
        lock_sha256=IO.sha(args.lock),prior_sha256=IO.sha(args.prior/'summary.json'),anchors=pins,
        arms=ARMS,channels=CHANNELS,solver_clock=PAIRED.CLOCK,candidate_cap=24,
        development_layouts=True,source_sha256={name:IO.sha(ROOT/name) for name in FILES})))
    with ProcessPoolExecutor(max_workers=3) as executor:
        rows = [row for batch in executor.map(evaluate,jobs) for row in batch]
    result = summarize(rows)
    by_group = {g:summarize([r for r in rows if r['group']==g]) for g in sorted({r['group'] for r in rows})}
    IO.write(args.out/'summary.json',IO.clean(dict(schema='v64_combined_paired',summary=result,
        groups=by_group,registration_sha256=IO.sha(registration),rows=rows)))
    print(result,flush=True)


if __name__=='__main__':
    main()
