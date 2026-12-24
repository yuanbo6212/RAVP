"""Run native visibility controls on the V65 frozen starts with the V64 clock and sensor."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from itertools import permutations
import json
from math import ceil, isclose
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments import run_integrated_v62 as runtime
from experiments import run_staggered_transfer_v59 as dense
from ravp import phase_single_v60, reactive_reacquisition_v61


IO = runtime.previous
CHANNELS = runtime.CHANNELS
MODELS = {'phase_single_q24':phase_single_v60.Planner, 'dense_q24':dense.DensePlanner,
          'reactive_dense_q24':reactive_reacquisition_v61.Planner}
METHODS = dict(phase_single_q24='V60 phase completion and one retained nominal path',
               dense_q24='V19 Q24 visibility and single nominal path, finite dense65 connector on forecast risk',
               reactive_dense_q24='V61 same phase controller, dense65 connector enabled only at observed Tracking.lost')
SOURCE_FILES = ('experiments/run_heldout_baselines_v65.py', 'experiments/run_integrated_v62.py',
    'experiments/run_branch_transfer_v61.py', 'experiments/replay_branch_observations_v59.py',
    'experiments/run_staggered_transfer_v59.py', 'experiments/replay_staggered_policy_v58.py',
    'ravp/phase_single_v60.py', 'ravp/reactive_reacquisition_v61.py', 'ravp/planner_recovery_resume_v19.py',
    'ravp/planner_window_v14.py', 'ravp/flow_candidates_v6.py', 'ravp/planner_connector_v18.py',
    'ravp/window_connector_v15.py', 'ravp/window_connector_v17.py', 'ravp/execution_recovery_resume_v21.py')


def adapter(base):
    class VisibilityController(base):
        _early_contract = None

        def __init__(self,world,cfg,*,connector,work_quota):
            super().__init__(world,cfg,connector='dense',work_quota=work_quota)

        def onboard_select(self,decision,state,mask,status):
            return decision['template_states'],None,None

    return VisibilityController


def no_structured_span(*args):
    """A one-path controller has no transferable structured span on overrun."""
    return None,dict(attempts=[],used=False,reason='single_path_has_no_structured_span')


def input_digest(request):
    data = {field:request[field] for field in runtime.FIRST_INPUTS}
    return sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode('utf8')).hexdigest()


def capture(raw, config, world, anchor, sensor, arm):
    audit = IO.check_unstaged(raw,config,world,anchor,sensor)
    dt = config['dt']
    requests = IO.boundary.fresh(raw)
    assert requests and raw['sensors'][:len(anchor['prefix_sensors'])]==anchor['prefix_sensors']
    assert raw['decisions'][:raw['resume']['inherited_requests']]==anchor['prefix_decisions']
    assert isclose(requests[0]['t'],.8)
    states = np.asarray([world['initial'],*[frame['state'] for frame in raw['sensors']]])
    attempts,choices = [],[]
    for req in requests:
        start = round(req['t']/dt)
        assert (req['transport_ms'],req['modeled_compute_ms'],req['reserved_steps'])==(200,100,3)
        assert req['wait_steps']==ceil((200+max(100.,req['external_total_ms']))/(1000*dt)-1.e-10)
        assert isclose(req['release_t'],(start+req['wait_steps'])*dt)
        observed = min(req['wait_steps']+1,len(states)-start)
        np.testing.assert_allclose(states[start:start+observed],req['waiting_states'][:observed],rtol=0.,atol=1.e-8)
        assert 'onboard_release' not in req and not req['info'].get('early_window',{}).get('issued')
        info = req['info']
        policy = info.get('evaluated_policy')
        if policy:
            branch, = policy['branches']
            assert branch['mask']==policy['root_mask']==req['mask']
        if not info:
            continue
        connector = info['connector']
        if arm=='phase_single_q24':
            assert info['single_visibility']['horizon_s']==6. and not connector['attempted']
        if arm=='reactive_dense_q24':
            assert connector['enabled_after_measured_loss']==req['tracking']['lost']
            assert not connector['attempted'] or req['tracking']['lost']
        if connector['attempted']:
            attempts.append(req['t'])
        if connector['selected']:
            assert connector['attempted']
            choices.append(req['t'])
    lost = [f['t'] for f in raw['sensors'] if f['tracking']['loss_trigger']==f['t']]
    events = raw['recovery_events']
    first = events[0] if events else None
    on_time = not lost or (first is not None and isclose(first['trigger'],lost[0],abs_tol=1.e-8)
                           and first['recovered_at']<=first['deadline']+1.e-8)
    timings = [req['external_total_ms'] for req in requests]
    return dict(audit,success=raw['metrics']['mission_success'],first_confirmation_on_time=bool(on_time),
                first_loss=bool(lost),secondary=len(lost)>1,uninterrupted=not lost,
                longest_miss_s=IO.censored_misses(raw,config),first_confirm_delay_s=first['recovery_time_s'] if first else None,
                first_confirm_s=first['recovered_at'] if first else None,first_plan_ms=timings[0],
                second_plan_ms=timings[1] if len(timings)>1 else None,all_plan_ms=timings,
                first_release_s=requests[0]['release_t'],injections=sum(row['actual_false_negative'] for row in sensor.log),
                connector_attempts=attempts,connector_selections=choices,
                first_input_sha256=input_digest(requests[0]))


def evaluate(job):
    case,mode,config,anchor,out,arms,channels = job
    name,world = case['geometry'],case['world']
    orders = tuple(permutations(arms))
    rows = []
    for index,channel in enumerate(channels):
        row = dict(geometry=name,mode=mode,group=case['group'],channel=channel,input_sha256=anchor['input_sha256'])
        order = orders[(mode+3*(case['mirror']>0)+index)%len(orders)]
        for arm in order:
            sensor = IO.boundary.Sensor(IO.boundary.CHANNELS[channel])
            live = runtime.live_runtime(sensor,adapter(MODELS[arm]))
            assert 'PREPARE_SPAN' in live.__globals__
            live.__globals__['PREPARE_SPAN'] = no_structured_span
            with patch.object(IO.roster.old.runtime,'resume_episode',live):
                raw = IO.clean(IO.roster.old.execute(None,world,config,anchor))
            details = capture(raw,config,world,anchor,sensor,arm)
            raw['sensor_delivery'] = IO.clean(sensor.log)
            receipt = IO.store(out/f'{name}_{mode}_{channel}_{arm}.json.gz',runtime.json_keys(raw))
            row[arm] = dict(details,**receipt)
        assert len({row[arm]['first_input_sha256'] for arm in arms})==1
        rows.append(row)
        IO.write(out/f'{name}_{mode}_{channel}_paired.json',IO.clean(row))
    print(name,mode,[(r['channel'],[(a,r[a]['success'],r[a]['peak_q']) for a in arms]) for r in rows],flush=True)
    return rows


def summarize(rows,arms,channels):
    figures = {}
    counts = ('success','first_confirmation_on_time','first_loss','secondary','uninterrupted','injections')
    for channel in channels:
        figures[channel] = {}
        for arm in arms:
            samples = [r[arm] for r in rows if r['channel']==channel]
            calls = [t for r in samples for t in r['all_plan_ms']]
            figures[channel][arm] = dict(tasks=len(samples),**{k:sum(r[k] for r in samples) for k in counts},
                peak_q=max(r['peak_q'] for r in samples),physical_failures=sum(bool(r['physical_failure']) for r in samples),
                cubic_failures=sum(len(r['cubic_failures']) for r in samples),all_plan_count=len(calls),
                all_plan_p95_ms=IO.percentile(calls),all_over_100=sum(t>100. for t in calls),
                first_over_100=sum(r['first_plan_ms']>100. for r in samples),
                first_plan_p95_ms=IO.percentile([r['first_plan_ms'] for r in samples]),
                second_plan_p95_ms=IO.percentile([r['second_plan_ms'] for r in samples]),
                first_confirm_delay_p95_s=IO.percentile([r['first_confirm_delay_s'] for r in samples]),
                longest_miss_p95_s=IO.percentile([r['longest_miss_s'] for r in samples]),
                connector_attempts=sum(len(r['connector_attempts']) for r in samples),
                connector_selections=sum(len(r['connector_selections']) for r in samples),
                first_releases=Counter(f"{r['first_release_s']:.1f}" for r in samples))
    return figures


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ('lock','prior','out'):
        parser.add_argument(f'--{arg}',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--arms',nargs='+',choices=tuple(MODELS),default=tuple(MODELS))
    parser.add_argument('--channels',nargs='+',choices=CHANNELS,default=CHANNELS)
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    arms,channels = tuple(args.arms),tuple(args.channels)
    assert len(set(arms))==len(arms) and len(set(channels))==len(channels)
    lock,starts = IO.read(args.lock),IO.read(args.prior/'summary.json')
    assert starts['lock_sha256']==IO.sha(args.lock) and lock['config']['horizon_s']==6.
    anchors = {(r['geometry'],r['mode']):r['source']['anchor_sha256'] for r in starts['rows'] if r['channel']=='archived_exact'}
    jobs,pins = [],[]
    for case in lock['cases']:
        name = case['geometry']
        for mode in case['modes']:
            source = args.prior/'sources'/f'{name}_{mode}_anchor.json'
            assert IO.sha(source)==anchors[name,mode]
            anchor = IO.read(source)
            assert anchor['anchor_t']==.8 and anchor['source_mode']==mode
            pins.append(dict(geometry=name,mode=mode,anchor_sha256=anchors[name,mode]))
            jobs.append((case,mode,lock['config'],anchor,args.out,arms,channels))
    assert len(jobs)==72
    if args.smoke:
        jobs,pins = jobs[:1],pins[:1]
    args.out.mkdir(parents=True)
    registry = args.out/'registration.json'
    IO.write(registry,IO.clean(dict(schema='v65_native_baselines_registration', lock_sha256=IO.sha(args.lock),
        prior_sha256=IO.sha(args.prior/'summary.json'),anchors=pins,arms=arms,channels=channels,
        controllers={a:METHODS[a] for a in arms},candidate_cap=24,nominal_horizon_s=6.,matched_sensor=True,
        start_utc=datetime.now(timezone.utc).isoformat(),worker_count=args.workers,
        cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
        solver_clock='200 ms + max(100 ms, measured caller time), quantized to 0.1 s',
        source_sha256={name:IO.sha(ROOT/name) for name in SOURCE_FILES})))
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        rows = [row for batch in executor.map(evaluate,jobs) for row in batch]
    assert len(rows)==len(jobs)*len(channels)
    figures = summarize(rows,arms,channels)
    IO.write(args.out/'summary.json',IO.clean(dict(schema='v65_native_baselines',summary=figures,
             registration_sha256=IO.sha(registry),rows=rows)))
    print(figures,flush=True)


if __name__=='__main__':
    main()
