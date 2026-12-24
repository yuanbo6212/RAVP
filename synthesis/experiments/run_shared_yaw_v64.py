"""Compare the V63 full integration with one shared-yaw candidate per release."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import run_integrated_full_v63 as integrated
from ravp import shared_yaw_v64


IO = integrated.IO
CONTINUOUS = integrated.CONTINUOUS
ARMS = ('full_v63', 'shared_yaw_v64')
FOCUS = {6106, 6107, 6110, 6111}
FILES = ('experiments/run_shared_yaw_v64.py', 'ravp/shared_yaw_v64.py',
         'experiments/run_integrated_full_v63.py', 'experiments/run_integrated_v62.py',
         'experiments/contact_cache_v62.py', 'ravp/first_suffix_v63.py')


def audit_shared(raw, requests, dt):
    states = raw['sensors']
    generated = 0
    commands = []
    for q in requests:
        event = q.get('onboard_release', {})
        trace = q['info'].get('shared_yaw_precheck')
        charge = q['info'].get('candidate_work', {}).get('shared_yaw_charge', 0)
        assert charge == int(trace is not None)
        generated += charge
        if not event.get('shared_yaw_v64'):
            continue
        assert trace['eligible'] and trace['source_row'] == event['source_row']
        assert q['release_mask'] == event['release_support'] == shared_yaw_v64.PAIR_MASK
        assert trace['request_mask'] == q['mask'] and q['mask'] & q['release_mask'] == q['release_mask']
        release_tick = round(q['release_t']/dt)
        assert trace['cut_tick'] == release_tick and states[release_tick-1]['mask_after'] == q['release_mask']
        np.testing.assert_allclose(q['execution_states'][:len(event['path'])], event['path'], rtol=0., atol=1.e-8)
        commands.append(dict(request_s=q['t'], release_s=q['release_t'], elapsed_ms=q['external_total_ms']))
    assert generated <= 1 and len(commands) <= generated
    lost = [s['t'] for s in states if s['tracking']['loss_trigger']==s['t']]
    events = raw['recovery_events']
    first = events[0] if events else None
    on_time = not lost or (first is not None and abs(first['trigger']-lost[0]) < 1.e-8
                           and first['recovered_at'] <= first['deadline']+1.e-8)
    return dict(shared_yaw_generated=generated, shared_yaw_issued=len(commands), shared_yaw_commands=commands,
                first_confirmation_on_time=bool(on_time), first_loss=bool(lost),
                first_recovery_deadline_s=first['deadline'] if first is not None else None)


def evaluate(job):
    case, mode, cfg, anchor, output, channels = job
    name, meta = case['geometry'], case['world']
    standard = IO.guide.adaptive(IO.stages.direct, IO.guide.compiler())
    planner = CONTINUOUS.planner_type(True)
    controllers = (planner, shared_yaw_v64.with_shared_yaw(planner))
    rows = []
    for index, channel in enumerate(channels):
        row = dict(geometry=name, mode=mode, group=case['group'], channel=channel,
                   input_sha256=anchor['input_sha256'])
        inputs = []
        order = (0, 1) if (mode+index+case['mirror']) % 2 == 0 else (1, 0)
        for position in order:
            arm = ARMS[position]
            compiler = integrated.paired.cached_compiler(standard, Counter())
            sensor = IO.boundary.Sensor(IO.boundary.CHANNELS[channel])
            live = CONTINUOUS.live_runtime(sensor, controllers[position])
            with patch.object(IO.roster.old.runtime, 'resume_episode', live), patch.object(IO.stages, 'direct', compiler):
                raw = IO.clean(IO.roster.old.execute(integrated.build_first, meta, cfg, anchor))
            outcome = CONTINUOUS.audit(raw, cfg, meta, anchor, sensor)
            requests = IO.boundary.fresh(raw)
            inputs.append(tuple(requests[0][k] for k in CONTINUOUS.FIRST_INPUTS))
            added = audit_shared(raw, requests, cfg['dt'])
            raw['sensor_delivery'] = IO.clean(sensor.log)
            receipt = IO.store(output/f'{name}_{mode}_{channel}_{arm}.json.gz', CONTINUOUS.json_keys(raw))
            row[arm] = dict(outcome, **added, **receipt)
        assert inputs[0] == inputs[1]
        IO.write(output/f'{name}_{mode}_{channel}_paired.json', IO.clean(row))
        rows.append(row)
    print(name, mode, [(r['channel'], [(r[a]['success'], r[a]['shared_yaw_issued']) for a in ARMS])
                       for r in rows], flush=True)
    return rows


def summarize(rows, channels):
    result = {}
    keys = ('success', 'first_confirmation_on_time', 'first_loss', 'secondary', 'uninterrupted',
            'shared_yaw_generated', 'shared_yaw_issued')
    for channel in channels:
        batch = [r for r in rows if r['channel']==channel]
        if not batch:
            continue
        summaries = {}
        for arm in ARMS:
            values = [r[arm] for r in batch]
            summaries[arm] = dict(tasks=len(values), **{k:sum(v[k] for v in values) for k in keys},
                first_plan_p95_ms=IO.percentile([v['first_plan_ms'] for v in values]),
                all_plan_p95_ms=IO.percentile([ms for v in values for ms in v['all_plan_ms']]),
                shared_yaw_release_plan_p95_ms=IO.percentile([q['elapsed_ms'] for v in values for q in v['shared_yaw_commands']]),
                confirm_delay_p95_s=IO.percentile([v['first_confirm_delay_s'] for v in values]),
                longest_miss_p95_s=IO.percentile([v['longest_miss_s'] for v in values]),
                peak_q=max(v['peak_q'] for v in values))
        summaries['paired'] = {key:dict(wins=sum(r[ARMS[1]][key] and not r[ARMS[0]][key] for r in batch),
                                        reversals=sum(r[ARMS[0]][key] and not r[ARMS[1]][key] for r in batch))
                               for key in ('success', 'first_confirmation_on_time')}
        result[channel] = summaries
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--lock', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--focus', action='store_true')
    options = parser.parse_args()
    lock = IO.read(options.lock)
    prior = IO.read(options.prior/'summary.json')
    assert prior['lock_sha256'] == IO.sha(options.lock)
    assert all(IO.sha(ROOT/p) == digest for p, digest in lock['sources'].items())
    expected = {(r['geometry'], r['mode']):r['source']['anchor_sha256']
                for r in prior['rows'] if r['channel']=='archived_exact'}
    channels = tuple(c for c in CONTINUOUS.CHANNELS if not options.focus or c!='archived_exact')
    options.out.mkdir(parents=True)
    jobs, pins = [], []
    for case in sorted(lock['cases'], key=lambda c: (c['world']['seed'] not in FOCUS, c['world']['seed'])):
        name = case['geometry']
        if options.focus and case['world']['seed'] not in FOCUS:
            continue
        for mode in sorted(case['modes'], key=lambda m: (m not in shared_yaw_v64.PEERS, m)):
            if options.focus and mode not in shared_yaw_v64.PEERS:
                continue
            source = options.prior/'sources'/f'{name}_{mode}_anchor.json'
            assert IO.sha(source) == expected[name,mode]
            jobs.append((case,mode,lock['config'],IO.read(source),options.out,channels))
            pins.append(dict(geometry=name,mode=mode,anchor_sha256=expected[name,mode]))
    registration = dict(schema='v64_shared_yaw_paired_registration', lock_sha256=IO.sha(options.lock),
        prior_sha256=IO.sha(options.prior/'summary.json'), anchors=pins, arms=ARMS, channels=channels,
        solver_clock=integrated.paired.CLOCK, candidate_cap=24, sources={f:IO.sha(ROOT/f) for f in FILES})
    IO.write(options.out/'registration.json', IO.clean(registration))
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        rows = [r for group in pool.map(evaluate,jobs) for r in group]
    stats = summarize(rows,channels)
    focus = [r for r in rows if int(r['geometry'].split('_')[-1]) in FOCUS and r['mode'] in shared_yaw_v64.PEERS]
    IO.write(options.out/'summary.json', IO.clean(dict(schema='v64_shared_yaw_paired',
        registration_sha256=IO.sha(options.out/'registration.json'), summary=stats,
        focus_summary=summarize(focus,channels), rows=rows)))
    print(stats, flush=True)


if __name__ == '__main__':
    main()
