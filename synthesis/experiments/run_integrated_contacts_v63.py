"""Pair cached second-call contacts with continuous realtime V62 execution."""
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

from experiments import run_integrated_v62 as continuous
from experiments.contact_cache_v62 import cached_compiler


IO = continuous.previous
ARMS = ('integrated', 'cached_contacts')
CHANNELS = ('archived_exact', 'false_negative_6p8')
CLOCK = '200 ms + max(100 ms, measured caller time), quantized to 0.1 s'
FILES = (
    'experiments/run_integrated_contacts_v63.py',
    'experiments/run_integrated_v62.py',
    'experiments/contact_cache_v62.py',
    'experiments/contact_fallback_v62.py',
    'experiments/staggered_execution_v58.py',
    'experiments/run_terminal_grid_v61.py',
    'experiments/replay_observed_turn_v57.py',
    'ravp/first_span_budget_v61.py',
    'ravp/terminal_grid_v61.py',
)


def evaluate(job):
    case, mode, config, anchor, output = job
    name, meta = case['geometry'], case['world']
    standard = IO.guide.adaptive(IO.stages.direct, IO.guide.compiler())
    rows = []
    for index, channel in enumerate(CHANNELS):
        row = dict(geometry=name, mode=mode, group=case['group'], channel=channel,
                   input_sha256=anchor['input_sha256'])
        selectors = {}
        order = ARMS if (mode+index+case['mirror']) % 2 == 0 else ARMS[::-1]
        for arm in order:
            ledger = Counter()
            compiler = standard if arm == 'integrated' else cached_compiler(standard, ledger)
            sensor = IO.boundary.Sensor(IO.boundary.CHANNELS[channel])
            live = continuous.live_runtime(sensor, continuous.planner_type(True))
            with (patch.object(IO.roster.old.runtime, 'resume_episode', live),
                  patch.object(IO.stages, 'direct', compiler)):
                raw = IO.clean(IO.roster.old.execute(continuous.terminal_grid.run_optimized, meta, config, anchor))
            result = continuous.audit(raw, config, meta, anchor, sensor)
            requests = IO.boundary.fresh(raw)
            first = requests[0]
            selectors[arm] = tuple(first[k] for k in continuous.FIRST_INPUTS)
            turn = next((req for req in requests if 'traffic_turn' in req['info']), None)
            note = turn['info']['traffic_turn'] if turn is not None else {}
            raw['sensor_delivery'] = IO.clean(sensor.log)
            receipt = IO.store(output/f'{name}_{mode}_{channel}_{arm}.json.gz', continuous.json_keys(raw))
            row[arm] = dict(result, **receipt, alternate_attempts=ledger['alternate_attempt'],
                            alternate_feasible=ledger['alternate_lp_feasible'],
                            second_plan_ms=requests[1]['external_total_ms'] if len(requests) > 1 else None,
                            turn_plan_ms=note.get('turn_wall_ms'),
                            turn_release_s=turn['release_t'] if turn is not None else None,
                            turn_request_s=turn['t'] if turn is not None else None,
                            turn_too_late=note.get('reason') == 'missed_turn_release_span',
                            verified_second_release=note.get('attempts', [{}])[0].get('assumed_release_s')
                            if note.get('attempts') else None)
        assert selectors[ARMS[0]] == selectors[ARMS[1]]
        rows.append(row)
    print(name, mode, [(r['channel'], [(r[a]['success'], r[a]['staged'], r[a]['stage_reason'],
            r[a]['alternate_feasible']) for a in ARMS]) for r in rows], flush=True)
    return rows


def summarize(rows):
    summary = {}
    for channel in CHANNELS:
        batch = [row for row in rows if row['channel'] == channel]
        result = summary[channel] = {}
        for arm in ARMS:
            values = [row[arm] for row in batch]
            timing = {}
            for name in ('first_plan_ms', 'second_plan_ms', 'turn_plan_ms', 'longest_miss_s',
                         'first_confirm_delay_s'):
                metric, unit = name.rsplit('_', 1)
                timing[f'{metric}_p95_{unit}'] = IO.percentile([value[name] for value in values])
            plan = [t for value in values for t in value['all_plan_ms']]
            result[arm] = dict(tasks=len(values), **timing, all_plan_p95_ms=IO.percentile(plan),
                longest_miss_mean_s=float(np.mean([v['longest_miss_s'] for v in values])),
                reasons=Counter(v['stage_reason'] for v in values), peak_q=max(v['peak_q'] for v in values),
                **{k:sum(v[k] for v in values) for k in ('success','staged','secondary','uninterrupted',
                    'injections','alternate_attempts','alternate_feasible','common','peer13_used','peer13_verified',
                    'peer13_fallback','turn_too_late')})
        a, b = ARMS
        result['paired'] = dict(wins=sum(r[b]['success'] and not r[a]['success'] for r in batch),
            reversals=sum(r[a]['success'] and not r[b]['success'] for r in batch),
            newly_staged=sum(r[b]['staged'] and not r[a]['staged'] for r in batch),
            lost_stages=sum(r[a]['staged'] and not r[b]['staged'] for r in batch),
            first_release_changes=sum(r[a]['first_release_s']!=r[b]['first_release_s'] for r in batch),
            longest_miss_delta_s=float(np.mean([r[b]['longest_miss_s']-r[a]['longest_miss_s'] for r in batch])))
    return IO.clean(summary)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--lock', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    options = parser.parse_args()
    lock = IO.read(options.lock)
    prior = IO.read(options.prior/'summary.json')
    assert prior['lock_sha256'] == IO.sha(options.lock)
    assert all(IO.sha(ROOT/p) == sha for p, sha in lock['sources'].items())
    if 'channel' in prior['rows'][0]:
        previous = {(r['geometry'], r['mode']):r['source']['anchor_sha256'] for r in prior['rows']
                    if r['channel'] == 'archived_exact'}
    else:
        previous = {(r['geometry'], r['mode']):r['anchor_sha256'] for r in prior['rows']}
    options.out.mkdir(parents=True)
    jobs, pins = [], []
    for case in lock['cases']:
        for mode in case['modes']:
            name = case['geometry']
            source = options.prior/'sources'/f'{name}_{mode}_anchor.json'
            assert IO.sha(source) == previous[name, mode]
            jobs.append((case, mode, lock['config'], IO.read(source), options.out))
            pins.append(dict(geometry=name, mode=mode, anchor_sha256=previous[name, mode]))
    receipt = dict(schema='v63_integrated_contact_registration', lock_sha256=IO.sha(options.lock),
                   prior_sha256=IO.sha(options.prior/'summary.json'), arms=ARMS, channels=CHANNELS,
                   anchors=pins, solver_clock=CLOCK, candidate_cap=24,
                   source_sha256={p:IO.sha(ROOT/p) for p in FILES})
    IO.write(options.out/'registration.json', IO.clean(receipt))
    with ProcessPoolExecutor(max_workers=options.workers) as executor:
        results = [row for group in executor.map(evaluate, jobs) for row in group]
    groups = {key:summarize([r for r in results if r['group']==key]) for key in sorted({r['group'] for r in results})}
    summary = summarize(results)
    IO.write(options.out/'summary.json', IO.clean(dict(schema='v63_integrated_cached_contacts',
        registration_sha256=IO.sha(options.out/'registration.json'), summary=summary, groups=groups, rows=results)))
    print(summary, flush=True)


if __name__ == '__main__':
    main()
