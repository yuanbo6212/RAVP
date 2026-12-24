"""Pair frozen native planners on the original 72 V75 simulator anchors."""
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
sys.path.insert(0, str(ROOT))

from experiments import run_heldout_baselines_v65 as controls
from experiments import run_late_certification_v69 as treatment


IO = controls.IO
RUNTIME = controls.runtime
TREATMENT = treatment.ARMS[1]
ARMS = (*controls.MODELS, TREATMENT)
SOURCES = tuple(sorted(set((*controls.SOURCE_FILES, *treatment.CONTROL.FILES,
    'experiments/run_feasible_closed_v66.py', 'ravp/feasible_handover_v66.py',
    'ravp/fallback_portfolio_v67.py', 'experiments/run_fallback_portfolio_v67.py',
    'ravp/fallback_process_v67.py', 'experiments/run_fallback_process_v67.py',
    'ravp/staged_fallback_v68.py', 'experiments/run_staged_fallback_v68.py',
    'experiments/run_late_certification_v69.py', 'experiments/run_frozen_topology_v76.py'))))


def run_control(case, mode, config, anchor, out, channel, arm):
    sensor = IO.boundary.Sensor(IO.boundary.CHANNELS[channel])
    live = RUNTIME.live_runtime(sensor, controls.adapter(controls.MODELS[arm]))
    live.__globals__['PREPARE_SPAN'] = controls.no_structured_span
    with patch.object(IO.roster.old.runtime, 'resume_episode', live):
        raw = IO.clean(IO.roster.old.execute(None, case['world'], config, anchor))
    result = controls.capture(raw, config, case['world'], anchor, sensor, arm)
    raw['sensor_delivery'] = IO.clean(sensor.log)
    path = out/f'{case["geometry"]}_{mode}_{channel}_{arm}.json.gz'
    return dict(result, **IO.store(path, RUNTIME.json_keys(raw)))


def run_block(spec):
    jobs, channel, out, caller, search = spec
    os.sched_setaffinity(0, {caller})
    rows = []
    with treatment.base.base.process_pool(max_workers=1) as worker:
        worker.submit(os.sched_setaffinity, 0, {search}).result()
        for index, case, mode, config, anchor in jobs:
            name = case['geometry']
            row = dict(geometry=name, mode=mode, group=case['group'], channel=channel,
                       input_sha256=anchor['input_sha256'], caller_core=caller, search_core=search)
            shift = (index + controls.CHANNELS.index(channel)) % len(ARMS)
            order = ARMS[shift:] + ARMS[:shift]
            if (index // len(ARMS)) % 2:
                order = order[::-1]
            row['order'] = order
            for arm in order:
                if arm == TREATMENT:
                    result, inputs = treatment.episode(case, mode, config, anchor, out, channel, arm, worker, search)
                    with gzip.open(out/result['file'], 'rt', encoding='utf8') as stream:
                        first = IO.boundary.fresh(json.load(stream))[0]
                    assert tuple(first[key] for key in RUNTIME.FIRST_INPUTS) == inputs
                    result['first_input_sha256'] = controls.input_digest(first)
                    row[arm] = result
                else:
                    row[arm] = run_control(case, mode, config, anchor, out, channel, arm)
            assert len({row[arm]['first_input_sha256'] for arm in ARMS}) == 1
            IO.write(out/f'{name}_{mode}_{channel}_paired.json', IO.clean(row))
            rows.append(row)
            print(channel, name, mode, [(arm, row[arm]['success'], row[arm]['first_release_s'],
                   round(row[arm]['first_plan_ms'], 1)) for arm in ARMS], flush=True)
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('lock', 'prior', 'out', 'calibration'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--cores', nargs='+', type=int, default=(20, 21, 22, 23, 24, 25))
    parser.add_argument('--channels', nargs='+', choices=controls.CHANNELS, default=controls.CHANNELS)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    assert len(args.cores) in (2, 4, 6) and len(set(args.cores)) == len(args.cores)
    assert set(args.cores) <= os.sched_getaffinity(0)
    channels = tuple(args.channels)
    assert len(set(channels)) == len(channels)
    lock = IO.read(args.lock)
    source = IO.read(args.prior/'summary.json')
    assert source['lock_sha256'] == IO.sha(args.lock)
    assert lock['config']['horizon_s'] == 6.
    expected = {(row['geometry'], row['mode']): row['source']['anchor_sha256']
                for row in source['rows'] if row['channel'] == 'archived_exact'}
    jobs, pins = [], []
    planned = {(row['geometry'], row['mode']) for row in lock['planned_smoke']}
    for case in lock['cases']:
        for mode in case['modes']:
            name = case['geometry']
            if args.smoke and (name, mode) not in planned:
                continue
            path = args.prior/'sources'/f'{name}_{mode}_anchor.json'
            digest = IO.sha(path)
            assert expected[name, mode] == digest
            anchor = IO.read(path)
            assert anchor['anchor_t'] == .8 and anchor['source_mode'] == mode
            pins.append(dict(geometry=name, mode=mode, anchor_sha256=digest))
            jobs.append((len(jobs), case, mode, lock['config'], anchor))
    assert len(jobs) == (3 if args.smoke else 72) and len(expected) == 72
    core_pairs = list(zip(args.cores[::2], args.cores[1::2], strict=True))
    args.out.mkdir(parents=True)
    registry = args.out/'registration.json'
    IO.write(registry, IO.clean(dict(schema='v76_frozen_v75_native_matrix_registration',
        lock_sha256=IO.sha(args.lock), prior_sha256=IO.sha(args.prior/'summary.json'),
        anchors=pins, arms=ARMS, channels=channels, candidate_cap=24, transport_ms=200,
        smoke=args.smoke, core_pairs=core_pairs, solver_clock=treatment.CONTROL.PAIRED.CLOCK,
        controllers={**controls.METHODS, TREATMENT: 'V69 late-receipt native certified process portfolio'},
        treatment_decision_policy_ms=treatment.POLICY[TREATMENT],
        calibration=treatment.calibration(args.calibration),
        start_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256={name: IO.sha(ROOT/name) for name in SOURCES})))
    rows = []
    for channel in channels:
        specs = [(jobs[rank::len(core_pairs)], channel, args.out, caller, search)
                 for rank, (caller, search) in enumerate(core_pairs)]
        with ProcessPoolExecutor(max_workers=len(specs)) as pool:
            group = [row for batch in pool.map(run_block, specs) for row in batch]
        group.sort(key=lambda row: (row['geometry'], row['mode']))
        assert len(group) == len(jobs)
        rows.extend(group)
        IO.write(args.out/f'{channel}_complete.json', IO.clean(dict(tasks=len(jobs),
            raw_episodes=len(group)*len(ARMS), registration_sha256=IO.sha(registry), channel=channel)))
    IO.write(args.out/'summary.json', IO.clean(dict(schema='v76_frozen_v75_native_matrix',
        registration_sha256=IO.sha(registry), rows=rows)))


if __name__ == '__main__':
    main()
