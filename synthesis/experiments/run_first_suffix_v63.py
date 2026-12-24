"""Pair the joint first-span candidate with the V62 integrated planner."""
from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import run_integrated_v62 as integrated
from ravp import first_suffix_v63, handover_search_v48, terminal_grid_v61


previous = integrated.previous
ARMS = ('v62', 'v63_first_suffix')
FOCUS = {6106, 6107, 6108, 6109, 6110, 6111}


def candidate(*args):
    with patch.object(handover_search_v48, 'terminal_nodes', terminal_grid_v61.terminal_nodes):
        return first_suffix_v63.build_corridor(*args)


def evaluate(job):
    case, mode, cfg, anchor, output = job
    geometry, meta = case['geometry'], case['world']
    stage = previous.guide.adaptive(previous.stages.direct, previous.guide.compiler())
    builders = (integrated.terminal_grid.run_optimized, candidate)
    planner = integrated.planner_type(True)
    order = np.roll(np.arange(len(ARMS)), (mode+case['mirror'])%len(ARMS))
    results = []
    for channel in integrated.CHANNELS:
        row = dict(geometry=geometry, mode=mode, group=case['group'], channel=channel,
                   input_sha256=anchor['input_sha256'])
        inputs = []
        for index in order:
            arm = ARMS[index]
            boundary = integrated.BOUNDARY
            sensor = boundary.Sensor(boundary.CHANNELS[channel])
            with patch.object(previous.roster.old.runtime, 'resume_episode', integrated.live_runtime(sensor, planner)), \
                    patch.object(previous.stages, 'direct', stage):
                raw = previous.clean(previous.roster.old.execute(builders[index], meta, cfg, anchor))
            outcome = integrated.audit(raw, cfg, meta, anchor, sensor)
            first = boundary.fresh(raw)[0]
            inputs.append(tuple(first[k] for k in integrated.FIRST_INPUTS))
            proof = first['info']['early_window'].get('corridor', {})
            raw['sensor_delivery'] = previous.clean(sensor.log)
            receipt = previous.store(output/f'{geometry}_{mode}_{channel}_{arm}.json.gz', integrated.json_keys(raw))
            row[arm] = dict(outcome, **receipt, joint_first=proof.get('v63_joint_completion', False),
                            solver_ms=proof.get('solver_ms'), survey_s=proof.get('survey_clock_s'),
                            split_s=proof.get('split_release_s'))
        assert inputs[0] == inputs[1]
        previous.write(output/f'{geometry}_{mode}_{channel}_paired.json', previous.clean(row))
        results.append(row)
    print(geometry, mode, [[int(row[a]['success']) for a in ARMS] for row in results],
          [results[0][a]['first_plan_ms'] for a in ARMS], flush=True)
    return results


def grouped(rows):
    results = {}
    for label, selected in [('all', rows), ('first_suffix_maps', [r for r in rows if int(r['geometry'].split('_')[-1]) in FOCUS])]:
        with patch.object(integrated, 'ARMS', ARMS):
            stats = integrated.grouped(selected)
        for channel in integrated.CHANNELS:
            source = [row for row in selected if row['channel']==channel]
            for arm in ARMS:
                stats[channel][arm].update(first_issued=sum(r[arm]['first_issued'] for r in source),
                    joint_first=sum(r[arm]['joint_first'] for r in source))
        results[label] = stats
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--lock', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--focus', action='store_true')
    options = parser.parse_args()
    lock = previous.read(options.lock)
    prior = previous.read(options.prior/'summary.json')
    assert prior['lock_sha256'] == previous.sha(options.lock)
    expected = {(r['geometry'], r['mode']):r['source']['anchor_sha256']
                for r in prior['rows'] if r['channel']=='archived_exact'}
    options.out.mkdir(parents=True)
    pins, jobs = [], []
    for case in sorted(lock['cases'], key=lambda c: (c['world']['seed'] not in FOCUS, c['world']['seed'])):
        if options.focus and case['world']['seed'] not in FOCUS:
            continue
        name = case['geometry']
        for mode in sorted(case['modes'], key=lambda n: (n not in (3,5), n)):
            source = options.prior/'sources'/f'{name}_{mode}_anchor.json'
            assert previous.sha(source) == expected[name,mode]
            jobs.append((case,mode,lock['config'],previous.read(source),options.out))
            pins.append(dict(geometry=name,mode=mode,anchor_sha256=previous.sha(source)))
    files = ('experiments/run_first_suffix_v63.py', 'ravp/first_suffix_v63.py',
             'experiments/run_integrated_v62.py', 'experiments/run_terminal_grid_v61.py',
             'ravp/terminal_grid_v61.py', 'ravp/single_release_span_v58.py',
             'ravp/execution_recovery_resume_v21.py', 'ravp/peer13_resplit_v60.py')
    registration = dict(lock_sha256=previous.sha(options.lock), prior_sha256=previous.sha(options.prior/'summary.json'),
        anchors=pins, arms=ARMS, channels=integrated.CHANNELS, source_sha256={f:previous.sha(ROOT/f) for f in files},
        solver_clock='200ms + max(100ms, caller wall time), quantized to 0.1s', roster='locked V61 development maps',
        first_suffix_maps=sorted(FOCUS))
    previous.write(options.out/'registration.json', previous.clean(registration))
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [row for group in pool.map(evaluate, jobs) for row in group]
    stats = grouped(rows)
    previous.write(options.out/'summary.json', previous.clean(dict(schema='v63_causal_first_suffix',
        registration_sha256=previous.sha(options.out/'registration.json'), rows=rows, summary=stats)))
    print(stats, flush=True)


if __name__ == '__main__':
    main()
