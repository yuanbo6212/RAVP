"""Pair the earlier wing-face transition with the existing shared-yaw planner."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import run_integrated_full_v63 as full, run_shared_yaw_v64 as paired
from ravp import first_suffix_v63, handover_search_v48, shared_yaw_v64, terminal_grid_v61


IO = full.IO
RUNTIME = full.CONTINUOUS
ARMS = ('shared_yaw_v64', 'shared_yaw_and_wing_v64')
BASE_SEARCH = first_suffix_v63.cached.nominal.PreparedSurvey


class WingSurvey(BASE_SEARCH):
    def primary(self):
        normal = super().primary()
        if normal is None:
            return None
        facade, wing = self.geometry['walls']
        width = wing[1, 0]-facade[1, 0]
        window = self.times[-1]-self.times[normal.step]
        if width <= .43 or not 3.15 < window <= 3.2+1.e-7:
            return normal
        gate = normal.handover
        earlier = min(gate.lower_wall, gate.lower+3*self.d.dt)
        return replace(normal, handover=replace(gate, lower_wall=earlier))


def wing_builder(*args):
    with (patch.object(first_suffix_v63.cached.nominal, 'PreparedSurvey', WingSurvey),
          patch.object(handover_search_v48, 'terminal_nodes', terminal_grid_v61.terminal_nodes)):
        result = first_suffix_v63.build_corridor(*args)
    if result is None:
        return None
    bank, block, proof = result
    return bank, block, dict(proof, v63_first_candidate=True, wing_recipe_option=True)


def evaluate(job):
    case, mode, cfg, anchor, output = job
    name, meta = case['geometry'], case['world']
    standard = IO.guide.adaptive(IO.stages.direct, IO.guide.compiler())
    planner = shared_yaw_v64.with_shared_yaw(RUNTIME.planner_type(True))
    rows = []
    for index, channel in enumerate(full.CHANNELS):
        row = dict(geometry=name, mode=mode, group=case['group'], channel=channel,
                   input_sha256=anchor['input_sha256'])
        inputs = []
        order = (0, 1) if (mode+index+case['mirror']) % 2 == 0 else (1, 0)
        for position in order:
            arm = ARMS[position]
            compiler = full.paired.cached_compiler(standard, Counter())
            sensor = IO.boundary.Sensor(IO.boundary.CHANNELS[channel])
            engine = RUNTIME.live_runtime(sensor, planner)
            builder = (full.build_first, wing_builder)[position]
            with (patch.object(IO.roster.old.runtime, 'resume_episode', engine),
                  patch.object(IO.stages, 'direct', compiler)):
                raw = IO.clean(IO.roster.old.execute(builder, meta, cfg, anchor))
            outcome = RUNTIME.audit(raw, cfg, meta, anchor, sensor)
            requests = IO.boundary.fresh(raw)
            inputs.append(tuple(requests[0][k] for k in RUNTIME.FIRST_INPUTS))
            flags = paired.audit_shared(raw, requests, cfg['dt'])
            proof = requests[0]['info']['early_window'].get('corridor', {})
            raw['sensor_delivery'] = IO.clean(sensor.log)
            receipt = IO.store(output/f'{name}_{mode}_{channel}_{arm}.json.gz', RUNTIME.json_keys(raw))
            row[arm] = dict(outcome, **flags, **receipt, wing_recipe=proof.get('wing_recipe_option', False),
                            split_release_s=proof.get('split_release_s'), solver_ms=proof.get('solver_ms'))
        assert inputs[0] == inputs[1]
        rows.append(row)
    print(name, mode, [(r['channel'], [(r[a]['success'], r[a]['first_issued']) for a in ARMS])
                       for r in rows], flush=True)
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--lock', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    lock, prior = IO.read(args.lock), IO.read(args.prior/'summary.json')
    assert prior['lock_sha256'] == IO.sha(args.lock)
    expected = {(r['geometry'], r['mode']):r['source']['anchor_sha256'] for r in prior['rows']
                if r['channel']=='archived_exact'}
    args.out.mkdir(parents=True)
    jobs, pins = [], []
    for case in lock['cases']:
        if case['group'] != 'vehicle_early_long_wing':
            continue
        name = case['geometry']
        for mode in case['modes']:
            path = args.prior/'sources'/f'{name}_{mode}_anchor.json'
            assert IO.sha(path) == expected[name, mode]
            pins.append(dict(geometry=name, mode=mode, anchor_sha256=expected[name, mode]))
            jobs.append((case, mode, lock['config'], IO.read(path), args.out))
    assert len(jobs) == 12
    sources = (*paired.FILES, 'experiments/run_wing_connection_v64.py')
    registration = dict(schema='v64_wing_connection_paired_registration', candidate_cap=24,
                        solver_clock=full.paired.CLOCK, channels=full.CHANNELS, anchors=pins,
                        lock_sha256=IO.sha(args.lock), prior_sha256=IO.sha(args.prior/'summary.json'),
                        arms=ARMS,
                        source_sha256={name: IO.sha(ROOT/name) for name in sources})
    IO.write(args.out/'registration.json', IO.clean(registration))
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [row for group in pool.map(evaluate, jobs) for row in group]
    mapped = [dict(row, **{key: row[arm] for key, arm in zip(paired.ARMS, ARMS, strict=True)}) for row in rows]
    summary = paired.summarize(mapped, full.CHANNELS)
    for channel in summary.values():
        arms = [channel.pop(arm) for arm in paired.ARMS]
        channel.update(zip(ARMS, arms, strict=True))
    IO.write(args.out/'summary.json', IO.clean(dict(schema='v64_wing_connection_paired', summary=summary,
        registration_sha256=IO.sha(args.out/'registration.json'), rows=rows)))


if __name__ == '__main__':
    main()
