"""Measure joint first-suffix and cached second-contact planning in one rollout."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import run_first_suffix_v63 as first_suffix, run_integrated_contacts_v63 as paired


IO = paired.IO
CONTINUOUS = paired.continuous
ARMS = ('integrated', 'full_v63')
CHANNELS = CONTINUOUS.CHANNELS
STANDARD_SUMMARY = paired.summarize


def build_first(*args):
    candidate = first_suffix.candidate(*args)
    if candidate is None:
        return None
    bank, block, proof = candidate
    return bank, block, dict(proof, v63_first_candidate=True)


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
            combined = arm == 'full_v63'
            compiler = paired.cached_compiler(standard, ledger) if combined else standard
            builder = build_first if combined else CONTINUOUS.terminal_grid.run_optimized
            sensor = IO.boundary.Sensor(IO.boundary.CHANNELS[channel])
            live = CONTINUOUS.live_runtime(sensor, CONTINUOUS.planner_type(True))
            with (patch.object(IO.roster.old.runtime, 'resume_episode', live),
                  patch.object(IO.stages, 'direct', compiler)):
                raw = IO.clean(IO.roster.old.execute(builder, meta, config, anchor))
            result = CONTINUOUS.audit(raw, config, meta, anchor, sensor)
            requests = IO.boundary.fresh(raw)
            first = requests[0]
            selectors[arm] = tuple(first[k] for k in CONTINUOUS.FIRST_INPUTS)
            proof = first['info']['early_window'].get('corridor', {})
            turn = next((req for req in requests if 'traffic_turn' in req['info']), None)
            note = turn['info']['traffic_turn'] if turn is not None else {}
            raw['sensor_delivery'] = IO.clean(sensor.log)
            receipt = IO.store(output/f'{name}_{mode}_{channel}_{arm}.json.gz', CONTINUOUS.json_keys(raw))
            row[arm] = dict(result, **receipt, first_candidate=proof.get('v63_first_candidate', False),
                joint_first=proof.get('v63_joint_completion', False), first_solver_ms=proof.get('solver_ms'),
                alternate_attempts=ledger['alternate_attempt'], alternate_feasible=ledger['alternate_lp_feasible'],
                alternate_installed=bool(result['staged'] and ledger['alternate_lp_feasible']),
                second_plan_ms=requests[1]['external_total_ms'] if len(requests) > 1 else None,
                turn_plan_ms=note.get('turn_wall_ms'), turn_release_s=turn['release_t'] if turn is not None else None,
                turn_too_late=note.get('reason') == 'missed_turn_release_span')
        assert selectors[ARMS[0]] == selectors[ARMS[1]]
        rows.append(row)
    print(name, mode, [(r['channel'],[(r[a]['success'],r[a]['first_candidate'],r[a]['staged']) for a in ARMS])
                       for r in rows], flush=True)
    return rows


def summarize(rows):
    result = STANDARD_SUMMARY(rows)
    for channel in CHANNELS:
        cases = [r for r in rows if r['channel'] == channel]
        for arm in ARMS:
            outcome = result[channel][arm]
            samples = [r[arm] for r in cases]
            outcome.update({key:sum(v[key] for v in samples)
                            for key in ('first_candidate','first_issued','joint_first','alternate_installed')})
            outcome['first_candidate_issued'] = sum(v['first_candidate'] and v['first_issued'] for v in samples)
    return result


if __name__ == '__main__':
    with patch.multiple(paired, ARMS=ARMS, CHANNELS=CHANNELS, evaluate=evaluate, summarize=summarize,
                        FILES=(*paired.FILES, 'experiments/run_integrated_full_v63.py',
                               'experiments/run_first_suffix_v63.py', 'ravp/first_suffix_v63.py')):
        paired.main()
