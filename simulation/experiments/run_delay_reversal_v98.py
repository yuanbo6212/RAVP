"""Prospectively test every strict two-segment ranking reversal in V98."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from run_delay_margin_v98 import (ARMS, ROOT, Case, candidate, candidate_record, digest, execute, inputs,
                                 read, registered_ticks, templates_for, write)


SEED = 981202
DRAWS = 24


def check_forecast(source):
    lock = read(source / 'registration.json')
    frozen = read(source / 'forecast.json')
    assert frozen['registration_sha256'] == digest(source / 'registration.json')
    assert all(digest(ROOT / file) == signature for file, signature in lock['sha256'].items())
    return frozen


def register(source, out):
    frozen = check_forecast(source)
    pairs = []
    for block_number, block in enumerate(frozen['blocks']):
        for early, late in product(block['pool'], repeat=2):
            if (early['B_ticks'] is None or late['B_ticks'] is None
                    or early['first_discrimination_tick'] is None or late['first_discrimination_tick'] is None):
                continue
            if (0 <= early['B_ticks'] < late['B_ticks']
                    and early['first_discrimination_tick'] < late['first_discrimination_tick']):
                pairs.append(dict(block=block_number, selected=dict(zip(ARMS, (early['index'], late['index']), strict=True)),
                                  extra_delay_ticks=registered_ticks((early, late))))
    write(out / 'registration.json', dict(
        schema='v98_all_strict_ranking_reversals', forecast_sha256=digest(source / 'forecast.json'),
        source_sha256=digest(Path(__file__)), seed=SEED, draws=DRAWS,
        eval_perturbations=dict(actor_phase_ticks=(-.35, .35), acceleration_scale=(.99, 1.01)),
        primary='Compare the two segments within every nominally strict reversal. A new paired '
                'perturbation is shared across modes, segments, and delay levels. The primary '
                'stress cell for each pair is the first tick above the lower predicted margin.',
        pairs=pairs,
    ))


def count_panel(rows, arm):
    return dict(task_complete=sum(row[arm]['complete'] for row in rows),
                activations=sum(row[arm]['action'] is not None for row in rows),
                physical_pass=sum(row[arm]['physical'] for row in rows),
                terminal_confirmed=sum(row[arm]['terminal'] for row in rows))


def run(source, out):
    frozen = check_forecast(source)
    lock = read(out / 'registration.json')
    assert lock['forecast_sha256'] == digest(source / 'forecast.json')
    assert lock['source_sha256'] == digest(Path(__file__))
    rng = np.random.default_rng(lock['seed'])
    phase = lock['eval_perturbations']['actor_phase_ticks']
    response = lock['eval_perturbations']['acceleration_scale']
    draws = [(float(rng.uniform(*phase)), float(rng.uniform(*response))) for _ in range(lock['draws'])]
    blocks = {}
    ledger = []
    started = perf_counter()
    for pair_number, pair in enumerate(lock['pairs']):
        block_number = pair['block']
        block = frozen['blocks'][block_number]
        if block_number not in blocks:
            case = Case(read(inputs(block['layout'])[0]), block['modes'])
            bank = templates_for(block['layout'], case.dt)
            realized = [Case(case.fixture, case.modes, actor_phase) for actor_phase, _ in draws]
            blocks[block_number] = case, bank, realized, {}, {}
        case, bank, realized, candidates, results = blocks[block_number]
        for index in pair['selected'].values():
            if index not in candidates:
                row = block['pool'][index]
                value = candidate(case, bank, row['deceleration'], row['yaw_offset'])
                assert candidate_record(value, index) == row
                candidates[index] = value
        for draw, mode, delay in product(range(lock['draws']), range(len(case.modes)), pair['extra_delay_ticks']):
            arms = {}
            for arm, index in pair['selected'].items():
                key = index, draw, mode, delay
                if key not in results:
                    results[key] = execute(case, realized[draw], bank, candidates[index], mode, delay, draws[draw][1])
                arms[arm] = results[key]
            ledger.append(dict(pair=pair_number, draw=draw, mode=case.modes[mode], extra_delay_ticks=delay, arms=arms))
        print('pair', pair_number+1, '/', len(lock['pairs']), 'elapsed_s', round(perf_counter()-started, 1), flush=True)
    write(out / 'rollouts.json', dict(registration_sha256=digest(out / 'registration.json'), draws=draws, rows=ledger))

    counts = Counter()
    at_limit = []
    for pair_number, pair in enumerate(lock['pairs']):
        block = frozen['blocks'][pair['block']]
        predicted = {arm: block['pool'][index]['B_ticks'] for arm, index in pair['selected'].items()}
        critical_delay = predicted[ARMS[0]]+1
        all_pairs = [row for row in ledger if row['pair'] == pair_number]
        stress = [row for row in all_pairs if row['extra_delay_ticks'] == critical_delay]
        assert len(stress) == lock['draws']*len(block['modes'])
        panels = {arm: count_panel([row['arms'] for row in stress], arm) for arm in ARMS}
        for arm in ARMS:
            panels[arm]['both_modes_complete'] = sum(
                all(row['arms'][arm]['complete'] for row in stress if row['draw'] == draw)
                for draw in range(lock['draws']))
        paired = Counter((row['arms'][ARMS[0]]['complete'], row['arms'][ARMS[1]]['complete']) for row in stress)
        difference = paired[False, True]-paired[True, False]
        counts['positive_pairs' if difference > 0 else 'negative_pairs' if difference < 0 else 'tied_pairs'] += 1
        at_limit.append(dict(pair=pair_number, layout=block['layout'], modes=block['modes'], segments=pair['selected'],
                             first_discrimination={arm: block['pool'][index]['first_discrimination_tick']
                                                   for arm, index in pair['selected'].items()},
                             predicted_B_ticks=predicted, extra_delay_ticks=critical_delay,
                             paired_tasks=len(stress), delta_percentage_points=100.*difference/len(stress), arms=panels))
    write(out / 'summary.json', dict(registration_sha256=digest(out / 'registration.json'),
                                    rollout_sha256=digest(out / 'rollouts.json'), pairs=len(lock['pairs']),
                                    paired_evaluations=len(ledger), distinct_rollouts=sum(len(block[-1]) for block in blocks.values()),
                                    independent_draws=lock['draws'], critical_outcomes=counts, critical_panels=at_limit))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('register', 'run'))
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    dict(register=register, run=run)[args.action](args.source, args.out)
