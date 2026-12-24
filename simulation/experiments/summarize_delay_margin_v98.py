"""Independently summarize the frozen V98 geometric delay-margin comparison."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import inf
from pathlib import Path
from random import Random
from statistics import mean, quantiles


EARLY = 'earliest_discrimination'
MARGIN = 'max_delay_margin'
ARMS = (EARLY, MARGIN)


def load(path):
    contents = path.read_bytes()
    return json.loads(contents), sha256(contents).hexdigest()


def context(row):
    return row['layout'], tuple(row['modes'])


def classify(pool, choices):
    early = pool[choices[EARLY]]
    margin = pool[choices[MARGIN]]

    def value(row):
        return inf if row['B_ticks'] is None else row['B_ticks']

    def separation(row):
        tick = row['first_discrimination_tick']
        return inf if tick is None else tick

    if max(map(value, pool.values())) < 0:
        return 'no_base_feasibility'
    if choices[EARLY] == choices[MARGIN]:
        return 'identical_shared_segment'
    if value(early) == value(margin):
        return 'equal_delay_margin'
    if separation(early) == separation(margin):
        return 'first_discrimination_tie'
    if separation(early) < separation(margin) and value(early) < value(margin):
        return 'strict_ranking_reversal'
    raise ValueError('The selection scores are inconsistent with the registered rules')


def failures(result):
    if result['complete']:
        return []
    return [name for name, failed in (
        ('physical_constraint', not result['physical']),
        ('confirmation_deadline', result['failed']),
        ('terminal_detection', not result['terminal']),
        ('terminal_tracking_state', result['terminal_unconfirmed']),
    ) if failed]


def metrics(results, root_tick):
    complete = sum(result['complete'] for result in results)
    activated = sum(result['action'] is not None for result in results)
    return dict(n=len(results), complete=complete, activated=activated,
                terminal_confirmed=sum(result['terminal'] for result in results),
                physically_feasible=sum(result['physical'] for result in results),
                root_common_commit=sum(result['submitted_tick'] == root_tick for result in results),
                common_before_split_commit=sum(result['action'] is not None and len(result['final_compatible_modes']) > 1
                                               for result in results),
                completed_without_activation=sum(result['complete'] and result['action'] is None for result in results),
                failed_without_activation=sum(not result['complete'] and result['action'] is None for result in results),
                failure_flags=dict(Counter(flag for result in results for flag in failures(result))))


def paired(pairs, *, cluster_interval=False):
    margin_only = sum(not early and margin for early, margin in pairs)
    early_only = sum(early and not margin for early, margin in pairs)
    result = dict(n=len(pairs), both_complete=sum(early and margin for early, margin in pairs),
                  both_fail=sum(not early and not margin for early, margin in pairs),
                  earliest_only=early_only, max_margin_only=margin_only,
                  delta_percentage_points=100*(margin_only-early_only)/len(pairs))
    if cluster_interval and len(pairs) > 1:
        differences = [int(margin)-int(early) for early, margin in pairs]
        rng = Random(981201)
        samples = [100*mean(rng.choices(differences, k=len(pairs))) for _ in range(5000)]
        percentiles = quantiles(samples, n=100, method='inclusive')
        bounds = [(percentiles[percent-1]+percentiles[percent])/2 for percent in (2, 97)]
        result['draw_bootstrap_ci95_percentage_points'] = bounds
    return result


def boundary(status):
    passing = [delay for delay, passed in status if passed]
    if not passing:
        return dict(maximum_passing_tested_tick=None, next_failing_tested_tick=status[0][0],
                    kind='no_passing_delay')
    last = max(passing)
    after = [delay for delay, passed in status if delay > last and not passed]
    if any(delay < last and not passed for delay, passed in status):
        kind = 'nonmonotone'
    else:
        kind = 'bracketed' if after else 'right_censored'
    return dict(maximum_passing_tested_tick=last, next_failing_tested_tick=min(after, default=None), kind=kind)


def verify_pair(row, lock):
    if set(row['arms']) != set(ARMS):
        raise ValueError(f'Unexpected result arms in {context(row)}')
    for result in row['arms'].values():
        action, submitted, receipt = (result[key] for key in ('action', 'submitted_tick', 'receipt_tick'))
        if action is None:
            if submitted is not None or receipt is not None:
                raise ValueError('An unissued action cannot have a submission or receipt')
            continue
        template, activation = action
        if (template not in lock['templates'] or activation not in lock['release_ticks']
                or submitted < lock['root_tick']
                or receipt != submitted + lock['base_transport_ticks'] + row['extra_delay_ticks']
                or receipt > activation):
            raise ValueError(f'Invalid command clock in {context(row)}, draw {row["draw"]}')


def summarize_context(block, rows, lock):
    delays = block['extra_delay_ticks']
    modes = block['modes']
    draws = range(lock['eval_draws'])
    choices = block['index_by_arm']
    pool = {record['index']: record for record in block['pool']}
    summaries = {arm: {key: pool[choices[arm]][key] for key in (
        'index', 'B_ticks', 'first_discrimination_tick', 'common_bound_ticks', 'deceleration', 'yaw_offset', 'cost',
    )} for arm in ARMS}
    state = {}
    clocks = defaultdict(set)
    for row in rows:
        key = row['draw'], row['extra_delay_ticks'], row['mode']
        if key in state:
            raise ValueError(f'Duplicate rollout {context(block)}, {key}')
        verify_pair(row, lock)
        state[key] = row['arms']
        clocks[row['draw']].add((row['actor_phase_ticks'], row['acceleration_scale']))
    if set(state) != {(draw, delay, mode) for draw in draws for delay in delays for mode in modes}:
        raise ValueError(f'Rollouts differ from the registered panel for {context(block)}')
    if any(len(values) != 1 for values in clocks.values()):
        raise ValueError(f'Unpaired physical draws for {context(block)}')
    all_modes = {(draw, delay, arm): all(state[draw, delay, mode][arm]['complete'] for mode in modes)
                 for draw in draws for delay in delays for arm in ARMS}
    panels = []
    for delay in delays:
        results = [state[draw, delay, mode] for draw in draws for mode in modes]
        by_draw = [tuple(all_modes[draw, delay, arm] for arm in ARMS) for draw in draws]
        panels.append(dict(extra_delay_ticks=delay,
                           predicted_all_modes={arm: summaries[arm]['B_ticks'] is None
                                               or delay <= summaries[arm]['B_ticks'] for arm in ARMS},
                           methods={arm: metrics([row[arm] for row in results], lock['root_tick']) for arm in ARMS},
                           by_mode=[dict(mode=mode, methods={arm: metrics(
                               [state[draw, delay, mode][arm] for draw in draws], lock['root_tick']) for arm in ARMS})
                                    for mode in modes],
                           paired_tasks=paired([tuple(row[arm]['complete'] for arm in ARMS) for row in results]),
                           paired_all_modes_by_draw=paired(by_draw, cluster_interval=True)))
    brackets = {arm: Counter() for arm in ARMS}
    draw_boundaries = []
    for draw in draws:
        by_arm = {arm: boundary([(delay, all_modes[draw, delay, arm]) for delay in delays]) for arm in ARMS}
        draw_boundaries.append(dict(draw=draw, **by_arm))
        for arm in ARMS:
            brackets[arm][by_arm[arm]['kind']] += 1
    return dict(layout=block['layout'], modes=modes, n_draws=len(draws), n_paired_tasks=len(rows),
                candidate_count=len(pool), construction_wall_ms=block['construction_wall_ms'],
                ranking=classify(pool, choices), selected=summaries,
                delay_panels=panels, draw_boundaries=draw_boundaries, empirical_boundary_kinds=brackets)


def summarize(folder):
    lock, registration_hash = load(folder/'registration.json')
    forecast, forecast_hash = load(folder/'forecast.json')
    runs, _ = load(folder/'rollouts.json')
    if forecast['registration_sha256'] != registration_hash or runs['forecast_sha256'] != forecast_hash:
        raise ValueError('Forecast or rollout file does not match its frozen input')
    grouped = defaultdict(list)
    for row in runs['rows']:
        grouped[context(row)].append(row)
    expected = {(layout, tuple(modes)) for layout in lock['layouts'] for modes in lock['mode_pairs']}
    if (set(grouped) != expected or {context(block) for block in forecast['blocks']} != expected
            or len(forecast['blocks']) != len(expected)):
        raise ValueError('Forecast or rollouts differ from the registered contexts')
    panels = [summarize_context(block, grouped[context(block)], lock) for block in forecast['blocks']]
    bins = Counter(panel['ranking'] for panel in panels)
    pooled = {}
    for label in sorted(bins):
        matching = {context(panel) for panel in panels if panel['ranking'] == label}
        pool = [row['arms'] for key in matching for row in grouped[key]]
        pooled[label] = dict(contexts=bins[label], paired_tasks=len(pool),
                             methods={arm: metrics([row[arm] for row in pool], lock['root_tick']) for arm in ARMS},
                             paired=paired([tuple(row[arm]['complete'] for arm in ARMS) for row in pool]))
    return dict(schema='v98_delay_margin_paired_summary', registration_sha256=registration_hash,
                forecast_sha256=forecast_hash, contexts=len(panels), paired_tasks=len(runs['rows']),
                executed_rollouts=len(ARMS)*len(runs['rows']), contexts_by_ranking=bins,
                pooled_by_ranking=pooled, context_panels=panels,
                notes=['Paired tasks retain all registered layout, mode, delay and draw combinations.',
                       'All-mode pairs require both motions to complete in the same draw.',
                       'Failure flags may overlap. Absence of activation is recorded separately.',
                       'Boundary ticks are sampled extremes, with no monotonicity imposed.'])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--in', dest='folder', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    result = summarize(args.folder)
    output = args.out or args.folder/'summary.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({key: result[key] for key in ('contexts', 'paired_tasks', 'executed_rollouts', 'contexts_by_ranking')}))


if __name__ == '__main__':
    main()
