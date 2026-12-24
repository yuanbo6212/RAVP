"""Recompute V76 outcomes and paired topology intervals from archived replays."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import groupby
import json
from math import ceil, isclose
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import run_frozen_topology_v76 as protocol


IO, ARMS, TREATMENT = protocol.IO, protocol.ARMS, protocol.TREATMENT
RATE_FIELDS = ('success', 'first_on_time', 'first_loss', 'secondary', 'uninterrupted')
INTERVAL_FIELDS = (*RATE_FIELDS, 'mean_longest_miss_s', 'plan_p95_ms', 'first_plan_p95_ms')


def read_replay(folder, recorded):
    path = folder/recorded['file']
    assert IO.sha(path) == recorded['sha256']
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        return json.load(stream)


def inspect(row, folder, world, config, anchor):
    def matches(x, y):
        return isclose(x, y, rel_tol=0., abs_tol=1.e-8)

    dt = config['dt']
    reports, first_digests = {}, set()
    for arm in ARMS:
        recorded = row[arm]
        raw = read_replay(folder, recorded)
        requests = raw['decisions'][raw['resume']['inherited_requests']:]
        assert requests and matches(requests[0]['t'], anchor['anchor_t'])
        assert raw['decisions'][:raw['resume']['inherited_requests']] == anchor['prefix_decisions']
        assert raw['sensors'][:len(anchor['prefix_sensors'])] == anchor['prefix_sensors']
        digest = protocol.controls.input_digest(requests[0])
        assert digest == recorded['first_input_sha256']
        first_digests.add(digest)
        sensor = IO.boundary.Sensor(IO.boundary.CHANNELS[row['channel']])
        sensor.log = raw['sensor_delivery']
        replay = IO.check_unstaged(raw, config, world, anchor, sensor)
        assert replay['peak_q'] == recorded['peak_q']
        assert replay['cubic_failures'] == recorded['cubic_failures']
        assert replay['physical_failure'] == recorded['physical_failure']
        releases, timings, work = [], [], []
        states = np.asarray([world['initial'], *(frame['state'] for frame in raw['sensors'])])
        for req in requests:
            start = round(req['t']/dt)
            assert (req['transport_ms'], req['modeled_compute_ms'], req['reserved_steps']) == (200, 100, 3)
            assert req['compute_wall_used_ms'] == max(100., req['external_total_ms'])
            assert req['wait_steps'] == ceil((200 + req['compute_wall_used_ms'])/(1000*dt)-1.e-10)
            assert matches(req['release_t'], (start + req['wait_steps'])*dt)
            count = min(req['wait_steps'] + 1, len(states) - start)
            np.testing.assert_allclose(states[start:start + count], req['waiting_states'][:count], rtol=0., atol=1.e-8)
            releases.append(req['wait_steps'])
            timings.append(req['external_total_ms'])
            work.append(req['info'].get('candidate_work', {}).get('total', 0))
        assert timings == recorded['all_plan_ms'] and matches(requests[0]['release_t'], recorded['first_release_s'])
        assert max(work) == replay['peak_q']
        lost = [frame['t'] for frame in raw['sensors'] if frame['tracking']['loss_trigger'] == frame['t']]
        events = raw['recovery_events']
        recovery = next((event for event in events if lost and matches(event['trigger'], lost[0])), None)
        later_recovery = next((event for event in events if len(lost) > 1 and matches(event['trigger'], lost[1])), None)
        on_time = not lost or bool(recovery and recovery['recovered_at'] <= recovery['deadline'] + 1.e-8)
        assert on_time == recorded['first_confirmation_on_time']
        assert (bool(lost), len(lost) > 1) == (recorded['first_loss'], recorded['secondary'])
        assert raw['metrics']['mission_success'] == recorded['success']
        visible = [frame['target_detection'] for frame in raw['sensors']]
        visible.extend([False] * max(0, round(config['episode_s']/dt) - len(visible)))
        miss = dt * max((sum(1 for _ in run) for seen, run in groupby(visible) if not seen), default=0)
        assert matches(miss, recorded['longest_miss_s'])
        activation = Counter()
        if arm == TREATMENT:
            portfolio = requests[0]['info']['v67_portfolio']
            worker = raw['v67_completed_worker']
            assert portfolio == recorded['portfolio'] and worker == recorded['worker_completed']
            granted = portfolio['credit']['granted']
            assert granted in (0, 7) and portfolio['fallback']['charge'] <= 17+granted
            assert portfolio['fallback']['charge']+worker['charge'] <= work[0]
            assert not granted or (worker['charge'] == 0 and not worker['generated'])
            receipt_gate, certificate_gate = protocol.treatment.POLICY[TREATMENT]
            assert portfolio['absolute_selection_deadline_ms'] == certificate_gate
            issued = portfolio['selection'] == 'structured'
            if issued:
                assert worker['generated'] and portfolio['structured'] == worker
                assert portfolio['received_ms'] <= receipt_gate
                assert portfolio['certified_ready_ms'] <= certificate_gate
                assert requests[0]['info']['early_window']['issued']
            activation.update(fallback=not issued, topup=bool(granted), bank_generated=bool(worker['generated']),
                structured_issued=issued, shared_yaw_issued=sum(bool(q.get('onboard_release', {}).get('shared_yaw_v64'))
                    for q in requests), native_deadline_discard=bool(worker['generated'] and not issued))
            activation[recorded['stages_v69']['disposition']] += 1
        else:
            connector = [request['info'].get('connector', {}) for request in requests]
            activation.update(connector_attempts=sum(bool(item.get('attempted')) for item in connector),
                              connector_selections=sum(bool(item.get('selected')) for item in connector))
        reports[arm] = dict(success=recorded['success'], first_on_time=on_time, first_loss=bool(lost),
            secondary=len(lost)>1, uninterrupted=not lost, physical_failure=replay['physical_failure'],
            cubic_failures=len(replay['cubic_failures']), miss=miss, plan_ms=timings, releases=releases,
            first_release_s=requests[0]['release_t'], peak_q=max(work), activation=dict(activation),
            first_recovery_delay_s=recovery['recovery_time_s'] if recovery else None,
            secondary_on_time=bool(later_recovery and later_recovery['recovered_at'] <= later_recovery['deadline']+1.e-8),
            false_negatives=sum(item['actual_false_negative'] for item in raw['sensor_delivery']))
    assert len(first_digests) == 1
    return dict(geometry=row['geometry'], mode=row['mode'], group=row['group'], channel=row['channel'],
                input_sha256=row['input_sha256'], caller_core=row['caller_core'], **reports)


def inspect_job(job):
    return inspect(*job)


def p95(values):
    return float(np.quantile(values, .95)) if len(values) else None


def summarize(rows, arm):
    samples = [row[arm] for row in rows]
    calls = [x for sample in samples for x in sample['plan_ms']]
    first = [sample['plan_ms'][0] for sample in samples]
    confirmation = [sample['first_recovery_delay_s'] for sample in samples if sample['first_recovery_delay_s'] is not None]
    activation = Counter()
    for sample in samples:
        activation.update(sample['activation'])
    return dict(episodes=len(rows), **{field: sum(sample[field] for sample in samples) for field in RATE_FIELDS},
        recovered_on_time_after_loss=sum(sample['first_loss'] and sample['first_on_time'] for sample in samples),
        second_recovered_on_time=sum(sample['secondary_on_time'] for sample in samples),
        first_confirmation_delay_p95_s=p95(confirmation), first_confirmation_delay_sample=len(confirmation),
        longest_miss_p95_s=p95([sample['miss'] for sample in samples]),
        mean_longest_miss_s=float(np.mean([sample['miss'] for sample in samples])),
        physical_failures=sum(bool(sample['physical_failure']) for sample in samples),
        cubic_failures=sum(sample['cubic_failures'] for sample in samples),
        false_negatives=sum(sample['false_negatives'] for sample in samples), peak_q=max(sample['peak_q'] for sample in samples),
        plan_calls=len(calls), plan_p95_ms=p95(calls), first_plan_p95_ms=p95(first),
        calls_over_100=sum(x>100. for x in calls), first_calls_over_100=sum(x>100. for x in first),
        waits_over_300_ms=sum(x>3 for sample in samples for x in sample['releases']),
        first_release_s=dict(Counter(f"{sample['first_release_s']:.1f}" for sample in samples)),
        activation=dict(activation))


def block_quantiles(blocks, weights):
    """Quantile of the pooled calls after resampling complete topology blocks."""
    values = np.concatenate(blocks)
    labels = np.repeat(np.arange(len(blocks)), [len(block) for block in blocks])
    order = np.argsort(values)
    values, labels = values[order], labels[order]
    quantiles = []
    for chunk in np.array_split(weights, ceil(len(weights)/512)):
        cdf = np.cumsum(chunk[:, labels], axis=1, dtype=np.int32)
        positions = .95*(cdf[:, -1] - 1)
        lower, upper = np.floor(positions).astype(int), np.ceil(positions).astype(int)
        left = values[(cdf <= lower[:, None]).sum(axis=1)]
        right = values[(cdf <= upper[:, None]).sum(axis=1)]
        quantiles.extend(left + (right-left)*(positions-lower))
    return np.asarray(quantiles)


def paired(rows, draws):
    by_geometry = defaultdict(list)
    for row in rows:
        by_geometry[row['geometry']].append(row)
    blocks = [by_geometry[key] for key in sorted(by_geometry)]
    assert len({len(block) for block in blocks}) == 1
    count = len(blocks)
    indices = np.random.default_rng(7601).integers(count, size=(draws, count))
    weights = np.count_nonzero(indices[:, :, None] == np.arange(count), axis=1)
    estimates = {}
    for arm in ARMS:
        result = {}
        for field in (*RATE_FIELDS, 'mean_longest_miss_s'):
            key = 'miss' if field == 'mean_longest_miss_s' else field
            means = np.asarray([np.mean([row[arm][key] for row in block]) for block in blocks])
            result[field] = float(np.mean(means)), np.mean(means[indices], axis=1)
        for field in ('plan_p95_ms', 'first_plan_p95_ms'):
            timing = [np.asarray([x for row in block for x in (row[arm]['plan_ms'][:1]
                     if field == 'first_plan_p95_ms' else row[arm]['plan_ms'])]) for block in blocks]
            result[field] = p95(np.concatenate(timing)), block_quantiles(timing, weights)
        estimates[arm] = result
    result = {}
    for arm in ARMS[:-1]:
        intervals = {}
        for field in INTERVAL_FIELDS:
            target, target_draws = estimates[TREATMENT][field]
            control, control_draws = estimates[arm][field]
            intervals[field] = dict(delta=target-control,
                ci95=np.quantile(target_draws-control_draws, [.025, .975]).tolist())
        discordant = {key: dict(target_only=sum(row[TREATMENT][key] and not row[arm][key] for row in rows),
                               control_only=sum(row[arm][key] and not row[TREATMENT][key] for row in rows)) for key in RATE_FIELDS}
        result[arm] = dict(intervals=intervals, discordant=discordant, identical_first_release=sum(
            row[TREATMENT]['first_release_s'] == row[arm]['first_release_s'] for row in rows))
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ('lock', 'prior', 'run', 'out'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--draws', type=int, default=20000)
    args = parser.parse_args()
    lock, reg, recorded = (IO.read(path) for path in (args.lock, args.run/'registration.json', args.run/'summary.json'))
    assert recorded['registration_sha256'] == IO.sha(args.run/'registration.json')
    assert reg['lock_sha256'] == IO.sha(args.lock) and reg['prior_sha256'] == IO.sha(args.prior/'summary.json')
    assert all(IO.sha(ROOT/source) == digest for source, digest in reg['source_sha256'].items())
    locked = {(case['geometry'], mode): case for case in lock['cases'] for mode in case['modes']}
    anchors = {(row['geometry'], row['mode']): row['anchor_sha256'] for row in reg['anchors']}
    assert not reg['smoke'] and set(anchors) == set(locked) and len(locked) == 72
    rows_by_key = {(row['geometry'], row['mode'], row['channel']): row for row in recorded['rows']}
    expected = {(name, mode, channel) for name, mode in locked for channel in reg['channels']}
    assert set(rows_by_key) == expected and len(rows_by_key) == len(recorded['rows'])
    jobs = []
    for (name, mode), case in locked.items():
        file = args.prior/'sources'/f'{name}_{mode}_anchor.json'
        assert anchors[name, mode] == IO.sha(file)
        anchor = IO.read(file)
        for channel in reg['channels']:
            row = rows_by_key[name, mode, channel]
            assert row['input_sha256'] == anchor['input_sha256'] and row['group'] == case['group']
            assert row == IO.read(args.run/f'{name}_{mode}_{channel}_paired.json')
            jobs.append((row, args.run, case['world'], lock['config'], anchor))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(inspect_job, jobs))
    channels = {}
    for channel in reg['channels']:
        subset = [row for row in rows if row['channel'] == channel]
        family = {}
        for name in sorted({row['group'] for row in subset}):
            group = [row for row in subset if row['group'] == name]
            family[name] = dict(by_arm={arm: summarize(group, arm) for arm in ARMS}, paired=paired(group, args.draws))
        layout = {name: {arm: summarize([row for row in subset if row['geometry'] == name], arm) for arm in ARMS}
                  for name in sorted({row['geometry'] for row in subset})}
        channels[channel] = dict(by_arm={arm: summarize(subset, arm) for arm in ARMS},
                                 by_family=family, by_layout=layout, paired=paired(subset, args.draws))
    result = dict(schema='v76_frozen_v75_matrix_audit', lock_sha256=reg['lock_sha256'],
        run_registration_sha256=recorded['registration_sha256'], summary_sha256=IO.sha(args.run/'summary.json'),
        independent_geometry_and_observation_replay=True, topology_blocks=12, anchors=72, groups=len(rows),
        raw_episodes=len(rows)*len(ARMS), bootstrap_draws=args.draws, paired_delta='V69 minus baseline',
        metrics_note='First on time includes uninterrupted trials. Confirmation-delay P95 is conditional on recorded recovery.',
        channels=channels)
    IO.write(args.out, IO.clean(result))


if __name__ == '__main__':
    main()
