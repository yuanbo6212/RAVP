"""Pair the two V60 contingencies under the original branch-boundary protocol."""
from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gzip
import json
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import replay_branch_observations_v59 as prior
from experiments import replay_common_peer_fallback_v60 as common
from experiments import replay_peer13_resplit_v60 as split


CHANNELS = ('archived_exact', 'tolerant_clean', 'false_negative_6p7', 'false_negative_6p8')


def combined_planner(contract, prepare):
    base = common.extend_planner(contract)
    # Both prototypes are pinned to the versions used in their separate replays.
    # Compose their existing decisions at one release, with one candidate ledger.
    with patch.object(prior, 'planner_type', return_value=base):
        return split.contingency_planner(contract, prepare)


def execute_pair(job):
    seed, archive, source, witness, output = job
    entry, config, paths, _ = seed
    geometry = entry['geometry_id']
    mode = entry['source_mode']
    history = source['condition']
    meta = prior.read(paths[1])
    reference = common.episode(archive, source['staggered_v58'])
    anchor, contract = prior.boundary(reference, config)
    controllers = {
        'archived': prior.planner_type('release_selection', contract),
        'combined': combined_planner(contract, split.stored_candidate(witness)),
    }
    order = tuple(controllers) if mode % 2 == 0 else tuple(reversed(controllers))
    rows = []
    for channel in CHANNELS:
        row = dict(geometry=geometry, mode=mode, history=history, condition=channel,
                   anchor_source=source['staggered_v58']['sha256'])
        for arm in order:
            sensor = prior.Sensor(prior.CHANNELS[channel])
            resume = prior.sensor_runtime(sensor, controllers[arm])
            with patch.object(prior.runtime, 'resume_episode', resume):
                raw = prior.clean(prior.execute(prior.shared_prescreen_v55.build_corridor,
                                                meta, config, anchor))
            stats = common.audit(raw, reference, meta, config, anchor, sensor, contract)
            stats.update(split.check_peer(raw, config, meta, stats))
            assert not (stats['common'] and stats['peer13_used'])
            raw['sensor_delivery'] = prior.clean(sensor.log)
            path = output / f'{geometry}_{mode}_{history}_{channel}_{arm}.json.gz'
            with gzip.open(path, 'wt', encoding='utf8') as stream:
                json.dump(raw, stream, allow_nan=False, separators=(',', ':'))
            row[arm] = dict(stats, file=path.name, sha256=prior.sha(path))
        rows.append(row)
    print(geometry, mode, history, [(r['condition'], r['archived']['success'],
          r['combined']['success']) for r in rows], flush=True)
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folders', nargs=2, type=Path)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--witness', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    seeds, pins = prior.source_cases(args.folders, ('hard_5612', 'hard_5613'),
                                     'shared_prescreen_v55', 'development_v55')
    archived = prior.read(args.archive / 'summary.json')
    source = {(r['geometry'], r['mode'], r['condition']): r for r in archived['rows']}
    witnesses = {(r['geometry'], r['condition']): r for r in prior.read(args.witness)['rows']}
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = []
    for seed in seeds:
        geometry, mode = seed[0]['geometry_id'], seed[0]['source_mode']
        for history in ('natural', 'two_overruns'):
            jobs.append((seed, args.archive, source[geometry, mode, history],
                         witnesses[geometry, history], args.out))
    with ProcessPoolExecutor(max_workers=2) as executor:
        rows = [row for result in executor.map(execute_pair, jobs) for row in result]
    normalized = [dict(r, common_peer35=r['combined']) for r in rows]
    summary = common.summarize(normalized, CHANNELS)
    for channel, stats in summary.items():
        stats['combined'] = stats.pop('common_peer35')
        stats['combined']['peer13_used'] = sum(r['combined']['peer13_used'] for r in rows
                                               if r['condition'] == channel)
    sources = (__file__, common.__file__, split.__file__)
    prior.write(args.out / 'summary.json', prior.clean(dict(
        schema='v60_combined_common_and_conditioned_contingencies',
        sources={Path(path).name: prior.sha(path) for path in sources}, pins=pins,
        archived_sha256=prior.sha(args.archive / 'summary.json'),
        witness_sha256=prior.sha(args.witness),
        peer13_scope='Stored offline pair; time covers validation and release only.',
        summary=summary, rows=rows)))
    print(prior.clean(summary), flush=True)


if __name__ == '__main__':
    main()
