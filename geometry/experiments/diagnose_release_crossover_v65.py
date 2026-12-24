"""Replay the three held-out reversals with only first-release compute fixed."""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import gzip
import json
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import run_combined_v64 as combined


IO = combined.IO
RUNTIME = combined.RUNTIME
STAGGERED = RUNTIME.STAGGERED
STOCK_RUNTIME = RUNTIME.live_runtime
STOCK_STAGE_SPAN = STAGGERED.stage_span
STOCK_STAGE_REBUILD = STAGGERED.stage_rebuild


def crossed_runtime(timed_ms):
    def span(source):
        source = STOCK_STAGE_SPAN(source)
        assert source.count('spent = max(COMPUTE_SLOT_MS,') == 5
        return source.replace('spent = max(COMPUTE_SLOT_MS,',
                              f'spent = {timed_ms}. if ordinal==1 else max(COMPUTE_SLOT_MS,')

    def rebuild(source):
        source = STOCK_STAGE_REBUILD(source)
        marker = 'initial_wait = release_steps(TRANSPORT_MS+max(COMPUTE_SLOT_MS,elapsed),c.dt)'
        assert source.count(marker) == 1
        return source.replace(marker, 'initial_wait = release_steps(TRANSPORT_MS+'
                              f'({timed_ms}. if ordinal==1 else max(COMPUTE_SLOT_MS,elapsed)),c.dt)')

    def runtime(sensor, planner):
        with patch.multiple(STAGGERED, stage_span=span, stage_rebuild=rebuild):
            return STOCK_RUNTIME(sensor, planner)

    return runtime


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--lock',type=Path,required=True)
    parser.add_argument('--prior',type=Path,required=True)
    parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    lock = IO.read(args.lock)
    defects = IO.read(args.raw/'failure_attribution.json')
    assert defects['lock_sha256'] == IO.sha(args.lock)
    assert defects['summary_sha256'] == IO.sha(args.raw/'summary.json')
    cases = {case['geometry']:case for case in lock['cases']}
    arms = combined.ARMS
    reaches = []
    for timed_ms in (100,120):
        output = args.out/str(timed_ms)
        output.mkdir(parents=True)
        for defect in defects['regressions']:
            geometry, channel, mode = (defect[k] for k in ('geometry','channel','mode'))
            source = args.prior/'sources'/f'{geometry}_{mode}_anchor.json'
            with patch.object(combined, 'CHANNELS', (channel,)), \
                    patch.object(RUNTIME, 'live_runtime', crossed_runtime(timed_ms)):
                row, = combined.evaluate((cases[geometry],mode,lock['config'],IO.read(source),output))
            for arm in arms:
                with gzip.open(output/row[arm]['file'],'rt') as raw:
                    requests = IO.boundary.fresh(json.load(raw))
                q = requests[0]
                assert q['compute_wall_used_ms'] == timed_ms
                assert q['wait_steps'] == (3 if timed_ms==100 else 4)
                assert all(r['compute_wall_used_ms'] >= 100 for r in requests[1:])
                row[arm].update(raw_first_elapsed_ms=q['external_total_ms'],
                    first_used_compute_ms=q['compute_wall_used_ms'], forecast_release_s=q['planned_t'],
                    later_releases_s=[x['release_t'] for x in requests[1:]])
            reaches.append(dict(row, first_compute_intervention_ms=timed_ms, anchor_sha256=IO.sha(source)))
    IO.write(args.out/'summary.json',IO.clean(dict(schema='v65_timing_intervention',
        source=IO.sha(args.raw/'summary.json'), first_compute_ms=(100,120), later_compute='measured', rows=reaches)))


if __name__=='__main__':
    main()
