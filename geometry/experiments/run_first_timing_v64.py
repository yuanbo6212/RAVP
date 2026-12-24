"""Pair first release latency after an output-equivalent motion calculation."""
from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import run_integrated_full_v63 as full
from ravp import bridged_windows_v27, early_suffix_v39, early_trunk_v39, first_timing_v64, flow_candidates_v6


IO = full.IO
RUNTIME = full.CONTINUOUS
ARMS = ('stock', 'fast_motion')


class FirstReleaseCaptured(Exception):
    """The real scheduler has calculated and reached the first measured release."""


@contextmanager
def optimized_motion():
    pairs = (('staged_paths', bridged_windows_v27.staged_paths, first_timing_v64.staged_paths),
             ('track_yaw_batch', flow_candidates_v6.track_yaw_batch, first_timing_v64.track_yaw_batch))
    excluded = (bridged_windows_v27, flow_candidates_v6, first_timing_v64)
    modules = {early_trunk_v39,early_suffix_v39}
    modules.update(module for name,module in tuple(sys.modules.items())
                   if name.startswith('ravp.') and module is not None and module not in excluded)
    with ExitStack() as stack:
        for module in modules:
            for key, old, new in pairs:
                if getattr(module,key,None) is old:
                    stack.enter_context(patch.object(module,key,new))
        yield


def signature(value):
    payload = json.dumps(IO.clean(RUNTIME.json_keys(value)), sort_keys=True, separators=(',',':'))
    return sha256(payload.encode('utf8')).hexdigest()


def measured(case, mode, config, anchor, channel, fast):
    captured = {}
    candidate, request_info = None, None
    sensor = IO.boundary.Sensor(IO.boundary.CHANNELS[channel])
    parent = RUNTIME.planner_type(True)

    class Measured(parent):
        def decide(self, *args, **kwargs):
            nonlocal candidate, request_info
            candidate, request_info = super().decide(*args, **kwargs)
            return candidate, request_info

        def onboard_select(self, decision, state, mask, status):
            _,_,selection = super().onboard_select(decision,state,mask,status)
            early = dict(request_info['early_window'])
            if 'corridor' in early:
                early['corridor'] = {key:value for key,value in early['corridor'].items() if key!='solver_ms'}
            captured.update(first_ms=decision['external_total_ms'], released_s=decision['release_t'],
                wait_steps=decision['wait_steps'], issue=early['issued'], units=request_info['candidate_work']['total'],
                catalogue_sha256=signature((candidate,early,request_info['candidate_work'])),
                initial_sha256=signature(tuple(decision[k] for k in RUNTIME.FIRST_INPUTS)),
                release_mask=mask, release_selection=selection)
            raise FirstReleaseCaptured

    live = RUNTIME.live_runtime(sensor,Measured)
    with ExitStack() as stack:
        if fast:
            stack.enter_context(optimized_motion())
        stack.enter_context(patch.object(IO.roster.old.runtime,'resume_episode',live))
        try:
            IO.roster.old.execute(full.build_first,case['world'],config,anchor)
        except FirstReleaseCaptured:
            pass
        else:
            raise RuntimeError(f"Missing first release for {case['geometry']} mode {mode}")
    return IO.clean(captured)


def pair(job):
    case, mode, config, anchor = job
    rows = []
    for index,channel in enumerate(full.CHANNELS):
        row = dict(geometry=case['geometry'],mode=mode,channel=channel)
        order = ARMS if (mode+index+case['mirror'])%2==0 else ARMS[::-1]
        for arm in order:
            result = measured(case,mode,config,anchor,channel,arm==ARMS[1])
            row[arm] = result
        for key in ('initial_sha256','catalogue_sha256','issue','units'):
            assert row[ARMS[0]][key] == row[ARMS[1]][key], (row['geometry'], mode, channel, key, row)
        rows.append(row)
    return rows


def summary(rows):
    groups = {}
    for channel in full.CHANNELS:
        cases = [r for r in rows if r['channel']==channel]
        groups[channel] = dict(pairs=len(cases),same_catalogues=len(cases),
            released_earlier=sum(r['stock']['released_s']>r['fast_motion']['released_s'] for r in cases),
            released_later=sum(r['stock']['released_s']<r['fast_motion']['released_s'] for r in cases))
        for arm in ARMS:
            timing = [r[arm]['first_ms'] for r in cases]
            long_wing = [r[arm]['first_ms'] for r in cases if r['geometry'] in ('hard_6108','hard_6109')]
            groups[channel][arm] = dict(p95_ms=IO.percentile(timing),
                long_wing_p95_ms=IO.percentile(long_wing), over_100=sum(t>100. for t in timing))
    return groups


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--lock',type=Path,required=True)
    parser.add_argument('--prior',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    lock = IO.read(args.lock)
    prior = IO.read(args.prior/'summary.json')
    assert prior['lock_sha256'] == IO.sha(args.lock)
    anchors = {(r['geometry'],r['mode']):r['source']['anchor_sha256'] for r in prior['rows']
               if r['channel']=='archived_exact'}
    jobs = []
    for case in lock['cases']:
        for mode in case['modes']:
            source = args.prior/'sources'/f'{case["geometry"]}_{mode}_anchor.json'
            assert IO.sha(source)==anchors[case['geometry'],mode]
            jobs.append((case,mode,lock['config'],IO.read(source)))
    with ProcessPoolExecutor(max_workers=3) as executor:
        rows = [row for batch in executor.map(pair,jobs) for row in batch]
    results = summary(rows)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    IO.write(args.out,dict(lock_sha256=IO.sha(args.lock),summary=results,rows=rows))
    print(results,flush=True)


if __name__=='__main__':
    main()
