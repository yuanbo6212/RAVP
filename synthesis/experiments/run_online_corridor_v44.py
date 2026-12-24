"""Paired native replay of geometry-derived V44 online corridor builders."""
from __future__ import annotations

import argparse
from importlib import import_module
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_joint_window_v42 as harness
from ravp.corridor_traffic_margin_v43 import build_corridor as reference_bank


REFERENCE = '73b7f5352f7a2b32994e34cbf3c281fb4d513cbf4b458066fa330f8745d02ad3'
SCHEMA = 'online_delayed_corridor_v44'
PROTOCOL = """Start from the same 0.8 s native checkpoint. All methods use
200 ms transport, a 100 ms modeled compute slot, Q24, at most seven fully checked
early trajectories and the unchanged 10 s task deadline. External timing
includes geometry generation, continuous optimization, scoring, and command
queue construction. V44 candidate builders use only the current public world
forecast and anchor state. Actual observed support selects released suffixes.
The archived V43 fresh cohort was used for V44 design checks."""
MODULES = {'geometry_v44':'ravp.fast_witness_v44',
           'prototype_v44':'ravp.prototype_corridor_v44',
           'knots_v44':'ravp.corridor_knots_v44'}
DEPENDENCIES = {
    'geometry_v44':('ravp/reachable_split_v43.py','ravp/timed_traffic_v42.py'),
    'prototype_v44':('ravp/fast_convex_v44.py','ravp/reachable_split_v43.py','ravp/timed_traffic_v42.py'),
    'knots_v44':(),
}
BASE = 'traffic_margin_v43'


def with_fallback(build, label):
    def bank(*args):
        result = build(*args)
        if result is None:
            return reference_bank(*args)
        paths,block,proof = result
        assert 1<=len(paths)<=7
        return paths,block,dict(proof,online_builder=label)
    return bank


def frozen_builders(reference, variants):
    sha,read = harness.base.SHA,harness.base.READ
    if sha(reference)!=REFERENCE:
        raise ValueError('Expected the archived V43 original-even plan')
    sources = read(reference)['source_sha256']
    assert sources=={name:sha(ROOT/name) for name in sources}
    filenames = {'experiments/run_online_corridor_v44.py'}
    planners = {BASE:reference_bank}
    for arm in variants:
        module = import_module(MODULES[arm])
        filenames.add(MODULES[arm].replace('.','/')+'.py')
        filenames.update(DEPENDENCIES[arm])
        planners[arm] = with_fallback(module.build_corridor,arm)
    sources.update({name:sha(ROOT/name) for name in sorted(filenames)})
    return sources,planners


def run(args):
    with patch.multiple(harness,SCHEMA=SCHEMA,PROTOCOL=PROTOCOL,sources_and_builders=frozen_builders):
        return harness.run(args)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint-root','receipt','map-lock','reference','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--registration',type=Path)
    p.add_argument('--cohort',choices=('original','fixed','fresh'),required=True)
    p.add_argument('--selection',choices=('full-even','full-odd'),required=True)
    p.add_argument('--geometry',nargs='+')
    p.add_argument('--variants',nargs='+',choices=tuple(MODULES),required=True)
    p.add_argument('--cpu',type=int,required=True)
    args = p.parse_args()
    print(json.dumps(run(args)),flush=True)
