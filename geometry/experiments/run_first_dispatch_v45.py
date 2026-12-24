"""Compare V45 first-request routing with the archived V44 portfolio."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.run_online_corridor_v44 import harness, with_fallback
from ravp.first_dispatch_v45 import build_corridor as selected
from ravp.guarded_corridor_v44 import build_corridor as previous


REFERENCE = '3d9fb07e81c088c8084c1c797a21b41637fdf6fed3b9530b49e7a7c2a12f7b76'
V44 = 'guarded_v44'
V45 = 'dispatch_v45'
SCHEMA = 'paired_first_dispatch_v45'
PROTOCOL = """Both arms replay identical native anchors, 200 ms transport,
100 ms modeled compute, Q24, up to seven early rows and 10 s task deadlines.
V45 uses V43 for the original short overlap, one compact face-template solve in
supported long-wing layouts, and the unchanged native generic planner directly
in the empirically identified high-gap long-wing layouts. Wall time includes
route selection, all solver work, complete candidate scoring and fallback."""


def frozen_builders(reference, _variants):
    read,sha = harness.base.READ,harness.base.SHA
    if sha(reference)!=REFERENCE:
        raise ValueError('Expected the archived V44 protected portfolio plan')
    sources = read(reference)['source_sha256']
    assert sources=={name:sha(ROOT/name) for name in sources}
    names = ('experiments/run_first_dispatch_v45.py','ravp/first_dispatch_v45.py')
    sources.update({name:sha(ROOT/name) for name in names})
    return sources,{V44:with_fallback(previous,V44),V45:selected}


def run(args):
    if args.cohort=='independent':
        read,sha = harness.base.READ,harness.base.SHA
        if (sha(args.map_lock),sha(args.receipt))!=(args.lock_sha,args.receipt_sha):
            raise ValueError('Use the exact V44 holdout registration and input receipt')
        assert not read(args.map_lock)['treatment_outcomes_used']
        assert read(args.receipt)['manifest_sha256']==sha(args.checkpoint_root/'manifest.json')
    with patch.multiple(harness,SCHEMA=SCHEMA,PROTOCOL=PROTOCOL,sources_and_builders=frozen_builders):
        return harness.run(args)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint-root','receipt','map-lock','reference','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--registration',type=Path)
    p.add_argument('--lock-sha')
    p.add_argument('--receipt-sha')
    p.add_argument('--cohort',choices=('original','fixed','fresh','independent'),required=True)
    p.add_argument('--selection',choices=('full-even','full-odd'),required=True)
    p.add_argument('--cpu',type=int,required=True)
    p.set_defaults(geometry=None,variants=None)
    args=p.parse_args()
    print(json.dumps(run(args)),flush=True)
