"""Pair V39 seven rows, charged corridor shadow and V40 rollout."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_early_window_v39 as previous
from experiments.run_early_window_v39 import base
from ravp import early_trunk_v39, planner_early_window_v39
from ravp.planner_corridor_v40 import Planner, ShadowPlanner
from ravp.two_window_bank_v38 import build_bank, MAX_PATHS


REFERENCE_SHA = '8f7114e0667975cf3ded27783dc3c29a795e2cb6bbdfe229e8504d44b1700051'
SCHEMA = 'paired_moving_corridor_v40'
METHODS = {
    'early_v39': planner_early_window_v39.Planner,
    'shadow_v40': ShadowPlanner,
    'corridor_v40': Planner,
}
PROTOCOL = '''V40 online delayed corridor comparison. All methods start at a
frozen 0.8 s checkpoint with 200 ms transport, a 100 ms modeled compute slot,
the same physical Q24 and 10 s terminal task. Reference V39 uses one shared
primitive and up to seven early rows. When supported geometry provides a
coupled corridor bank, both new arms build and charge it within the same cap.
Only V40 issues the corridor when all supported observation groups are valid.
The reference and both new variants use the same original V39 fallback bank.
'''


def run(args):
    if base.SHA(args.reference)!=REFERENCE_SHA:
        raise ValueError('Expected the exact seven-row V39 original plan')
    sources = base.READ(args.reference)['source_sha256']
    assert sources=={name:base.SHA(ROOT/name) for name in sources}
    files = ('experiments/run_corridor_v40.py','ravp/planner_corridor_v40.py','ravp/moving_corridor_v40.py')
    sources = dict(sources,**{name:base.SHA(ROOT/name) for name in files})
    selected,seeds,manifest = base.roster(args)
    if args.selection=='pilot':
        selected = [case for case in selected if case['geometry_id'] in previous.TECHNICAL]
        assert len(selected)==36
    engine = base.v36.v35.ENGINE
    original = engine.execute_episode
    arms = {arm:dict(module=planner.__module__,planner_class=planner.__name__,
                     role=arm) for arm,planner in METHODS.items()}

    def execute(runtime,_default,method,world,config,checkpoint):
        planner = METHODS[method]
        with patch.multiple(base.planner_natural_window_v35,build_bank=build_bank,MAX_PATHS=MAX_PATHS):
            raw = original(runtime,planner,method,world,config,checkpoint)
        raw['metrics']['actual_planner_class'] = planner.__name__
        return raw

    settings = dict(METHODS=tuple(arms),ARM_BINDINGS=arms,SCHEMA=SCHEMA,
                    FRESH_MANIFEST_SHA256=manifest,FRESH_SEEDS=seeds,PROTOCOL=PROTOCOL,
                    execute_episode=execute)
    with ExitStack() as stack:
        stack.enter_context(patch.multiple(engine,**settings))
        stack.enter_context(patch.object(engine.shared,'source_hashes',lambda:dict(sources)))
        stack.enter_context(patch.object(early_trunk_v39,'HEADING_DEGREES',early_trunk_v39.HEADING_DEGREES[:1]))
        stack.enter_context(patch.object(planner_early_window_v39,'MAX_EARLY_UNITS',7))
        for geometry in (base.windows_v2,base.planner_budget_v7,base.planner_search_v8,base.window_chain_fast_v22):
            stack.enter_context(patch.object(geometry,'segment_aabb_intersects',base.axis_slabs))
        outcome = engine.run(args.checkpoint_root,args.out,cohort='fresh',cpu=args.cpu,
                             checkpoint_ids=[case['checkpoint_id'] for case in selected],dry_run=args.dry_run)
    (args.out/'map_lock_v40.json').write_bytes(args.map_lock.read_bytes())
    base.v36.json_new(args.out/'roster_v40.json',dict(schema=SCHEMA,selection=args.selection,
        cohort=args.cohort,selected=selected,plan_sha256=base.SHA(args.out/'plan.json'),
        manifest_sha256=manifest,map_lock_sha256=base.SHA(args.map_lock),
        receipt_sha256=base.SHA(args.receipt)))
    return outcome


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('checkpoint-root','receipt','map-lock','reference','out'):
        parser.add_argument('--'+option,type=Path,required=True)
    parser.add_argument('--registration',type=Path)
    parser.add_argument('--cpu',type=int,required=True)
    parser.add_argument('--cohort',choices=('original','independent'),required=True)
    parser.add_argument('--selection',choices=('pilot','full-even','full-odd'),required=True)
    parser.add_argument('--dry-run',action='store_true')
    print(json.dumps(run(parser.parse_args())),flush=True)
