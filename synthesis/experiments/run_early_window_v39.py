"""Pair native early-window methods on exact V38 inputs and Q24."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_two_windows_v38 as base
from ravp.planner_early_window_v39 import Planner, ShadowPlanner
from ravp.two_window_bank_v38 import build_bank, MAX_PATHS


REFERENCE_SHA = '1a0a5ddc387305caeaafc22da769efeb22f1d9921ea90f9cb817ce66cbf540bb'
SCHEMA = 'paired_early_window_v39'
METHODS = {
    'two_windows_v38': base.Planner,
    'shadow_v39': ShadowPlanner,
    'early_v39': Planner,
}
TECHNICAL = ('hard_3212','hard_3213','hard_3216','hard_3217','hard_3220','hard_3221')
PROTOCOL = '''V39 tests whether a path over two windows can be computed from the
first scheduled release with unresolved hypotheses. V38 is the reference.
The shadow arm computes and charges the same first policy bank as V39, then
continues normal rolling. Both use exact physical time and request-time
observations. All arms run on the same 200 ms transport, modeled 100 ms
compute slot, Q24, checkpoint and 10 s task endpoint. P95 is measured.
'''


def run(args):
    if base.SHA(args.reference)!=REFERENCE_SHA:
        raise ValueError('Expected the frozen V38 original-even plan')
    sources = base.READ(args.reference)['source_sha256']
    assert sources=={name:base.SHA(ROOT/name) for name in sources}
    files = ('experiments/run_early_window_v39.py','ravp/planner_early_window_v39.py',
             'ravp/early_trunk_v39.py','ravp/early_suffix_v39.py')
    sources = dict(sources,**{name:base.SHA(ROOT/name) for name in files})
    is_pilot = args.selection=='pilot'
    selected,seeds,manifest = base.roster(args)
    if is_pilot:
        selected = [case for case in selected if case['geometry_id'] in TECHNICAL]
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
        for geometry in (base.windows_v2,base.planner_budget_v7,base.planner_search_v8,base.window_chain_fast_v22):
            stack.enter_context(patch.object(geometry,'segment_aabb_intersects',base.axis_slabs))
        result = engine.run(args.checkpoint_root,args.out,cohort='fresh',cpu=args.cpu,
                            checkpoint_ids=[case['checkpoint_id'] for case in selected],dry_run=args.dry_run)
    (args.out/'map_lock_v39.json').write_bytes(args.map_lock.read_bytes())
    base.v36.json_new(args.out/'roster_v39.json',dict(schema=SCHEMA,selection=args.selection,
        cohort=args.cohort,selected=selected,plan_sha256=base.SHA(args.out/'plan.json'),
        manifest_sha256=manifest,map_lock_sha256=base.SHA(args.map_lock),
        receipt_sha256=base.SHA(args.receipt)))
    return result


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
