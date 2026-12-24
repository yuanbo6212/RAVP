"""Compare the signed-reserve V41 bank with corrected V40 on frozen inputs."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.run_corridor_v40 import base
from ravp import early_trunk_v39, planner_corridor_v40, planner_early_window_v39
from ravp.corridor_forward_v40 import build_corridor as v40
from ravp.corridor_margin_v41 import build_corridor as v41
from ravp.two_window_bank_v38 import build_bank, MAX_PATHS


REFERENCE_SHA = '8005d46e92791bc7e19ebf624a3c2ff0aaa3183bcc0039402c931df7391927be'
FRESH_LOCK = '4cf97d011b67ce6fdebe245f1d54849d815553839482cff0261ec933a14ae016'
FRESH_MANIFEST = 'c6d87dc1df946c39562ed9fb43557292f905b9972792ea813c3d0fc78a884aa0'
FRESH_RECEIPT = '3f018c146f2f5aee13183d689d9f4ef5f8b722fc2c15891ce34c8dbfb62d2f23'
SCHEMA = 'paired_corridor_reserve_v41'
BANKS = {'corridor_v40':v40,'margin_v41':v41}
PROTOCOL = '''V41 compares the corrected V40 transition bank with a max-min
signed reserve for terminal line-of-sight and traffic clearance, at identical
case inputs. All arms use 200 ms transport, 100 ms modeled compute, 10 s task,
Q24 and at most seven fully checked early rows. The actual tracking rule
requires two observed frames in every condition. Latency is measured externally.
The prospective roster was registered without treatment outcomes.'''


def run(args):
    if base.SHA(args.reference)!=REFERENCE_SHA:
        raise ValueError('Expected the exact corrected V40 reference plan')
    sources = base.READ(args.reference)['source_sha256']
    assert sources=={name:base.SHA(ROOT/name) for name in sources}
    new = ('experiments/run_corridor_margin_v41.py','ravp/corridor_margin_v41.py')
    sources = dict(sources,**{name:base.SHA(ROOT/name) for name in new})
    selected,seeds,manifest = base.roster(args)
    if args.cohort=='fresh':
        if (base.SHA(args.map_lock),manifest,base.SHA(args.receipt))!=(FRESH_LOCK,FRESH_MANIFEST,FRESH_RECEIPT):
            raise ValueError('Fresh V41 inputs differ from the frozen study')
    elif args.selection=='pilot':
        selected = [case for case in selected if case['geometry_id'] in ('hard_3220','hard_3221')]
        assert len(selected)==12
    engine = base.v36.v35.ENGINE
    original = engine.execute_episode
    cls = planner_corridor_v40.Planner
    arms = {name:dict(module=cls.__module__,planner_class=cls.__name__,role=name) for name in BANKS}

    def execute(runtime,_default,method,world,config,checkpoint):
        with (patch.object(planner_corridor_v40,'build_corridor',BANKS[method]),
              patch.multiple(base.planner_natural_window_v35,build_bank=build_bank,MAX_PATHS=MAX_PATHS)):
            return original(runtime,cls,method,world,config,checkpoint)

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
                             checkpoint_ids=[case['checkpoint_id'] for case in selected])
    (args.out/'map_lock_v41.json').write_bytes(args.map_lock.read_bytes())
    base.v36.json_new(args.out/'roster_v41.json',dict(schema=SCHEMA,selection=args.selection,
        cohort=args.cohort,selected=selected,plan_sha256=base.SHA(args.out/'plan.json'),
        manifest_sha256=manifest,map_lock_sha256=base.SHA(args.map_lock),receipt_sha256=base.SHA(args.receipt)))
    return outcome


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('checkpoint-root','receipt','map-lock','reference','out'):
        parser.add_argument('--'+option,type=Path,required=True)
    parser.add_argument('--registration',type=Path)
    parser.add_argument('--cohort',choices=('original','fixed','fresh'),required=True)
    parser.add_argument('--selection',choices=('pilot','full-even','full-odd'),required=True)
    parser.add_argument('--cpu',type=int,required=True)
    print(json.dumps(run(parser.parse_args())),flush=True)
