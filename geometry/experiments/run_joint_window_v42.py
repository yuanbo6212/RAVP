"""Replay delayed observation-corridor planners from frozen native anchors."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from importlib import import_module
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.run_corridor_margin_v41 import BANKS as REFERENCES
from experiments.run_corridor_margin_v41 import FRESH_LOCK, FRESH_MANIFEST, FRESH_RECEIPT, base
from ravp import early_trunk_v39, planner_corridor_v40, planner_early_window_v39
from ravp.two_window_bank_v38 import MAX_PATHS, build_bank


REFERENCE_SHA = '9d81b09e62851908f83ec55f7cfabf13acec36a08fb081045f94964c88ece2ff'
SCHEMA = 'paired_joint_observation_windows_v42'
MODULES = {'joint_v42': 'ravp.joint_window_margin_v42', 'traffic_v42': 'ravp.timed_traffic_v42'}
PROTOCOL = """All arms start from the same native 0.8 s checkpoint and run to
10 s with 200 ms transport, a 100 ms modeled compute slot, Q24 and at most seven
complete early rows. A row is a full trajectory checked across the belief
support. Observation branches used in execution are selected from actual
request-time history. V41-fresh was used for V42 mechanism diagnosis.
Measured planner durations are stored separately from modeled delay."""


def sources_and_builders(reference, variants):
    if base.SHA(reference) != REFERENCE_SHA:
        raise ValueError('Expected the archived V41 original-even plan')
    sources = base.READ(reference)['source_sha256']
    if any(base.SHA(ROOT/name) != expected for name,expected in sources.items()):
        raise ValueError('Archived reference sources differ')
    builders = dict(REFERENCES)
    names = ['experiments/run_joint_window_v42.py']
    for arm in variants:
        module = import_module(MODULES[arm])
        builders[arm] = module.build_corridor
        names.append(MODULES[arm].replace('.', '/')+'.py')
    sources.update({name:base.SHA(ROOT/name) for name in names})
    return sources,builders


def run(args):
    sources, builders = sources_and_builders(args.reference, args.variants)
    selected, seeds, manifest = base.roster(args)
    if args.cohort == 'fresh':
        inputs = (base.SHA(args.map_lock), manifest, base.SHA(args.receipt))
        if inputs != (FRESH_LOCK, FRESH_MANIFEST, FRESH_RECEIPT):
            raise ValueError('Expected the frozen V41 fresh inputs')
    if args.geometry:
        selected = [row for row in selected if row['geometry_id'] in args.geometry]
        if {row['geometry_id'] for row in selected} != set(args.geometry):
            raise ValueError('Selected geometry absent from roster')

    engine = base.v36.v35.ENGINE
    execute_episode = engine.execute_episode
    planner = planner_corridor_v40.Planner
    arms = {arm:dict(module=planner.__module__,planner_class=planner.__name__,role=arm)
            for arm in builders}

    def execute(runtime, _default, method, world, config, checkpoint):
        with (patch.object(planner_corridor_v40, 'build_corridor', builders[method]),
              patch.multiple(base.planner_natural_window_v35,build_bank=build_bank,MAX_PATHS=MAX_PATHS)):
            return execute_episode(runtime,planner,method,world,config,checkpoint)

    with ExitStack() as stack:
        stack.enter_context(patch.multiple(engine,METHODS=tuple(arms),ARM_BINDINGS=arms,SCHEMA=SCHEMA,
            FRESH_MANIFEST_SHA256=manifest,FRESH_SEEDS=seeds,PROTOCOL=PROTOCOL,execute_episode=execute))
        stack.enter_context(patch.object(engine.shared,'source_hashes',lambda:dict(sources)))
        stack.enter_context(patch.object(early_trunk_v39,'HEADING_DEGREES',early_trunk_v39.HEADING_DEGREES[:1]))
        stack.enter_context(patch.object(planner_early_window_v39,'MAX_EARLY_UNITS',7))
        for geometry in (base.windows_v2,base.planner_budget_v7,base.planner_search_v8,base.window_chain_fast_v22):
            stack.enter_context(patch.object(geometry,'segment_aabb_intersects',base.axis_slabs))
        result = engine.run(args.checkpoint_root,args.out,cohort='fresh',cpu=args.cpu,
            checkpoint_ids=[row['checkpoint_id'] for row in selected])
    (args.out/'map_lock_v42.json').write_bytes(args.map_lock.read_bytes())
    base.v36.json_new(args.out/'roster_v42.json',dict(schema=SCHEMA,selection=args.selection,
        cohort=args.cohort,selected=selected,plan_sha256=base.SHA(args.out/'plan.json'),
        manifest_sha256=manifest,map_lock_sha256=base.SHA(args.map_lock),receipt_sha256=base.SHA(args.receipt)))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint-root','receipt','map-lock','reference','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--registration',type=Path)
    parser.add_argument('--cohort',choices=('original','fixed','fresh'),required=True)
    parser.add_argument('--selection',choices=('pilot','full-even','full-odd'),required=True)
    parser.add_argument('--geometry',nargs='+')
    parser.add_argument('--variants',nargs='+',choices=tuple(MODULES),default=['joint_v42'])
    parser.add_argument('--cpu',type=int,required=True)
    print(json.dumps(run(parser.parse_args())),flush=True)
