"""Serial, prespecified-map generalization experiment for window search.

The explicit geometry inventory is authoritative. Every episode uses the
frozen V7 external clock and task/sensor loop with a new V8 planner.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from experiments.run_budget_v7 import (
    ExternalClockPlanner, balanced_method_orders, frozen_episode, save, serial,
    summarize as frozen_summarize,
)
from ravp.planner_v2 import Config
from ravp.scenes_v2 import FAMILIES

METHODS = ('interleaved_100', 'visibility_100', 'window_100', 'full_nominal')
METHOD_ROLES = dict(main='window_100', interleaved='interleaved_100',
                    visibility='visibility_100', full='full_nominal')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        default=serial, allow_nan=False).encode()).hexdigest()


def source_hashes():
    return {path.relative_to(PROJECT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for folder in ('ravp', 'experiments', 'tests')
        for path in sorted((PROJECT/folder).glob('*.py'))
        if any(f'v{version}' in path.stem for version in range(2, 9))}


def geometry_inventory(families=FAMILIES, indices=range(10)):
    """Round-robin families within each index; no selection by task outcome."""
    return [dict(family=family, index=int(index), seed=1000+int(index),
                 geometry_id=f'{family}_{1000+int(index):03d}')
            for index in indices for family in families]


def physical_signature(world, config):
    """Ignore label/seed and fingerprint geometry plus six physical futures."""
    metadata = world.metadata()
    physical = {key: value for key, value in metadata.items() if key not in ('family', 'seed')}
    times = np.arange(int(round(config['episode_s']/config['dt']))+1)*config['dt']
    target, bus = world.predict(times)
    return digest(dict(world=physical, sensor_times=times, target=target, bus=bus))


def episode(planner, method, mode):
    if method not in METHODS:
        raise ValueError(method)
    # V7's wrapper validates its older arm names. The same underlying frozen
    # loop accepts V8 methods, with the identical outer decide clock.
    return frozen_episode(ExternalClockPlanner(planner), method, mode)


def prepare_worlds(out, geometries, config, world_factory):
    worlds, records = {}, []
    for item in geometries:
        family, index = item['family'], item['index']
        world = world_factory(family, index)
        if world.family != family or int(world.seed) != item['seed']:
            raise ValueError(f'Factory identity mismatch: {item}')
        manifest = getattr(world, 'generation_manifest', None)
        if manifest is None:
            raise ValueError(f'Factory must attach generation_manifest: {item}')
        case = Path(out)/item['geometry_id']
        case.mkdir()
        metadata = world.metadata()
        save(case/'world.json', metadata)
        save(case/'scene_manifest.json', manifest)
        record = dict(item, world_sha256=hashlib.sha256((case/'world.json').read_bytes()).hexdigest(),
            metadata_sha256=digest(metadata), physical_sha256=physical_signature(world, config),
            scene_manifest_sha256=hashlib.sha256((case/'scene_manifest.json').read_bytes()).hexdigest(),
            generation_manifest=manifest)
        records.append(record)
        worlds[item['geometry_id']] = world
    groups = defaultdict(list)
    for record in records:
        groups[record['physical_sha256']].append(record['geometry_id'])
    manifest = dict(status='prepared', geometries=records, geometry_count=len(records),
        unique_physical_worlds=len(groups),
        duplicate_physical_worlds=[dict(physical_sha256=key, geometry_ids=ids)
                                  for key, ids in groups.items() if len(ids) > 1])
    save(Path(out)/'scene_manifest.json', manifest)
    return worlds, manifest


def run_geometry(out, geometry, world, methods, config, planner_factory=None, episode_runner=episode):
    if planner_factory is None:
        from ravp.planner_search_v8 import Planner
        planner_factory = Planner
    case = Path(out)/geometry['geometry_id']
    rows, decisions, counts = [], defaultdict(list), Counter()
    begun = time.perf_counter()
    for method in methods:
        for mode in range(len(world.weights)):
            planner = planner_factory(world, Config(**config))
            result = episode_runner(planner, method, mode)
            save(case/f'{method}_mode{mode}.json', result)
            rows.append(dict(family=geometry['family'], seed=geometry['seed'], index=geometry['index'],
                geometry_id=geometry['geometry_id'], weight=float(world.weights[mode]), **result['metrics']))
            decisions[method].extend(result['decisions'])
            counts.update(planner.counts)
        print(json.dumps(dict(geometry_id=geometry['geometry_id'], method=method,
            completed=len(world.weights), elapsed_s=time.perf_counter()-begun)), flush=True)
    return rows, dict(geometry, elapsed_s=time.perf_counter()-begun,
        actual_method_order=list(methods), **counts), decisions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--families', nargs='+', default=list(FAMILIES))
    parser.add_argument('--indices', type=int, nargs='+', default=list(range(10)))
    parser.add_argument('--methods', nargs='+', default=list(METHODS))
    parser.add_argument('--workers', type=int, choices=(1,), default=1)
    parser.add_argument('--order-seed', type=int, default=20261117)
    parser.add_argument('--technical', action='store_true')
    args = parser.parse_args(argv)
    if len(set(args.families)) != len(args.families) or any(f not in FAMILIES for f in args.families):
        parser.error('Require distinct recognized families')
    if len(set(args.indices)) != len(args.indices) or any(index < 0 for index in args.indices):
        parser.error('Require distinct nonnegative indices')
    if len(set(args.methods)) != len(args.methods) or any(method not in METHODS for method in args.methods):
        parser.error('Require distinct recognized methods')
    formal = (set(args.families) == set(FAMILIES) and set(args.indices) == set(range(10))
              and set(args.methods) == set(METHODS))
    if not args.technical and not formal:
        parser.error('The main batch requires all six families, indices0..9, and four methods; use --technical for another inventory')
    from ravp.scenes_generalization_v8 import make_generalization_world, suite_manifest
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    config = asdict(Config())
    all_geometries = geometry_inventory()
    geometries = geometry_inventory(args.families, args.indices)
    orders = balanced_method_orders(len(geometries), args.methods, args.order_seed)
    suite = suite_manifest()
    save(out/'suite_manifest.json', suite)
    protocol = PROJECT/'docs/GENERALIZATION_PROTOCOL_V8_20261117.md'
    plan = dict(algorithm_revision='independent_maps_window_search_v8',
        stage='technical' if args.technical else 'locked_generalization', date='2026-11-17',
        families=args.families, seeds=sorted({g['seed'] for g in geometries}), indices=args.indices,
        methods=args.methods, modes=list(range(6)), method_roles=METHOD_ROLES,
        method_specs={method: dict(ordering=method.rsplit('_', 1)[0],
                                  budget_ms=None if method == 'full_nominal' else 100.) for method in args.methods},
        geometries=geometries, all_geometries=all_geometries, geometry_order='index then declared family order',
        all_design_geometry_count=len(all_geometries), geometry_count=len(geometries),
        config=config, source_sha256=source_hashes(), workers=1,
        protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
        suite_manifest_sha256=hashlib.sha256((out/'suite_manifest.json').read_bytes()).hexdigest(),
        python=sys.version, numpy=np.__version__, platform=sys.platform,
        host=platform.node(), machine=platform.machine(), processor=platform.processor(),
        thread_environment={key: os.environ.get(key) for key in (
            'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')},
        order_seed=args.order_seed, method_order_policy='seeded balanced Latin rotations by geometry',
        geometry_method_orders=[dict(geometry_id=g['geometry_id'], methods=order)
                                for g, order in zip(geometries, orders)],
        episode_initialization='fresh planner and empty memory per method/mode episode',
        factory='ravp.scenes_generalization_v8.make_generalization_world(family,index)',
        objective='loss_seconds + .01*path_m + .002*integral(acceleration_squared)',
        library='shared phase-completed .5/1/1.5/2s flow and rest-Hermite candidates',
        memory='shared nominal physical warmstart checked under current belief',
        timing='caller perf_counter encloses complete decide; physical task clock advances by committed prefix',
        sampling='all60maps prespecified; generation accepts on physical rules without planner outcomes',
        statistical_unit='map; six joint modes and all methods remain paired within each map',
        early_stopping='run every declared task; no stopping based on interim scores')
    save(out/'plan.json', plan)
    begun = time.perf_counter()
    rows, timing, decisions = [], [], defaultdict(list)
    try:
        worlds, manifest = prepare_worlds(out, geometries, config, make_generalization_world)
        if manifest['duplicate_physical_worlds']:
            raise RuntimeError('Declared new-map slots contain duplicate physical worlds; see scene_manifest.json')
        expected = len(geometries)*len(args.methods)*6
        for geometry, order in zip(geometries, orders):
            rr, tt, dd = run_geometry(out, geometry, worlds[geometry['geometry_id']], order, config)
            rows.extend(rr); timing.append(tt)
            for method, values in dd.items():
                decisions[(geometry['family'], method)].extend(values)
            (out/'progress.json').write_text(json.dumps(dict(completed_episodes=len(rows),
                planned_episodes=expected, completed_geometries=len(timing),
                elapsed_s=time.perf_counter()-begun)), encoding='utf-8')
        # Same timing/task aggregation as V7; the authoritative grid is plan.geometries.
        frozen_summarize(out, rows, timing, decisions, args.methods)
        save(out/'complete.json', dict(status='completed', episodes=len(rows),
            geometries=len(geometries), elapsed_s=time.perf_counter()-begun))
    except Exception as exc:
        save(out/'failure.json', dict(error=repr(exc), traceback=traceback.format_exc(),
            completed_episodes=len(rows), completed_geometries=len(timing)))
        raise


if __name__ == '__main__':
    main()
