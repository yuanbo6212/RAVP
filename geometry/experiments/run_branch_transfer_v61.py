"""Freeze local corridor variants and compare release-time continuations."""
from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
from itertools import groupby
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import replay_branch_observations_v59 as boundary
from experiments import replay_combined_fallback_v60 as joint
from experiments import replay_common_peer_fallback_v60 as common
from experiments import replay_staggered_policy_v58 as staggered
from experiments import replay_transfer_scout_v59 as guide
from experiments import run_staggered_transfer_v59 as roster
from experiments import staggered_execution_v58 as stages
from experiments.extract_recovery_checkpoints_v19 import write
from experiments.verify_reposition_physics_v25 import clean, read, sha
from experiments.verify_windows_v2 import observation_tokens_scalar
from experiments.verify_windows_v4 import audit_committed_cubic_safety, audit_cubic_segment
from ravp import peer13_resplit_v60, single_release_span_v58 as single
from ravp.planner_v2 import Config


ARMS = ('release_selection', 'common35', 'online_joint')
CHANNELS = ('archived_exact', 'false_negative_6p8')
DESIGNS = (
    ('vehicle_early_near', -.032, 0., 0.),
    ('vehicle_late_near', .026, 0., 0.),
    ('wing_short_near', 0., -.055, 0.),
    ('turn_early_near', 0., 0., -.021),
    ('vehicle_early_long_wing', -.043, .07, .018),
    ('vehicle_late_short_wing', .031, -.08, -.023),
)
SOURCES = (
    'experiments/run_branch_transfer_v61.py',
    'experiments/run_staggered_transfer_v59.py',
    'experiments/replay_staggered_policy_v58.py',
    'experiments/replay_transfer_scout_v59.py',
    'experiments/replay_branch_observations_v59.py',
    'experiments/replay_combined_fallback_v60.py',
    'experiments/replay_common_peer_fallback_v60.py',
    'experiments/replay_peer13_resplit_v60.py',
    'ravp/peer13_resplit_v60.py',
)


def register(folders, prior_lock, output):
    previous = read(prior_lock)
    seen = {c['physical_sha256'] for c in previous['cases']}
    cases = []
    for mirror, folder in enumerate(folders):
        plan = read(folder / 'plan.json')
        assert plan['config'] == previous['config']
        source = folder / next(x['world_file'] for x in plan['checkpoints']
                               if x['geometry_id'] == f'hard_{5612 + mirror}')
        base = read(source)
        seen.add(roster.physical_signature(roster.load_world(base), plan['config']))
        for index, (label, bus, wing, turn) in enumerate(DESIGNS):
            meta = deepcopy(base)
            meta['seed'] = 6100 + 2 * index + mirror
            meta['bus_offset'] += bus * 1.25
            meta['static'][2][1][0] += wing
            meta['fork_x'] += turn * meta['speed']
            world = roster.load_world(meta)
            xyz = np.pad(world.anchors, ((0, 0), (0, 3)))
            keep = roster.collision_free(xyz, world.static, altitude=world.altitude, margin=.35)
            meta['anchors'] = world.anchors[keep].tolist()
            signature = roster.physical_signature(roster.load_world(meta), plan['config'])
            assert signature not in seen
            seen.add(signature)
            cases.append(dict(geometry=f'hard_{meta["seed"]}', group=label, mirror=mirror,
                              physical_sha256=signature, source_sha256=sha(source), world=meta,
                              modes=list(range(6))))
    payload = dict(schema='v61_prespecified_branch_transfer', cases=cases, config=previous['config'],
                   previous_lock_sha256=sha(prior_lock), arms=ARMS, channels=CHANNELS,
                   slot_ms=100, transport_ms=200, work_quota=24, anchor_after_s=6.6,
                   first_stage='V58 native measured runtime with frozen V59 early-scout rule',
                   scope='Six new local variants and both mirrors, with all six modes and no outcome selection.',
                   sources={name: sha(ROOT / name) for name in SOURCES})
    write(output, clean(payload))
    print('prespecified maps', len(cases), 'sha256', sha(output), flush=True)


def store(file, data):
    with gzip.open(file, 'wt', encoding='utf8', compresslevel=3) as stream:
        json.dump(data, stream, separators=(',', ':'), allow_nan=False)
    return dict(file=file.name, sha256=sha(file))


def source_history(meta, mode, config, destination, name):
    timer = roster.SourceClock()
    raw = roster.cut_source()(roster.PrefixPlanner(roster.load_world(meta), Config(**config), connector='dense'),
                              'visibility_100', 200, mode, clock=timer)
    for decision, elapsed in zip(raw['decisions'], timer.measured_ms, strict=True):
        decision.update(source_measured_external_ms=elapsed, source_modeled_compute_ms=100)
    raw = clean(raw)
    prefix = destination / f'{name}_{mode}_source.json'
    write(prefix, raw)
    roster.verify_prefix(raw, meta, config, mode)
    checkpoint = roster.inputs.prefix(raw, dict(checkpoint_id=f'v61/{name}/{mode}',
        source_mode=mode, source_episode_path=prefix.name, source_episode_sha256=sha(prefix),
        world_file=name), config)
    path = destination / f'{name}_{mode}_anchor.json'
    write(path, checkpoint)
    adjusted = guide.adaptive(stages.direct, guide.compiler())
    loop = staggered.measured_runtime(True)(0., 0.)
    with patch.object(roster.old.runtime, 'resume_episode', loop), patch.object(stages, 'direct', adjusted):
        reference = clean(roster.old.execute(single.build_corridor, meta, config, checkpoint))
    source = store(destination / f'{name}_{mode}_native.json.gz', reference)
    source['anchor_sha256'] = sha(path)
    decisions = boundary.fresh(reference)
    turn = decisions[1]['info'].get('traffic_turn', {}) if len(decisions) > 1 else {}
    staggered_origin = bool(turn.get('used') and 'events' in turn)
    if staggered_origin:
        source['events'] = turn['events']
    source['source_tree'] = staggered_origin
    source['source_tree_reason'] = turn.get('reason', 'unreached')
    source['first_ms'] = decisions[0]['external_total_ms']
    return reference, source


def paired_boundary(reference, config, source_tree):
    if source_tree:
        # These are the events on which the frozen V60 branch controller operates.
        return boundary.boundary(reference, config)
    frames = reference['sensors'][:66]
    recovered = next((i for i, frame in enumerate(frames) if frame['reset_after_recovery']), len(frames))
    frames = frames[:recovered]
    last = frames[-1]
    decisions = deepcopy(reference['decisions'][:last['request_id'] + 1])
    inherited = decisions[-1]
    if 'applied_template' in inherited:
        inherited['template_states'] = inherited['applied_template']
    misses = sum(1 for _ in next(groupby(reversed(frames), key=lambda s: s['target_detection']))[1]) \
        if not last['target_detection'] else 0
    checkpoint = dict(anchor_t=last['t'], anchor_sensor_index=len(frames)-1, request_id=last['request_id'],
                      source_mode=reference['metrics']['mode'], phase=last['phase'], tracking=last['tracking'],
                      state=last['state'], mask=last['mask_after'], history_key=last['history_key'], raw_miss_count=misses,
                      prefix_sensors=frames, prefix_decisions=decisions, source_recovery_event=None,
                      checkpoint_id='v61-pre-intervention')
    return checkpoint, None


def censored_misses(raw, config):
    seen = [s['target_detection'] for s in raw['sensors']]
    horizon = round(config['episode_s'] / config['dt'])
    seen.extend([False] * max(0, horizon - len(seen)))
    runs = [sum(1 for _ in items) for present, items in groupby(seen) if not present]
    return max(runs, default=0) * config['dt']


def check_unstaged(raw, config, meta, anchor, sensor):
    dt = config['dt']
    mode = anchor['source_mode']
    states = np.asarray([meta['initial'], *[f['state'] for f in raw['sensors']]])
    clock = np.arange(len(states)) * dt
    predictions, _, _ = observation_tokens_scalar(meta, states, clock)
    mask = anchor['mask']
    check = boundary.Sensor(sensor.condition)
    for tick in range(len(anchor['prefix_sensors']) + 1, len(states)):
        mask, reported = check.update([tokens[tick] for tokens in predictions], mask, mode, tick)
        frame = raw['sensors'][tick-1]
        assert frame['mask_after'] == mask and frame['observation'] == clean(reported)
    assert clean(check.log) == clean(sensor.log)
    failures = []
    for i, (a, b) in enumerate(zip(states, states[1:])):
        try:
            audit_cubic_segment(a, b, dt)
            audit_committed_cubic_safety(meta, config, a, b, clock[i], clock[i+1], 1 << mode)
        except AssertionError as error:
            failures.append(dict(tick=i+1, error=str(error)))
    work = [q['info']['candidate_work'] for q in boundary.fresh(raw) if 'candidate_work' in q['info']]
    assert all(q['total'] == q['exact_evaluated'] + sum(v for k, v in q.items() if k.endswith('_charge'))
               and q['total'] <= 24 for q in work)
    return dict(cubic_failures=failures, peak_q=max((q['total'] for q in work), default=0),
                physical_failure=raw['metrics']['execution_failure'], common=False, peer13_used=False)


def evaluate(job):
    case, mode, config, output = job
    name, meta = case['geometry'], case['world']
    reference, source = source_history(meta, mode, config, output / 'sources', name)
    anchor, contract = paired_boundary(reference, config, source['source_tree'])
    controllers = (boundary.planner_type('release_selection', contract), common.extend_planner(contract),
                   joint.combined_planner(contract, peer13_resplit_v60.prepare))
    start = (mode + case['mirror']) % len(ARMS)
    order = ARMS[start:] + ARMS[:start]
    rows = []
    for channel in CHANNELS:
        result = dict(geometry=name, group=case['group'], mode=mode, channel=channel, source=source,
                      replay_anchor_s=anchor['anchor_t'], replay_anchor_history=anchor['history_key'])
        for arm in order:
            sensor = boundary.Sensor(boundary.CHANNELS[channel])
            with patch.object(boundary.runtime, 'resume_episode', boundary.sensor_runtime(sensor, controllers[ARMS.index(arm)])):
                raw = clean(boundary.execute(boundary.shared_prescreen_v55.build_corridor, meta, config, anchor))
            if contract is None:
                audit = check_unstaged(raw, config, meta, anchor, sensor)
            else:
                audit = common.audit(raw, reference, meta, config, anchor, sensor, contract)
                audit.update(joint.split.check_peer(raw, config, meta, audit))
            measurements = raw['sensors']
            assert measurements[:len(anchor['prefix_sensors'])] == anchor['prefix_sensors']
            calls = boundary.fresh(raw)
            assert all(q['transport_ms'] == 200 and q['modeled_compute_ms'] == 100 for q in calls)
            planning = [q['external_total_ms'] for q in calls]
            loss = [s['t'] for s in measurements if s['tracking']['loss_trigger'] == s['t']]
            events = raw['recovery_events']
            raw['sensor_delivery'] = clean(sensor.log)
            raw_file = store(output / 'episodes' / f'{name}_{mode}_{channel}_{arm}.json.gz', raw)
            result[arm] = dict(raw_file, success=raw['metrics']['mission_success'], secondary=len(loss)>1,
                unique_loss=len(loss), miss_injected=any(e['actual_false_negative'] for e in sensor.log),
                longest_miss_capped_s=censored_misses(raw, config), max_miss_observed_s=raw['metrics']['max_no_detection_s'],
                confirm_s=[e['recovered_at'] for e in events], first_confirmation_delay_s=events[0]['recovery_time_s'] if events else None,
                first_planning_ms=planning[0] if planning else None, all_planning_ms=planning,
                source_uninterrupted=not raw['metrics']['lost'], source_tree=source['source_tree'],
                plan_over_slot=sum(t>100 for t in planning), raw_audit=audit)
        rows.append(result)
    print(name, mode, source['source_tree_reason'], source['source_tree'],
          [[r[a]['success'] for a in ARMS] for r in rows], flush=True)
    return rows


def percentile(values):
    x = [v for v in values if v is not None]
    return float(np.quantile(x, .95)) if x else None


def figures(rows):
    report = {}
    for channel in CHANNELS:
        selection = [r for r in rows if r['channel'] == channel]
        groups = report[channel] = {}
        for label, selected in (('all', selection), ('source_tree', [r for r in selection if r['source']['source_tree']])):
            if not selected:
                groups[label] = dict(tasks=0)
                continue
            arms = {}
            for arm in ARMS:
                outcomes = [r[arm] for r in selected]
                arms[arm] = dict(tasks=len(outcomes), complete=sum(x['success'] for x in outcomes),
                    actual_miss_injections=sum(x['miss_injected'] for x in outcomes),
                    uninterrupted=sum(x['source_uninterrupted'] for x in outcomes), secondary=sum(x['secondary'] for x in outcomes),
                    nonconvex_physics=sum(bool(x['raw_audit']['physical_failure']) for x in outcomes),
                    cubic_failures=sum(len(x['raw_audit']['cubic_failures']) for x in outcomes),
                    common35=sum(x['raw_audit']['common'] for x in outcomes),
                    online_peer13=sum(x['raw_audit']['peer13_used'] for x in outcomes),
                    longest_miss_mean_s=np.mean([x['longest_miss_capped_s'] for x in outcomes]),
                    longest_miss_p95_s=percentile([x['longest_miss_capped_s'] for x in outcomes]),
                    first_confirmation_p95_s=percentile([x['first_confirmation_delay_s'] for x in outcomes]),
                    first_request_p95_ms=percentile([x['first_planning_ms'] for x in outcomes]),
                    all_call_p95_ms=percentile([s for x in outcomes for s in x['all_planning_ms']]),
                    over_slot=sum(x['plan_over_slot'] for x in outcomes), q_peak=max(x['raw_audit']['peak_q'] for x in outcomes))
            pairs = {}
            for comparator in ARMS[:-1]:
                treatment = ARMS[-1]
                deltas = [r[treatment]['longest_miss_capped_s'] - r[comparator]['longest_miss_capped_s'] for r in selected]
                groups_seen = sorted({r['group'] for r in selected})
                block_rows = [[r for r in selected if r['group']==g] for g in groups_seen]
                rng = np.random.default_rng(6100)
                draws = rng.integers(len(block_rows), size=(10000, len(block_rows)))
                count = np.asarray([len(block) for block in block_rows])
                comp = np.asarray([sum(r[treatment]['success'] - r[comparator]['success'] for r in b) for b in block_rows])
                miss = np.asarray([sum(r[treatment]['longest_miss_capped_s'] - r[comparator]['longest_miss_capped_s'] for r in b)
                                   for b in block_rows])
                totals = count[draws].sum(1)
                pairs[comparator] = dict(better=sum(r[treatment]['success'] and not r[comparator]['success'] for r in selected),
                    worse=sum(r[comparator]['success'] and not r[treatment]['success'] for r in selected),
                    miss_shorter=sum(d < -1.e-8 for d in deltas), miss_longer=sum(d > 1.e-8 for d in deltas),
                    miss_delta_mean_s=np.mean(deltas), miss_delta_ci95_s=np.quantile(miss[draws].sum(1) / totals, (.025,.975)),
                    completion_delta_ci95=np.quantile(comp[draws].sum(1) / totals, (.025,.975)), design_blocks=len(block_rows))
            groups[label] = dict(arms=arms, paired=pairs)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    lock = stages.add_parser('register')
    lock.add_argument('folders', nargs=2, type=Path)
    lock.add_argument('--previous', type=Path, required=True)
    lock.add_argument('--out', type=Path, required=True)
    run = stages.add_parser('run')
    run.add_argument('--lock', type=Path, required=True)
    run.add_argument('--out', type=Path, required=True)
    run.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.stage == 'register':
        if args.out.exists():
            raise FileExistsError(args.out)
        register(args.folders, args.previous, args.out)
        return
    manifest = read(args.lock)
    assert manifest['sources'] == {name: sha(ROOT / name) for name in SOURCES}
    args.out.mkdir()
    (args.out / 'sources').mkdir()
    (args.out / 'episodes').mkdir()
    jobs = [(case, mode, manifest['config'], args.out) for case in manifest['cases'] for mode in case['modes']]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        data = [row for result in pool.map(evaluate, jobs) for row in result]
    outcomes = clean(figures(data))
    write(args.out / 'summary.json', clean(dict(schema='v61_branch_transfer_pairs', lock_sha256=sha(args.lock),
                                               summary=outcomes, rows=data)))
    print(outcomes, flush=True)


if __name__ == '__main__':
    main()
