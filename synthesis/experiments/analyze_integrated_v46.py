"""Audit the sealed paired V46 rollout and its observed route decisions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import takewhile
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.analyze_corridor_v40 import check_baseline
from experiments.analyze_early_window_v39 import early_trace
from experiments.analyze_first_dispatch_v45 import route
from experiments.analyze_window_seed_v37 import audit_episode, percentile, summarize
from experiments.check_frozen_v32_replay_v35 import EVIDENCE
from experiments.check_rolling_replay_v36 import collect
from experiments.verify_early_window_v39 import audit_arm, part_at_cut
from experiments.verify_reposition_physics_v25 import clean, read, same, sha
from experiments.verify_window_margin_v28 import validate_files
from experiments.verify_windows_v4 import audit_committed_cubic_safety, audit_cubic_segment
from ravp.planner_v2 import Config


SCHEMA = 'paired_integrated_survey_v46'
V45, V46 = 'dispatch_v45', 'integrated_survey_v46'
ARMS = (V45, V46)
PROTOCOL_FIELDS = ('transport_ms', 'compute_slot_ms', 'work_quota')
ANCHOR_FIELDS = ('t', 'history_key', 'state', 'mask', 'planned_t', 'planned_state',
                 'pending_buffer', 'waiting_states', 'planned_mode_tracking')
RETAINED_INFO = ('early_window', 'natural_window', 'window_seed', 'window_preservation',
                 'candidate_work')
PROFILES = ('success', 'uninterrupted', 'secondary', 'secondary_3s', 'secondary_confirmed')
ROUTES = ('legacy', 'template', 'ordinary')
RESULTS = ('out_of_route', 'pre_admission_fallback', 'native_rejection', 'issued')


def first_request(raw):
    return raw['decisions'][raw['resume']['inherited_requests']]


def exact_retained(current, baseline):
    """Retained commands, observations and candidate ledgers agree bit-for-bit."""
    for name in ('sensors', 'final_tracking', 'recovery_events'):
        assert current[name] == baseline[name], name
    for one, two in zip(current['decisions'], baseline['decisions'], strict=True):
        assert all(one.get(k) == two.get(k) for k in EVIDENCE), one['request_id']
        assert all(one['info'].get(k) == two['info'].get(k) for k in RETAINED_INFO), one['request_id']


def audit_profile(raw):
    figures = audit_episode(raw)
    requests = raw['decisions'][raw['resume']['inherited_requests']:]
    assert requests and all(np.isfinite(q['external_total_ms']) and q['external_total_ms'] >= 0
                            for q in requests)
    assert all(q['compute_slot_exceeded'] == (q['external_total_ms'] > 100.) for q in requests)
    early, counts = early_trace(raw)
    assert requests[0]['info']['early_window']['charge'] <= 7
    figures['counts'].update(counts)
    figures['early'] = early
    events = raw['recovery_events']
    figures['second'] = events[1] if len(events) > 1 else None
    terminal_visible = takewhile(lambda frame: frame['target_detection'], reversed(raw['sensors']))
    figures['terminal_frame_run'] = sum(1 for _ in terminal_visible)
    return figures


def audit_survey(raw, meta, cfg, mode):
    """Check the survey bank and its command at the actual scheduled split."""
    first = first_request(raw)
    trace = first['info']['early_window']
    marker = trace['corridor']
    assert marker['online_survey'] is True and marker['v46_dispatch'] == 'online_survey'
    block, = trace['blocks']
    groups = sorted(tuple(g) for g in block['groups'])
    assert groups == [(m,) for m in range(6)]
    paths = np.asarray(trace['paths'])
    cut = block['release_step']
    dt = cfg['dt']
    clock = dt * (round(first['planned_t']/dt) + np.arange(paths.shape[1]))
    assert len(paths) == trace['charge'] <= 7 and 0 < cut < len(clock)
    same(paths[0, 0], first['planned_state'], 'compensated initial state')
    same(paths[:, :cut+1], np.broadcast_to(paths[0, :cut+1], paths[:, :cut+1].shape),
         'same common commands through delayed release')
    release, request = clock[cut], clock[cut]-first['wait_steps']*dt
    same((marker['split_request_s'], marker['split_release_s']), (request, release),
         'forecast split at the native request and release')
    same(marker['split_state'], paths[0, cut], 'common split state')
    assert marker['survey_clock_s'] <= request+1.e-8
    assert part_at_cut(first, paths[0], clock, cut, list(range(6)), meta, cfg) == groups
    proof = dict(survey_s=marker['survey_clock_s'], split_request_s=request, split_release_s=release,
                 rows=trace['charge'], suffix_issued=False)
    if not trace['issued']:
        assert trace['selection'] is None
        return proof

    scheduled = [q for q in raw['decisions'] if abs(q['t']-request) < 1.e-8]
    command, = scheduled
    frame, = (f for f in raw['sensors'] if abs(f['t']-request) < 1.e-8)
    same(command['release_t'], release, 'actual scheduled release')
    assert command['history_key'] == frame['history_key'] and command['mask'] == frame['mask_after']
    stage = command['info']['early_window']
    proof.update(observed_mask=command['mask'], suffix_stage=stage['stage'],
                 suffix_issued=stage['stage'] == 'suffix' and stage['issued'])
    if proof['suffix_issued']:
        assert command['mask'] == 1 << mode, 'a suffix was sent only from its observed support'
        row = trace['selection']['assignment'][mode]
        assert stage['active_rows'] == [row]
        same(command['execution_states'][:len(clock)-cut], paths[row, cut:],
             'issued command is the suffix associated with actual observation')
    return proof


def deep_verify(job):
    src, anchor_src, world_src, cfg, mode = job
    raw, anchor, world = map(read, (src, anchor_src, world_src))
    independent, stats, _ = audit_arm(raw, V46, anchor, world, cfg)
    assert independent['complete'] == raw['metrics']['mission_success']
    states = [world['initial'], *[s['state'] for s in raw['sensors']]]
    dt = cfg['dt']
    for k, (a, b) in enumerate(zip(states, states[1:])):
        audit_cubic_segment(a, b, dt)
        audit_committed_cubic_safety(world, cfg, a, b, k*dt, (k+1)*dt, 1 << mode)
        stats['exact_executed_cubic_intervals'] += 1
    return stats


def arm_summary(rows):
    result = {}
    for arm in ARMS:
        how = summarize(rows, arm)
        first = [r[arm]['timing_ms'][0] for r in rows]
        del2 = [r[arm]['second']['recovery_time_s'] for r in rows if r[arm]['second']]
        terminal = [r[arm]['terminal_frame_run'] for r in rows]
        how.update(first_p95_ms=percentile(first), first_max_ms=max(first),
                   first_over_100=sum(t > 100 for t in first), second_confirm_p95_s=percentile(del2),
                   terminal_frame_run_mean=float(np.mean(terminal)),
                   terminal_frame_run_counts=dict(sorted(Counter(terminal).items())))
        result[arm] = how
    return result


def paired_by_map(rows, dt, *, clusters=None, seed=20261124, resamples=10000):
    blocks = defaultdict(list)
    delays, changes = [], []
    for case in rows:
        left, right = (case[arm] for arm in ARMS)
        effects = [100*(int(right[k])-int(left[k])) for k in PROFILES]
        timing = [left['timing_ms'][0], right['timing_ms'][0]]
        outcome = [*effects, dt*(right['missed_frames']-left['missed_frames']),
                   right['path_m']-left['path_m'], right['terminal_frame_run']-left['terminal_frame_run'],
                   100*(int(timing[1] > 100)-int(timing[0] > 100))]
        key = case['geometry'] if clusters is None else clusters[case['geometry']]
        blocks[key].append((outcome, timing))
        if left['first'] and right['first']:
            delays.append([part['first']['recovery_time_s'] for part in (left, right)])
        if any(effects):
            changes.append(dict(checkpoint=case['checkpoint'], geometry=case['geometry'], mode=case['mode'],
                                effects_pp=effects, survey=case['survey']))
    block_size = 6 if clusters is None else 12
    assert all(len(block) == block_size for block in blocks.values()), 'every map needs all six modes'
    units = np.stack([np.mean([data for data, _ in block], axis=0) for block in blocks.values()])
    times = np.array([[timing for _, timing in block] for block in blocks.values()])
    draws = np.random.default_rng(seed).integers(len(units), size=(resamples, len(units)))
    sample = units[draws].mean(axis=1)
    columns = tuple(f'{key}_pp' for key in PROFILES) + (
        'mean_missed_s', 'path_m', 'terminal_frame_run', 'first_over_100_pp')
    intervals = {name: dict(delta=float(mu), ci95=span.tolist()) for name, mu, span in
                 zip(columns, units.mean(0), np.percentile(sample, [2.5, 97.5], axis=0).T)}
    timing_draws = np.percentile(times[draws].reshape(len(draws), -1, 2), 95, axis=1)
    p95 = np.percentile(times.reshape(-1, 2), 95, axis=0)
    intervals['first_p95_ms'] = dict(delta=float(p95[1]-p95[0]),
                                   ci95=np.percentile(timing_draws[:, 1]-timing_draws[:, 0],
                                                      [2.5, 97.5]).tolist())
    return dict(maps=len(rows)//6, pairing_blocks=len(blocks), conditions_per_block=block_size,
                resamples=len(draws), bootstrap_seed=seed, intervals=intervals, changes=changes,
                matched_confirmation=dict(count=len(delays),
                                          p95_s=[percentile(x) for x in zip(*delays)] if delays else [None, None]))


def analyze(folders, previous=(), *, registration=None, scalar_workers=0):
    archived = collect(previous, V45) if previous else {}
    rows, coverage, receipts = {}, defaultdict(set), {}
    cohort, lock_digest, manifest, dt, inventory = None, None, None, None, None
    registered = read(registration) if registration is not None else None
    registration_digest = sha(registration) if registration is not None else None
    exact, scalar_jobs, suffixes = Counter(), [], {}
    for folder in folders:
        plan, done, roster, lock = (read(folder/f'{name}.json') for name in
                                    ('plan', 'complete', 'roster_v42', 'map_lock_v42'))
        assert plan['schema'] == roster['schema'] == SCHEMA and tuple(plan['methods']) == ARMS
        assert done['status'] == 'completed' and done['frozen_sources_unchanged']
        assert tuple(plan[key] for key in PROTOCOL_FIELDS) == (200, 100, 24)
        assert (plan['config']['dt'], plan['config']['prefix_s'], plan['config']['episode_s']) == (.1, .5, 10.)
        assert (roster['plan_sha256'], roster['map_lock_sha256'], plan['protocol_sha256']) == (
            sha(folder/'plan.json'), sha(folder/'map_lock_v42.json'), sha(folder/'protocol.md'))
        assert plan['checkpoint_manifest_sha256'] == roster['manifest_sha256']
        if roster['cohort'] == 'prospective':
            if registered is None and 'analysis' in lock:
                registered, registration_digest = lock, roster['map_lock_sha256']
            if registered is None:
                raise ValueError('Use --registration with the preregistered prospective geometry file')
            assert lock['treatment_outcomes_used'] is False and not archived
            assert lock.get('dense_lock_sha256', roster['map_lock_sha256']) == registration_digest
            assert lock['geometry_inventory'] == registered['geometry_inventory']
            assert registered['treatment_outcomes_used'] is False
        else:
            assert registered is None
        geometry_lock = lock if registered is None else registered
        assert plan['config'] == geometry_lock['config']
        validate_files(folder, plan)
        if cohort is None:
            cohort, lock_digest, manifest = roster['cohort'], roster['map_lock_sha256'], roster['manifest_sha256']
            dt = plan['config']['dt']
            inventory = {g['geometry_id'] for g in lock['geometry_inventory']}
        assert (cohort, lock_digest, manifest) == (roster['cohort'], roster['map_lock_sha256'],
                                                   roster['manifest_sha256'])
        entries = {entry['checkpoint_id']: entry for entry in plan['checkpoints']}
        files = {(r['checkpoint_id'], r['method']): r for r in done['completed_files']}
        assert set(entries) == {x['checkpoint_id'] for x in roster['selected']}
        assert set(files) == {(key, arm) for key in entries for arm in ARMS}
        assert len(files) == done['episodes'] == plan['expected_episodes']
        cfg_dict = plan['config']
        cfg = Config(**cfg_dict)
        for key, entry in entries.items():
            mode, geometry = entry['source_mode'], entry['geometry_id']
            assert key not in rows and mode not in coverage[geometry]
            coverage[geometry].add(mode)
            world_src, anchor_src = (folder/entry[k] for k in ('world_file', 'input_checkpoint_file'))
            world, anchor = read(world_src), read(anchor_src)
            assert world == geometry_lock['world_metadata'][geometry]
            row = dict(checkpoint=key, geometry=geometry, mode=mode)
            raw, source = {}, {}
            for arm in ARMS:
                record = files[key, arm]
                source[arm] = folder/record['file']
                assert sha(source[arm]) == record['sha256']
                part = raw[arm] = read(source[arm])
                assert part['metrics']['method'] == arm+'_d200' and part['metrics']['mode'] == mode
                assert part['sensors'][:len(anchor['prefix_sensors'])] == anchor['prefix_sensors']
                assert part['decisions'][:part['resume']['inherited_requests']] == anchor['prefix_decisions']
                row[arm] = audit_profile(part)

            left, right = (first_request(raw[arm]) for arm in ARMS)
            assert all(left[k] == right[k] for k in ANCHOR_FIELDS)
            if archived:
                old, path = archived[key]
                assert all(old[k] == entry[k] for k in ('input_sha256', 'world_sha256', 'checkpoint_sha256'))
                check_baseline(raw[V45], read(path))
                exact['archived_v45_matches'] += 1
            row['route'] = route(world, cfg, left)
            assert row['route'] in ROUTES
            new = right['info']['early_window']
            marker = new.get('corridor', {}).get('online_survey', False)
            if row['route'] != 'ordinary':
                assert not marker
                row['survey'] = 'out_of_route'
            elif not marker:
                row['survey'] = 'pre_admission_fallback'
            else:
                row['survey'] = 'issued' if new['issued'] else 'native_rejection'
                row['survey_proof'] = audit_survey(raw[V46], world, cfg_dict, mode)
                scalar_jobs.append((source[V46], anchor_src, world_src, cfg_dict, mode))
                for q in raw[V46]['decisions'][raw[V46]['resume']['inherited_requests']:]:
                    h = (geometry, q['t'], repr(q['history_key']), repr(q['pending_buffer']))
                    if h in suffixes:
                        assert q['execution_states'] == suffixes[h], 'same history and committed states'
                        exact['public_history_command_matches'] += 1
                    else:
                        suffixes[h] = q['execution_states']
            if not marker:
                exact_retained(raw[V46], raw[V45])
                exact[row['survey']+'_matches'] += 1
            exact['issued_suffixes'] += bool(row.get('survey_proof', {}).get('suffix_issued'))
            rows[key] = row
        receipts[folder.name] = dict(
            plan_sha256=roster['plan_sha256'], complete_sha256=sha(folder/'complete.json'),
            map_lock_sha256=lock_digest, input_receipt_sha256=roster['receipt_sha256'])
    assert set(coverage) == inventory and all(m == set(range(6)) for m in coverage.values())
    assert not archived or rows.keys() == archived.keys()
    data = sorted(rows.values(), key=lambda r: (r['geometry'], r['mode']))
    result_counts = {label: sum(r['survey'] == label for r in data) for label in RESULTS}
    scalar = Counter()
    if scalar_workers and scalar_jobs:
        with ProcessPoolExecutor(max_workers=scalar_workers) as pool:
            for counts in pool.map(deep_verify, scalar_jobs):
                scalar.update(counts)
    timing_groups = {f'route:{label}': [r for r in data if r['route'] == label] for label in ROUTES}
    timing_groups.update({f'survey:{label}': [r for r in data if r['survey'] == label] for label in RESULTS})
    result = dict(
        schema='integrated_survey_v46_analysis', status='passed', cohort=cohort, conditions=len(data),
        maps=len(coverage), receipts=receipts, analyzer_sha256=sha(__file__), exact_checks=dict(exact),
        survey=dict(eligible=len(data)-result_counts['out_of_route'], **result_counts),
        scalar_audit=dict(episodes=len(scalar_jobs) if scalar_workers else 0, counts=dict(scalar)),
        summary=arm_summary(data),
        by_route={name: arm_summary(group) for name, group in timing_groups.items() if group},
        paired=paired_by_map(data, dt), rows=data)
    if registered is not None:
        protocol = registered['analysis']
        fields = protocol['pair_group']
        assert fields == ['design_cell', 'bus_lane_phase_s']
        groups = {g['geometry_id']: tuple(g[k] for k in fields) for g in registered['geometry_inventory']}
        mirrors = defaultdict(set)
        for g in registered['geometry_inventory']:
            mirrors[groups[g['geometry_id']]].add(g['mirror'])
        assert len(mirrors) == 12 and all(m == {-1., 1.} for m in mirrors.values())
        result['registered_pairing'] = dict(
            registration_sha256=registration_digest, group_fields=fields,
            **paired_by_map(data, dt, clusters=groups, seed=protocol['bootstrap_seed'],
                            resamples=protocol['bootstrap_draws']))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--folders', nargs='+', type=Path, required=True)
    cli.add_argument('--previous', nargs='+', type=Path, default=())
    cli.add_argument('--registration', type=Path)
    cli.add_argument('--scalar-workers', type=int, default=0)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    result = clean(analyze(args.folders, args.previous, registration=args.registration,
                           scalar_workers=args.scalar_workers))
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps({k: v for k, v in result.items() if k not in ('rows', 'by_route', 'paired',
                                                                  'registered_pairing')},
                     ensure_ascii=False))
