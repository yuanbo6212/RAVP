"""Check V39 candidates, forecast splits, applied buffers and Q24 independently."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import verify_preserve_windows_v36 as preservation
from experiments.verify_far_side_v30_pilot import fold_work
from experiments.verify_reposition_physics_v25 import (
    case, chord_clearance_reference, clean, dynamics_reference, read, same, sha,
)
from experiments.verify_two_windows_v38 import issued_tail_by_request, verify_bank
from experiments.verify_window_margin_v28 import audit_execution, validate_files
from experiments.verify_window_policy_v32 import first_and_task
from experiments.verify_window_seed_v37 import audit_extensions
from experiments.verify_windows_v2 import _equal, observation_tokens_scalar, predict_world_scalar, visible_scalar


PREFIX = 397
EPS = 1e-8


def task_failure(profile):
    return profile['failed'] or profile['terminal_unconfirmed'] or profile['episodes'] > 1


def evaluated_bank(decision, receipt, meta, cfg):
    paths = np.asarray(receipt['paths'])
    modes = [m for m in range(6) if decision['mask'] & (1 << m)]
    assert modes == receipt['modes']
    assert paths.ndim == 3 and paths.shape[0] == receipt['charge'] and paths.shape[-1] == 5
    assert len(paths) > 0 and np.isfinite(paths).all()
    dt = cfg['dt']
    ticks = round(decision['planned_t'] / dt) + np.arange(paths.shape[1])
    clock = ticks * dt
    same(clock[-1], cfg['episode_s'], 'candidate forecast extends to the unchanged endpoint')
    forecasts = [predict_world_scalar(meta, t) for t in clock]
    safe, seen, profiles = [], [], []
    for row in paths:
        same(row[0], decision['planned_state'], 'candidate starts from compensated position, velocity and yaw')
        assert all(dynamics_reference(a, b, dt)['valid'] for a, b in zip(row, row[1:]))
        row_safe, row_seen, row_profiles = [], [], []
        for m in modes:
            sweeps = zip(row, row[1:], clock, clock[1:])
            row_safe.append(all(chord_clearance_reference(meta, cfg, a, b, float(t0), float(t1), m)
                                for a, b, t0, t1 in sweeps))
            detections = [visible_scalar(p, f[0][m], meta['static'], [f[1][m]], meta['bus_half'],
                                         meta['altitude']) for p, f in zip(row, forecasts)]
            row_seen.append(detections)
            result, _, _ = first_and_task(detections, clock, decision['planned_mode_tracking'][m], cfg)
            row_profiles.append(result)
        safe.append(row_safe)
        seen.append(row_seen)
        profiles.append(row_profiles)
    assert safe == receipt['safe']
    _equal(receipt['profiles'], profiles, 'independent early forecast tracking')
    return paths, clock, np.asarray(safe), np.asarray(seen), profiles


def part_at_cut(decision, root, clock, cut, modes, meta, cfg):
    """Construct histories up to the request that would trigger the cut."""
    wait = decision['wait_steps']
    period = wait + round(cfg['prefix_s'] / cfg['dt'])
    assert 0 < cut < len(root) and cut % period == 0
    states = np.vstack((decision['waiting_states'], root[1:cut-wait+1]))
    ending_tick = round(decision['t'] / cfg['dt']) + np.arange(len(states))
    times = ending_tick * cfg['dt']
    same(times[-1], clock[cut]-.3, 'branch forecast excludes the pending frames')
    tokens, _, _ = observation_tokens_scalar(meta, states, times)
    groups = {}
    for mode in modes:
        groups.setdefault(tokens[mode], []).append(mode)
    return sorted(tuple(g) for g in groups.values())


def score(paths, seen, profiles, columns, assignment, modes, meta, cfg):
    p = [profiles[r][c] for r, c in zip(assignment, columns)]
    suffix_runs, cost = [], []
    for r, c in zip(assignment, columns):
        missed = np.flatnonzero(~seen[r, c])
        suffix_runs.append(len(seen[r, c]) if not len(missed) else len(seen[r, c])-1-int(missed[-1]))
        path = paths[r]
        travel = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).sum()
        accel = np.square(np.diff(path[:, 2:4], axis=0)).sum()/cfg['dt']
        cost.append(len(missed)*cfg['dt'] + .01*travel + .002*accel)
    weights = np.asarray(meta['weights'])[[modes[c] for c in columns]]
    return (max(x['episodes'] for x in p), round(max(x['first_delay'] for x in p), 9),
            -min(suffix_runs), round(float(np.average(cost, weights=weights)), 9))


def audit_initial(decision, trace, bank_data, meta, cfg):
    paths, clock, safe, seen, profiles = bank_data
    modes = trace['modes']
    assert 0 < trace['charge'] <= 14
    same(clock[0], 1.1, 'common planning starts at the first effective release')
    all_rows, candidates = [], []
    stats = Counter(early_initial_banks=1)
    for block in trace['blocks']:
        rows, cut = block['rows'], block['release_step']
        root = rows[0]
        all_rows.extend(rows)
        if cut is None:
            assert len(rows) == 1
            continue
        groups = part_at_cut(decision, paths[root], clock, cut, modes, meta, cfg)
        assert groups == sorted(tuple(g) for g in block['groups'])
        for j in rows:
            same(paths[j, :cut+1], paths[root, :cut+1], 'all branch paths retain shared states through the cut')
        assignment = [-1] * len(modes)
        for group in groups:
            columns = [modes.index(m) for m in group]
            eligible = [r for r in rows if all(safe[r, c] and not task_failure(profiles[r][c]) for c in columns)]
            if eligible:
                best = min(eligible, key=lambda r: (score(paths, seen, profiles, columns, [r]*len(columns),
                                                           modes, meta, cfg), r))
                for col in columns:
                    assignment[col] = best
        stats['early_observation_partitions'] += 1
        if min(assignment) >= 0:
            merit = score(paths, seen, profiles, list(range(len(modes))), assignment, modes, meta, cfg)
            candidates.append((merit, cut, root, assignment))
    assert sorted(all_rows) == list(range(len(paths)))
    if not candidates:
        assert trace['selection'] is None and trace['proposed_path'] is None and not trace['issued']
        return None, stats
    merit, cut, root, rows = min(candidates)
    _equal(trace['selection'], dict(root=root,assignment=rows,cut=cut,score=merit), 'best admissible policy')
    same(trace['proposed_path'], paths[root, :cut+1], 'proposed common segment')
    stats['early_initial_feasible'] += 1
    return dict(clock=clock, cut=cut, root=root, paths=paths, rows=dict(zip(modes, rows))), stats


def audit_recheck(decision, trace, contract, bank_data, cfg):
    assert contract is not None
    paths, clock, safe, _, profiles = bank_data
    origin = round(contract['clock'][0] / cfg['dt'])
    offset = round(clock[0] / cfg['dt']) - origin
    cut = contract['cut']
    assert trace['origin'] == origin and trace['cut'] == cut and offset > 0
    assignment = [contract['rows'][m] for m in trace['modes']]
    active = sorted(set(assignment))
    assert trace['active_rows'] == active and trace['assignment'] == assignment
    assert trace['charge'] == len(active)
    awaiting = contract['root'] if offset <= cut else active[0]
    same(decision['waiting_states'], contract['paths'][awaiting,offset-decision['wait_steps']:offset+1],
         'already-issued transport states follow the common or observed path')
    same(paths, contract['paths'][active, offset:], 'recheck uses the originally selected suffixes')
    valid = all(safe[active.index(r), c] and not task_failure(profiles[active.index(r)][c])
                for c, r in enumerate(assignment))
    if not valid:
        assert trace['stage'] == 'rejected' and not trace['issued']
        return
    before = offset < cut
    assert trace['stage'] == ('common' if before else 'suffix')
    if before:
        expected = contract['paths'][contract['root'], offset:cut+1]
    else:
        assert len(active) == 1, 'unresolved modes must share the same suffix before any split command'
        expected = paths[0]
    same(trace['proposed_path'], expected, 'rechecked command matches the observed policy')


def audit_arm(raw, arm, anchor, meta, cfg):
    inherited = raw['resume']['inherited_requests']
    assert raw['metrics']['planner_display_name'] == arm
    assert raw['decisions'][:inherited] == anchor['prefix_decisions']
    assert raw['sensors'][:len(anchor['prefix_sensors'])] == anchor['prefix_sensors']
    normalized, stats, _ = audit_extensions(raw, 'window_seed_v37', meta, cfg)
    past_tails = issued_tail_by_request(raw['decisions'], cfg)
    active, previous, applied, folded = None, None, [], normalized['decisions'][:inherited]
    for d, n in zip(raw['decisions'][inherited:], normalized['decisions'][inherited:], strict=True):
        info = d['info']
        work = info['candidate_work']
        trace = info.get('early_window', {})
        charge = work.get('early_window_charge', 0)
        assert work['cap'] == 24 and work['exact_evaluated'] == len(work['units'])
        assert work['total'] == work['exact_evaluated'] + sum(v for k,v in work.items() if k.endswith('_charge')) <= 24
        assert type(charge) is int and charge == trace.get('charge', 0)
        assert (info['prefix_id'] == PREFIX) == trace.get('issued', False)
        if charge:
            bank_data = evaluated_bank(d, trace, meta, cfg)
            stats['early_charged_paths'] += charge
            stats['early_scalar_path_world_checks'] += charge * len(trace['modes'])
            if trace['stage'] == 'initial':
                assert active is None and d['request_id'] == inherited
                active, local = audit_initial(d, trace, bank_data, meta, cfg)
                stats.update(local)
            else:
                audit_recheck(d, trace, active, bank_data, cfg)
                stats['early_charged_rechecks'] += 1
        if trace.get('issued'):
            assert active is not None and 'shadow' not in arm
            path = np.asarray(trace['proposed_path'])
            issued = np.asarray(d['execution_states'])
            same(issued[:len(path)], path, 'applied command follows the verified proposal')
            same(issued, trace['issued_path'], 'execution and issued policy trace agree')
            if trace['stage'] != 'suffix':
                assert d['release_t'] + (len(issued)-1)*cfg['dt'] <= active['clock'][active['cut']] + EPS
            stats['early_issued_' + trace['stage']] += 1
            applied.append(dict(request=d['t'],release=d['release_t'],mask=d['mask'],stage=trace['stage'],
                                split=active['clock'][active['cut']]))
        else:
            active = None
        ordinary = info['natural_window']
        if ordinary['charge']:
            assert ordinary['charge'] == work['natural_window_charge']
            labels = ordinary['metadata']['candidate_labels']
            old_arm = 'two_windows_v38' if 'two_window_approach' in labels else 'evidence_v37'
            stats.update(verify_bank(d, ordinary, meta, cfg, old_arm, past_tails[d['request_id']]))

        proof = info['window_preservation']
        expected = preservation.expected_proof(previous, d, meta, cfg)
        fields = {'same_command','normal_prefix_id','applied'}
        _equal({k:v for k,v in proof.items() if k not in fields},
               {k:v for k,v in expected.items() if k!='applied'}, 'independent legacy preservation proof')
        assert proof['charge'] == work['window_preserve_charge']
        if not trace.get('issued'):
            if proof['applied']:
                same(d['execution_states'], expected['path'], 'legacy preserved trajectory')
            elif proof.get('same_command'):
                used = round(cfg['prefix_s']/cfg['dt'])+d['wait_steps']+1
                same(d['execution_states'][:used], expected['path'][:used], 'legacy equivalent trajectory')
            else:
                assert expected['stage'] not in ('common_prefix', 'observed_suffix')
        if proof['stage'] != 'common_prefix' or trace.get('issued'):
            previous = None
        if ordinary['selected']:
            assert not trace.get('issued') and info['prefix_id'] == 391
            row = ordinary['alternatives'][1]
            same(d['execution_states'], ordinary['paths'][row][:len(d['execution_states'])], 'legacy selected root trajectory')
            previous = preservation.root_contract(d, ordinary)
        folded_decision = fold_work(n)
        ledger = folded_decision['info']['candidate_work']
        ledger['nominal_bank_charge'] += sum(ledger.pop(k, 0) for k in (
            'early_window_charge','natural_window_charge','window_preserve_charge'))
        folded.append(folded_decision)
    rebuilt, histories = case(dict(raw, decisions=folded), meta, cfg, 'early_reposition')
    stats.update(rebuilt['counts'])
    stats.update(audit_execution(raw, meta, cfg))
    commands = []
    for d in raw['decisions'][inherited:]:
        tick = round(d['t']/cfg['dt'])
        key = (repr(histories[:tick+1]), repr(d['pending_buffer']), repr(d['planned_state']))
        commands.append((key,d['execution_states']))
    return dict(preservation.outcome(raw, rebuilt, cfg), early_issued=applied), stats, commands


def verify_pair(job):
    folder, entry, files, methods, cfg, thin = job
    anchor = read(folder/entry['input_checkpoint_file'])
    meta = read(folder/entry['world_file'])
    stats, outcomes, public, initial = Counter(), {}, {}, {}
    for arm in methods:
        path = folder/files[arm]['file']
        assert sha(path) == files[arm]['sha256']
        raw = read(path)
        assert raw['metrics']['mode'] == entry['source_mode']
        assert raw['metrics']['method'] == arm + '_d200'
        outcomes[arm], counts, public[arm] = audit_arm(raw, arm, anchor, meta, cfg)
        first = raw['decisions'][raw['resume']['inherited_requests']]
        initial[arm] = first['info'].get('early_window', {})
        if thin and initial[arm].get('stage') == 'initial':
            assert initial[arm]['charge'] <= 7 and len(initial[arm]['blocks']) == 1
        stats.update(counts)
    first = [public[arm][0][0] for arm in methods]
    assert all(k == first[0] for k in first), 'arms are paired at the original public state'
    if 'early_v39' in initial and 'shadow_v39' in initial:
        ignored = {'issued','issued_path','ordinary_prefix_id'}
        _equal({k:v for k,v in initial['early_v39'].items() if k not in ignored},
               {k:v for k,v in initial['shadow_v39'].items() if k not in ignored}, 'same first charged bank')
        stats['matched_early_shadow_banks'] += 1
    return dict(checkpoint_id=entry['checkpoint_id'],geometry_id=entry['geometry_id'],
                mode=entry['source_mode'],arms=outcomes,counts=dict(stats),public=public)


def verify(folder, workers, limit, cases=None):
    plan = read(folder/'plan.json')
    done = read(folder/'complete.json')
    methods = plan['methods']
    assert len(methods) >= 2 and len(set(methods)) == len(methods)
    assert (plan['work_quota'],plan['compute_slot_ms'],plan['transport_ms']) == (24,100,200)
    cfg = plan['config']
    assert (cfg['dt'],cfg['prefix_s'],cfg['episode_s']) == (.1,.5,10)
    assert done['status'] == 'completed' and done['frozen_sources_unchanged']
    assert plan['protocol_sha256'] == sha(folder/'protocol.md')
    validate_files(folder, plan)
    entries = {entry['checkpoint_id']:entry for entry in plan['checkpoints']}
    registration_path = folder/'roster_v39.json'
    if registration_path.exists():
        receipt = read(registration_path)
        map_path = folder/'map_lock_v39.json'
        lock = read(map_path)
        manifest = read(folder/plan['checkpoint_manifest_file'])
        assert plan['schema'] == receipt['schema'] == 'paired_early_window_v39'
        assert receipt['plan_sha256'] == sha(folder/'plan.json')
        assert receipt['manifest_sha256'] == plan['checkpoint_manifest_sha256']
        assert receipt['map_lock_sha256'] == sha(map_path) == manifest['holdout_lock_sha256']
        assert not lock['treatment_outcomes_used'] and not manifest['enrollment_uses_dense_future_outcomes']
        assert not manifest['new_treatment_outcomes_used_for_selection']
        assert {r['checkpoint_id'] for r in receipt['selected']} == set(entries)
        selected = defaultdict(set)
        for entry in entries.values():
            geometry = entry['geometry_id']
            selected[geometry].add(entry['source_mode'])
            assert read(folder/entry['world_file']) == lock['world_metadata'][geometry]
        assert all(modes == set(range(6)) for modes in selected.values())
        if receipt['selection'] != 'pilot':
            parity = {'full-even':0,'full-odd':1}[receipt['selection']]
            assert set(selected) == set(sorted(lock['world_metadata'])[parity::2])
    files = {(f['checkpoint_id'],f['method']):f for f in done['completed_files']}
    assert set(files) == {(case_id,arm) for case_id in entries for arm in methods}
    assert len(files) == plan['expected_episodes'] == done['episodes']
    thin = 'experiments/run_early_window_thin_v39.py' in plan['source_sha256']
    jobs = [(folder,entry,{a:files[case_id,a] for a in methods},methods,cfg,thin)
            for case_id,entry in entries.items()]
    if cases is not None:
        assert len(cases) == len(set(cases)) and set(cases) <= set(entries)
        jobs = [job for job in jobs if job[1]['checkpoint_id'] in cases]
    if limit is not None:
        jobs = jobs[:limit]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(verify_pair,jobs))
    counts, history = Counter(), {}
    for row in rows:
        counts.update(row['counts'])
        for arm, commands in row.pop('public').items():
            for key, command in commands:
                context = row['geometry_id'], arm, key
                if context in history:
                    same(command, history[context], 'equal observed history gives equal controls')
                    counts['same_history_same_command'] += 1
                else:
                    history[context] = command
    return dict(schema='v39_independent_early_window_scalar_audit',
                status='passed' if limit is None and cases is None else 'technical_passed',plan_sha256=sha(folder/'plan.json'),
                auditor_sha256=sha(__file__),episodes=len(rows)*len(methods),counts=dict(counts),rows=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--limit',type=int)
    p.add_argument('--cases',nargs='+')
    a = p.parse_args()
    result = clean(verify(a.folder,a.workers,a.limit,a.cases))
    with a.out.open('x',encoding='utf8') as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(result['counts']))
