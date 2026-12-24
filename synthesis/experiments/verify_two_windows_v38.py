"""Scalar audit of V38 closed-loop motion, observation splits and Q24 work."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import verify_preserve_windows_v36 as preservation
from experiments.verify_evidence_v37 import ROOT_LABEL, evidence_candidate_audit
from experiments.verify_far_side_v31 import intent_reference
from experiments.verify_natural_window_v35 import bank_audit
from experiments.verify_reposition_physics_v25 import clean, dynamics_reference, read, same, sha
from experiments.verify_window_margin_v28 import validate_files
from experiments.verify_window_seed_v37 import audit_extensions
from experiments.verify_windows_v2 import _equal, predict_world_scalar

ARMS = ('evidence_v37', 'two_windows_v38')
APPROACH = 'two_window_approach'
SUFFIX = 'two_window_suffix'


def check_new_geometry(trace, meta, cfg, state, clock, modes, a, fork):
    geometry = trace['metadata']['two_windows']
    early = np.asarray([predict_world_scalar(meta, t)[0] for t in (0., .8)])
    weights = np.asarray(meta['weights'])
    road = np.average(early[1, modes, :2]-early[0, modes, :2], axis=0, weights=weights[modes])
    road /= np.linalg.norm(road)
    normal = np.array([-road[1], road[0]])
    same(geometry['road'], road, 'longitudinal direction of the native incoming lane')
    assert geometry['model_separation_step'] == fork
    stop = round((cfg['episode_s']-clock[0])/cfg['dt'])
    lane = a[0, 0] @ normal
    walls = []
    for low, high in np.asarray(meta['static']):
        if not low[2] <= meta['altitude'] <= high[2]:
            continue
        corners = np.array([[x, y] for x in (low[0], high[0]) for y in (low[1], high[1])])
        along = corners @ road
        across = corners @ normal
        wall_exit = along.max()
        flank = 1. if lane >= across.mean() else -1.
        edge = max(across*flank)
        if not cfg['margin'] < lane*flank-edge < 7.:
            continue
        if not wall_exit > state[:2]@road+2. or not along.min() < (a[stop] @ road).max():
            continue
        rear = (a[stop] @ road > wall_exit) & (a[stop] @ road < wall_exit+3.)
        rear &= (a[stop] @ normal)*flank < edge-cfg['margin']
        if rear.any():
            walls.append((np.ptp(along), normal*flank, edge, wall_exit, rear))
    assert walls
    _, lateral, edge, exit_, rear = max(walls, key=lambda v: v[0])
    same(lateral, geometry['lateral'], 'wall-facing lateral axis')
    same([edge,exit_], [geometry['facade_edge'],geometry['facade_exit']], 'wall extents')
    return road, lateral, edge, rear, stop


def custom_rows(decision, trace, meta, cfg, offset):
    """Reconstruct new approach and suffix motion from the scalar predictions."""
    labels = trace['metadata']['candidate_labels']
    assert set(labels[offset:]) <= {APPROACH, SUFFIX}
    rows = [block for block in trace['blocks'] if block['rows'][0] >= offset]
    assert len(rows) in (1, 2)
    assert set(r for block in rows for r in block['rows']) == set(range(offset,len(labels)))
    assert all(labels[block['rows'][0]] == APPROACH for block in rows)
    modes = trace['modes']
    paths = np.asarray(trace['paths'])
    state = np.asarray(decision['planned_state'])
    dt = cfg['dt']
    clock = (round(decision['planned_t']/dt)+np.arange(paths.shape[1]))*dt
    target = np.asarray([predict_world_scalar(meta,float(t))[0] for t in clock])[:,modes,:2]
    weights = np.asarray(meta['weights'])[modes]
    quantized = np.rint(target/.25)
    fork = int(np.flatnonzero(np.any(quantized!=quantized[:,:1],axis=(1,2)))[0])
    cycle = decision['wait_steps']+round(cfg['prefix_s']/dt)
    assert fork >= 2*cycle
    road,lateral,edge,rear,stop = check_new_geometry(trace,meta,cfg,state,clock,modes,target,fork)
    assert stop+1-fork >= 2*cycle
    aim = np.average(target,axis=1,weights=weights)
    programs = [(fork,.62,.38), (max(cycle,fork-cycle),1.05,.52)]
    geometry = trace['metadata']['two_windows']
    assert geometry['root_switches'] == [step for step,_,_ in programs[:len(rows)]]
    for i, (block,(step,offset_m,outward)) in enumerate(zip(rows,programs)):
        first = block['rows'][0]
        duration = step*dt
        displacement = edge+cfg['margin']+offset_m-state[:2]@lateral
        coast = displacement/duration
        settle = min(.8,.25*duration)
        unconstrained = (displacement-.5*settle*(state[2:4]@lateral))/(duration-.5*settle)
        vy = max(-1.95,min(1.5,max(coast-.6,min(unconstrained,coast+.6))))
        intent = np.asarray([3*road+vy*lateral,3*(road+outward*lateral)])
        same(geometry['root_velocity_intents'][i],intent,'independently reconstructed approach intents')
        expected = intent_reference(state,clock,intent.copy(),[step],aim)
        same(paths[first],expected,'independent two-window common approach')
        cut = block['release_step']
        if cut is None:
            assert len(block['rows']) == 1
            continue
        for row in block['rows'][1:]:
            assert labels[row] == SUFFIX
            matches = 0
            for group in block['groups']:
                indices = [modes.index(mode) for mode in group]
                mean = np.average(target[cut:,indices],axis=1,weights=weights[indices])
                drift = (mean[min(stop-cut,cycle)]-mean[0])@lateral
                turn = .36 if rear[indices].any() else np.clip(drift*.34,-.1,.59)
                future = intent_reference(expected[cut],clock[cut:],[3*(road+turn*lateral)],[],mean)
                candidate = np.vstack((expected[:cut],future))
                matches += int(np.allclose(paths[row],candidate,rtol=0,atol=1e-8))
            assert matches, 'charged window suffix must be the scalar policy of some observed group'
    n = len(labels)-offset
    return Counter(two_window_candidate_units=n,two_window_roots=len(rows),
                   two_window_suffixes=n-len(rows),two_window_banks=1)


def verify_bank(decision, trace, meta, cfg, arm, cached_tail):
    labels = trace['metadata']['candidate_labels']
    offset = next((i for i,label in enumerate(labels) if label in (APPROACH,SUFFIX)),len(labels))
    counts = Counter()
    assert offset <= 8
    if offset < len(labels):
        assert arm == ARMS[1] and len(labels)-offset <= 8
        counts.update(custom_rows(decision,trace,meta,cfg,offset))
    else:
        assert 'two_windows' not in trace['metadata']
    legacy = dict(trace,paths=trace['paths'][:offset],
                  blocks=[block for block in trace['blocks'] if block['rows'][0]<offset],
                  metadata=dict(trace['metadata'],candidate_labels=labels[:offset]))
    counts.update(evidence_candidate_audit(decision,legacy,meta,cfg))
    root_indices = [block['rows'][0] for block in trace['blocks']]
    outside = set(trace['metadata']['roots'])-set(root_indices)
    assert all(labels[i] == ROOT_LABEL for i in outside)
    audit_trace = dict(trace,metadata=dict(trace['metadata'],roots=root_indices))
    # The risk forecast uses the most recent primed continuation. A short
    # command can change the actual pending controls without replacing it.
    assert cached_tail is not None
    origin,tail = cached_tail
    forecast_decision = dict(decision,pending_buffer=tail,pending_start_t=origin)
    if abs(origin-(decision['pending_start_t']+cfg['prefix_s'])) > 1e-8:
        counts['incumbent_survived_short_command'] += 1
    counts.update(bank_audit(forecast_decision,audit_trace,meta,cfg))
    return counts


def issued_tail_by_request(decisions,cfg):
    dt = cfg['dt']
    prefix = round(cfg['prefix_s']/dt)
    cached = None
    result = {}
    for decision in decisions:
        result[decision['request_id']] = cached
        poses = decision['execution_states']
        if poses is None or decision.get('selected_branch') is None:
            continue
        admissible = all(dynamics_reference(a,b,dt)['valid'] for a,b in zip(poses,poses[1:]))
        assert admissible == decision['issued_seed_dynamics_valid']
        if admissible and len(poses)-prefix >= 2:
            cached = decision['release_t']+prefix*dt,poses[prefix:]
    return result


def verify_pair(job):
    folder, entry, items, cfg = job
    meta = read(folder/entry['world_file'])
    anchor = read(folder/entry['input_checkpoint_file'])
    counts = Counter()
    summaries, public, commands = {}, {}, {}
    for arm in ARMS:
        item = items[arm]
        path = folder/item['file']
        assert sha(path) == item['sha256']
        raw = read(path)
        assert raw['metrics']['planner_display_name'] == arm
        assert raw['metrics']['mode'] == entry['source_mode'] and raw['metrics']['method'] == arm+'_d200'
        normalized, late, _ = audit_extensions(raw, 'window_seed_v37', meta,cfg)
        counts.update(late)
        prior_tails = issued_tail_by_request(raw['decisions'],cfg)
        chosen = []
        for decision in raw['decisions'][raw['resume']['inherited_requests']:]:
            trace = decision['info']['natural_window']
            if trace['selected']:
                _, row, assignments, cut = trace['alternatives']
                if trace['metadata']['candidate_labels'][row] == APPROACH:
                    counts['issued_two_window_roots'] += 1
                    chosen.append(dict(release=decision['release_t'],mask=decision['mask'],
                                       assignments=assignments,relative_split_step=cut))
        with patch.object(preservation,'bank_audit',
                          lambda d,t,m,c: verify_bank(d,t,m,c,arm,prior_tails[d['request_id']])):
            metrics, verified, public[arm], commands[arm] = preservation.audit_arm(
                normalized,'preserve_v36',anchor,meta,cfg)
        counts.update(verified)
        summaries[arm] = dict(metrics,two_window_roots=chosen)
    left,right = (public[key] for key in ARMS)
    assert left[0]['key'] == right[0]['key']
    for a,b in zip(left,right):
        if a['key'] != b['key']:
            break
        _equal(a['proof'],b['proof'],'identical causal state and saved policy give identical release proof')
        counts['matched_public_inputs'] += 1
        if a['bank'] == b['bank']:
            same(a['issued'],b['issued'],'same bank and causal state issue the same command')
            counts['matched_public_inputs_and_bank'] += 1
    return dict(checkpoint_id=entry['checkpoint_id'],geometry_id=entry['geometry_id'],mode=entry['source_mode'],
                arms=summaries,counts=dict(counts),commands=commands)


def audit(folder,workers,limit=None):
    plan = read(folder/'plan.json')
    complete = read(folder/'complete.json')
    registration = read(folder/'roster_v38.json')
    map_lock = read(folder/'map_lock_v38.json')
    assert plan['schema'] == 'matched_two_windows_v38' and tuple(plan['methods']) == ARMS
    assert plan['transport_ms'] == 200 and plan['compute_slot_ms'] == 100 and plan['work_quota'] == 24
    assert (plan['config']['dt'],plan['config']['prefix_s'],plan['config']['episode_s']) == (.1,.5,10)
    assert complete['status'] == 'completed' and complete['frozen_sources_unchanged']
    assert sha(folder/'plan.json') == registration['plan_sha256']
    assert registration['input_manifest_sha256'] == plan['checkpoint_manifest_sha256']
    assert registration['map_lock_sha256'] == sha(folder/'map_lock_v38.json')
    assert not map_lock['treatment_outcomes_used']
    validate_files(folder,plan)
    manifest = read(folder/plan['checkpoint_manifest_file'])
    assert manifest['holdout_lock_sha256'] == registration['map_lock_sha256']
    assert not manifest['enrollment_uses_dense_future_outcomes']
    assert not manifest['new_treatment_outcomes_used_for_selection']
    assert len(manifest['checkpoints']) == 144
    entries = {r['checkpoint_id']:r for r in plan['checkpoints']}
    assert set(entries) == {r['checkpoint_id'] for r in registration['selected']}
    parity = {'full-even':0,'full-odd':1}.get(registration['selection'])
    geometries = sorted(g['geometry_id'] for g in map_lock['geometry_inventory'])
    if parity is not None:
        assert {(r['geometry_id'],r['source_mode']) for r in entries.values()} == {
            (g,k) for g in geometries[parity::2] for k in range(6)}
    for row in entries.values():
        assert read(folder/row['world_file']) == map_lock['world_metadata'][row['geometry_id']]
    files = {(r['checkpoint_id'],r['method']):r for r in complete['completed_files']}
    assert set(files) == {(case,arm) for case in entries for arm in ARMS}
    assert len(files) == plan['expected_episodes'] == complete['episodes']
    jobs = [(folder,row,{arm:files[case,arm] for arm in ARMS},plan['config'])
            for case,row in entries.items()]
    if limit is not None:
        jobs = jobs[:limit]
    counts = Counter()
    checked = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(verify_pair,jobs))
    for row in rows:
        counts.update(row['counts'])
        for arm, values in row.pop('commands').items():
            for key, issued in values:
                identity = (row['geometry_id'],arm,key)
                if identity in checked:
                    assert checked[identity] == issued
                    counts['equal_history_equal_command'] += 1
                else:
                    checked[identity] = issued
    return dict(schema='two_windows_v38_independent_scalar_audit',
                status='passed' if limit is None else 'technical_passed',
                cohort=registration['cohort'],selection=registration['selection'],
                plan_sha256=registration['plan_sha256'],map_lock_sha256=registration['map_lock_sha256'],
                auditor_sha256=sha(__file__),episodes=2*len(rows),counts=dict(counts),rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--limit',type=int)
    args = parser.parse_args()
    result = clean(audit(args.folder,args.workers,args.limit))
    with args.out.open('x',encoding='utf8') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
