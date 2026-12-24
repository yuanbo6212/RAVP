"""Test an earlier diversion conditioned on an already observed vehicle direction."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.audit_late_replan_release_v55 import episode, fresh
from experiments.benchmark_axis_slabs_v37 import axis_slabs
from experiments.diagnose_prospective_survey_v46 import inputs
from experiments.extract_recovery_checkpoints_v19 import write
from experiments.probe_late_terminal_margin_v55 import choices
from experiments.probe_release_slack_v56 import verify_intervals
from experiments.verify_reposition_physics_v25 import chamber, clean, read, sha
from experiments.verify_windows_v2 import observation_tokens_scalar
from ravp import online_handover_v52 as survey, windows_v2
from ravp.execution_window_v14 import predict_wait_tracking
from ravp.fast_convex_v44 import FixedSplitLP
from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.joint_survey_v47 import Handover, collision_faces
from ravp.traffic_turn_v56 import driven_paths


def validate(paths, target, times, cut, request_tick, meta, settings, d, modes, q, forecast, pending, counters):
    start = round(times[0]/d.dt)
    past = np.vstack((pending, paths[0, 1:request_tick-start+1]))
    ticks = (round(q['t']/d.dt)+np.arange(len(past)))*d.dt
    tokens, _, _ = observation_tokens_scalar(meta, past, ticks)
    if len({tokens[m] for m in modes}) != len(modes):
        counters['unresolved_target_groups'] += 1
        return None
    result = []
    for mode in modes:
        candidates = []
        for branch, path in enumerate(paths):
            row = path.copy()
            track_yaw_batch(row[None, cut:], target[cut:, mode, :2], d)
            try:
                trace, losses, events, status, prior = chamber(meta, settings, row, times[0], mode,
                                                              task=asdict(forecast[mode]))
                verify_intervals(row, times, meta, settings, 1 << mode)
            except AssertionError:
                counters[f'physical_rejected_mode{mode}'] += 1
                continue
            if len(losses)+int(prior) == len(events) <= 1 and trace[-1][1] and not any(
                    status[k] for k in ('lost', 'failed', 'misses')):
                first = events[0]['recovered_at'] if events else None
                candidates.append(dict(mode=mode, branch=branch, confirmation_s=first))
            else:
                counters[f'tracking_rejected_mode{mode}'] += 1
        if not candidates:
            return None
        result.append(min(candidates, key=lambda x: x['confirmation_s'] or times[0]))
    return result


def probe(job):
    anchor, entries, meta_file, settings, traces_folder, arm = job
    meta = read(meta_file)
    trace = episode(traces_folder, entries[0][arm])
    q0, q = fresh(trace)[:2]
    modes = [m for m in range(6) if q['mask'] & (1 << m)]
    assert {e['mode'] for e in entries} == set(modes)
    keys = ('mask', 't', 'state', 'tracking', 'history_key', 'waiting_states', 'planned_t')
    for e in entries[1:]:
        sibling = episode(traces_folder, e[arm])
        for key in keys:
            assert fresh(sibling)[1][key] == q[key], (anchor, key, q['mask'], e['mode'])
    assert not q['tracking']['misses'] and q['t'] == 1.6 and round(q['release_t'], 1) == 2.0
    request = inputs(meta, settings, dict(q0, waiting_states=q0['forecast_waiting_states']))
    world, _, times, _, _, cfg, d = request
    dt = d.dt
    base = round(times[0]/dt)
    offset = round(q['release_t']/dt)-base
    clock = times[offset:]
    pending = np.asarray(q['waiting_states'])
    assert np.allclose(pending[-1], q['release_state'], atol=1.e-9, rtol=0.)
    proof = q0['info']['early_window']['corridor']
    geometry = survey.frozen.corridor_geometry(*request)
    basis = geometry['basis']
    state = pending[-1]
    body = np.r_[state[:2] @ basis.T, state[2:4] @ basis.T]
    forecast, _ = predict_wait_tracking(world, cfg, pending, q['t'], q['mask'], q['tracking'], 0)
    counters = Counter()
    receipts = []
    goal = next(m for m in modes if m in (4, 5))
    with patch.object(windows_v2, 'segment_aabb_intersects', axis_slabs):
        search = survey.frozen.LateSurvey(*request, geometry)
        cut = round(proof['split_release_s']/dt)-base
        request_tick = base+cut-search.wait
        candidate = replace(search.primary(), cut=cut, handover=Handover(*proof['v47_schedule']),
                            ranks=tuple(proof['terminal_support_index']))
        optics, (faces, (centres, half)) = survey.ready(search, candidate)
        wing, = np.flatnonzero(np.any(faces[0] == 0, axis=1) & (np.arange(len(half)) >= 2))
        _, traffic = world.predict(clock[-1:])
        progression = traffic[0,:,0,:2]@basis[0]
        known_near = np.isclose(progression[goal], progression.max())
        existing_vehicle = 0 if known_near else 1
        np.testing.assert_allclose(centres[-1,existing_vehicle], traffic[0,goal,0,:2]@basis.T)
        include = np.r_[existing_vehicle, np.arange(2, len(half))]
        model = FixedSplitLP(clock, cut-offset, body, d, directions=24)
        first = (np.asarray(optics[0][0][0])-offset, optics[0][0][1])
        second = (np.asarray(optics[0][1][0])-offset, optics[0][1][1])
        for shift, near_side in [(t,s) for s in (1,3) for t in (0., -.15, -.3, -.45, -.6, .15)]:
            timing = replace(candidate.handover, lower_wall=candidate.handover.lower_wall+shift)
            schedule = collision_faces(clock, timing, len(half), wing)
            if near_side == 3:
                switch = round((timing.lower-clock[0])*2/dt)
                schedule[1, 0, switch:] = 3
            build = dict(schedules=schedule[:, include], obstacles=(centres[offset:, include], half[include]))
            controls = model.assemble([first, second], **build).solve(method='highs-ds')
            counters['full_horizon_attempts'] += 1
            if controls is None:
                continue
            physical, margin = model.unpack(controls)
            paths, target = driven_paths(physical, state, basis, world, clock, cut-offset, d, modes)
            options = [([first, second], 'stock_optics')]
            for label, steps, facets in choices(world, clock[:-1], geometry, state, d, paths, (goal,), 1):
                options.append(([first, (np.r_[second[0], steps], [*second[1], *facets])], label))
            for optical, label in options:
                solution = controls if label == 'stock_optics' else model.assemble(optical, **build).solve(method='highs-ds')
                counters['window_attempts'] += 1
                if solution is None:
                    continue
                physical, margin = model.unpack(solution)
                paths, target = driven_paths(physical, state, basis, world, clock, cut-offset, d, modes)
                outcomes = validate(paths, target, clock, cut-offset, request_tick, meta, settings, d, modes, q,
                                    forecast, pending, counters)
                if outcomes is None:
                    counters['physical_or_task_rejected'] += 1
                    continue
                counters['full_task_pass'] += 1
                terminal = next(m['confirmation_s'] for m in outcomes if m['mode']==goal)
                receipt = dict(wing_shift_s=shift, near_side=near_side, optical=label, margin_m=margin,
                               outcomes=outcomes, terminal_by_9_9=terminal is None or terminal <= 9.9+1.e-8)
                receipts.append(receipt)
                if receipt['terminal_by_9_9']:
                    break
            if receipts and receipts[-1]['terminal_by_9_9']:
                break
    print(anchor, q['mask'], dict(counters), receipts[-1:], flush=True)
    return dict(geometry=anchor, observed_mask=q['mask'], request_s=q['t'], release_s=q['release_t'],
                target_branch_request_s=request_tick*dt, target_branch_release_s=(base+cut)*dt,
                group_archives=[r[arm]['sha256'] for r in entries], counts=counters, outcomes=receipts)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folders', nargs=2, type=Path)
    cli.add_argument('--traces', required=True, type=Path)
    cli.add_argument('--arm', default='release_span_v56')
    cli.add_argument('--out', required=True, type=Path)
    args = cli.parse_args()
    sample = read(args.traces/'summary.json')
    jobs = []
    for index, folder in enumerate(args.folders):
        name = f'hard_{5612+index}'
        plan = read(folder/'plan.json')
        meta_file = folder / next(e['world_file'] for e in plan['checkpoints'] if e['geometry_id']==name)
        for group in (0, 1):
            subset = [r for r in sample['rows'] if r['geometry']==name and r['condition']=='two_overruns' and r['mode']%2==group]
            jobs.append((name, subset, meta_file, plan['config'], args.traces, args.arm))
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(probe, jobs))
    write(args.out, clean(dict(schema='v56_traffic_conditioned_turn_windows', source_sha256=sha(__file__),
                              measured_source_sha256=sha(args.traces/'summary.json'), rows=rows)))
