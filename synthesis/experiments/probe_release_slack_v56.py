"""Measure motion and tracking feasibility beyond the original late-release clocks."""
from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.benchmark_axis_slabs_v37 import axis_slabs
from experiments.diagnose_prospective_survey_v46 import inputs
from experiments.extract_recovery_checkpoints_v19 import write
from experiments.probe_late_release_envelope_v54 import review
from experiments.replay_integrated_bridge_v53 import source_cases
from experiments.verify_reposition_physics_v25 import clean, read, sha
from experiments.verify_windows_v4 import audit_committed_cubic_safety, audit_cubic_segment
from ravp import online_handover_v52 as survey, windows_v2
from ravp.execution_schedule_v13 import buffer_slice
from ravp.execution_window_v14 import predict_wait_tracking
from ravp.fast_convex_v44 import FixedSplitLP
from ravp.fast_witness_v44 import compact_bank
from ravp.joint_survey_v47 import Handover


def verify_intervals(path, clock, meta, config, support):
    dt = config['dt']
    for a, b, start, end in zip(path, path[1:], clock, clock[1:]):
        audit_cubic_segment(a, b, dt)
        audit_committed_cubic_safety(meta, config, a, b, start, end, support)


def probe(sample):
    entry, config, files, digest = sample
    _, meta, raw = map(read, files)
    q = raw['decisions'][raw['resume']['inherited_requests']]
    request = inputs(meta, config, q)
    world, _, times, _, modes, cfg, d = request
    dt = d.dt
    base = round(times[0] / dt)
    first_tick = round(q['t'] / dt)
    buffer_origin = round(q['pending_start_t'] / dt)
    pending_buffer = np.asarray(q['pending_buffer'])
    geometry = survey.frozen.corridor_geometry(*request)
    proof = q['info']['early_window']['corridor']
    missed = 0
    for event in reversed([s for s in raw['sensors'] if s['t'] <= q['t'] + 1.e-8]):
        if event['target_detection']:
            break
        missed += 1
    rows = []
    with patch.object(windows_v2, 'segment_aabb_intersects', axis_slabs):
        search = survey.frozen.LateSurvey(*request, geometry)
        primary = search.primary()
        cut = round(proof['split_release_s'] / dt) - base
        request_tick = base + cut - search.wait
        candidate = replace(primary, cut=cut, handover=Handover(*proof['v47_schedule']),
                            ranks=tuple(proof['terminal_support_index']))
        optics, (faces, (centres, half)) = survey.ready(search, candidate)
        for offset in range(1, 13):
            delay = base + offset - first_tick
            clock = times[offset:]
            prefix = buffer_slice(pending_buffer, buffer_origin, first_tick, delay, dt)
            prefix_clock = (first_tick + np.arange(len(prefix))) * dt
            row = dict(release_s=clock[0], offset_ticks=offset, feasible=False, task_pass=False)
            rows.append(row)
            try:
                verify_intervals(prefix, prefix_clock, meta, config, q['mask'])
            except AssertionError:
                row['status'] = 'held_command_fails_physical_check'
                continue
            row['held_steps_after_buffer'] = max(0, base + offset - buffer_origin - len(pending_buffer) + 1)
            state, basis = prefix[-1], search.basis
            body = np.r_[state[:2] @ basis.T, state[2:4] @ basis.T]
            model = FixedSplitLP(clock, cut - offset, body, d, directions=24)
            rays = [(np.asarray(ticks) - offset, optical) for ticks, optical in optics[0]]
            program = model.assemble(rays, schedules=faces[:, :, 2*offset:],
                                     obstacles=(centres[offset:], half))
            started = perf_counter()
            solution = program.solve()
            row['solve_ms'] = (perf_counter() - started) * 1000
            row['status'] = 'fixed_schedule_infeasible'
            if solution is None:
                continue
            physical, margin = model.unpack(solution)
            paths, block = compact_bank(physical, basis, world, state, clock, prefix[-search.wait-1:],
                                        cut - offset, d)
            row.update(feasible=True, optical_margin_m=margin, status='observation_unresolved', groups=block['groups'])
            if sorted(block['groups']) != [[m] for m in modes]:
                continue
            assigned = [None] * len(modes)
            for index, group in zip(block['rows'][1:], block['groups'], strict=True):
                assigned[group[0]] = index
            forecast, _ = predict_wait_tracking(world, cfg, prefix, q['t'], q['mask'], q['tracking'], missed)
            outcome = review(paths, assigned, 0, clock, meta, config, q, prefix, forecast, request_tick,
                             alternate_rows=True)
            row.update(outcome, status='task_failed')
            if not outcome.get('task_pass'):
                continue
            for mode_row in outcome['mode_results']:
                index, mode = mode_row['row'], mode_row['mode']
                assert np.array_equal(paths[index, :cut-offset+1], paths[0, :cut-offset+1])
                verify_intervals(paths[index], clock, meta, config, 1 << mode)
            row.update(status='checked', checked_intervals=len(modes)*(len(clock)-1)+len(prefix)-1)
    print(entry['geometry_id'], [(round(r['release_s'], 1), r['status']) for r in rows], flush=True)
    return dict(geometry=entry['geometry_id'], source_sha256=digest, rows=rows)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folders', nargs=2, type=Path)
    cli.add_argument('--out', required=True, type=Path)
    args = cli.parse_args()
    jobs, receipts = source_cases(args.folders, ('hard_5612', 'hard_5613'), 'window_candidates_v53', 'development_v53')
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(probe, [job for job in jobs if job[0]['source_mode'] == 0]))
    write(args.out, clean(dict(schema='v56_fixed_survey_late_release_slack', source_sha256=sha(__file__),
                              source_receipts=receipts, observation_request_s=6.8, branch_release_s=7.1,
                              cases=rows)))
