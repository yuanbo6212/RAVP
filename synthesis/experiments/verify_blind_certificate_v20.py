"""Scalar independent checks of acceleration-box occlusion certificates.

No reachability/occlusion certificate generator is imported. For each declared
lambda interval, every camera-origin XY corner and both lambda endpoints are
checked inside the reported physical obstacle. The ray is multi-affine in
(origin_x, origin_y, lambda), so its extrema over that product box occur at
these corners. Midpoint checks are included as a numerical sanity check.
Three different blocked surface rays leave fewer than three of the camera's
five points observable, independently of yaw, field of view or range.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.verify_execution_delay_v12 import read, sha, same, equal
from experiments.verify_windows_v2 import predict_world_scalar

POINTS = ((0., 0., 0.), (.25, 0., 0.), (-.25, 0., 0.), (0., 0., .5), (0., 0., -.5))


def verify_blind_run(state, start_t, mask, blind_run, meta, *, amax=1.5, dt=.1,
                     required=3, horizon_end_t=None):
    """Verify a singleton-belief sufficient certificate; return thin counts."""
    state = np.asarray(state, float)
    assert state.shape == (5,) and np.isfinite(state).all()
    assert isinstance(mask, (int, np.integer)) and 0 < mask < 64 and int(mask).bit_count() == 1
    mode = int(mask).bit_length()-1
    assert math.isfinite(start_t) and math.isfinite(amax) and amax > 0. and dt > 0.
    assert len(blind_run) == required
    indices, checks, rays = [], 0, 0
    minimum_slack = math.inf
    frames = []
    for frame in blind_run:
        index, now = frame['index'], frame['time']
        assert isinstance(index, int) and index >= 1
        equal(now, start_t+index*dt, 'Absolute certificate forecast frame')
        if horizon_end_t is not None:
            assert now <= horizon_end_t+1e-8
        indices.append(index)
        elapsed = now-start_t
        centre = state[:2]+elapsed*state[2:4]
        radius = .5*amax*elapsed**2+1e-10
        lower_origin, upper_origin = centre-radius, centre+radius
        target, buses, _ = predict_world_scalar(meta, now)
        boxes = [[np.asarray(lo, float), np.asarray(hi, float)] for lo, hi in meta['static']]
        assert len(meta['bus_half']) == 1, 'This scenario has one dynamic box per mode'
        half, bus = np.asarray(meta['bus_half'][0]), np.asarray(buses[mode])
        boxes.append([bus-half, bus+half])
        ids = [proof['point_id'] for proof in frame['blocked_points']]
        assert len(ids) == len(set(ids)) and len(ids) >= 3 and set(ids) <= set(range(5))
        frame_slack = math.inf
        for proof in frame['blocked_points']:
            box_id = proof['box_id']
            assert isinstance(box_id, int) and 0 <= box_id < len(boxes)
            low, high = map(float, proof['lambda_bounds'])
            assert math.isfinite(low) and math.isfinite(high) and 0. <= low < high <= 1.
            point = np.asarray(target[mode])+np.asarray(POINTS[proof['point_id']])
            box_lo, box_hi = boxes[box_id]
            for camera_x, camera_y in itertools.product((lower_origin[0], upper_origin[0]),
                                                         (lower_origin[1], upper_origin[1])):
                origin = np.array([camera_x, camera_y, meta['altitude']])
                for fraction in (low, .5*(low+high), high):
                    ray = (1.-fraction)*origin+fraction*point
                    slack = float(np.min(np.r_[ray-box_lo, box_hi-ray]))
                    assert slack >= -5e-12, 'Declared common lambda does not occlude the entire outer origin box'
                    frame_slack, minimum_slack = min(frame_slack, slack), min(minimum_slack, slack)
                    checks += 1
            rays += 1
        frames.append(dict(time=now, blocked_points=len(ids), minimum_corner_face_slack_m=frame_slack))
    assert all(b == a+1 for a, b in zip(indices, indices[1:])), 'Blind sensor frames are not consecutive'
    return dict(passed=True, mode_from_snapshot_mask=mode, blind_frames=len(blind_run),
        blocked_surface_certificates=rays, corner_lambda_checks=checks,
        minimum_corner_face_slack_m=minimum_slack,
        entire_origin_box_and_lambda_intervals_verified_by_multiaffine_extrema=True,
        proof_relaxes_speed_clearance_yaw_and_camera_range=True, frames=frames)


def verify_certificate(path, source_root, out):
    path, source_root, out = Path(path), Path(source_root), Path(out)
    data, plan = read(path), read(source_root/'plan.json')
    assert data['schema'] == 'v20_outer_reach_box_occlusion'
    equal(data['plan_sha256'], sha(source_root/'plan.json'), 'Source quota24 plan')
    equal(data['bound_source_sha256'], sha(ROOT/'ravp/visibility_reachability_v20.py'), 'Recorded certificate-generator version')
    equal(data['analyzer_sha256'], sha(ROOT/'experiments/bound_reloss_v20.py'), 'Recorded offline analyzer version')
    assert data['amax'] == 1.5 and len(data['rows']) == 5
    roster = {row['checkpoint_id']: row for row in plan['checkpoints']}
    files = {row['checkpoint_id']: row for row in plan['episode_files'] if row['method'] == 'dense'}
    receipts = []
    for row in data['rows']:
        identity = row['checkpoint_id']; entry = roster[identity]
        file = source_root/files[identity]['file']; raw = read(file)
        meta = read(source_root/entry['world_file'])
        equal(sha(file), row['raw_sha256'], 'Original dense case raw bytes')
        equal(sha(source_root/entry['world_file']), row['world_sha256'], 'Original world bytes')
        fresh = raw['decisions'][raw['resume']['inherited_requests']]
        equal(fresh['mask'], row['mask'], 'Causal snapshot support')
        equal(fresh['planned_t'], row['first_fresh_release_t'], 'First known physical control anchor')
        equal(fresh['release_t'], row['first_fresh_release_t'], 'Actual first intervention release')
        same(fresh['planned_state'], row['release_state'], 'Forecasted causal release state')
        same(fresh['release_state'], row['release_state'], 'Actual unchanged pending-state release')
        run, trigger = 0, None
        for sensor in raw['sensors']:
            if sensor['t'] <= raw['resume']['confirmation_t']+1e-8:
                continue
            run = 0 if sensor['target_detection'] else run+1
            if run >= 3:
                trigger = sensor['t']; break
        assert trigger is not None
        equal(trigger, row['second_loss_trigger_t'], 'Real three-miss secondary-loss trigger')
        causal = trigger <= fresh['release_t']+1e-8
        equal(row['causal_unavoidable'], causal, 'No post-release control prevents an already recorded waiting event')
        equal(row['bound_establishes_unavoidable_blind_triple'], bool(row['blind_frames']), 'Sufficient-bound presence')
        result = dict(checkpoint_id=identity, causal_unavoidable=causal,
                      bound_unavoidable=bool(row['blind_frames']))
        if row['blind_frames']:
            result['proof'] = verify_blind_run(row['release_state'], row['first_fresh_release_t'], row['mask'],
                row['blind_frames'], meta, amax=data['amax'], dt=plan['config']['dt'],
                required=plan['config']['loss_frames'],
                horizon_end_t=min(10., raw['resume']['confirmation_t']+3.))
        receipts.append(result)
    summary = dict(cases=len(receipts), causal_unavoidable=sum(row['causal_unavoidable'] for row in receipts),
        bound_unavoidable=sum(row['bound_unavoidable'] for row in receipts),
        any_unavoidable=sum(row['causal_unavoidable'] or row['bound_unavoidable'] for row in receipts))
    equal(data['summary'], summary, 'Distinct-case sufficient-impossibility summary')
    report = dict(status='passed', schema='v20_independent_blind_certificate_audit', summary=summary,
        input_certificate_sha256=sha(path), source_plan_sha256=sha(source_root/'plan.json'),
        verifier_sha256=sha(__file__), generator_imported=False,
        corner_lambda_checks=sum(row.get('proof', {}).get('corner_lambda_checks', 0) for row in receipts),
        receipts=receipts)
    with out.open('x', encoding='utf8') as stream: json.dump(report, stream, indent=2, allow_nan=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--certificate', default='results/reachability_reloss_v20_upper_bound.json')
    parser.add_argument('--source-root', default='results/recovery_resume_v19_server/recovery_resume_v19_quota24')
    parser.add_argument('--out', default='results/reachability_reloss_v20_upper_bound_independent.json')
    args = parser.parse_args(); result = verify_certificate(args.certificate, args.source_root, args.out)
    print(json.dumps({key: value for key, value in result.items() if key != 'receipts'}, indent=2))


if __name__ == '__main__': main()
