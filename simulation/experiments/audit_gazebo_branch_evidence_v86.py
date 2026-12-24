"""Audit delivered RGB-D support and the queue on the Gazebo shared-prefix runs."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.gazebo_marker_v78 import MarkerCamera
from experiments.gazebo_mode_support_v86 import CameraEvidence, ModeSupport, NS
from experiments.gazebo_pinhole_v80 import PinholeGeometry
from ravp.scenes_v2 import World
from ravp.windows_v2 import segment_aabb_intersects


def read(path):
    return json.loads(path.read_bytes())


def world_from_metadata(metadata):
    fixed = dict(metadata)
    for k in ('initial', 'anchors', 'static', 'weights', 'bus_half'):
        fixed[k] = np.asarray(fixed[k], dtype=float)
    return World(**fixed)


def centres(world):
    def models(times):
        targets, obstacles = world.predict(times)
        return targets, obstacles[..., 0, :]
    return models


def rgbd_evidence(path, world, fixture, timeline):
    """Use the SDF, body pose and actual colour/depth as decision-side data."""
    frames = timeline['frames']
    optical = MarkerCamera.from_world_sdf((path/'world.sdf').read_bytes())
    pinhole = PinholeGeometry(optical)
    model = centres(world)
    support = ModeSupport(model, world.weights, fixture['target_half_size_m'], fixture['blocker_half_size_m'])
    times = np.asarray([f['stamp_ns'] for f in frames])/NS
    targets, blockers = model(times)
    uav_position = np.asarray([f['uav_position_enu_m'] for f in frames])
    body = np.asarray([f['body_to_world'] for f in frames])
    camera, rotation = pinhole.cameras_at(uav_position, body)
    k = np.asarray([f['pinhole'] for f in frames])
    visible_target = pinhole.visible(camera[:, None], rotation[:, None], targets, world.static,
                                     blockers[:, :, None], world.bus_half, intrinsics=k[:, None])
    visible_blocker = pinhole.visible(camera[:, None], rotation[:, None], blockers, world.static, intrinsics=k[:, None])
    assert visible_target.shape == visible_blocker.shape == (len(frames), 6)

    with np.load(path/'rgbd.npz') as data:
        for i, (frame, stamp, rgb, depth) in enumerate(zip(frames, data['stamps'], data['rgb'], data['depth_m'], strict=True)):
            assert stamp == frame['stamp_ns'] and stamp >= 0
            assert frame['odom_stamp_ns'] <= stamp <= frame['available_ns']
            assert frame['stamp_ns']-frame['odom_stamp_ns'] <= 20_000_000
            assert np.allclose(frame['pinhole'], optical.pinhole, atol=1.e-6, rtol=0.)
            inputs = (uav_position[i], body[i], tuple(k[i]))
            count, target = optical.detect(rgb, depth, *inputs)
            red_count, blocker = optical.detect(rgb[..., (1, 0, 2)], depth, *inputs)
            assert count == frame['marker_pixels'] and (target is not None) == frame['camera_detected']
            assert red_count == frame['blocker_pixels']
            for point, key in ((target,'position_enu_m'), (blocker,'blocker_enu_m')):
                assert (point is None) == (frame[key] is None)
                if point is not None:
                    np.testing.assert_allclose(point, frame[key], atol=1.e-10, rtol=0.)
            support.observe(CameraEvidence(int(stamp), frame['available_ns'], target, blocker,
                                           visible_target[i], visible_blocker[i]))
    return support


def select(support, fixture):
    assignment = fixture['same_bank_assignment']
    request = round(fixture['native_request_s']*NS)
    release = round(fixture['native_split_s']*NS)
    last_chance = release-240_000_000
    clocks = dict(original_request=request, latest_40ms_before_transport=last_chance, nominal_release=release)
    results = {}
    for name, use_absence in (('with_absence', True), ('positive_only', False)):
        receipts = {label: support.estimate(stamp, assignment, earliest_issue_ns=request, use_absence=use_absence)
                    for label, stamp in clocks.items()}
        # Read the data stream only at delivery events. The earliest candidate
        # can use the full planned slot only if its decision clock is in time.
        first = None
        through = min(release+400_000_000, support.frames[-1].available_ns)
        events = sorted({request, *(f.available_ns for f in support.frames if request <= f.available_ns <= through)})
        for at in events:
            receipt = support.estimate(at, assignment, earliest_issue_ns=request, use_absence=use_absence)
            if receipt['selected_row'] is not None:
                first = receipt
                break
        assert support.estimate(request-1, assignment, earliest_issue_ns=request,
                                use_absence=use_absence)['selected_row'] is None
        results[name] = dict(clocks=receipts, first_confirmed_row=first)
    return results


def measured_scene(truth, fixture, world, timeline):
    mode = truth['realized_mode']
    stamp = np.asarray([s['stamp_ns'] for s in truth['uav']], dtype=np.int64)
    position = np.asarray([s['position_enu_m'] for s in truth['uav']])
    task = (stamp[:-1] >= 0) & (stamp[1:] <= round(fixture['native_split_s']*NS))
    assert np.all(np.diff(stamp) > 0)
    half = np.asarray(fixture['blocker_half_size_m'])
    x = position[:, None, :]
    statics = np.asarray(world.static)
    wall = segment_aabb_intersects(x[:-1], x[1:], statics[:,0]-.35, statics[:,1]+.35).any(axis=1)
    block_ticks = np.asarray([p['stamp_ns'] for p in truth['blocker']])
    blocker = np.asarray([p['position_enu_m'] for p in truth['blocker']])
    matched = np.column_stack([np.interp(stamp, block_ticks, axis) for axis in blocker.T])
    relative = position-matched
    moving = segment_aabb_intersects(relative[:-1], relative[1:], -half-.35, half+.35)
    commands = [c for c in timeline['reference_requests'] if 'released_ns' in c and c['issued_ns'] >= 0]
    assert all(c['pose_ns'] <= c['issued_ns'] and c['due_ns']-c['issued_ns'] == 200_000_000
               and c['due_ns'] <= c['released_ns'] <= c['published_ns'] for c in commands)
    return dict(realized_mode=mode, static_margin_intervals=int((wall & task).sum()),
                dynamic_margin_intervals=int((moving & task).sum()), references_released=len(commands),
                reference_delay_p95_ms=float(np.percentile([c['published_ns']-c['issued_ns'] for c in commands],95)/1e6))


def audit(fixture, path):
    world = world_from_metadata(fixture['world'])
    timeline = read(path/'timeline.json')
    assert timeline['schema'] == 'v86_causal_branch_fixture'
    support = rgbd_evidence(path, world, fixture, timeline)
    # Evaluation-only realized mode is read only after all decisions are frozen.
    predictions = select(support, fixture)
    truth = read(path/'truth_50hz.json')
    score = measured_scene(truth, fixture, world, timeline)
    score['expected_branch'] = fixture['same_bank_assignment'][score['realized_mode']]
    return dict(predictions=predictions, score=score, camera_frames=len(support.frames),
                source_sha256=sha256((path/'timeline.json').read_bytes()).hexdigest())


def main():
    parser = ArgumentParser(description=__doc__)
    for n in ('fixture', 'runs', 'out'):
        parser.add_argument(f'--{n}', type=Path, required=True)
    args = parser.parse_args()
    fixture = read(args.fixture)
    rows = [audit(fixture, source.parent) for source in sorted(args.runs.rglob('truth_50hz.json'))]
    assert {r['score']['realized_mode'] for r in rows} == set(fixture['mode_specific_targets'])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(schema='v86_actual_gazebo_branch_evidence', rows=rows,
                       fixture_sha256=sha256(args.fixture.read_bytes()).hexdigest()), indent=2)+'\n', encoding='utf-8')
    for row in rows:
        print(row['score'])
        for k, v in row['predictions'].items():
            print(k, {c:r['selected_row'] for c,r in v['clocks'].items()},
                  v['first_confirmed_row']['now_ns']/NS if v['first_confirmed_row'] is not None else None)


if __name__ == '__main__':
    main()
