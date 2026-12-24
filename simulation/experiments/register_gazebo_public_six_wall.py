"""Freeze a shared Gazebo panel from Masnavi et al.'s six walls and target commands."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import atan2, ceil, floor, hypot, pi
from pathlib import Path

import numpy as np


DURATION_S = 14.0
STEP_S = 0.1
ALTITUDE_M = 1.75
TARGET_HEIGHT_M = 0.8
TARGET_HALF_M = (0.17, 0.23, TARGET_HEIGHT_M)
RELEASE_RADIUS_M = 2.4
RELEASE_CLEARANCE_M = 0.65
CLIPS_PER_ROUTE = 4
RELEASE_ANGLES = (0, 45, -45, 90, -90, 135, -135, 180)
SOURCE_COMMIT = '0dcd2635af7c376c8082958d6b985a4f292bff55'


def local_xy(xy, wall):
    dx, dy = np.asarray(xy) - wall['xyz_m'][:2]
    cs, sn = np.cos(wall['yaw_rad']), np.sin(wall['yaw_rad'])
    return np.array([cs*dx + sn*dy, -sn*dx + cs*dy])


def clear_view(xy, target, walls):
    """Require an unobstructed first observation and ample rotor clearance."""
    for wall in walls:
        a, b = local_xy(xy, wall), local_xy(target, wall)
        half = np.asarray(wall['size_m'][:2]) / 2
        if np.all(np.abs(a) <= half + RELEASE_CLEARANCE_M):
            return False
        near, far = 0., 1.
        for start, delta, extent in zip(a, b-a, half, strict=True):
            if abs(delta) < 1.e-12:
                if abs(start) > extent:
                    near, far = 1., 0.
                    break
                continue
            left, right = sorted(((-extent-start)/delta, (extent-start)/delta))
            near, far = max(near, left), min(far, right)
        if near <= far:
            return False
    return True


def release(world, wall_records, first_target, *, first_clip):
    drone = world['drone_start_xyz_m']
    if first_clip and clear_view(drone[:2], first_target, wall_records):
        return [*drone[:2], ALTITUDE_M, world['drone_start_rpy_rad'][2]]
    offset = np.asarray(drone[:2])-np.asarray(world['target_start_xyz_m'][:2])
    angle = atan2(offset[1], offset[0])
    for degrees in RELEASE_ANGLES:
        direction = angle + degrees*pi/180
        xy = first_target + RELEASE_RADIUS_M*np.array([np.cos(direction), np.sin(direction)])
        if clear_view(xy, first_target, wall_records):
            return [*xy.tolist(), ALTITUDE_M, atan2(*(first_target-xy)[::-1])]
    raise ValueError(f'No clear release point for target at {first_target.tolist()}')


def clipped_xy(samples, start_s):
    times = start_s + np.arange(round(DURATION_S/STEP_S)+1)*STEP_S
    if times[-1] > samples[-1, 0] + 1.e-8:
        raise ValueError('The registered clip runs beyond the released bag')
    return np.column_stack([np.interp(times, samples[:, 0], series) for series in samples[:, 1:3].T])


def register(source_path):
    assets = json.loads(source_path.read_bytes())
    source = assets['source']
    if source['commit'] != SOURCE_COMMIT:
        raise ValueError('Unexpected six-wall source commit')
    world = assets['world']
    walls = [dict(name=wall['name'], xyz_m=wall['xyz_m'], size_m=wall['size_m'], yaw_rad=wall['rpy_rad'][2])
             for wall in world['walls']]
    original = [(route, np.asarray(route['samples'], dtype=float)) for route in assets['routes']]
    if len(walls) != 6 or len(original) != 2:
        raise ValueError('The public panel requires the six walls and both recorded command streams')
    speeds = [max(np.linalg.norm(np.diff(samples[:, 1:3], axis=0), axis=1)/np.diff(samples[:, 0]))
              for _, samples in original]
    speed_bound = ceil((max(speeds) + 1.e-8)*10)/10
    anchors = [[x, y] for x in range(-4, 10, 2) for y in range(-6, 8, 2)]
    cases = []
    for route, samples in original:
        end = samples[-1, 0]
        stops = [floor((end-DURATION_S)*10*i/(CLIPS_PER_ROUTE-1))/10 for i in range(CLIPS_PER_ROUTE)]
        if min(np.diff(stops)) < DURATION_S:
            raise ValueError(f'{route["id"]} is too short for nonoverlapping clips')
        for i, start in enumerate(stops):
            positions = clipped_xy(samples, start)
            velocity = np.diff(positions, axis=0)/STEP_S
            velocity_schedule = [[round(tick*STEP_S, 4), *(round(float(axis), 10) for axis in v)]
                                 for tick, v in enumerate(velocity)]
            velocity_schedule.append([DURATION_S, 0., 0.])
            target_position = [*(round(float(axis), 10) for axis in positions[0]), TARGET_HEIGHT_M]
            initial = [round(float(value), 10) for value in release(world, walls, positions[0], first_clip=i == 0)]
            max_speed = max(hypot(*v) for v in velocity)
            if max_speed > speed_bound + 1.e-7:
                raise ValueError('Clipped target exceeds the common causal speed bound')
            cases.append(dict(case=f'masnavi_{route["id"]}_{i+1:02d}', family='masnavi_static_six_wall',
                development=False, seed=10201+len(cases), duration_s=DURATION_S, start_xyzh=initial,
                walls=walls, anchors_xy_m=anchors, source_split=route['id'],
                source_clip_s=[start, start+DURATION_S], target_prior_m=target_position,
                target_prior_speed_ms=speed_bound, blocker_prior_m=[100., 100., 1.], blocker=None,
                target=dict(initial_xyz_m=target_position, half_m=TARGET_HALF_M,
                            velocity_schedule=velocity_schedule, collision=False)))
    return dict(schema='gazebo_public_masnavi_six_wall', source=source,
                assets_sha256=sha256(source_path.read_bytes()).hexdigest(), duration_s=DURATION_S,
                clip_rule='Four nonoverlapping 14 s clips per source, evenly spread with start times floored to 0.1 s.',
                aircraft='V93 Gazebo quadrotor at fixed 1.75 m altitude; public launch xy/yaw at bag start when visible.',
                target='Released planar Twist commands reconstructed in world coordinates; shared green RGB-D marker.',
                runtime_inputs='Static map, initial priors, delivered sensor frames, applied commands and current state.',
                source_actor_use='Reconstructed route for evaluation and actor driver only.',
                scored_cases=[case['case'] for case in cases], cases=cases)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--assets', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    contents = (json.dumps(register(args.assets), indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and args.output.read_bytes() != contents:
        raise ValueError('Refusing to replace a different frozen registration')
    args.output.write_bytes(contents)
    print(f'{sha256(contents).hexdigest()}  {args.output}')
