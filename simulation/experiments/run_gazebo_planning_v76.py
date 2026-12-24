"""Execute unchanged Q24 window and dense planners against Gazebo odometry."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import sys
import time
from xml.etree import ElementTree as ET

import numpy as np

from gazebo_rgbd_world_v76 import BLOCKER_LATERAL_SPEED, BLOCKER_MOVE_END, BLOCKER_MOVE_START
from run_gazebo_rgbd_v76 import (
    CONTROL_PERIOD, NS, SIM_END, Reference, bearing_from_rgbd, move_blocker, publication, run,
    stamp_ns, state_from_odom,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ravp.dynamics_v2 import DynamicsConfig
from ravp.execution_schedule_v13 import interval_dynamics, nominal_template, replay
from ravp.execution_window_v14 import predict_wait_tracking
from ravp.planner_recovery_resume_v19 import Planner
from ravp.planner_v2 import Config, Tracking
from ravp.scenes_v2 import World
from ravp.windows_v2 import collision_free, safe_segments


TICK = CONTROL_PERIOD
FIRST_REQUEST = 8 * TICK
COMPUTE_NS = TICK
WORK_QUOTA = 24
ARMS = {"window_q24": "continuation_full", "dense_q24": "dense"}
SCENES = ("static_corner", "dynamic_crossing", "mixed")


class PilotWorld(World):
    """Use the existing planner world interface with the box positions from SDF."""

    def __init__(self, sdf, scene, target_prior=None):
        bounds = []
        blocker_half = np.zeros((1, 3))
        self.blocker_initial = np.array((100., 100., 1.))
        self.blocker_moves = False
        for model in ET.parse(sdf).findall("world/model"):
            name = model.get("name")
            if name == "target_marker" and target_prior is not None:
                self.target = np.array(target_prior, dtype=float)
                continue
            centre = np.array(model.findtext("pose").split()[:3], dtype=float)
            shape = np.array(model.findtext("link/collision/geometry/box/size").split(), dtype=float)
            if name == "target_marker":
                self.target = centre
            elif name == "ravp_quad":
                self.start_pose = centre
            elif name == "blocker":
                self.blocker_initial = centre
                self.blocker_moves = True
                blocker_half = shape[None] / 2
            else:
                bounds.append([centre - shape / 2, centre + shape / 2])
        initial = np.array((*self.start_pose[:2], 0., 0., 0.))
        bounds = np.asarray(bounds)
        anchors = np.array([(x, y) for x in (-1., 0., 1.2, 2.2) for y in (-2.5, -1.6, 0., 1.6, 2.5)])
        keep = collision_free(np.pad(anchors, ((0, 0), (0, 3))), bounds, altitude=self.start_pose[2])
        super().__init__(scene, 76, initial, anchors[keep], bounds, np.ones(6)/6, blocker_half,
                         0., 0., 0., 1., altitude=self.start_pose[2], bus_amax=0.)

    def predict(self, times):
        times = np.asarray(times)
        centre = np.broadcast_to(self.blocker_initial, times.shape + (3,)).copy()
        if self.blocker_moves:
            centre[..., 1] += BLOCKER_LATERAL_SPEED * np.clip(times - BLOCKER_MOVE_START, 0., BLOCKER_MOVE_END - BLOCKER_MOVE_START)
        return (np.broadcast_to(self.target, times.shape + (6, 3)),
                np.broadcast_to(centre[..., None, None, :], times.shape + (6, 1, 3)))

    def bus_velocity(self, times):
        times = np.asarray(times)
        velocity = np.zeros(times.shape + (6, 1, 3))
        if self.blocker_moves:
            velocity[..., 1] = (BLOCKER_LATERAL_SPEED * ((times >= BLOCKER_MOVE_START) & (times < BLOCKER_MOVE_END)))[..., None, None]
        return velocity


def state_xy(state):
    return np.array((*state.position[:2], *state.velocity[:2], state.yaw))


def sample(buffer, released_tick, tick):
    index = max(0, tick - released_tick)
    if index < len(buffer):
        return buffer[index]
    return np.array((*buffer[-1, :2], 0., 0., buffer[-1, 4]))


def next_tick(now_ns):
    return (now_ns + TICK - 1) // TICK


def decide(planner, forecast, tick, status, consecutive_misses):
    started = time.perf_counter_ns()
    planner.wait_tracking, _ = predict_wait_tracking(planner.w, planner.c, forecast, tick / 10, 1, status, consecutive_misses)
    try:
        release_time = (tick + len(forecast) - 1) / 10
        record, info = planner.decide("visibility_100", release_time, forecast[-1], 1, status)
        template, branch = nominal_template(record, info, planner.w.weights)
    except (RuntimeError, ValueError) as exc:
        return None, None, {"solver_error": str(exc), "planning_ms": (time.perf_counter_ns() - started)/1e6}
    work = info["candidate_work"]["total"]
    assert work <= WORK_QUOTA
    return template, branch, {"planning_ms": (time.perf_counter_ns() - started)/1e6, "work_units": int(work),
                              "prefix_id": int(info["prefix_id"]), "branch": branch,
                              "connector_attempted": bool(info["connector"]["attempted"]),
                              "connector_selected": bool(info["connector"]["selected"]),
                              "continuation_selected": bool(info["continuation"]["selected"]),
                              "fallback": bool(info["fallback"])}


def retain(planner, issued, branch, tick, status):
    planner.memory.reset()
    head = round(planner.c.prefix_s / planner.d.dt)
    tail = issued[head:]
    if branch is None or len(tail) < 2:
        return False
    times = tick / 10 + np.arange(len(issued))*planner.d.dt
    _, occluders = planner.w.predict(times)
    geometry = safe_segments(issued, occluders[:, 0], planner.w.static, planner.w.bus_half,
                             altitude=planner.w.altitude, margin=planner.c.margin)
    if not geometry or not all(interval_dynamics(issued[j:j+2], planner.d.dt, planner.d)["valid"] for j in range(len(issued)-1)):
        return False
    policy = {"creation_t": tick / 10, "start_t": (tick + head) / 10, "end_t": (tick + len(issued)-1) / 10,
              "root_mask": 1, "source_deadline": status.deadline,
              "branches": [dict(branch, mask=1, states=tail)]}
    planner.prime_policy("window_100", policy)
    return True


def collect_pilot(streams, simulation, output, scene, delay_ns, *, arm, frontend=None):
    assert delay_ns == 200_000_000
    if frontend is not None:
        frontend.attach(streams.node, output / "world.sdf")
    world = PilotWorld(output / "world.sdf", scene, frontend.prior if frontend is not None else None)
    config = Config(episode_s=SIM_END / NS)
    planner = Planner(world, config, connector=ARMS[arm], work_quota=WORK_QUOTA)
    planner.d = DynamicsConfig(vmax=1.35, amax=1.25, yaw_rate=.75)
    planner.reset_episode()
    state, latest_state_stamp, last_rgb_stamp = None, -1, -1
    previous_tick = -1
    tracking, consecutive_misses = Tracking(), 0
    job, awaited, issue = None, None, None
    buffer, release_tick = world.initial[None, :], 0
    next_request_tick = FIRST_REQUEST // TICK
    samples, images, requests, confirmations = [], [], [], []
    last_confirmation = None
    deadline = time.monotonic() + 45
    waiting_ticks = (COMPUTE_NS + delay_ns) // TICK

    with ThreadPoolExecutor(max_workers=1) as solver:
        while time.monotonic() < deadline:
            if simulation.poll() is not None:
                raise RuntimeError("Gazebo exited while the planner was running")
            now, odometry, pairs = streams.snapshot(last_rgb_stamp, latest_state_stamp)
            if odometry is not None:
                state = state_from_odom(odometry)
                latest_state_stamp = stamp_ns(odometry.header.stamp)
            for timestamp, rgb, depth, image_odom in pairs:
                if frontend is None:
                    _, _, pixels, _, _ = bearing_from_rgbd(rgb, depth, state_from_odom(image_odom))
                    images.append({"stamp_ns": timestamp, "marker_pixels": pixels, "camera_detected": pixels >= 10})
                else:
                    images.append(frontend.observe(timestamp, now, rgb, depth, image_odom))
                last_rgb_stamp = timestamp
            if now >= SIM_END:
                break
            tick = now // TICK
            if state is None or tick <= previous_tick:
                time.sleep(.002)
                continue
            previous_tick = tick
            actual = state_xy(state)
            blocker_position, blocker_stamp = streams.blocker_position(now)
            camera_sample = None
            if frontend is None:
                seen = bool(world.camera(actual, world.target, blocker_position[None] if blocker_position is not None else None))
            else:
                camera_sample = frontend.sample(now)
                seen = camera_sample["camera_detected"] if camera_sample is not None else None
            if tick > 0 and seen is not None:
                tracking.update(seen, tick / 10, config)
                consecutive_misses = 0 if seen else consecutive_misses + 1
            if tracking.recovered:
                confirmations.append({"confirmation_s": tick / 10, "deadline_s": tracking.deadline,
                                      "first_miss_s": tracking.first_miss, "loss_trigger_s": tracking.loss_trigger})
                tracking = Tracking()
                last_confirmation = tick

            if job is not None and job.done():
                template, branch, decision = job.result()
                issue.update(decision)
                issue["result_seen_ns"] = now
                if template is None:
                    next_request_tick = tick + 1
                else:
                    measured_interval_ns = round(issue["planning_ms"] * 1e6)
                    minimum_tick = issue["request_tick"] + next_tick(delay_ns + max(COMPUTE_NS, measured_interval_ns))
                    due_tick = max(minimum_tick, tick + delay_ns // TICK)
                    issue["scheduled_release_tick"] = due_tick
                    awaited = template, branch, issue, due_tick
                job = None

            if awaited is not None and tick >= awaited[3]:
                template, branch, released, _ = awaited
                buffer, release_tick = replay(template, actual, planner.d.dt), tick
                released.update(released_tick=tick, actual_release_state=actual.tolist(),
                                retained_seed=retain(planner, buffer, branch, tick, tracking),
                                issued_plan=buffer.tolist())
                next_request_tick = release_tick + round(config.prefix_s / planner.d.dt)
                awaited = None

            if (job is None and awaited is None and tick >= next_request_tick and
                    tick + waiting_ticks < SIM_END // TICK and not tracking.failed):
                if last_confirmation is not None:
                    planner.restore_confirmation(last_confirmation / 10)
                    last_confirmation = None
                plan = np.asarray([sample(buffer, release_tick, t) for t in range(tick, tick+waiting_ticks+1)])
                forecast = replay(plan, actual, planner.d.dt)
                now_status = Tracking(**asdict(tracking))
                issue = {"request_tick": tick, "state_stamp_ns": latest_state_stamp,
                         "request_state": actual.tolist(), "predicted_release_state": forecast[-1].tolist(),
                         "tracking": asdict(now_status)}
                if frontend is not None:
                    position, receipt = frontend.target_snapshot(now)
                    world.target = position
                    planner.w.clear_prediction_cache()
                    issue.update(target_input_enu_m=position.tolist(), target_observation=receipt, request_clock_ns=now)
                requests.append(issue)
                job = solver.submit(decide, planner, forecast, tick, now_status, consecutive_misses)

            desired = sample(buffer, release_tick, tick)
            reference = Reference(np.array((*desired[:2], world.altitude)), np.array((*desired[2:4], 0.)), desired[4])
            twist = publication(state, reference)
            if not streams.vehicle.publish(twist):
                raise RuntimeError("Failed to publish planned control")
            boxes = world.static
            if world.blocker_moves:
                move_blocker(streams, tick / 10)
                if blocker_position is not None:
                    lower, upper = blocker_position-world.bus_half[0], blocker_position+world.bus_half[0]
                    boxes = np.concatenate((boxes, np.array([[lower, upper]])))
            clearance = np.linalg.norm(np.maximum(np.maximum(boxes[:, 0] - state.position,
                                                             state.position - boxes[:, 1]), 0), axis=1).min()
            samples.append({"tick": tick, "state_stamp_ns": latest_state_stamp, "state_enu_xy": actual.tolist(),
                            "altitude_m": float(state.position[2]), "reference_enu_xy": desired.tolist(),
                            "geometric_visible" if frontend is None else "rgbd_visible": seen,
                            "tracking": asdict(tracking), "point_clearance_m": float(clearance),
                            "rgbd_tracking_frame_ns": camera_sample["stamp_ns"] if camera_sample is not None else None,
                            "blocker_stamp_ns": blocker_stamp,
                            "blocker_enu_m": blocker_position.tolist() if blocker_position is not None else None,
                            "position_error_m": float(np.linalg.norm(state.position - reference.position))})

    if now < SIM_END:
        raise RuntimeError(f"simulation wall deadline at simulation time {now / NS:.3f}")
    released = [row for row in requests if "released_tick" in row]
    timed = [row["planning_ms"] for row in requests if "planning_ms" in row]
    assert len(released) >= 2 and len(images) >= 100 and len(samples) >= 70
    assert all(row["released_tick"] >= row["scheduled_release_tick"] for row in released)
    if world.blocker_moves:
        assert sum(row["blocker_stamp_ns"] is not None for row in samples) >= 70
    errors = [row["position_error_m"] for row in samples]
    summary = {"arm": arm, "scene": scene, "source_planner": f"V19 Q24 / {ARMS[arm]}", "target_input": "exact fixed geometric centre",
               "solver_requests": len(requests), "released_trajectories": len(released),
               "solver_errors": [row["solver_error"] for row in requests if "solver_error" in row],
               "continuation_selected": sum(row.get("continuation_selected", False) for row in requests),
               "peak_work_units": max(row.get("work_units", 0) for row in requests),
               "planning_p95_ms": float(np.percentile(timed, 95)),
               "release_p95_ms": float(np.percentile([row["released_tick"]-row["request_tick"] for row in released], 95) * 100),
               "geometric_confirmations": confirmations, "final_tracking": asdict(tracking),
               "rgbd_pairs": len(images), "first_rgbd_detection_s": next((row["stamp_ns"] / NS for row in images if row["camera_detected"]), None),
               "min_centre_clearance_m": min(row["point_clearance_m"] for row in samples),
               "position_error_p95_m": float(np.percentile(errors, 95))}
    if frontend is not None:
        summary["target_input"] = "shared approximate prior, then causal RGB-D surface measurements"
        summary["rgbd_confirmations"] = summary.pop("geometric_confirmations")
        summary.update(frontend.report(output / "world.sdf", images, requests))
    (output / "planner_timeline.json").write_text(json.dumps({"requests":requests, "samples":samples, "rgbd_probe":images}, indent=2))
    (output / "planner_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--scene", choices=SCENES, default="static_corner")
    parser.add_argument("--output", type=Path, required=True)
    config = parser.parse_args()
    print(json.dumps(run(config.output, config.scene, 200_000_000,
                         collector=partial(collect_pilot, arm=config.arm)), indent=2))
