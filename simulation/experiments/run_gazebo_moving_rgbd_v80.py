"""Run the V19 window/dense controls on synchronized moving-target RGB-D."""

import argparse
from bisect import bisect_right
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import importlib
import json
import os
from pathlib import Path
import signal
import subprocess
from threading import Lock
import time
from xml.etree import ElementTree as ET

from gz.msgs10.odometry_pb2 import Odometry
from gz.msgs10.twist_pb2 import Twist
import numpy as np

from gazebo_moving_world_v80 import TARGET_CMD_TOPIC, TARGET_ODOM_TOPIC, target_velocity, write_moving_world
from gazebo_rgbd_world_v76 import wall_planning_bounds
from run_gazebo_planning_v76 import ARMS, WORK_QUOTA, decide, next_tick, retain, sample, state_xy
from run_gazebo_rgbd_planning_v78 import MarkerFrontend
from run_gazebo_rgbd_v76 import NS, CONTROL_PERIOD as TICK, GazeboStreams, Reference, coordinates, decode_rgbd, move_blocker, publication, stamp_ns, state_from_odom

from ravp.dynamics_v2 import DynamicsConfig
from ravp.execution_schedule_v13 import replay
from ravp.planner_recovery_resume_v19 import Planner
from ravp.planner_v2 import Config, Tracking
from ravp.scenes_v2 import World
from ravp.windows_v2 import collision_free


SCENES = ("static_corner", "dynamic_crossing", "mixed")
TARGET_PRIOR = (6.50, 0.02, .90)
BLOCKER_PRIOR = (4.55, .95, 1.25)
TRANSPORT_NS = 200_000_000
WAIT_TICKS = 3
FIRST_REQUEST_TICK = 8
CANDIDATE_PERIOD_S = .1
DURATION = 10.0


@dataclass(frozen=True)
class Estimate:
    reference_ns: int
    position: np.ndarray
    velocity: np.ndarray
    source_frames: tuple[int, ...]

    def at(self, times):
        scale = np.clip(np.asarray(times) - self.reference_ns / NS, 0., 1.25)
        return self.position + scale[..., None]*self.velocity

    def receipt(self):
        return {"reference_ns": self.reference_ns, "position_m": self.position.tolist(),
                "velocity_ms": self.velocity.tolist(), "camera_frame_ns": list(self.source_frames)}


class CausalTrack:
    def __init__(self, prior, speed_limit):
        self.prior = np.asarray(prior)
        self.speed_limit = speed_limit
        self.frames = deque(maxlen=10)

    def observe(self, stamp, arrival, position):
        if self.frames and stamp-self.frames[-1][0] > 350_000_000:
            self.frames.clear()
        self.frames.append((stamp, arrival, np.asarray(position)))

    def snapshot(self, now):
        if not self.frames:
            return Estimate(now, self.prior.copy(), np.zeros(3), ())
        stamps, arrivals, positions = zip(*self.frames, strict=True)
        assert max(arrivals) <= now
        xyz = np.asarray(positions)
        reference = stamps[-1]
        t = (np.asarray(stamps)-reference)/NS
        centered = t - t.mean()
        velocity = np.zeros(3)
        if len(t) >= 4:
            v = (centered @ xyz[:, :2]) / (centered @ centered + .015)
            velocity[:2] = v / max(1., np.linalg.norm(v)/self.speed_limit)
        position = np.median(xyz-t[:, None]*velocity, axis=0)
        return Estimate(reference, position, velocity, stamps)


class CausalScene(World):
    """Give the unchanged V19 forecast interface only frozen camera estimates."""

    def __init__(self, scene, sdf):
        model = ET.parse(sdf).find("world")
        self.has_blocker = model.find("model[@name='blocker']") is not None
        statics = []
        for item in model.findall("model"):
            if item.get("name") in {"ravp_quad", "target_marker", "blocker"}:
                continue
            pose = np.fromstring(item.findtext("pose"), sep=" ")
            half = np.fromstring(item.findtext("link/collision/geometry/box/size"), sep=" ")/2
            statics.extend(wall_planning_bounds(pose[:3], half, pose[5]))
        start = np.fromstring(model.findtext("model[@name='ravp_quad']/pose"), sep=" ")
        altitude = float(start[2])
        bounds = np.asarray(statics)
        anchors = np.array([(x, y) for x in (-1., 0., 1.2, 2.2) for y in (-2.5, -1.6, 0., 1.6, 2.5)])
        kept = collision_free(np.pad(anchors, ((0, 0), (0, 3))), bounds, altitude=altitude)
        if self.has_blocker:
            size = np.fromstring(model.findtext("model[@name='blocker']/link/collision/geometry/box/size"), sep=" ")
            bus_half = (size/2 + [.22, .22, .10])[None]
        else:
            bus_half = np.zeros((1, 3))
        initial = np.array((*start[:2], 0., 0., start[5]))
        super().__init__(scene, 80, initial, anchors[kept], bounds, np.ones(6)/6, bus_half,
                         0., 0., 0., 1., altitude, 0.)
        self.target = Estimate(0, np.array(TARGET_PRIOR), np.zeros(3), ())
        parked = BLOCKER_PRIOR if self.has_blocker else (100., 100., 1.)
        self.blocker = Estimate(0, np.array(parked), np.zeros(3), ())

    def predict(self, times):
        shape = np.shape(times)
        target = np.broadcast_to(self.target.at(times)[..., None, :], shape+(6, 3))
        blocker = np.broadcast_to(self.blocker.at(times)[..., None, None, :], shape+(6, 1, 3))
        return target, blocker

    def bus_velocity(self, times):
        return np.broadcast_to(self.blocker.velocity, np.shape(times)+(6, 1, 3))


class MovingFrontend(MarkerFrontend):
    def __init__(self, scene):
        super().__init__()
        self.target_track = CausalTrack(TARGET_PRIOR, .85)
        parked = BLOCKER_PRIOR if scene != "static_corner" else (100., 100., 1.)
        self.blocker_track = CausalTrack(parked, .80)
        self.has_blocker = scene != "static_corner"
        self.rgb = []
        self.depth = []

    def observe(self, stamp, available, color, depth, odom):
        row = super().observe(stamp, available, color, depth, odom)
        rgb, z = decode_rgbd(color, depth)
        self.rgb.append(rgb)
        self.depth.append(z)
        if row["camera_detected"]:
            self.target_track.observe(stamp, available, row["position_enu_m"])
        if self.has_blocker:
            # Rotate the channel order to apply the same chromatic mask to the red box.
            count, position = self.camera.detect(rgb[..., (1, 0, 2)], z, row["uav_position_enu_m"], row["body_to_world"], row["pinhole"])
            row.update(blocker_pixels=count, blocker_enu_m=position.tolist() if position is not None else None)
            if position is not None:
                self.blocker_track.observe(stamp, available, position)
        return row


class EvaluationRecorder:
    """Subscribe to actor poses without exposing them to the planner or sensor front end."""

    def __init__(self, streams):
        self.lock = Lock()
        self.target_rows = {}
        self.streams = streams
        assert streams.node.subscribe(Odometry, TARGET_ODOM_TOPIC, self.record)

    def record(self, message):
        with self.lock:
            self.target_rows[stamp_ns(message.header.stamp)] = coordinates(message.pose.position).tolist()

    def collect(self):
        with self.lock:
            target = dict(self.target_rows)
        with self.streams.lock:
            blocker = {t: coordinates(m.pose.position).tolist() for t, m in self.streams.blocker_odom.items()}
        return target, blocker


def drive_scene(streams, actor_publisher, scene, sim_time):
    vx, vy = target_velocity(sim_time)
    command = Twist()
    command.linear.x = vx
    command.linear.y = vy
    if not actor_publisher.publish(command):
        raise RuntimeError("Gazebo target velocity command publication failed")
    if scene != "static_corner":
        move_blocker(streams, sim_time)


class V19Adapter:
    def __init__(self, world, config, arm):
        self.label = f"V19 Q24 / {ARMS[arm]}"
        self.planner = Planner(world, config, connector=ARMS[arm], work_quota=WORK_QUOTA)
        self.d = self.planner.d = DynamicsConfig(dt=config.dt, vmax=1.35, amax=1.25, yaw_rate=.75)
        self.planner.reset_episode()

    def decide(self, forecast, tick, status, consecutive_misses):
        self.planner.w.clear_prediction_cache()
        return decide(self.planner, forecast, tick, status, consecutive_misses)

    def retain(self, issued, branch, tick, status):
        return retain(self.planner, issued, branch, tick, status)

    def restore_confirmation(self, time_s):
        self.planner.restore_confirmation(time_s)


def timed_solve(method, forecast, tick, status, misses, streams):
    started_wall = time.perf_counter_ns()
    template, branch, diagnostics = method.decide(forecast, tick, status, misses)
    done_wall = time.perf_counter_ns()
    with streams.lock:
        ready = streams.clock
    return template, branch, dict(diagnostics, compute_started_wall_ns=started_wall, compute_ready_wall_ns=done_wall,
                                   worker_ready_sim_ns=ready, planning_ms=(done_wall-started_wall)/1e6)


def collect_flight(streams, simulation, output, scene, arm, world, config, method):
    sdf = output / "world.sdf"
    frontend = MovingFrontend(scene)
    frontend.attach(streams.node, sdf)
    evaluator = EvaluationRecorder(streams)
    actor_command = streams.node.advertise(TARGET_CMD_TOPIC, Twist)
    state = None
    state_ns, image_ns, previous_tick = -1, -1, -1
    tracking, misses, detections = Tracking(), 0, 0
    primary_confirmation = None
    job, queued, request = None, None, None
    buffer, active_tick = world.initial[None, :], 0
    next_request = FIRST_REQUEST_TICK
    frames, samples, requests, losses, recoveries = [], [], [], [], []
    last_recovered = None
    wall_deadline = time.monotonic() + 48
    with ThreadPoolExecutor(max_workers=1) as executor:
        while time.monotonic() < wall_deadline:
            if simulation.poll() is not None:
                raise RuntimeError("Gazebo exited during the moving-target flight")
            now, odometry, pairs = streams.snapshot(image_ns, state_ns)
            if odometry is not None:
                state = state_from_odom(odometry)
                state_ns = stamp_ns(odometry.header.stamp)
            for image_ns, rgb, depth, image_odom in pairs:
                frames.append(frontend.observe(image_ns, now, rgb, depth, image_odom))
            if now >= round(DURATION*NS):
                break
            tick = now // TICK
            if state is None or tick <= previous_tick:
                time.sleep(.002)
                continue
            previous_tick = tick
            clock_s = tick*CANDIDATE_PERIOD_S
            actual = state_xy(state)
            camera_sample = frontend.sample(now)
            seen = camera_sample["camera_detected"] if camera_sample else None
            if tick > 0 and seen is not None:
                already_lost = tracking.lost
                tracking.update(seen, clock_s, config)
                misses = 0 if seen else misses+1
                detections = detections+1 if seen else 0
                if tracking.lost and not already_lost:
                    losses.append({"time_s": clock_s, "deadline_s": tracking.deadline, "first_miss_s": tracking.first_miss,
                                   "after_primary_confirmation": primary_confirmation is not None})
                if tracking.recovered:
                    recoveries.append({"time_s": clock_s, "deadline_s": tracking.deadline,
                                       "first_miss_s": tracking.first_miss, "trigger_s": tracking.loss_trigger})
                    tracking = Tracking()
                    last_recovered = tick
                if detections >= config.reid_frames and primary_confirmation is None and not tracking.failed:
                    primary_confirmation = clock_s

            if job is not None and job.done():
                template, branch, diagnostics = job.result()
                request.update(diagnostics, worker_result_seen_sim_ns=now)
                job = None
                if template is None:
                    next_request = tick+1
                else:
                    elapsed_ns = round(request["planning_ms"]*1e6)
                    due_tick = max(request["request_tick"]+next_tick(TRANSPORT_NS+max(TICK, elapsed_ns)), tick+TRANSPORT_NS//TICK)
                    request["scheduled_release_tick"] = due_tick
                    queued = template, branch, request, due_tick

            active_request = None
            if queued is not None and tick >= queued[3]:
                template, branch, ready_request, _ = queued
                verify = getattr(method, "verify_release", None)
                if verify is None:
                    issued = replay(template, actual, method.d.dt)
                else:
                    issued, gate = verify(actual.copy(), tick)
                    ready_request["release_gate"] = gate
                if issued is None:
                    ready_request.update(rejected_release_tick=tick, rejected_release_sim_ns=now,
                                         actual_release_state=actual.tolist())
                    next_request = tick+1
                else:
                    active_request = ready_request
                    buffer, active_tick = np.asarray(issued, dtype=float), tick
                    active_request.update(released_tick=tick, released_sim_ns=now,
                                          actual_release_state=actual.tolist(),
                                          retained_seed=method.retain(buffer, branch, tick, tracking),
                                          issued_plan=buffer.tolist())
                    next_request = active_tick+round(config.prefix_s / method.d.dt)
                queued = None

            if (job is None and queued is None and tick >= next_request and not tracking.failed and
                    tick+WAIT_TICKS < round(DURATION / method.d.dt)):
                if last_recovered is not None:
                    method.restore_confirmation(last_recovered*method.d.dt)
                    last_recovered = None
                plan = np.asarray([sample(buffer, active_tick, t) for t in range(tick, tick+WAIT_TICKS+1)])
                forecast = replay(plan, actual, method.d.dt)
                world.target = frontend.target_track.snapshot(now)
                world.blocker = frontend.blocker_track.snapshot(now)
                snapshot = Tracking(**asdict(tracking))
                request = {"request_tick": tick, "request_sim_ns": now, "state_stamp_ns": state_ns,
                           "request_state": actual.tolist(), "predicted_release_state": forecast[-1].tolist(),
                           "issued_prefix_forecast": forecast.tolist(), "target": world.target.receipt(),
                           "blocker": world.blocker.receipt(), "tracking": asdict(snapshot)}
                requests.append(request)
                job = executor.submit(timed_solve, method, forecast, tick, snapshot, misses, streams)

            desired = sample(buffer, active_tick, tick)
            reference = Reference(np.array((*desired[:2],world.altitude)), np.array((*desired[2:4],0.)), desired[4])
            twist = publication(state, reference)
            if not streams.vehicle.publish(twist):
                raise RuntimeError("Gazebo UAV velocity command publication failed")
            drive_scene(streams, actor_command, scene, clock_s)
            with streams.lock:
                simulator_now = streams.clock
            if active_request is not None:
                active_request.update(command_publish_sim_ns=simulator_now, first_body_velocity_ms=coordinates(twist.linear).tolist(),
                                      first_body_yaw_rate_rad_s=twist.angular.z)
            samples.append({"tick": tick, "control_sim_ns": now, "command_publish_sim_ns": simulator_now, "state_stamp_ns": state_ns,
                            "state_xy": actual.tolist(), "altitude_m": float(state.position[2]),
                            "reference": desired.tolist(), "rgbd_tracking_frame_ns": camera_sample["stamp_ns"] if camera_sample else None,
                            "visible": seen, "tracking": asdict(tracking)})
    if now < round(DURATION*NS):
        raise RuntimeError(f"simulation reached wall cap at {now/NS:.3f} seconds")
    actor_truth, blocker_truth = evaluator.collect()
    with streams.lock:
        dense_uav = dict(streams.odom)
    dense_uav = odometry_rows(dense_uav)
    actor_truth = ordered_truth(actor_truth)
    blocker_truth = ordered_truth(blocker_truth)
    recorded = {"requests": requests, "samples": samples, "frames": frames, "losses": losses, "recoveries": recoveries}
    summary = summarize(world, method.label, arm, primary_confirmation, recorded, actor_truth, blocker_truth, dense_uav)
    save(output, "timeline.json", recorded)
    save(output, "truth_50hz.json", {"uav": dense_uav, "target": actor_truth, "blocker": blocker_truth})
    save(output, "summary.json", summary)
    np.savez_compressed(output / "rgbd.npz", stamps=np.array([f["stamp_ns"] for f in frames]),
                        rgb=np.stack(frontend.rgb), depth_m=np.stack(frontend.depth))
    return summary


def ordered_truth(rows):
    return [{"stamp_ns": stamp, "position_enu_m": position} for stamp, position in sorted(rows.items()) if stamp <= DURATION*NS]


def odometry_rows(messages):
    output = []
    for stamp, message in sorted(messages.items()):
        if stamp <= DURATION*NS:
            physical = state_from_odom(message)
            output.append({"stamp_ns": stamp, "position_enu_m": physical.position.tolist(), "velocity_enu_ms": physical.velocity.tolist(),
                           "body_to_world": physical.rotation.tolist(), "yaw_rad": physical.yaw})
    return output


def summarize(world, label, arm, first_confirm, data, actor_truth, blocker_truth, drone):
    requests, frames, losses, recoveries = (data[name] for name in ("requests", "frames", "losses", "recoveries"))
    assert len(drone) >= 470 and len(actor_truth) >= 470 and len(frames) >= 180
    if world.has_blocker:
        assert len(blocker_truth) >= 470
    assert all(row["odom_stamp_ns"] <= row["stamp_ns"] <= row["available_ns"] for row in frames)
    assert all(f["camera_info_stamp_ns"] is not None for f in frames if f["camera_detected"])
    timestamps = [row["stamp_ns"] for row in actor_truth]
    updates = [r for r in requests if r["target"]["camera_frame_ns"]]
    errors = []
    for request in updates:
        comparison_ns = request["target"]["reference_ns"]
        index = bisect_right(timestamps, comparison_ns)-1
        assert index >= 0 and comparison_ns-timestamps[index] <= 25_000_000
        errors.append(np.linalg.norm(np.asarray(request["target"]["position_m"]) - actor_truth[index]["position_enu_m"]))
    path = np.asarray([row["position_enu_m"] for row in actor_truth])
    actual_travel = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    assert actual_travel >= 1.2
    releases = [r for r in requests if "released_tick" in r]
    assert all(row["released_tick"] >= row["scheduled_release_tick"] for row in releases)
    times = [r["planning_ms"] for r in requests if "planning_ms" in r]
    first_recovery = recoveries[0]["time_s"] if recoveries else None
    return {"scene": world.family, "arm": arm, "planner": label, "target_actual_travel_m": actual_travel,
            "target_truth_samples": len(actor_truth), "blocker_truth_samples": len(blocker_truth), "uav_truth_samples": len(drone),
            "rgbd_frames": len(frames), "delivered_green_detections": sum(f["camera_detected"] for f in frames),
            "target_rgbd_requests": len(updates), "blocker_rgbd_requests": sum(bool(r["blocker"]["camera_frame_ns"]) for r in requests),
            "request_target_location_p95_m": float(np.percentile(errors,95)) if errors else None,
            "primary_confirmation_s": first_confirm, "losses": losses, "recoveries": recoveries,
            "first_recovery_after_loss_s": first_recovery,
            "first_loss_on_time": first_recovery is not None if losses else first_confirm is not None,
            "secondary_loss_count": sum(event["after_primary_confirmation"] for event in losses),
            "failed_end": bool(data["samples"][-1]["tracking"]["failed"] or data["samples"][-1]["tracking"]["lost"]),
            "requests": len(requests), "released": len(releases), "peak_work_units": max((r.get("work_units",0) for r in requests), default=0),
            "solver_errors": [r["solver_error"] for r in requests if "solver_error" in r],
            "planning_p95_ms": float(np.percentile(times,95)) if times else None,
            "request_to_publish_p95_ms": (float(np.percentile([r["command_publish_sim_ns"]-r["request_sim_ns"] for r in releases],95)/1e6)
                                           if releases else None)}


def save(root, name, value):
    (root / name).write_text(json.dumps(value, indent=2))


def run(scene, arm, output, adapter_factory=V19Adapter):
    output.mkdir(parents=True, exist_ok=True)
    sdf = output / "world.sdf"
    write_moving_world(sdf, scene)
    world = CausalScene(scene, sdf)
    config = Config(episode_s=DURATION)
    os.environ["GZ_PARTITION"] = f"ravp_v80_{os.getpid()}"
    method = adapter_factory(world, config, arm)
    try:
        streams = GazeboStreams()
        with (output / "gazebo.log").open("wb") as log:
            process = subprocess.Popen(["gz", "sim", "-s", "-r", "--headless-rendering", "--seed", "80", "-v", "3", str(sdf.resolve())],
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                return collect_flight(streams, process, output, scene, arm, world, config, method)
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGINT)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=2)
    finally:
        close = getattr(method, "close", None)
        if close is not None:
            close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", help="Inject a factory as package.module:factory")
    args = parser.parse_args()
    if args.adapter:
        module, factory = args.adapter.split(":", 1)
        adapter = getattr(importlib.import_module(module), factory)
    else:
        if args.arm not in ARMS:
            parser.error(f"built-in arms are {', '.join(ARMS)}")
        adapter = V19Adapter
    print(json.dumps(run(args.scene, args.arm, args.output, adapter), indent=2))


if __name__ == "__main__":
    main()
