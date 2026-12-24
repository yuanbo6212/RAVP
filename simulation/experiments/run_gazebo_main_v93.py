"""Run registered occlusions with a shared causal Gazebo collector and servo."""

from argparse import ArgumentParser
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import signal
import subprocess
from time import monotonic, sleep

from gz.msgs10.twist_pb2 import Twist
import numpy as np

from experiments.gazebo_marker_v78 import MarkerCamera
from experiments.gazebo_pinhole_v80 import PinholeGeometry
from gazebo_main_world_v93 import (
    BLOCKER_PRIOR_SPEED_MS, TARGET_PRIOR_SPEED_MS, drive_scene, get_case, simulator_command, start_public_replay, write_world,
)
from gazebo_moving_world_v80 import TARGET_CMD_TOPIC
from gazebo_servo_v93 import StrictServo
from ravp.dynamics_v2 import DynamicsConfig
from ravp.execution_schedule_v13 import interval_dynamics, replay
from ravp.planner_v2 import Config, Tracking
from ravp.windows_v2 import collision_free, safe_segments
from run_gazebo_moving_rgbd_v80 import CausalScene, CausalTrack, EvaluationRecorder, MovingFrontend, timed_solve
from run_gazebo_planning_v76 import sample, state_xy
from run_gazebo_rgbd_v76 import GazeboStreams, NS, Reference, coordinates, stamp_ns, state_from_odom


DT = .1
TICK_NS = 100_000_000
COMPUTE_NS = 100_000_000
TRANSPORT_NS = 200_000_000
WAIT_TICKS = (COMPUTE_NS+TRANSPORT_NS)//TICK_NS
FIRST_REQUEST = 8
MEASURED_LIMITS = DynamicsConfig(dt=DT, vmax=3., amax=1.5, yaw_rate=.75)
FRAMES_MARGIN_NS = 65_000_000


class FlightScene(CausalScene):
    def __init__(self, fixture, sdf):
        super().__init__(fixture["case"], sdf)
        anchors = np.asarray(fixture["anchors_xy_m"])
        safe = collision_free(np.pad(anchors, ((0, 0), (0, 3))), self.static, altitude=self.altitude)
        self.anchors = anchors[safe]
        self.seed = fixture["seed"]
        self.bus_amax = .90
        rotated_walls = any(wall.get("yaw_rad", 0.) for wall in fixture["walls"])
        self.optics = PinholeGeometry(MarkerCamera.from_world_sdf(sdf.read_bytes()), filter_static_rays=rotated_walls)

    def camera(self, states, targets, buses=None):
        return self.optics.planar_visible(states, targets, self.static, buses,
                                         self.bus_half if buses is not None else None, altitude=self.altitude)


def frontend_for(fixture, sdf, streams):
    frontend = MovingFrontend("mixed" if fixture["blocker"] else "static_corner")
    frontend.target_track = CausalTrack(fixture["target_prior_m"], fixture.get("target_prior_speed_ms", TARGET_PRIOR_SPEED_MS))
    frontend.blocker_track = CausalTrack(fixture["blocker_prior_m"], BLOCKER_PRIOR_SPEED_MS)
    frontend.attach(streams.node, sdf)
    return frontend


def save(output, filename, value):
    (output/filename).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def exact_release(world, template, actual, tick, config):
    limit = round(config.prefix_s/DT)+WAIT_TICKS+1
    issued = replay(template, actual, DT)
    checked = issued[:limit]
    if len(checked) < min(limit, round(config.episode_s/DT)-tick+1):
        return None, {"passed": False, "reason": "insufficient_command_buffer"}
    dynamics = [interval_dynamics(checked[k:k+2], DT, MEASURED_LIMITS) for k in range(len(checked)-1)]
    if not all(r["valid"] for r in dynamics):
        return None, {"passed": False, "reason": "continuous_dynamics", "intervals": dynamics}
    times = (tick+np.arange(len(checked)))*DT
    _, trajectories = world.predict(times)
    margin = config.margin+(MEASURED_LIMITS.amax+world.bus_amax)*DT**2/8
    safe = bool(safe_segments(checked, trajectories[:, 0], world.static, world.bus_half,
                              altitude=world.altitude, margin=margin))
    return (issued if safe else None), {"passed": safe, "reason": "passed" if safe else "swept_clearance",
                                      "covered_until_s": float(times[-1]), "intervals": dynamics}


def update_tracking(tracking, seen, tick, config, history):
    now = tick*DT
    was_lost = tracking.lost
    tracking.update(seen, now, config)
    if tracking.lost and not was_lost:
        history["losses"].append({"time_s": now, "deadline_s": tracking.deadline, "first_miss_s": tracking.first_miss,
                                  "after_primary_confirmation": history["first_confirmation_s"] is not None})
    if tracking.recovered:
        history["recoveries"].append({"time_s": now, "deadline_s": tracking.deadline,
                                       "first_miss_s": tracking.first_miss, "trigger_s": tracking.loss_trigger})
        return Tracking(), True
    return tracking, False


def control_reference(buffer, buffer_tick, tick, altitude):
    row = sample(buffer, buffer_tick, tick)
    future = sample(buffer, buffer_tick, tick+1)
    acceleration = (future[2:4]-row[2:4])/DT if tick-buffer_tick+1 < len(buffer) else np.zeros(2)
    reference = Reference(np.r_[row[:2], altitude], np.r_[row[2:4], 0.], row[4])
    return row, reference, acceleration


def score_worker(job, row, current_tick):
    template, branch, diagnostics = job.result()
    due = row["request_tick"]+WAIT_TICKS
    row.update(diagnostics, scheduled_release_tick=due, compute_observed_on_tick=current_tick)
    if template is None:
        row["candidate_status"] = "no_candidate"
        return None
    if (diagnostics["planning_ms"] > COMPUTE_NS/1e6 or
            diagnostics["worker_ready_sim_ns"]+TRANSPORT_NS > due*TICK_NS or current_tick > due):
        row["candidate_status"] = "compute_or_transport_slot_missed"
        return None
    row["candidate_status"] = "queued"
    row["candidate_template"] = template.tolist()
    return template, branch, row, due


def raw_truth(evaluator, streams, last_ns):
    target, blocker = evaluator.collect()
    with streams.lock:
        snapshots = sorted(streams.odom.items())
    actors = {name: [{"stamp_ns": t, "position_enu_m": p} for t, p in sorted(rows.items()) if t <= last_ns]
              for name, rows in (("target", target), ("blocker", blocker))}
    for t, message in snapshots:
        if t > last_ns:
            break
        physical = state_from_odom(message)
        actors.setdefault("uav", []).append({"stamp_ns": t, "position_enu_m": physical.position.tolist(),
                                             "velocity_enu_ms": physical.velocity.tolist(),
                                             "body_to_world": physical.rotation.tolist(), "yaw_rad": physical.yaw})
    return actors


def collect(streams, process, output, fixture, world, config, method):
    frontend = frontend_for(fixture, output/"world.sdf", streams)
    evaluator = EvaluationRecorder(streams)
    target_publisher = streams.node.advertise(TARGET_CMD_TOPIC, Twist)
    if fixture.get("source_split"):
        start_public_replay(streams, target_publisher, process, fixture)
    control = StrictServo()
    last_tick = -1
    odom_stamp, camera_stamp = -1, -1
    physical = None
    job, request, pending = None, None, None
    track = Tracking()
    raw_miss_run, hit_run = 0, 0
    last_confirmed = None
    notified_frames = 0
    next_request = FIRST_REQUEST
    buffer, buffer_tick = world.initial[None, :], 0
    previous_sample = None
    halted = False
    end_tick = round(config.episode_s/DT)
    finish_ns = end_tick*TICK_NS+FRAMES_MARGIN_NS
    trace = {"schema": "v93_gazebo_causal_online", "case": fixture["case"], "frames": [], "samples": [],
             "requests": [], "losses": [], "recoveries": [], "actor_commands": [],
             "first_confirmation_s": None, "envelope_events": []}
    deadline = monotonic()+75.
    with ThreadPoolExecutor(max_workers=1) as worker:
        while monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError("Gazebo exited before the scheduled finish")
            now, odom, frames = streams.snapshot(camera_stamp, odom_stamp)
            if odom is not None:
                odom_stamp = stamp_ns(odom.header.stamp)
                physical = state_from_odom(odom)
            for camera_stamp, rgb, depth, camera_odom in frames:
                trace["frames"].append(frontend.observe(camera_stamp, now, rgb, depth, camera_odom))
            if now >= finish_ns:
                break
            tick = now//TICK_NS
            if physical is None or tick <= last_tick or tick > end_tick:
                sleep(.002)
                continue
            last_tick = tick
            actual = state_xy(physical)
            vision = frontend.sample(now)
            seen = None if vision is None else vision["camera_detected"]
            if tick > 0 and seen is not None:
                track, recovered = update_tracking(track, seen, tick, config, trace)
                raw_miss_run = 0 if seen else raw_miss_run+1
                hit_run = hit_run+1 if seen else 0
                if recovered:
                    last_confirmed = tick
                if trace["first_confirmation_s"] is None and hit_run >= config.reid_frames and not track.failed:
                    trace["first_confirmation_s"] = tick*DT

            if previous_sample is not None and not halted:
                last_stamp, velocity = previous_sample
                gap = (odom_stamp-last_stamp)/NS
                speed = float(np.linalg.norm(actual[2:4]))
                acceleration = float(np.linalg.norm(actual[2:4]-velocity)/gap) if gap > 0. else 0.
                if speed > 3.+1e-6 or (.095 <= gap <= .105 and acceleration > 1.5+1e-6):
                    halted = True
                    trace["envelope_events"].append({"tick": tick, "pose_stamp_ns": odom_stamp, "speed_ms": speed,
                                                     "acceleration_ms2": acceleration, "interval_s": gap})
                    buffer = np.array([[*actual[:2], 0., 0., actual[4]]])
                    buffer_tick = tick
            previous_sample = (odom_stamp, actual[2:4].copy())

            if job is not None and job.done():
                pending = score_worker(job, request, tick)
                job = None
                if pending is None:
                    next_request = tick+1

            issued = None
            if pending is not None and tick >= pending[3]:
                template, branch, row, due = pending
                pending = None
                row["actual_release_state"] = actual.tolist()
                row["release_pose_stamp_ns"] = odom_stamp
                if tick != due or halted:
                    row["release_gate"] = {"passed": False, "reason": "late_release_or_halted"}
                else:
                    world.target = frontend.target_track.snapshot(now)
                    world.blocker = frontend.blocker_track.snapshot(now)
                    new_path, gate = exact_release(world, template, actual, tick, config)
                    row["release_gate"] = gate
                    if new_path is not None:
                        buffer, buffer_tick, issued = new_path, tick, row
                        row.update(released_tick=tick, released_sim_ns=now, issued_plan=new_path.tolist(),
                                   retained_seed=method.retain(new_path, branch, tick, track))
                next_request = tick+(round(config.prefix_s/DT) if issued is not None else 1)

            request_due = (method is not None and job is None and pending is None and tick >= next_request and
                           not halted and not track.failed and tick+WAIT_TICKS < end_tick)
            if request_due:
                if last_confirmed is not None:
                    method.restore_confirmation(last_confirmed*DT)
                    last_confirmed = None
                observe = getattr(method, "observe_frame", None)
                if observe is not None:
                    for frame in trace["frames"][notified_frames:]:
                        observe(frame)
                    notified_frames = len(trace["frames"])
                hold = np.asarray([sample(buffer, buffer_tick, t) for t in range(tick, tick+WAIT_TICKS+1)])
                forecast = replay(hold, actual, DT)
                world.target = frontend.target_track.snapshot(now)
                world.blocker = frontend.blocker_track.snapshot(now)
                snapshot = Tracking(**asdict(track))
                request = {"request_tick": tick, "request_sim_ns": now, "state_stamp_ns": odom_stamp,
                           "request_state": actual.tolist(), "predicted_release_state": forecast[-1].tolist(),
                           "issued_prefix_forecast": forecast.tolist(), "target": world.target.receipt(),
                           "blocker": world.blocker.receipt(), "tracking": asdict(snapshot)}
                trace["requests"].append(request)
                job = worker.submit(timed_solve, method, forecast, tick, snapshot, raw_miss_run, streams)

            desired, reference, accel = control_reference(buffer, buffer_tick, tick, world.altitude)
            command = control.command(physical, reference, accel)
            if not streams.vehicle.publish(command):
                raise RuntimeError("Gazebo refused the UAV velocity command")
            trace["actor_commands"].append(dict(tick=tick, **drive_scene(fixture, streams, target_publisher, tick*DT)))
            with streams.lock:
                published = streams.clock
            if issued is not None:
                issued["command_publish_sim_ns"] = published
            trace["samples"].append({"tick": tick, "control_sim_ns": now, "command_publish_sim_ns": published,
                                     "state_stamp_ns": odom_stamp, "state_xy": actual.tolist(),
                                     "altitude_m": float(physical.position[2]), "reference": desired.tolist(),
                                     "body_velocity_ms": coordinates(command.linear).tolist(),
                                     "body_yaw_rate_rad_s": command.angular.z, "visible": seen,
                                     "rgbd_tracking_frame_ns": vision["stamp_ns"] if vision else None,
                                     "tracking": asdict(track)})
        if job is not None:
            score_worker(job, request, last_tick)
            request["candidate_status"] = "no_application_before_end"
    if now < finish_ns or len(trace["frames"]) < round(config.episode_s*18):
        raise RuntimeError(f"Incomplete V93 capture ending at {now/NS:.3f} s")
    save(output, "timeline.json", trace)
    save(output, "truth_50hz.json", raw_truth(evaluator, streams, finish_ns))
    np.savez_compressed(output/"rgbd.npz", stamps=np.array([f["stamp_ns"] for f in trace["frames"]]),
                        rgb=np.stack(frontend.rgb), depth_m=np.stack(frontend.depth))
    solved = [r for r in trace["requests"] if "planning_ms" in r]
    applied = [r for r in solved if "released_tick" in r]
    return {"case": fixture["case"], "frames": len(trace["frames"]),
            "visible_frames": sum(f["camera_detected"] for f in trace["frames"]),
            "first_confirmation_s": trace["first_confirmation_s"], "losses": trace["losses"],
            "recoveries": trace["recoveries"], "requests": len(solved), "released": len(applied),
            "planning_p95_ms": float(np.percentile([r["planning_ms"] for r in solved], 95)) if solved else None,
            "envelope_events": trace["envelope_events"]}


def run(registration, case, arm, output, factory_reference):
    fixture = get_case(registration, case)
    output.mkdir(parents=True, exist_ok=False)
    sdf = output/"world.sdf"
    write_world(sdf, fixture)
    world = FlightScene(fixture, sdf)
    config = Config(episode_s=fixture["duration_s"])
    os.environ["GZ_PARTITION"] = f"ravp_v93_{os.getpid()}"
    factory = None
    if arm != "calibration_hold":
        module, attribute = factory_reference.split(":", 1)
        factory = getattr(importlib.import_module(module), attribute)
    method = None if factory is None else factory(world, config, arm)
    save(output, "manifest.json", {"arm": arm, "case": case, "registration_sha256": sha256(registration.read_bytes()).hexdigest(),
                                   "sdf_sha256": sha256(sdf.read_bytes()).hexdigest(), "episode_s": config.episode_s,
                                   "controller": "gazebo_servo_v93.StrictServo", "factory": factory_reference if factory else None})
    streams = GazeboStreams()
    with (output/"gazebo.log").open("wb") as log:
        process = subprocess.Popen(simulator_command(sdf, fixture), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            result = collect(streams, process, output, fixture, world, config, method)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=2)
            close = getattr(method, "close", None)
            if close is not None:
                close()
    save(output, "summary.json", dict(result, arm=arm))
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registration", required=True, type=Path)
    parser.add_argument("--case", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--factory", default="experiments.gazebo_online_windows_v93:factory")
    args = parser.parse_args()
    outcome = run(args.registration, args.case, args.arm, args.output, args.factory)
    print(json.dumps(outcome, indent=2))
