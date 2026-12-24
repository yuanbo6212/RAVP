"""Run a Gazebo Harmonic quadrotor and log a causal RGB-D/control timeline."""

import argparse
import bisect
from collections import deque
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import signal
import subprocess
from threading import Lock
import time

from gz.msgs10.clock_pb2 import Clock
from gz.msgs10.image_pb2 import Image
from gz.msgs10.odometry_pb2 import Odometry
from gz.msgs10.twist_pb2 import Twist
from gz.transport13 import Node
import numpy as np

from gazebo_rgbd_world_v76 import (
    BLOCKER_LATERAL_SPEED, BLOCKER_MOVE_END, BLOCKER_MOVE_START, BLOCKER_ODOMETRY_TOPIC,
    BLOCKER_TWIST_TOPIC, CAMERA_PITCH, CAMERA_TOPIC, FOV, ODOMETRY_TOPIC, START,
    VEHICLE_TWIST_TOPIC, write_world,
)


NS = 1_000_000_000
CONTROL_PERIOD = 100_000_000
SIM_END = 8 * NS
PIXEL_FORMATS = Image.DESCRIPTOR.fields_by_name["pixel_format_type"].enum_type.values_by_name


@dataclass(frozen=True)
class Reference:
    position: np.ndarray
    velocity: np.ndarray
    yaw: float


@dataclass(frozen=True)
class State:
    position: np.ndarray
    velocity: np.ndarray
    rotation: np.ndarray
    yaw: float


def stamp_ns(stamp):
    return stamp.sec * NS + stamp.nsec


def coordinates(msg):
    return np.array((msg.x, msg.y, msg.z))


def state_from_odom(msg):
    x, y, z, w = msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w
    rotation = np.array((
        (1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)),
        (2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)),
        (2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)),
    ))
    return State(coordinates(msg.pose.position), rotation @ coordinates(msg.twist.linear), rotation,
                 math.atan2(rotation[1, 0], rotation[0, 0]))


class GazeboStreams:
    def __init__(self):
        self.lock = Lock()
        self.clock = 0
        self.odom = {}
        self.blocker_odom = {}
        self.rgb = {}
        self.depth = {}
        self.node = Node()
        assert self.node.subscribe(Clock, "/world/ravp_v76/clock", self.on_clock)
        assert self.node.subscribe(Odometry, ODOMETRY_TOPIC, self.reader(self.odom))
        assert self.node.subscribe(Odometry, BLOCKER_ODOMETRY_TOPIC, self.reader(self.blocker_odom))
        assert self.node.subscribe(Image, f"{CAMERA_TOPIC}/image", self.reader(self.rgb))
        assert self.node.subscribe(Image, f"{CAMERA_TOPIC}/depth_image", self.reader(self.depth))
        self.vehicle = self.node.advertise(VEHICLE_TWIST_TOPIC, Twist)
        self.blocker = self.node.advertise(BLOCKER_TWIST_TOPIC, Twist)

    def on_clock(self, message):
        with self.lock:
            self.clock = stamp_ns(message.sim)

    def reader(self, destination):
        def store(message):
            timestamp = stamp_ns(message.header.stamp)
            with self.lock:
                destination[timestamp] = message
        return store

    def snapshot(self, processed_rgb_stamp, last_state_stamp):
        with self.lock:
            now = self.clock
            odom_times = sorted(self.odom)
            odom_index = bisect.bisect_right(odom_times, now) - 1
            odom = None
            if odom_index >= 0 and odom_times[odom_index] > last_state_stamp:
                odom = self.odom[odom_times[odom_index]]
            pairs = []
            for timestamp in sorted(self.rgb.keys() & self.depth.keys()):
                state_index = bisect.bisect_right(odom_times, timestamp) - 1
                if processed_rgb_stamp < timestamp <= now and state_index >= 0:
                    pairs.append((timestamp, self.rgb[timestamp], self.depth[timestamp], self.odom[odom_times[state_index]]))
        return now, odom, pairs

    def blocker_position(self, now):
        with self.lock:
            timestamp = max((key for key in self.blocker_odom if key <= now), default=None)
            return (coordinates(self.blocker_odom[timestamp].pose.position), timestamp) if timestamp is not None else (None, None)


def decode_rgbd(rgb_message, depth_message):
    assert rgb_message.pixel_format_type == PIXEL_FORMATS["RGB_INT8"].number, rgb_message.pixel_format_type
    assert depth_message.pixel_format_type == PIXEL_FORMATS["R_FLOAT32"].number, depth_message.pixel_format_type
    assert (rgb_message.width, rgb_message.height) == (depth_message.width, depth_message.height)
    assert rgb_message.step == rgb_message.width * 3
    assert depth_message.step == depth_message.width * 4
    width, height = rgb_message.width, rgb_message.height
    return (np.frombuffer(rgb_message.data, dtype=np.uint8).reshape(height, width, 3),
            np.frombuffer(depth_message.data, dtype='<f4').reshape(height, width))


def bearing_from_rgbd(rgb_message, depth_message, image_state):
    rgb, depth = decode_rgbd(rgb_message, depth_message)
    height, width = depth.shape
    color = rgb.astype(np.int16)
    red, green, blue = color.transpose(2, 0, 1)
    ys, xs = np.nonzero((green > 70) & (green > red + 32) & (green > blue + 32) & np.isfinite(depth))
    if len(xs) < 10:
        return rgb, depth, len(xs), None, None
    fx = 0.5 * width / math.tan(FOV / 2)
    distance = float(np.median(depth[ys, xs]))
    camera_vector = np.array((1, -((xs.mean() + 0.5) - width/2)/fx, -((ys.mean() + 0.5) - height/2)/fx))
    c, s = math.cos(CAMERA_PITCH), math.sin(CAMERA_PITCH)
    camera_to_body = np.array(((c, 0, s), (0, 1, 0), (-s, 0, c)))
    relative_world = image_state.rotation @ (camera_to_body @ (distance * camera_vector) + np.array((0.14, 0, 0)))
    target_position = image_state.position + relative_world
    return rgb, depth, len(xs), distance, target_position.tolist()


def reference_at(time_ns, state, observation):
    # Shared position/velocity interface. A five-second smooth lateral climb exposes the marker.
    duration = 5.0
    fraction = np.clip((time_ns / NS - 0.70) / duration, 0.0, 1.0)
    progress = 10*fraction**3 - 15*fraction**4 + 6*fraction**5
    rate = 30*fraction**2*(1-fraction)**2 / duration
    displacement = np.array((1.10, 2.30, 0.45))
    position = np.asarray(START) + progress * displacement
    yaw = -0.15 - 0.15 * progress
    if observation and observation["target_enu_m"] is not None:
        direction = np.asarray(observation["target_enu_m"]) - state.position
        yaw = math.atan2(direction[1], direction[0])
    return Reference(position, rate * displacement, yaw)


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def publication(state, reference):
    velocity_world = reference.velocity + 1.45*(reference.position - state.position) - 0.22*(state.velocity - reference.velocity)
    scale = max(1.0, np.linalg.norm(velocity_world) / 1.4)
    vx, vy, vz = velocity_world / scale
    c, s = math.cos(state.yaw), math.sin(state.yaw)
    message = Twist()
    message.linear.x = c*vx + s*vy
    message.linear.y = -s*vx + c*vy
    message.linear.z = vz
    message.angular.z = float(np.clip(2.0*wrap(reference.yaw - state.yaw), -0.8, 0.8))
    return message


def move_blocker(streams, time_s):
    command = Twist()
    command.linear.y = BLOCKER_LATERAL_SPEED if BLOCKER_MOVE_START <= time_s < BLOCKER_MOVE_END else 0.0
    if not streams.blocker.publish(command):
        raise RuntimeError("failed to publish the scripted occluder velocity")


def run(output, scene, delay_ns, *, collector=None):
    output.mkdir(parents=True, exist_ok=True)
    world = output / "world.sdf"
    write_world(world, scene)
    os.environ["GZ_PARTITION"] = os.environ.get("RAVP_GZ_PARTITION", f"ravp_v76_{os.getpid()}")
    streams = GazeboStreams()
    with (output / "gazebo.log").open("wb") as log:
        simulation = subprocess.Popen(
            ["gz", "sim", "-s", "-r", "--headless-rendering", "--seed", "76", "-v", "3", str(world.resolve())],
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            return (collector or collect)(streams, simulation, output, scene, delay_ns)
        finally:
            if simulation.poll() is None:
                os.killpg(simulation.pid, signal.SIGINT)
                try:
                    simulation.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(simulation.pid, signal.SIGKILL)
                    simulation.wait(timeout=2)


def collect(streams, simulation, output, scene, delay_ns):
    commands, pending, image_log = [], deque(), []
    rgbs, depths = [], []
    state = None
    last_state_stamp = -1
    last_rgb_stamp = -1
    next_plan = 0
    active = None
    state_log = []
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if simulation.poll() is not None:
            raise RuntimeError(f"Gazebo stopped at {streams.clock/NS:.2f} s, inspect {output / 'gazebo.log'}")
        now, odometry, pairs = streams.snapshot(last_rgb_stamp, last_state_stamp)
        if odometry is not None:
            state = state_from_odom(odometry)
            last_state_stamp = stamp_ns(odometry.header.stamp)
            state_log.append({"stamp_ns": last_state_stamp, "position_enu_m": state.position.tolist(),
                              "velocity_enu_ms": state.velocity.tolist(), "yaw_rad": state.yaw})
        for timestamp, color, depth, image_odom in pairs:
            observation_start = time.monotonic_ns()
            rgb, z, pixel_count, distance, target = bearing_from_rgbd(color, depth, state_from_odom(image_odom))
            observation_ms = (time.monotonic_ns() - observation_start) / 1e6
            rgbs.append(rgb)
            depths.append(z)
            image_log.append({"stamp_ns": timestamp, "available_ns": now,
                              "odom_stamp_ns": stamp_ns(image_odom.header.stamp), "marker_pixels": pixel_count,
                              "marker_depth_m": distance, "target_enu_m": target, "extraction_ms": observation_ms})
            last_rgb_stamp = timestamp
        if state is None:
            time.sleep(0.002)
            continue
        if now >= SIM_END:
            break
        command = None
        if now >= next_plan:
            next_plan = (now // CONTROL_PERIOD + 1) * CONTROL_PERIOD
            clock = time.monotonic_ns()
            due = now + delay_ns
            observation = image_log[-1] if image_log and now - last_rgb_stamp <= 150_000_000 else None
            reference = reference_at(due, state, observation)
            computation_ms = (time.monotonic_ns() - clock) / 1e6
            command = {"issued_ns": now, "due_ns": due, "state_ns": last_state_stamp,
                       "rgbd_ns": observation["stamp_ns"] if observation else None,
                       "vision_yaw": bool(observation and observation["target_enu_m"] is not None),
                       "reference_position_enu_m": reference.position.tolist(),
                       "reference_velocity_enu_ms": reference.velocity.tolist(),
                       "reference_yaw_rad": reference.yaw, "reference_computation_ms": computation_ms}
            pending.append((reference, command))
            commands.append(command)
        # Deliver queued references only when their simulation-clock release time has arrived.
        released = None
        while pending and pending[0][1]["due_ns"] <= now:
            active, released = pending.popleft()
            released["released_ns"] = now
        if command is None and released is None:
            time.sleep(0.002)
            continue
        if active is None:
            active = reference_at(0, state, None)
        vehicle_command = publication(state, active)
        if not streams.vehicle.publish(vehicle_command):
            raise RuntimeError("failed to publish motor-controller velocity setpoint")
        if released is not None:
            released["dispatched_ns"] = now
            released["dispatched_body_velocity_ms"] = coordinates(vehicle_command.linear).tolist()
            released["dispatched_body_yaw_rate_rad_s"] = vehicle_command.angular.z
        if scene != "static_corner":
            move_blocker(streams, now / NS)
        if command is not None:
            command["active_reference_position_enu_m"] = active.position.tolist()
            command["active_position_error_m"] = float(np.linalg.norm(active.position - state.position))
            command["published_body_velocity_ms"] = coordinates(vehicle_command.linear).tolist()
            command["published_body_yaw_rate_rad_s"] = vehicle_command.angular.z
    if now < SIM_END:
        raise RuntimeError(f"simulation exceeded wall-time allowance at {now/NS:.2f} s")
    summary = summarize(commands, state_log, image_log, scene, delay_ns)
    (output / "timeline.json").write_text(json.dumps({"commands": commands, "odometry": state_log, "rgbd": image_log}, indent=2))
    np.savez_compressed(output / "rgbd.npz", stamps=np.array([frame["stamp_ns"] for frame in image_log]),
                        rgb=np.stack(rgbs), depth_m=np.stack(depths))
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def visible_intervals(images):
    intervals, run = [], []
    previous = -1
    for frame in images:
        timestamp = frame["stamp_ns"]
        if run and (timestamp - previous > 75_000_000 or frame["target_enu_m"] is None):
            intervals.append(run)
            run = []
        if frame["target_enu_m"] is not None:
            run.append(timestamp)
        previous = timestamp
    if run:
        intervals.append(run)
    return [{"start_sim_s": run[0] / NS, "end_sim_s": run[-1] / NS, "frames": len(run),
             "confirmation_sim_s": run[2] / NS if len(run) >= 3 else None} for run in intervals]


def summarize(commands, states, images, scene, delay_ns):
    assert len(images) >= 100 and len(commands) >= 70 and len(states) >= 300
    assert all(frame["odom_stamp_ns"] <= frame["stamp_ns"] <= frame["available_ns"] for frame in images)
    assert all(row["state_ns"] <= row["issued_ns"] and (row["rgbd_ns"] is None or row["rgbd_ns"] <= row["issued_ns"]) for row in commands)
    released = [row for row in commands if "released_ns" in row]
    assert released and all(row["released_ns"] >= row["due_ns"] for row in released)
    assert all(row.get("dispatched_ns") == row["released_ns"] for row in released)
    assert max(row["released_ns"] - row["due_ns"] for row in released) <= CONTROL_PERIOD
    marker = [row for row in images if row["target_enu_m"] is not None]
    assert marker, "visible marker pixel test never passed"
    if scene in {"static_corner", "mixed"}:
        assert images[0]["target_enu_m"] is None, "marker should begin fully occluded"
    position_errors = [row["active_position_error_m"] for row in commands]
    intervals = visible_intervals(images)
    first_confirmation = next((run["confirmation_sim_s"] for run in intervals if run["confirmation_sim_s"] is not None), None)
    return {
        "scene": scene, "command_delay_config_ms": delay_ns / 1e6,
        "planned_references": len(commands), "released_references": len(released),
        "odometry_samples": len(states), "exact_stamp_rgbd_pairs": len(images),
        "visible_marker_frames": len(marker), "vision_feedback_commands": sum(row["vision_yaw"] for row in commands),
        "first_visible_sim_s": marker[0]["stamp_ns"] / NS,
        "first_confirmation_sim_s": first_confirmation, "marker_visible_intervals": intervals,
        "first_rgbd_sim_s": images[0]["stamp_ns"] / NS,
        "maximum_causal_rgbd_odom_skew_ms": max(row["stamp_ns"] - row["odom_stamp_ns"] for row in images) / 1e6,
        "median_capture_to_available_sim_ms": float(np.median([row["available_ns"] - row["stamp_ns"] for row in images]) / 1e6),
        "release_delay_p50_ms": float(np.median([row["released_ns"] - row["issued_ns"] for row in released]) / 1e6),
        "release_delay_p95_ms": float(np.percentile([row["released_ns"] - row["issued_ns"] for row in released], 95) / 1e6),
        "tracking_position_rmse_m": float(np.sqrt(np.mean(np.square(position_errors)))),
        "tracking_position_p95_m": float(np.percentile(position_errors, 95)),
        "rgbd_marker_extraction_p95_ms": float(np.percentile([row["extraction_ms"] for row in images], 95)),
        "reference_computation_p95_ms": float(np.percentile([row["reference_computation_ms"] for row in commands], 95)),
        "initial_enu_m": states[0]["position_enu_m"], "final_enu_m": states[-1]["position_enu_m"],
        "final_yaw_rad": states[-1]["yaw_rad"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=("static_corner", "dynamic_crossing", "mixed"), required=True)
    parser.add_argument("--delay-ms", type=int, choices=(0, 100, 200, 400), default=200)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    print(json.dumps(run(options.output, options.scene, options.delay_ms*1_000_000), indent=2))
