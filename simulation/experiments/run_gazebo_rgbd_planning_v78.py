"""Feed delivered RGB-D marker measurements to both V19 planners in Gazebo."""

import argparse
from collections import deque
from functools import partial
import json
from pathlib import Path
from threading import Lock

from gz.msgs10.camera_info_pb2 import CameraInfo
import numpy as np

from gazebo_marker_v78 import MarkerCamera, evaluation_target, location_statistics
from gazebo_rgbd_world_v76 import CAMERA_TOPIC
from run_gazebo_planning_v76 import ARMS, collect_pilot
from run_gazebo_rgbd_v76 import NS, decode_rgbd, run, stamp_ns, state_from_odom


PRIOR = (6.20, 0.10, 0.90)
INFO_TOPIC = f"{CAMERA_TOPIC}/camera_info"
MAX_SENSOR_AGE_NS = 150_000_000


class MarkerFrontend:
    def __init__(self):
        self.prior = PRIOR
        self.intrinsics = {}
        self.calibration_lock = Lock()
        self.recent = deque(maxlen=5)
        self.latest = None
        self.last_tracking_frame = -1

    def attach(self, node, sdf):
        self.camera = MarkerCamera.from_world_sdf(sdf.read_bytes())
        if not node.subscribe(CameraInfo, INFO_TOPIC, self.receive_intrinsics):
            raise RuntimeError(f"Cannot subscribe to {INFO_TOPIC}")

    def receive_intrinsics(self, message):
        k = tuple(message.intrinsics.k)
        if len(k) != 9 or k[0] <= 0 or k[4] <= 0 or not np.all(np.isfinite(k)):
            raise ValueError("CameraInfo does not supply a usable pinhole matrix")
        if (message.width, message.height) != (self.camera.width, self.camera.height):
            raise ValueError("CameraInfo resolution differs from the RGB-D sensor")
        with self.calibration_lock:
            self.intrinsics[stamp_ns(message.header.stamp)] = (k[0], k[4], k[2], k[5])

    def observe(self, capture_ns, available_ns, rgb_message, depth_message, odometry):
        odom_ns = stamp_ns(odometry.header.stamp)
        assert odom_ns <= capture_ns <= available_ns
        state = state_from_odom(odometry)
        with self.calibration_lock:
            info_ns = max((stamp for stamp in self.intrinsics if stamp <= capture_ns), default=None)
            calibration = self.intrinsics[info_ns] if info_ns is not None else self.camera.pinhole
        rgb, depth = decode_rgbd(rgb_message, depth_message)
        pixels, position = self.camera.detect(rgb, depth, state.position, state.rotation, calibration)
        observation = {"stamp_ns": capture_ns, "available_ns": available_ns, "odom_stamp_ns": odom_ns,
                       "camera_info_stamp_ns": info_ns, "pinhole": list(calibration), "marker_pixels": pixels,
                       "camera_detected": position is not None, "position_enu_m": position.tolist() if position is not None else None,
                       "uav_position_enu_m": state.position.tolist(), "body_to_world": state.rotation.tolist()}
        self.latest = observation
        if position is not None:
            self.recent.append(observation)
        return observation

    def sample(self, now):
        choice = self.latest
        if choice is None or choice["stamp_ns"] <= self.last_tracking_frame or now - choice["stamp_ns"] > MAX_SENSOR_AGE_NS:
            return None
        assert choice["available_ns"] <= now
        self.last_tracking_frame = choice["stamp_ns"]
        return choice

    def target_snapshot(self, now):
        if not self.recent:
            return np.array(self.prior), {"source": "common_approximate_prior", "frame_stamps_ns": [], "latest_ready_ns": None}
        latest = self.recent[-1]
        assert latest["available_ns"] <= now
        return (np.median([row["position_enu_m"] for row in self.recent], axis=0),
                {"source": "rgbd_median", "frame_stamps_ns": [row["stamp_ns"] for row in self.recent],
                 "latest_ready_ns": latest["available_ns"]})

    def report(self, sdf, frames, requests):
        # The target model pose is used for scoring after collection has stopped.
        true_centre, size = evaluation_target(sdf.read_bytes())
        hits = [frame for frame in frames if frame["camera_detected"]]
        rgbd_requests = [req for req in requests if req["target_observation"]["source"] == "rgbd_median"]
        assert requests[0]["target_observation"]["source"] == "common_approximate_prior" and len(hits) >= 1
        assert rgbd_requests and all(frame["camera_info_stamp_ns"] is not None for frame in hits)
        assert all(req["target_observation"]["latest_ready_ns"] <= req["request_clock_ns"] for req in rgbd_requests)
        return {"prior_enu_m": list(self.prior), "prior_err_m": float(np.linalg.norm(np.asarray(self.prior)-true_centre)),
                "rgbd_requests": len(rgbd_requests), "first_rgbd_request_s": rgbd_requests[0]["request_clock_ns"] / NS,
                "rgbd_pinhole_from_camera_info": hits[0]["pinhole"],
                "first_detection_available_s": hits[0]["available_ns"] / NS,
                "maximum_image_odom_skew_ms": max(row["stamp_ns"]-row["odom_stamp_ns"] for row in frames)/1e6,
                "frame_location_error": location_statistics([row["position_enu_m"] for row in hits], true_centre, size),
                "request_location_error": location_statistics([req["target_input_enu_m"] for req in rgbd_requests], true_centre, size)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output, "static_corner", 200_000_000,
                         collector=partial(collect_pilot, arm=args.arm, frontend=MarkerFrontend())), indent=2))
