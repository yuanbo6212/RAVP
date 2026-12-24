"""Run the author UAST checkpoint with the V93 causal RGB-D and planar executor."""

from argparse import ArgumentParser
from collections import deque
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import os
import sys

import cv2
import numpy as np

from experiments import run_gazebo_main_v93 as common


ARM = "uast_common_planar"
V_MAX = 2.75
COMMAND_ACCEL = 1.24
DEPTH_MIN = .04
DEPTH_MAX = 20.
STALE_NS = 150_000_000
LOST_NS = 2_000_000_000
ARRIVAL_M = 5.
SEARCH_RADIUS_M = 25.
MAP_RES_M = .5
MAP_SIZE = 200
MAP_ORIGIN = -MAP_RES_M*MAP_SIZE/2
MODEL_ROOT = None
FRONTEND = None


class DeliveredRGBD(common.MovingFrontend):
    """Expose raw observations alongside the existing common marker receipts."""

    def __init__(self, scene):
        super().__init__(scene)
        self.inputs = {}

    def observe(self, stamp, arrival, color, depth, odom):
        row = super().observe(stamp, arrival, color, depth, odom)
        self.inputs[stamp] = self.rgb[-1], self.depth[-1]
        return row


def create_frontend(fixture, sdf, streams):
    global FRONTEND
    FRONTEND = DeliveredRGBD("mixed" if fixture["blocker"] else "static_corner")
    FRONTEND.target_track = common.CausalTrack(
        fixture["target_prior_m"], fixture.get("target_prior_speed_ms", common.TARGET_PRIOR_SPEED_MS)
    )
    FRONTEND.blocker_track = common.CausalTrack(fixture["blocker_prior_m"], common.BLOCKER_PRIOR_SPEED_MS)
    FRONTEND.attach(streams.node, sdf)
    return FRONTEND


def target_mask(camera, row, rgb, depth):
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    mask = ((green > 70) & (green > red+32) & (green > blue+32) & np.isfinite(depth)
            & (depth >= camera.near_m) & (depth <= camera.far_m))
    if np.count_nonzero(mask) != row["marker_pixels"]:
        raise RuntimeError("UAST input mask disagrees with the common detector")
    return mask if row["camera_detected"] else np.zeros_like(mask)


class AuthorPolicy:
    def __init__(self, root, camera):
        import torch
        from ruamel.yaml import YAML

        sys.path.insert(0, str(root))
        from policy.poly_solver import Poly5Solver, calculate_yaw_track
        from policy.primitive import LatticePrimitive
        from policy.uast_network import UASTNetworkTrack

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        if torch.cuda.is_available():
            raise RuntimeError("This Gazebo panel uses the registered CPU-only UAST runtime")
        with (root/"config/traj_opt.yaml").open(encoding="utf-8") as source:
            settings = YAML().load(source)
        settings["velocity"] = V_MAX
        fx, fy, _, _ = camera.pinhole
        settings["horizon_camera_fov"] = float(np.degrees(2*np.arctan(camera.width/(2*fx))))
        settings["vertical_camera_fov"] = float(np.degrees(2*np.arctan(camera.height/(2*fy))))
        self.lattice = LatticePrimitive.get_instance(settings)
        self.model = UASTNetworkTrack()
        weights = root/"saved/UAST_track/epoch50.pth"
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        self.model.eval()
        self.weights_hash = sha256(weights.read_bytes()).hexdigest()
        self.torch = torch
        self.depth_size = int(settings["image_width"]), int(settings["image_height"])
        self.mask_size = int(settings["mask_width"]), int(settings["mask_height"])
        self.poly = Poly5Solver
        self.yaw = calculate_yaw_track
        self.warmup_ms = []
        for _ in range(5):
            start = perf_counter()
            self.predict(np.full((camera.height, camera.width), DEPTH_MAX, np.float32),
                         np.zeros((camera.height, camera.width), bool), np.zeros(9))
            self.warmup_ms.append((perf_counter()-start)*1000)

    def predict(self, depth, mask, observation):
        resized = cv2.resize(depth, self.depth_size, interpolation=cv2.INTER_NEAREST)
        invalid = np.isnan(resized) | (resized < DEPTH_MIN)
        normalized = np.clip(np.nan_to_num(resized, nan=0., posinf=DEPTH_MAX), 0., DEPTH_MAX)/DEPTH_MAX
        processed = cv2.inpaint((normalized*255).astype(np.uint8), invalid.astype(np.uint8), 1, cv2.INPAINT_NS)
        depth_input = self.torch.from_numpy(processed.astype(np.float32)[None, None]/255)
        mask_input = self.torch.from_numpy(cv2.resize(mask.astype(np.float32), self.mask_size,
                                                       interpolation=cv2.INTER_NEAREST)[None, None])
        obs = self.torch.from_numpy(np.asarray(observation, np.float32).reshape(1, 9))
        with self.torch.inference_mode():
            transform = self.model.state_transform
            obs = transform.prepare_input(transform.normalize_obs(obs))
            raw, scores = self.model(depth_input, mask_input, obs)
            scores = scores.flatten().numpy()
            index = int(np.argmin(scores))
            decoded = transform.pred_to_endstate_cpu(
                raw[0].reshape(9, -1)[:, index].numpy()[None], len(scores)-1-index)
        return decoded.reshape(3, 3).T, scores, index


class UASTSearch:
    """Port the public demo's last-observation and unknown-voxel search rules."""

    def __init__(self, prior, seed):
        self.goal = np.asarray(prior).copy()
        self.last_seen = 0
        self.last_mapped = -1
        self.searching = False
        self.occupied = np.zeros((MAP_SIZE, MAP_SIZE), bool)
        self.random = np.random.default_rng(seed)
        self.spiral_angle = 0.
        indices = np.indices((MAP_SIZE, MAP_SIZE))
        self.centres = np.stack((indices[1], indices[0]), axis=-1)*MAP_RES_M+MAP_ORIGIN

    def track(self, delivered, now, position, camera):
        for row, _, depth in delivered:
            if row["stamp_ns"] <= self.last_mapped:
                continue
            self.last_mapped = row["stamp_ns"]
            if row["camera_detected"]:
                self.goal = np.asarray(row["position_enu_m"])
                self.last_seen = row["stamp_ns"]
                self.searching = False
            elif row["stamp_ns"]-self.last_seen > LOST_NS:
                if not self.searching:
                    self.occupied.fill(False)
                    self.searching = True
                self.add_depth(row, depth, camera)

        if self.searching and np.linalg.norm(position[:2]-self.goal[:2]) < ARRIVAL_M:
            delta = self.centres-position[:2]
            distances = np.einsum("...i,...i->...", delta, delta)
            valid = np.flatnonzero(~self.occupied & (distances <= SEARCH_RADIUS_M**2))
            if len(valid):
                local = distances.ravel()[valid]
                count = min(10, len(valid))
                candidates = valid[np.argpartition(local, -count)[-count:]]
                chosen = int(self.random.choice(candidates))
                self.goal = np.r_[self.centres.reshape(-1, 2)[chosen], position[2]]
            else:
                self.spiral_angle += np.pi/4
                self.goal = position+SEARCH_RADIUS_M*np.r_[np.cos(self.spiral_angle), np.sin(self.spiral_angle), 0.]
        if self.searching:
            state = "unknown_voxel_search"
        elif self.last_seen > 0 and now-self.last_seen > 65_000_000:
            state = "last_observed_goal"
        elif self.last_seen > 0:
            state = "active_tracking"
        else:
            state = "initial_common_prior"
        return self.goal, state

    def add_depth(self, row, depth, sensor):
        ys, xs = np.nonzero(np.isfinite(depth) & (depth > 0.) & (depth < DEPTH_MAX))
        z = depth[ys, xs]
        fx, fy, cx, cy = row["pinhole"]
        points = np.column_stack((z, -(xs+.5-cx)*z/fx, -(ys+.5-cy)*z/fy))
        body = np.asarray(row["body_to_world"])
        rotation = body@sensor.rotation_camera_to_body
        origin = np.asarray(row["uav_position_enu_m"])+body@sensor.translation_body_m
        world_xy = points@rotation[:2, :].T+origin[:2]
        indices = ((world_xy-MAP_ORIGIN)/MAP_RES_M).astype(int)
        indices = indices[np.all((indices >= 0) & (indices < MAP_SIZE), axis=1)]
        self.occupied[indices[:, 1], indices[:, 0]] = True


class UASTAdapter:
    def __init__(self, world):
        self.world = world
        self.camera = world.optics.sensor
        self.policy = AuthorPolicy(MODEL_ROOT, self.camera)
        self.packets = deque(maxlen=24)
        self.search = None
        self.last_velocity = None
        self.last_request_ns = None

    def observe_frame(self, row):
        self.packets.append((row, *FRONTEND.inputs.pop(row["stamp_ns"])))

    def restore_confirmation(self, _):
        pass

    def retain(self, *_):
        return False

    def decide(self, forecast, tick, _tracking, _misses):
        now = tick*common.TICK_NS
        delivered = [packet for packet in self.packets if packet[0]["available_ns"] <= now]
        if not delivered or now-delivered[-1][0]["stamp_ns"] > STALE_NS:
            return None, None, {"reason": "no_fresh_delivered_rgbd", "work_units": 0}
        row, rgb, depth = delivered[-1]
        mask = target_mask(self.camera, row, rgb, depth)
        own_z = self.world.altitude
        position = np.r_[forecast[0, :2], own_z]
        velocity = np.r_[forecast[0, 2:4], 0.]
        acceleration = np.zeros(3)
        if self.last_velocity is not None:
            acceleration = (velocity-self.last_velocity)/((now-self.last_request_ns)/common.NS)
            acceleration /= max(1., np.linalg.norm(acceleration)/COMMAND_ACCEL)
        self.last_velocity, self.last_request_ns = velocity, now
        if self.search is None:
            self.search = UASTSearch(FRONTEND.target_track.prior, self.world.seed)
        goal, regime = self.search.track(delivered, now, position, self.camera)
        rotation = np.asarray(row["body_to_world"])@self.camera.rotation_camera_to_body
        observation = np.concatenate((rotation.T@velocity, rotation.T@acceleration, rotation.T@(goal-position)))
        start_wall = perf_counter()
        endpoint_camera, scores, best = self.policy.predict(depth, mask, observation)
        inference_ms = (perf_counter()-start_wall)*1000
        endpoint_world = rotation@endpoint_camera
        start = forecast[-1]
        holding = not self.search.searching and np.linalg.norm(position-goal) < ARRIVAL_M
        path = self.trajectory(start, acceleration, endpoint_world, goal, holding)
        diagnostics = {"work_units": int(len(scores)), "uast_policy_ms": inference_ms,
                       "policy_regime": regime, "arrival_hold": bool(holding), "goal_enu_m": goal.tolist(),
                       "selected_lattice_image_index": best, "selected_lattice_score": float(scores[best]),
                       "lattice_scores": scores.tolist(), "decoded_camera_pva": endpoint_camera.tolist(),
                       "decoded_world_pva": endpoint_world.tolist(), "rgbd_capture_ns": row["stamp_ns"],
                       "rgbd_available_ns": row["available_ns"], "rgbd_uav_odom_ns": row["odom_stamp_ns"],
                       "uast_input_mask_pixels": int(mask.sum()), "rgbd_marker_pixels": row["marker_pixels"]}
        return path, None, diagnostics

    def trajectory(self, start, accel, endpoint, goal, holding):
        horizon = self.policy.lattice.segment_time
        times = np.arange(0., horizon, common.DT)
        path = np.empty((len(times), 5))
        path[0] = start
        if not holding:
            for axis in range(2):
                p, v, a = endpoint[axis]
                solver = self.policy.poly(start[axis], start[axis+2], accel[axis],
                                          start[axis]+p, v, a, horizon)
                path[:, axis] = solver.get_position(times)
                path[:, axis+2] = solver.get_velocity(times)
        for i in range(1, len(path)):
            if holding:
                previous = path[i-1, 2:4]
                speed = np.linalg.norm(previous)
                path[i, 2:4] = previous*max(0., 1.-COMMAND_ACCEL*common.DT/max(speed, 1e-12))
                path[i, :2] = path[i-1, :2]+(path[i, 2:4]+previous)*common.DT/2
            goal_dir = goal-np.r_[path[i, :2], self.world.altitude]
            wrapped = (path[i-1, 4]+np.pi)%(2*np.pi)-np.pi
            yaw, _ = self.policy.yaw(np.r_[path[i, 2:4], 0.], goal_dir, wrapped,
                                     common.DT, common.MEASURED_LIMITS.yaw_rate/np.pi)
            path[i, 4] = path[i-1, 4]+(yaw-wrapped+np.pi)%(2*np.pi)-np.pi
        return path

    def close(self):
        return None


def factory(world, _config, arm):
    if arm != ARM:
        raise ValueError(f"Unexpected arm {arm}")
    return UASTAdapter(world)


def main():
    global MODEL_ROOT
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--author-root", required=True, type=Path)
    parser.add_argument("--registration", required=True, type=Path)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    MODEL_ROOT = args.author_root.resolve()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    common.frontend_for = create_frontend
    result = common.run(args.registration, args.case, ARM, args.output, "__main__:factory")
    model_state = {"author_root": str(MODEL_ROOT), "author_commit": os.environ.get("UAST_AUTHOR_COMMIT"),
                   "weights_sha256": sha256((MODEL_ROOT/"saved/UAST_track/epoch50.pth").read_bytes()).hexdigest(),
                   "cpu_torch_threads": 1, "speed_scale_ms": V_MAX, "fixed_altitude": True,
                   "two_stage_dispatch_ms": [100, 200], "native_candidates": 15,
                   "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
    common.save(args.output, "uast_registration.json", model_state)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
