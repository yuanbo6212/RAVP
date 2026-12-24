"""Backproject a color marker with co-timestamped Gazebo RGB-D observations."""

import argparse
from dataclasses import dataclass
from io import BytesIO
import json
import math
from pathlib import Path
import tarfile
from xml.etree import ElementTree as ET

import numpy as np


def rotation_rpy(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(((cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr),
                     (sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr),
                     (-sp, cp*sr, cp*cr)))


@dataclass(frozen=True)
class MarkerCamera:
    width: int
    height: int
    near_m: float
    far_m: float
    translation_body_m: np.ndarray
    rotation_camera_to_body: np.ndarray
    pinhole: tuple[float, float, float, float]

    @classmethod
    def from_world_sdf(cls, xml):
        model = ET.fromstring(xml).find("world/model[@name='ravp_quad']/link[@name='base_link']/sensor[@name='rgbd']")
        mount = np.fromstring(model.findtext("pose"), sep=" ")
        intrinsics = model.find("camera")
        width, height = int(intrinsics.findtext("image/width")), int(intrinsics.findtext("image/height"))
        focal = (width / 2) / math.tan(float(intrinsics.findtext("horizontal_fov")) / 2)
        return cls(width, height, float(intrinsics.findtext("clip/near")), float(intrinsics.findtext("clip/far")),
                   mount[:3], rotation_rpy(*mount[3:]), (focal, focal, width / 2, height / 2))

    def detect(self, rgb, depth, body_position, rotation_body_to_world, pinhole=None):
        if rgb.shape != (self.height, self.width, 3) or depth.shape != (self.height, self.width):
            raise ValueError("RGB-D dimensions must match the mounted camera")
        red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
        mask = ((green > 70) & (green > red + 32) & (green > blue + 32)
                & np.isfinite(depth) & (depth >= self.near_m) & (depth <= self.far_m))
        rows, columns = np.nonzero(mask)
        if len(rows) < 10:
            return len(rows), None
        fx, fy, cx, cy = pinhole or self.pinhole
        forward = depth[rows, columns].astype(float)
        camera_points = np.stack((forward, -(columns + .5 - cx)*forward/fx,
                                  -(rows + .5 - cy)*forward/fy), axis=1)
        body = camera_points @ self.rotation_camera_to_body.T + self.translation_body_m
        world = body @ np.asarray(rotation_body_to_world).T + np.asarray(body_position)
        return len(rows), np.median(world, axis=0)


def evaluation_target(xml):
    marker = ET.fromstring(xml).find("world/model[@name='target_marker']")
    centre = np.fromstring(marker.findtext("pose"), sep=" ")[:3]
    size = np.fromstring(marker.findtext("link/visual/geometry/box/size"), sep=" ")
    return centre, size


def location_statistics(points, centre, size):
    points = np.asarray(points)
    if not len(points):
        return {"count": 0}
    offset = points - centre
    centre_error = np.linalg.norm(offset, axis=1)
    outside_box = np.linalg.norm(np.maximum(np.abs(offset) - size/2, 0), axis=1)
    return {"count": len(points), "centre_error_rmse_m": float(np.sqrt(np.mean(centre_error**2))),
            "centre_error_median_m": float(np.median(centre_error)), "centre_error_p95_m": float(np.percentile(centre_error, 95)),
            "median_offset_xyz_m": np.median(offset, axis=0).tolist(),
            "measured_point_distance_to_box_p95_m": float(np.percentile(outside_box, 95))}


def calibrate(archive, output):
    scenes = {}
    with tarfile.open(archive, "r:gz") as data:
        for name in sorted(n for n in data.getnames() if n.endswith("/rgbd.npz")):
            directory = name.removesuffix("/rgbd.npz")
            sdf = data.extractfile(f"{directory}/world.sdf").read()
            timeline = json.load(data.extractfile(f"{directory}/timeline.json"))
            camera = MarkerCamera.from_world_sdf(sdf)
            odometry = {row["stamp_ns"]: row for row in timeline["odometry"]}
            output_frames = []
            with np.load(BytesIO(data.extractfile(name).read())) as observations:
                for stamp, rgb, depth, event in zip(observations["stamps"], observations["rgb"], observations["depth_m"],
                                                    timeline["rgbd"], strict=True):
                    assert stamp == event["stamp_ns"]
                    odom = odometry[event["odom_stamp_ns"]]
                    assert odom["stamp_ns"] <= stamp <= event["available_ns"]
                    count, point = camera.detect(rgb, depth, odom["position_enu_m"], rotation_rpy(0, 0, odom["yaw_rad"]))
                    if point is not None:
                        output_frames.append({"stamp_ns": int(stamp), "odom_stamp_ns": odom["stamp_ns"],
                                              "marker_pixels": count, "raw_yaw_only_world_m": point.tolist(),
                                              "stored_v76_full_attitude_world_m": event["target_enu_m"]})
            centre, size = evaluation_target(sdf)
            scenes[directory] = {"raw_yaw_only": location_statistics([row["raw_yaw_only_world_m"] for row in output_frames], centre, size),
                                 "stored_v76_full_attitude": location_statistics([row["stored_v76_full_attitude_world_m"]
                                                                                  for row in output_frames if row["stored_v76_full_attitude_world_m"] is not None], centre, size),
                                 "frames": output_frames}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scenes, indent=2))
    print(json.dumps({name: {key: value for key, value in row.items() if key != "frames"}
                      for name, row in scenes.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    calibrate(args.archive, args.output)
