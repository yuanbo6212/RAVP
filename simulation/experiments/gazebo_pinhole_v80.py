"""Evaluate geometric visibility in the mounted Gazebo RGB-D camera."""
from dataclasses import dataclass, field

import numpy as np

from experiments.gazebo_marker_v78 import MarkerCamera
from ravp.windows_v2 import _TARGET_POINTS, segment_aabb_intersects


def _intersects_static_box(start, end, lower, upper):
    direction = end - start
    entry = np.zeros(len(start))
    exit = np.ones(len(start))
    outside_parallel = np.zeros(len(start), dtype=bool)
    for axis in range(3):
        offset = direction[:, axis]
        parallel = np.abs(offset) <= 1.e-12
        axis_start = start[:, axis]
        divisor = np.where(parallel, 1., offset)
        near = (lower[axis] - axis_start) / divisor
        far = (upper[axis] - axis_start) / divisor
        outside_parallel |= parallel & ((axis_start < lower[axis]) | (axis_start > upper[axis]))
        entry = np.maximum(entry, np.where(parallel, -np.inf, np.minimum(near, far)))
        exit = np.minimum(exit, np.where(parallel, np.inf, np.maximum(near, far)))
    return ~outside_parallel & (entry <= exit)


def _static_ray_occlusion(origins, targets, boxes):
    start, end = np.broadcast_arrays(origins, targets)
    shape = start.shape[:-1]
    start, end = start.reshape(-1, 3), end.reshape(-1, 3)
    # Retain borderline candidates whose slab parameter rounds to 0 or 1.
    tolerance = 4*np.finfo(float).eps*np.maximum(1., np.maximum(np.abs(start), np.abs(end)))
    ray_lower = np.minimum(start, end) - tolerance
    ray_upper = np.maximum(start, end) + tolerance
    blocked = np.zeros(len(start), dtype=bool)
    for lower, upper in boxes:
        # Closed ray bounds retain every possible entry, including grazing contacts.
        candidates = ~blocked
        for axis in range(3):
            candidates &= (ray_lower[:, axis] <= upper[axis]) & (ray_upper[:, axis] >= lower[axis])
        if np.any(candidates):
            blocked[candidates] = _intersects_static_box(start[candidates], end[candidates], lower, upper)
    return blocked.reshape(shape)


@dataclass(frozen=True)
class PinholeGeometry:
    sensor: MarkerCamera
    filter_static_rays: bool = field(default=False, kw_only=True)

    def cameras_at(self, position, rotation):
        """Convert body pose(s) to camera origin and camera-to-world rotation."""
        position = np.asarray(position, dtype=float)
        rotation = np.asarray(rotation, dtype=float)
        origin = position + rotation @ self.sensor.translation_body_m
        camera_rotation = rotation @ self.sensor.rotation_camera_to_body
        return origin, camera_rotation

    def visible(self, origins, rotations, targets, static_boxes, dynamic_centres=None,
                dynamic_half=None, *, intrinsics=None):
        """Use the native three-of-five ray rule and the calibrated RGB-D frustum."""
        origins = np.asarray(origins, dtype=float)[..., None, :]
        targets = np.asarray(targets, dtype=float)[..., None, :] + _TARGET_POINTS
        local = np.einsum('...ij,...pi->...pj', rotations, targets-origins)
        fx, fy, cx, cy = np.moveaxis(np.asarray(
            self.sensor.pinhole if intrinsics is None else intrinsics, dtype=float), -1, 0)
        forward, left, up = np.moveaxis(local, -1, 0)
        x = cx[..., None]*forward-fx[..., None]*left
        y = cy[..., None]*forward-fy[..., None]*up
        visible = ((forward >= self.sensor.near_m) & (forward <= self.sensor.far_m) &
                   (x >= 0.) & (x < self.sensor.width*forward) &
                   (y >= 0.) & (y < self.sensor.height*forward))
        boxes = np.asarray(static_boxes, dtype=float).reshape((-1, 2, 3))
        if len(boxes):
            if self.filter_static_rays:
                occluded = _static_ray_occlusion(origins, targets, boxes)
            else:
                occluded = segment_aabb_intersects(origins[..., None, :], targets[..., None, :],
                                                   boxes[:, 0], boxes[:, 1]).any(axis=-1)
            visible &= ~occluded
        if dynamic_centres is not None and np.shape(dynamic_centres)[-2]:
            centres = np.asarray(dynamic_centres, dtype=float)
            half = np.asarray(dynamic_half, dtype=float)
            occluded = segment_aabb_intersects(origins[..., None, :], targets[..., None, :],
                                               (centres-half)[..., None, :, :],
                                               (centres+half)[..., None, :, :]).any(axis=-1)
            visible = visible & ~occluded
        return np.count_nonzero(visible, axis=-1) >= 3

    def planar_visible(self, states, targets, static_boxes, dynamic_centres=None,
                       dynamic_half=None, *, altitude):
        """Camera model for a flat planned flight at fixed height with a yaw state."""
        states = np.asarray(states, dtype=float)
        positions = np.concatenate((states[..., :2], np.full(states.shape[:-1]+(1,), altitude)), axis=-1)
        rotation = np.zeros(states.shape[:-1]+(3, 3))
        c, s = np.cos(states[..., 4]), np.sin(states[..., 4])
        rotation[..., 0, 0] = rotation[..., 1, 1] = c
        rotation[..., 1, 0], rotation[..., 0, 1] = s, -s
        rotation[..., 2, 2] = 1.
        centre, axis = self.cameras_at(positions, rotation)
        return self.visible(centre, axis, targets, static_boxes, dynamic_centres, dynamic_half)
