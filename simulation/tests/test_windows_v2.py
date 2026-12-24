import math
import unittest

import numpy as np

from ravp.windows_v2 import (visible, collision_free, safe_segments, swept_safe,
                             extract_windows, segment_aabb_intersects)


EMPTY = np.empty((0, 2, 3))


class WindowGeometryTests(unittest.TestCase):
    def test_window_exact_dwell_and_single_false_gap(self):
        windows = extract_windows([1, 1, 0, 1, 1, 1, 0, 1], dt=.1, min_dwell=.2, start_time=2.)
        np.testing.assert_allclose(windows, [(2., 2.2), (2.3, 2.6)])
        self.assertEqual(extract_windows([], min_dwell=0), [])
        self.assertEqual(extract_windows([False, False]), [])
        np.testing.assert_allclose(extract_windows([True, True]), [(0., .2)])

    def test_field_of_view_and_range(self):
        cameras = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, math.pi], [0, 0, 0, 0, 0]])
        targets = np.array([[8, 0, 1], [8, 0, 1], [30, 0, 1]])
        np.testing.assert_array_equal(visible(cameras, targets, EMPTY), [True, False, False])
        self.assertFalse(visible(cameras[0], [0, 0, 20], EMPTY))

    def test_rectangular_pinhole_off_axis_pitch_coupling(self):
        # An azimuth/elevation box accepts this target (azimuth 45 deg,
        # elevation about 9 deg); a pitched rectangular pinhole frustum does
        # not, because its camera-frame vertical projection is outside vfov.
        camera = [0, 0, 0, 0, 0]
        self.assertFalse(visible(camera, [8, 8, 4.8], EMPTY))
        self.assertTrue(visible(camera, [8, 0, 1], EMPTY))
        # Rotation about world z must rotate the camera and target together.
        self.assertFalse(visible([0, 0, 0, 0, math.pi/2], [-8, 8, 4.8], EMPTY))
        self.assertTrue(visible([0, 0, 0, 0, math.pi/2], [0, 8, 1], EMPTY))

    def test_geometry_broadcasts_batch_time_and_modes(self):
        states = np.zeros((2, 3, 1, 5))
        states[1, ..., 4] = math.pi
        targets = np.array([[8, 0, 1], [-8, 0, 1]])[None, None, :, :]
        centres = np.full((1, 3, 1, 1, 3), 100.)
        half = np.ones((1, 3))
        result = visible(states, targets, EMPTY, centres, half)
        self.assertEqual(result.shape, (2, 3, 2))
        np.testing.assert_array_equal(result[0], [[True, False]]*3)
        np.testing.assert_array_equal(result[1], [[False, True]]*3)

    def test_surface_points_not_just_centre_ray(self):
        camera = [0, 0, 0, 0, 0]
        target = [8, 0, 1]
        # A narrow cross-section at the target blocks only its centre and two
        # horizontal samples; the vertical samples remain visible (2/5 fails).
        box = np.array([[[7.5, -.05, .95], [8.5, .05, 1.05]]])
        self.assertFalse(visible(camera, target, box))
        # A thin remote horizontal screen blocks the centre/horizontal rays, but
        # a pinhole-sized box centered at one side sample blocks only one point.
        side_box = np.array([[[8.23, -.01, .99], [8.27, .01, 1.01]]])
        self.assertTrue(visible(camera, target, side_box))

    def test_static_and_dynamic_occlusion_broadcast(self):
        cameras = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0]])
        target = np.array([8, 0, 1])
        centres = np.array([[[4, 0, 2]], [[4, 3, 2]]])
        half = np.array([[.5, .5, 2.]])
        np.testing.assert_array_equal(visible(cameras, target, EMPTY, centres, half), [False, True])
        self.assertFalse(visible(cameras[0], target, np.array([[[3.5, -.5, 0], [4.5, .5, 4]]])))
        # Independent target scenarios and camera-time arrays broadcast.
        v = visible(cameras[:, None], np.array([[8, 0, 1], [-8, 0, 1]])[None], EMPTY)
        np.testing.assert_array_equal(v, [[True, False], [True, False]])

    def test_sample_collision_and_margin(self):
        camera = np.array([[0, 0, 0, 0, 0], [2, 0, 0, 0, 0]])
        box = np.array([[[.3, -.1, 2], [.5, .1, 4]]])
        np.testing.assert_array_equal(collision_free(camera, box), [False, True])
        np.testing.assert_array_equal(collision_free(camera, box, margin=0.), [True, True])

    def test_swept_static_collision_between_safe_samples(self):
        states = np.array([[-2, 0, 0, 0, 0], [2, 0, 0, 0, 0]])
        box = np.array([[[-.1, -.1, 2.], [.1, .1, 4.]]])
        self.assertTrue(np.all(collision_free(states, box)))
        self.assertFalse(safe_segments(states, None, box))
        safe = states.copy();safe[:, 1] = 2
        np.testing.assert_array_equal(safe_segments(np.stack([states, safe]), None, box), [False, True])

    def test_dynamic_swept_collision_between_safe_samples(self):
        states = np.zeros((2, 5))
        centres = np.array([[[-2, 0, 3]], [[2, 0, 3]]], dtype=float)
        half = np.array([[.1, .1, .1]])
        self.assertTrue(np.all(collision_free(states, EMPTY, centres, half)))
        self.assertFalse(safe_segments(states, centres, EMPTY, half))
        self.assertFalse(swept_safe(states, [0., 1.], EMPTY, lambda times: centres, half))
        # A single point and constant centre time axes remain supported.
        self.assertTrue(safe_segments(states[:1], centres[:1], EMPTY, half))
        self.assertTrue(safe_segments(states, centres[:1], EMPTY, half))

    def test_slab_parallel_and_boundary(self):
        lo, hi = np.zeros(3), np.ones(3)
        self.assertTrue(segment_aabb_intersects([-1, .5, .5], [2, .5, .5], lo, hi))
        self.assertFalse(segment_aabb_intersects([-1, 2, .5], [2, 2, .5], lo, hi))
        self.assertTrue(segment_aabb_intersects([0, .5, .5], [0, .5, .5], lo, hi))

    def test_input_validation(self):
        with self.assertRaises(ValueError):visible([0, 0, 0, 0], [1, 1, 1], EMPTY)
        with self.assertRaises(ValueError):extract_windows([True], dt=0)
        with self.assertRaises(ValueError):safe_segments(np.empty((0, 5)), None, EMPTY)
        with self.assertRaises(ValueError):swept_safe(np.zeros((2, 5)), [1., 0.], EMPTY)


if __name__ == '__main__':
    unittest.main()
