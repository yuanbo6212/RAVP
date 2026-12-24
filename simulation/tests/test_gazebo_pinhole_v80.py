from dataclasses import replace

import numpy as np

from experiments.gazebo_marker_v78 import MarkerCamera
from experiments.gazebo_pinhole_v80 import PinholeGeometry, _static_ray_occlusion
from ravp.windows_v2 import segment_aabb_intersects


def test_filtered_static_rays_match_closed_slab_intersection():
    boxes = np.array([[[0., 0., 0.], [1., 1., 1.]], [[2., 2., 2.], [3., 3., 3.]]])
    start = np.array([[-1., .5, .5], [-1., -1., -1.], [.5, .5, .5],
                      [-1., 1., .5], [-1., 1.+5.e-13, .5], [-2., .5, .5]])
    end = np.array([[0., .5, .5], [0., 0., 0.], [.5, .5, .5],
                    [2., 1., .5], [2., 1., .5], [np.nextafter(0., -1.), .5, .5]])
    expected = segment_aabb_intersects(start[:, None], end[:, None], boxes[:, 0], boxes[:, 1]).any(axis=-1)
    np.testing.assert_array_equal(_static_ray_occlusion(start, end, boxes), expected)


def test_filtered_pinhole_matches_batched_static_and_dynamic_visibility():
    rng = np.random.default_rng(72)
    sensor = MarkerCamera(160, 120, .1, 30., np.array([.14, 0., 0.]), np.eye(3), (117., 117., 80., 60.))
    default = PinholeGeometry(sensor)
    filtered = replace(default, filter_static_rays=True)
    states = rng.uniform(-1., 1., size=(4, 7, 1, 5))
    targets = rng.uniform([2., -.8, .4], [4., .8, 2.], size=(1, 7, 3, 3))
    centres = rng.uniform([1., -2., 0.], [5., 2., 2.], size=(24, 3))
    boxes = np.stack((centres-.15, centres+.15), axis=1)
    blocker = rng.uniform([1., -2., 0.], [5., 2., 2.], size=(1, 7, 1, 1, 3))
    half = np.array([[.2, .2, .45]])
    expected = default.planar_visible(states, targets, boxes, blocker, half, altitude=1.75)
    result = filtered.planar_visible(states, targets, boxes, blocker, half, altitude=1.75)
    assert result.shape == (4, 7, 3)
    np.testing.assert_array_equal(result, expected)
