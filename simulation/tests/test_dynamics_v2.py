import math
import unittest

import numpy as np

from ravp.dynamics_v2 import (DynamicsConfig, advance, batch_arrival_times, batch_connections, connect,
                              earliest_connection, make_prefix, position_lower_bound)


class DynamicsV2Tests(unittest.TestCase):
    def setUp(self):
        self.cfg = DynamicsConfig()
        self.rest = np.zeros(5)

    def test_terminal_state_and_analytic_energy(self):
        r = connect(self.rest, [2., 0.], .3, 4., self.cfg)
        self.assertTrue(r['valid'])
        self.assertEqual(r['states'].shape, (41, 5))
        self.assertEqual(r['accel'].shape, (40, 2))
        np.testing.assert_allclose(r['states'][-1], [2., 0., 0., 0., .3], atol=1e-12)
        self.assertAlmostEqual(r['energy'], 12.*2.**2/4.**3, places=10)
        self.assertAlmostEqual(r['path_m'], 2., places=10)
        self.assertAlmostEqual(r['max_accel'], .75, places=10)

    def test_excess_acceleration_is_rejected_without_clipping(self):
        r = connect(self.rest, [2., 0.], 0., 2., self.cfg)
        self.assertFalse(r['valid'])
        self.assertAlmostEqual(r['max_accel'], 3.)
        self.assertGreater(np.max(np.linalg.norm(r['accel'], axis=1)), self.cfg.amax)
        with self.assertRaises(ValueError):
            advance(r, 1)

    def test_speed_extremum_between_samples(self):
        # v(u)=1+2u-3u^2 peaks at u=1/3, outside samples {0,.5,1}.
        cfg = DynamicsConfig(dt=.5, vmax=1.3, amax=100.)
        r = connect([0, 0, 1, 0, 0], [1., 0.], 0., 1., cfg)
        self.assertLess(np.max(np.linalg.norm(r['states'][:, 2:4], axis=1)), cfg.vmax)
        self.assertAlmostEqual(r['max_speed'], 4./3., places=10)
        self.assertFalse(r['valid'])

    def test_initial_velocity_changes_earliest_arrival(self):
        toward = earliest_connection([0, 0, 1.5, 0, 0], [3., 0.], 0., self.cfg)
        rest = earliest_connection(self.rest, [3., 0.], 0., self.cfg)
        away = earliest_connection([0, 0, -1.5, 0, 0], [3., 0.], 0., self.cfg,
                                    max_duration=8.)
        self.assertIsNotNone(toward)
        self.assertIsNotNone(rest)
        self.assertIsNotNone(away)
        self.assertLess(toward['duration'], rest['duration'])
        self.assertLess(rest['duration'], away['duration'])

    def test_nonzero_velocity_is_preserved_during_replanning(self):
        first = connect(self.rest, [3., 0.], 0., 4., self.cfg)
        actual = advance(first, 5)
        self.assertGreater(actual[2], 0.)
        second = earliest_connection(actual, [4., 1.], .2, self.cfg)
        self.assertIsNotNone(second)
        np.testing.assert_array_equal(second['states'][0], actual)
        np.testing.assert_array_equal(second['states'][-1, 2:4], [0., 0.])
        np.testing.assert_allclose(np.diff(second['states'][:, 2:4], axis=0),
                                   second['accel']*self.cfg.dt, atol=2e-14)
        actual[:] = 123.
        self.assertNotEqual(first['states'][5, 0], 123.)

    def test_yaw_rate_and_shortest_wrap(self):
        bad = connect(self.rest, [0, 0], math.pi/2, 1., self.cfg)
        self.assertFalse(bad['valid'])
        start = np.array([0, 0, 0, 0, math.radians(179.)])
        short = connect(start, [0, 0], math.radians(-179.), .5, self.cfg)
        self.assertTrue(short['valid'])
        self.assertAlmostEqual(short['states'][-1, 4]-start[4], math.radians(2.), places=12)

    def test_sampling_interval_limits_and_no_feasible_connection(self):
        with self.assertRaises(ValueError):
            connect(self.rest, [1, 0], 0., .15, self.cfg)
        with self.assertRaises(ValueError):
            DynamicsConfig(dt=0.)
        self.assertIsNone(earliest_connection(self.rest, [100, 0], 0., self.cfg,
                                             min_duration=.5, max_duration=1.))
        r = connect(self.rest, [0, 0], 0., 1., self.cfg)
        with self.assertRaises(IndexError):
            advance(r, 11)
        self.assertEqual(position_lower_bound(6., 3.), 2.)

    def test_batch_is_conservative_and_exactly_rechecked(self):
        state = np.array([0.,0.,1.2,.3,.1])
        goals = np.array([[2.,1.],[4.,0.],[-2.,0.],[100.,0.]])
        yaws = np.array([.2,0.,-.4,0.])
        records = batch_connections(state,goals,yaws,self.cfg)
        self.assertEqual(len(records),4)
        self.assertIsNone(records[-1])
        for goal,yaw,record in zip(goals[:-1],yaws[:-1],records[:-1]):
            self.assertIsNotNone(record)
            reference = earliest_connection(state,goal,yaw,self.cfg)
            self.assertTrue(record['valid'])
            self.assertGreaterEqual(record['duration']+1e-9,reference['duration'])
            self.assertLessEqual(record['max_speed'],self.cfg.vmax)
            self.assertLessEqual(record['max_accel'],self.cfg.amax)

    def test_prefix_preserves_motion_and_checks_whole_interval(self):
        state = np.array([1.,2.,.8,-.2,.3])
        r = make_prefix(state,[.5,.2],.1,.5,self.cfg)
        self.assertTrue(r['valid'])
        np.testing.assert_allclose(advance(r,5),[1.4625,1.925,1.05,-.1,.35],atol=1e-12)
        self.assertAlmostEqual(r['energy'],(.5**2+.2**2)*.5)
        self.assertFalse(make_prefix(state,[10.,0.],0.,.5,self.cfg)['valid'])

    def test_arrival_bounds_match_original_batch_and_exact_connections(self):
        state = np.array([0.,0.,1.2,.3,.1])
        goals = np.array([[2.,1.],[4.,0.],[-2.,0.],[100.,0.]])
        yaws = np.array([.2,0.,-.4,0.])
        times = batch_arrival_times(state,goals,yaws,self.cfg)
        # Frozen outputs from the original batch implementation before factoring.
        np.testing.assert_allclose(times[:3],[2.4,3.3,4.9],atol=1e-12)
        self.assertTrue(np.isnan(times[-1]))
        records = batch_connections(state,goals,yaws,self.cfg)
        for goal,yaw,duration,record in zip(goals,yaws,times,records):
            if np.isfinite(duration):
                self.assertTrue(connect(state,goal,yaw,duration,self.cfg)['valid'])
                self.assertAlmostEqual(record['duration'],duration)
            else:
                self.assertIsNone(record)

    def test_arrival_bounds_do_not_build_connections_or_solve_roots(self):
        from unittest.mock import patch
        with patch('ravp.dynamics_v2.connect',side_effect=AssertionError('connection built')):
            with patch('numpy.roots',side_effect=AssertionError('roots evaluated')):
                times = batch_arrival_times(self.rest,np.array([[2.,0.]]),np.array([0.]),self.cfg)
        self.assertTrue(np.isfinite(times[0]))


if __name__ == '__main__':
    unittest.main()
