"""Optimize shared position and velocity knots, with dense collision faces."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, vstack

from ravp.fast_convex_v44 import _matrix
from ravp.timed_traffic_v42 import NORMALS


class SurveyMotion:
    """Constant acceleration within each knot interval on both continuations."""

    def __init__(self, times, cut, start, dynamics, *, stride=4, directions=16):
        knots = np.unique(np.r_[np.arange(0, len(times)-1, stride), cut, len(times)-1])
        self.cut, self.count = cut, len(times)
        split = int(np.searchsorted(knots, cut))
        start_rows = np.arange(4*len(knots)).reshape(-1, 4)
        extra = np.arange(start_rows.size, 4*(2*len(knots)-split-1)).reshape(-1, 4)
        branches = np.stack((start_rows, np.vstack((start_rows[:split+1], extra))))
        self.size = int(branches.max())+2
        step = len(times)*2-1
        dense = np.arange(step)/2
        intervals = np.clip(np.searchsorted(knots, dense, side='right')-1, 0, len(knots)-2)
        length = np.diff(times[knots])
        elapsed = (dense-knots[intervals])*dynamics.dt
        blend = elapsed**2/(2*length[intervals])
        p_coeff = np.column_stack((np.ones(step), elapsed-blend, blend))
        ratio = elapsed/length[intervals]
        v_coeff = np.column_stack((1-ratio, ratio))
        self.positions, self.velocities = [], []
        for branch in branches:
            self.positions.append([
                _matrix(np.c_[branch[intervals, axis], branch[intervals, axis+2],
                              branch[intervals+1, axis+2]], p_coeff, self.size)
                for axis in range(2)])
            self.velocities.append([
                _matrix(np.c_[branch[intervals, axis+2], branch[intervals+1, axis+2]], v_coeff, self.size)
                for axis in range(2)])

        later = np.vstack((branches[0, 1:], branches[1, split+1:]))
        earlier = np.vstack((branches[0, :-1], branches[1, split:-1]))
        durations = np.r_[length, length[split:]]
        xy = np.stack((later[:, :2], earlier[:, :2], later[:, 2:], earlier[:, 2:]), axis=2)
        eq_coeff = np.tile([1., -1., 0., 0.], (len(later), 2, 1))
        eq_coeff[:, :, 2:] = -.5*durations[:, None, None]
        self.equal = vstack((_matrix(start_rows[0, :, None], [1.], self.size),
                             _matrix(xy.reshape(-1, 4), eq_coeff.reshape(-1, 4), self.size)), format='csr')
        self.equal_rhs = np.r_[start, np.zeros(2*len(later))]

        angles = (np.arange(directions)+.5)*2*np.pi/directions
        normals = np.column_stack((np.cos(angles), np.sin(angles)))
        step_shape = (len(later), directions, 2)
        previous = np.broadcast_to(earlier[:, None, 2:], step_shape)
        following = np.broadcast_to(later[:, None, 2:], step_shape)
        accel_columns = np.concatenate((following, previous), axis=-1).reshape(-1, 4)
        speed_shape = (len(later)+1, directions, 2)
        knot_velocities = np.vstack((start_rows[0, 2:], later[:, 2:]))
        speed = _matrix(np.broadcast_to(knot_velocities[:, None, :], speed_shape).reshape(-1, 2),
                        np.tile(normals, (len(later)+1, 1)), self.size)
        accel = _matrix(accel_columns, np.tile(np.c_[normals, -normals], (len(later), 1)), self.size)
        scale = np.cos(np.pi/directions)*.999
        self.motion = vstack((speed, accel), format='csr')
        self.motion_rhs = np.r_[np.full(speed.shape[0], dynamics.vmax*scale),
                                np.repeat(dynamics.amax*scale*.999*durations, directions)]
        self.objective = np.zeros(self.size)
        self.objective[-1] = -1.
        self.bounds = [(None, None)]*(self.size-1)+[(0., 1.)]

    def optical_rows(self, optics):
        operators, rhs = [], []
        for points, (steps, groups) in zip(self.positions, optics, strict=True):
            rows = [(step, normal, offset) for step, faces in zip(steps, groups, strict=True)
                    for normal, offset in faces]
            if not rows:
                continue
            ticks, normals, offsets = zip(*rows)
            ticks = 2*np.asarray(ticks)
            normals = np.asarray(normals)
            plane = -points[0][ticks].multiply(normals[:, 0, None])-points[1][ticks].multiply(normals[:, 1, None])
            slack = _matrix(np.full((len(ticks), 1), self.size-1), [1.], self.size)
            operators.append(plane+slack)
            rhs.extend(-np.asarray(offsets))
        matrix = vstack(operators, format='csr') if operators else csr_matrix((0, self.size))
        return matrix, np.asarray(rhs)

    def swept_rows(self, schedules, obstacles):
        centers, halves = obstacles
        mid = (centers[:-1]+centers[1:])/2
        dense_center = np.empty((2*self.count-1, len(halves), 2))
        dense_center[::2], dense_center[1::2] = centers, mid
        operators, rhs = [], []
        for branch, points in enumerate(self.positions):
            begin = 0 if branch==0 else 2*self.cut
            seq = schedules[branch, :, begin:]
            faces = np.concatenate((seq, seq), axis=1)
            step = np.tile(np.arange(begin, 2*(self.count-1)), 2)
            step[len(step)//2:] += 1
            obstacles_index = np.broadcast_to(np.arange(len(halves))[:, None], faces.shape)
            for axis, operator in enumerate(points):
                obs, j = np.nonzero(faces%2==axis)
                obstacle = obstacles_index[obs, j]
                ticks = step[j]
                sign = NORMALS[faces[obs, j], axis]
                operators.append(-operator[ticks].multiply(sign[:, None]))
                rhs.extend(-halves[obstacle, axis]-sign*dense_center[ticks, obstacle, axis])
        return vstack(operators, format='csr'), np.asarray(rhs)

    def solve(self, optical, swept, *, time_limit=None):
        optics, optics_rhs = optical
        clearance, clearance_rhs = swept
        options = {} if time_limit is None else {'time_limit': time_limit}
        result = linprog(self.objective, A_ub=vstack((self.motion, optics, clearance), format='csr'),
                         b_ub=np.r_[self.motion_rhs, optics_rhs, clearance_rhs], A_eq=self.equal,
                         b_eq=self.equal_rhs, bounds=self.bounds, method='highs', options=options)
        if not result.success:
            return None
        x = result.x
        paths = [np.column_stack([row[::2]@x for row in (*points, *velocities)])
                 for points, velocities in zip(self.positions, self.velocities, strict=True)]
        return np.asarray(paths), float(x[-1])
