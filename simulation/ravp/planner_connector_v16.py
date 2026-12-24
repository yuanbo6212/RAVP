"""Use a recovery connection as a nominal candidate in the V14 planner."""
from __future__ import annotations

import math

import numpy as np

from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.planner_v2 import Config
from ravp.planner_window_v14 import Planner as TimedPlanner
from ravp.window_connector_v15 import ConnectorConfig
from ravp.window_connector_v16 import solve_connection


CONNECTOR_BUDGET_MS = 18.
CONNECTOR_PREFIX_ID = 200


class NominalForecast:
    """Expose one mode from a snapshot prediction with relative time."""

    def __init__(self, world, start_t, mode):
        self.world = world
        self.start_t = start_t
        self.mode = mode
        self.static = world.static
        self.bus_half = world.bus_half
        self.bus_amax = world.bus_amax
        self.altitude = world.altitude
        self.camera = world.camera

    def predict(self, times):
        targets, buses = self.world.predict(self.start_t+np.asarray(times))
        mode = slice(self.mode, self.mode+1)
        return targets[:, mode], buses[:, mode]


def extend_recovery(witness, mean_target, dynamics, *, brake):
    """Continue the certified segment continuously with coast or braking."""
    prefix = np.asarray(witness, dtype=float)
    states = np.empty((len(mean_target), 5))
    states[:len(prefix)] = prefix
    dt = dynamics.dt
    for j in range(len(prefix), len(states)):
        position = states[j-1, :2]
        velocity = states[j-1, 2:4]
        speed = np.linalg.norm(velocity)
        fraction = min(1., .9*dynamics.amax*dt/speed) if brake and speed > 0 else 0.
        next_velocity = velocity*(1.-fraction)
        states[j, :2] = position+.5*dt*(velocity+next_velocity)
        states[j, 2:4] = next_velocity
    track_yaw_batch(states, mean_target, dynamics, first_new=len(prefix))
    return states


class Planner(TimedPlanner):
    def __init__(self, world, cfg=Config(), *, connector, clock=None):
        if connector not in ('view_window', 'dense'):
            raise ValueError('V16 compares view_window and dense')
        super().__init__(world, cfg, objective='timed', propagate_wait=True,
                         protect_window=False, clock=clock)
        self.connector = connector
        self._connector_trace = None

    def decide(self, method, t, state, mask, status):
        self._snapshot_status = status
        self._connector_trace = dict(method=self.connector, attempted=False,
                                     budget_ms=CONNECTOR_BUDGET_MS, reason='tracking')
        record, info = super().decide(method, t, state, mask, status)
        self._connector_trace['selected'] = info['prefix_id'] >= CONNECTOR_PREFIX_ID
        info['connector'] = self._connector_trace
        return record, info

    def _prefixes(self, state, t, mask):
        prefixes = list(super()._prefixes(state, t, mask))
        states = self.wait_tracking
        active = [k for k in self._worlds(mask) if self._at_risk(states[k] if states is not None
                                                               else self._snapshot_status)]
        if not active:
            return prefixes
        mode = min(active, key=lambda k: (-float(self.w.weights[k]), k))
        status = states[mode] if states is not None else self._snapshot_status
        deadline = status.deadline if status.deadline is not None else status.first_miss+self.c.recovery_s
        end = min(self.c.episode_s, deadline, t+2.)
        steps = math.floor((end-t)/self.c.dt+1e-8)
        if steps < 2:
            self._connector_trace.update(reason='less_than_two_future_samples', mode=mode,
                                         deadline=deadline)
            return prefixes
        cfg = ConnectorConfig(dt=self.c.dt, vmax=self.d.vmax, amax=self.d.amax,
                              yaw_rate=self.d.yaw_rate, margin=self.c.margin,
                              deadline_s=steps*self.c.dt)
        started = self.clock()
        result = solve_connection(NominalForecast(self.w, t, mode), state, self.connector, cfg,
                                  stop_at=started+CONNECTOR_BUDGET_MS/1000, clock=self.clock)
        self._connector_trace.update(result, attempted=True, reason='searched', mode=mode,
                                     deadline=deadline, horizon_s=cfg.deadline_s)
        if result['witness'] is None:
            return prefixes
        steps = round(self.c.horizon_s/self.c.dt)
        target, _ = self.w.predict(t+np.arange(steps+1)*self.c.dt)
        modes = self._worlds(mask)
        mean_target = np.average(target[:, modes, :2], axis=1, weights=self.w.weights[modes])
        prefix_steps = round(self.c.prefix_s/self.c.dt)
        witness = result['witness']['states']
        batches = []
        for tail_id, brake in ((2000, False), (2001, True)):
            full = extend_recovery(witness, mean_target, self.d, brake=brake)
            prefix = full[:prefix_steps+1]
            candidate = dict(tail_id=tail_id, anchor=full[len(witness)-1, :2].tolist(), full=full)
            if batches and np.array_equal(prefix, batches[0]['states']):
                batches[0]['connector_candidates'].append(candidate)
            else:
                batches.append(dict(states=prefix, connector_candidates=[candidate]))
        self._connector_trace['prefixes_proposed'] = len(batches)
        return prefixes+[(CONNECTOR_PREFIX_ID+i, prefix) for i, prefix in enumerate(batches)]

    @staticmethod
    def _at_risk(status):
        return not status.failed and status.first_miss is not None and (status.lost or status.misses > 0)

    def _coast_prefix_order(self, prefixes, t, mask, status):
        ranked, count = super()._coast_prefix_order(prefixes, t, mask, status)
        connections = [row for row in ranked if row[0] >= CONNECTOR_PREFIX_ID]
        ordinary = [row for row in ranked if row[0] < CONNECTOR_PREFIX_ID]
        return connections+ordinary, count

    def _candidates(self, prefix, t, mask, *, coast_only=False):
        if 'connector_candidates' in prefix:
            return prefix['connector_candidates']
        return super()._candidates(prefix, t, mask, coast_only=coast_only)
