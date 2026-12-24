"""Trigger common-gate search for jointly unresolved observation windows."""
from __future__ import annotations

import numpy as np

from ravp.planner_window_margin_v28 import EXPERIMENT_CONTRACT as BASELINE, WORK_QUOTA, Planner as V28Planner
from ravp.window_margin_v28 import gate_spec


EXPERIMENT_CONTRACT = dict(BASELINE, variant='targeted_observation_gate_window_margin_v28',
    trigger='The existing trajectory projects an unconfirmed first loss across every motion sharing the preferred moving-occluder forecast.',
    trial_budget='At most four candidate units for one common approach and up to three continuations.')


class Planner(V28Planner):
    def _search_gate(self, state, t, mask, remaining):
        if (remaining < 4 or self._continuation['attempted'] or self._joint['child_charge']
                or self._joint['options']):
            return None
        modes = self._worlds(mask)
        forecast = self._before_recovery.get('reference_signature', [])
        if len(forecast) != len(modes):
            return None
        dt = self.d.dt
        times = t+np.arange(round((self.c.episode_s-t)/dt)+1)*dt
        target, buses = self.w.predict(times)
        spec = gate_spec(self.w, state, times, modes, target, buses, margin=self.c.margin, vmax=self.d.vmax)
        if spec is None:
            return None
        preferred = spec[1]
        motion_family = [i for i,mode in enumerate(modes) if np.array_equal(buses[:,mode], buses[:,preferred])]
        if len(motion_family) < 2 or not all(forecast[i]['first_unresolved'] for i in motion_family):
            return None
        return super()._search_gate(state, t, mask, 4)
