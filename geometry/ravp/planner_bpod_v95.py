"""BPOD expected covariance and detection objectives on the shared V19 Q24 bank."""
from ctypes import CDLL, c_double, c_int
from functools import lru_cache
import math
import os

import numpy as np
from numpy.ctypeslib import ndpointer

from ravp.planner_recovery_resume_v19 import Planner as DensePlanner
from ravp.window_events_v14 import evaluate_events


QUANTIZATION_M = .25
PARAMETERS = dict(
    position_variance_m2=QUANTIZATION_M**2/12.,
    velocity_variance_m2_s2=QUANTIZATION_M**2/12.,
    measurement_variance_m2=QUANTIZATION_M**2/12.,
    target_acceleration_density_m2_s3=.25**2,
    uav_acceleration_density_m2_s3=.10**2,
    uav_yaw_density_rad2_s=math.radians(2.)**2,
    pending_release_s=.3,
)
PAPER = 'https://arxiv.org/html/2306.06363v2'
POINTER = ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')


@lru_cache(maxsize=1)
def load_kernel():
    library = CDLL(os.environ['RAVP_BPOD_V95_LIBRARY'])
    library.bpod_score.argtypes = [POINTER]*6+[c_int]*5+[c_double]*2+[POINTER]*2
    library.bpod_score.restype = None
    library.bpod_geometry.argtypes = [POINTER,c_double,POINTER,POINTER,c_int,POINTER,POINTER,c_int]
    library.bpod_geometry.restype = c_double
    return library


def contiguous(a):
    return np.ascontiguousarray(a, dtype=np.float64)


def forecast_risk(states, target, blockers, static, half, altitude, ages, dt, parameters=None):
    """Return cumulative conditional entropy, expected missed time, and final covariance trace."""
    b, n, _ = states.shape
    k = target.shape[1]
    values = np.empty((b, k, 3))
    v = parameters if parameters is not None else list(PARAMETERS.values())
    load_kernel().bpod_score(contiguous(states), contiguous(target), contiguous(blockers), contiguous(static),
                            contiguous(half), contiguous(ages), b, n, k, len(static), len(half),
                            dt, altitude, contiguous(v), values)
    return values


class Planner(DensePlanner):
    """Use the original dense candidate generator and replace its final objective."""

    belief_cost = 'entropy'

    def decide(self, method, t, state, mask, status):
        self._belief_receipts = []
        record, info = super().decide(method, t, state, mask, status)
        # These fields are diagnostics about the selected reference, excluded from BPOD ranking.
        selected = min(self._belief_receipts, key=lambda r: abs(r['cost']-info['cost'])) if info['cost'] is not None else None
        info.update(objective=f'bpod_{self.belief_cost}', bpod_selected=selected,
                    predicted_failure_probability=selected['nominal_failure'] if selected else None)
        return record, info

    def _evaluate_paths(self, trajectories, t, modes, initial, weights):
        times = t + np.arange(trajectories.shape[1]) * self.c.dt
        admitted = self._admitted(trajectories, times, modes)
        if not np.any(admitted):
            return [None] * len(trajectories)
        last = int(np.searchsorted(times, self.c.episode_s+1.e-8, side='right'))
        states = trajectories[admitted, :last]
        times = times[:last]
        targets,buses = self.w.predict(times)
        targets,buses = targets[:,modes],buses[:,modes]
        ages = [max(0., t-s.first_miss+self.c.dt) if s.first_miss is not None else 0. for s in initial]
        totals = forecast_risk(states,targets,buses,self.w.static,self.w.bus_half,self.w.altitude,ages,self.c.dt)
        entropy = totals[:,:,0] @ weights
        expected_loss = totals[:,:,1] @ weights
        posterior_trace = totals[:,:,2] @ weights
        displacement = np.diff(states[:,:,:2],axis=1)
        velocity_delta = np.diff(states[:,:,2:4],axis=1)
        motion = .01*np.linalg.norm(displacement,axis=2).sum(axis=1)
        motion += .002*(velocity_delta**2).sum(axis=(1,2))/self.c.dt
        cost = (entropy if self.belief_cost == 'entropy' else expected_loss) + motion
        # The original nominal task automaton is logged without participating in this objective.
        detection = self.w.camera(states[:,:,None],targets[None],buses[None])
        events = evaluate_events(detection,times,initial,self.c)
        output = []
        for i, value in enumerate(cost):
            self._belief_receipts.append(dict(cost=float(value), integrated_entropy=float(entropy[i]),
                expected_missed_s=float(expected_loss[i]), final_state_covariance_trace=float(posterior_trace[i]),
                nominal_failure=float(events['failure'][i] @ weights)))
            output.append(dict(cost=float(value), fail=0., recovery=events['first_recovered_at'][i].copy(),
                               deadline_failure=float(events['deadline_failure'][i] @ weights),
                               terminal_unconfirmed=float(events['terminal_unconfirmed'][i] @ weights)))
        selected = iter(output)
        return [next(selected) if valid else None for valid in admitted]


class DetectionPlanner(Planner):
    belief_cost = 'detection'
