"""Evaluate the short tracking automaton without per-frame array allocations."""
from __future__ import annotations

import math

import numpy as np

from ravp.window_chain_fast_v22 import EXPERIMENT_CONTRACT as RAY_CONTRACT, Planner as RayPlanner
from ravp.window_events_v14 import _initial_fields, evaluate_events


EXPERIMENT_CONTRACT = dict(RAY_CONTRACT,variant='shared_rays_and_small_batch_tracking_v22',
    timing_trial='Same controller and score, with shared rays and a direct small-candidate/mode tracking recurrence.')


def evaluate_small_batch(detection,times,initial,config):
    if detection.shape[0]*detection.shape[2]>32:
        return evaluate_events(detection,times,initial,config)
    stop = int(np.searchsorted(times,config.episode_s+1e-8,side='right'))
    raw_times = times[:stop].tolist()
    now = [min(t,config.episode_s) for t in raw_times[1:]]
    intervals = [end-begin for begin,end in zip(raw_times,now)]
    fields = [_initial_fields(status,float(times[0])) for status in initial]
    shape = (len(detection),len(fields))
    deadline_failure = np.zeros(shape,dtype=bool)
    terminal = deadline_failure.copy()
    loss = np.zeros(shape)
    first_confirmation = np.full(shape,np.nan)
    ends_task = times[-1]>=config.episode_s-1e-8
    histories = detection[:,:stop].transpose(0,2,1).tolist()
    for row,hypotheses in enumerate(histories):
        for mode,sequence in enumerate(hypotheses):
            misses,seen,lost,failed,first,deadline = fields[mode]
            missing_time = 0.
            confirmed = False
            for time,dt,visible in zip(now,intervals,sequence[1:]):
                if not visible:
                    missing_time += dt
                if failed:
                    continue
                if lost:
                    seen = seen+1 if visible else 0
                    if seen>=config.reid_frames and time<=deadline+1e-8:
                        if not confirmed:
                            first_confirmation[row,mode] = time
                            confirmed = True
                        lost,misses,seen,first,deadline = False,0,0,math.nan,math.nan
                elif visible:
                    misses,first = 0,math.nan
                else:
                    if math.isnan(first):
                        first = time
                    misses += 1
                    if misses>=config.loss_frames:
                        lost,seen,deadline = True,0,first+config.recovery_s
                if time>deadline+1e-8:
                    failed = True
            loss[row,mode] = missing_time
            deadline_failure[row,mode] = failed
            terminal[row,mode] = ends_task and (lost or misses>0)
    return dict(failure=deadline_failure|terminal,deadline_failure=deadline_failure,
                terminal_unconfirmed=terminal,loss_seconds=loss,first_recovered_at=first_confirmation)


class Planner(RayPlanner):
    def _evaluate_paths(self,trajectories,t,modes,initial,weights):
        times = t+np.arange(trajectories.shape[1])*self.c.dt
        admitted = self._admitted(trajectories,times,modes)
        if not admitted.any():
            return [None]*len(trajectories)
        states = trajectories[admitted]
        target,buses = self.w.predict(times)
        detect = self.w.camera(states[:,:,None],target[:,modes][None],buses[:,modes][None])
        events = evaluate_small_batch(detect,times,initial,self.c)
        end = int(np.searchsorted(times,self.c.episode_s+1e-8,side='right'))
        move = np.diff(states[:,:end,:2],axis=1)
        dv = np.diff(states[:,:end,2:4],axis=1)
        motion = .01*np.linalg.norm(move,axis=2).sum(axis=1)+.002*(dv**2).sum(axis=(1,2))/self.c.dt
        failures = events['failure']@weights
        base_costs = events['loss_seconds']@weights+motion
        values = []
        for i,path in enumerate(states):
            recovery = events['first_recovered_at'][i].copy()
            base = dict(cost=float(base_costs[i]),fail=float(failures[i]),recovery=recovery,
                        deadline_failure=float(events['deadline_failure'][i]@weights),
                        terminal_unconfirmed=float(events['terminal_unconfirmed'][i]@weights))
            for item in self._chain_values:
                if not np.array_equal(item['states'],path):
                    continue
                item.update(base_cost=base['cost'],base_fail=base['fail'])
                conditioned = evaluate_small_batch(item['detections'][None],times,initial,self.c)
                displacement = np.diff(path[:end,:2],axis=0)
                velocity = np.diff(path[:end,2:4],axis=0)
                motion_cost = .01*np.linalg.norm(displacement,axis=1).sum()+.002*(velocity**2).sum()/self.c.dt
                base.update(cost=float(conditioned['loss_seconds'][0]@weights+motion_cost-item['credit_s']),
                    fail=float(conditioned['failure'][0]@weights),
                    recovery=conditioned['first_recovered_at'][0],
                    deadline_failure=float(conditioned['deadline_failure'][0]@weights),
                    terminal_unconfirmed=float(conditioned['terminal_unconfirmed'][0]@weights))
                break
            values.append(base)
        admitted_iter = iter(values)
        return [next(admitted_iter) if valid else None for valid in admitted]
