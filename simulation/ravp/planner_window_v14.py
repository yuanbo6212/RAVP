"""Finite-budget search over nominal trajectories with exact task clocks."""
from __future__ import annotations

import time

import numpy as np

from ravp.dynamics_v2 import connect
from ravp.flow_candidates_v6 import flow_candidates
from ravp.planner_search_v8 import Planner as SearchPlanner
from ravp.planner_v2 import Config
from ravp.window_events_v14 import evaluate_events
from ravp.windows_v2 import safe_segments


class Planner(SearchPlanner):
    def __init__(self, world, cfg=Config(), *, objective='timed',
                 propagate_wait=False, protect_window=False, clock=None):
        super().__init__(world, cfg, clock=clock or time.perf_counter)
        if objective not in ('timed', 'loss'):
            raise ValueError('Unrecognized objective')
        self.objective = objective
        self.propagate_wait = propagate_wait
        self.protect_window = protect_window
        self.wait_tracking = None

    def reset_episode(self):
        super().reset_episode()
        self.wait_tracking = None

    def search_cutoff(self, elapsed_origin):
        return elapsed_origin + .092

    def _worlds(self, mask):
        return [mode for mode in range(len(self.w.weights)) if mask & (1 << mode)]

    def _admitted(self, trajectories, times, modes):
        _, buses = self.w.predict(times)
        inflation = (self.d.amax + self.w.bus_amax) * self.c.dt**2 / 8
        safe = safe_segments(trajectories[:, None], buses[:, modes].transpose(1, 0, 2, 3)[None],
            self.w.static, self.w.bus_half, altitude=self.w.altitude, margin=self.c.margin+inflation)
        return np.all(safe, axis=1)

    def _evaluate_paths(self, trajectories, t, modes, initial, weights):
        times = t + np.arange(trajectories.shape[1]) * self.c.dt
        admitted = self._admitted(trajectories, times, modes)
        if not np.any(admitted):
            return [None] * len(trajectories)
        states = trajectories[admitted]
        target, buses = self.w.predict(times)
        detection = self.w.camera(states[:, :, None], target[:, modes][None], buses[:, modes][None])
        events = evaluate_events(detection, times, initial, self.c)
        last = int(np.searchsorted(times, self.c.episode_s + 1e-8, side='right'))
        motion_states = states if self.objective == 'loss' else states[:, :last]
        displacement = np.diff(motion_states[:, :, :2], axis=1)
        velocity_delta = np.diff(motion_states[:, :, 2:4], axis=1)
        motion = .01*np.linalg.norm(displacement, axis=2).sum(axis=1)
        motion += .002*(velocity_delta**2).sum(axis=(1, 2))/self.c.dt
        loss = ((~detection[:, 1:]).sum(axis=1)*self.c.dt if self.objective == 'loss'
                else events['loss_seconds'])
        failure = events['failure'] @ weights
        costs = loss @ weights + motion
        output = iter(dict(cost=float(costs[i]), fail=float(failure[i]),
            recovery=events['first_recovered_at'][i].copy(),
            deadline_failure=float(events['deadline_failure'][i] @ weights),
            terminal_unconfirmed=float(events['terminal_unconfirmed'][i] @ weights))
            for i in range(len(states)))
        return [next(output) if valid else None for valid in admitted]

    def _candidates(self, prefix, t, mask, *, coast_only=False):
        start = t+self.c.prefix_s
        remaining = self.c.horizon_s-self.c.prefix_s
        state = prefix['states'][-1]
        kwargs = {'durations': ()} if coast_only else {}
        candidates = [dict(tail_id=1000+row['flow_id'], anchor=row['anchor'],
            full=np.vstack((prefix['states'], row['states'][1:])))
            for row in flow_candidates(state, start, mask, self.w, remaining, self.d, **kwargs)]
        if coast_only:
            return candidates
        anchors, specs = self._goal_records(state, start, mask, remaining)
        for index, spec in enumerate(specs):
            if spec is None:
                continue
            row = connect(state, anchors[index], spec['goal_yaw'], spec['duration'], self.d)
            self.counts['constructed_connections'] += 1
            if row['valid']:
                tail = self._hold(row, start, mask, remaining)
                candidates.append(dict(tail_id=index, anchor=anchors[index].tolist(),
                    full=np.vstack((prefix['states'], tail[1:]))))
        return candidates

    def decide(self, method, t, state, mask, status):
        if method not in ('window_100', 'visibility_100'):
            raise ValueError('V14 compares window and visibility ordering at 100 ms')
        if t > self.c.episode_s + 1e-8:
            raise RuntimeError('Reserved command release is after the task endpoint')
        self._search_mode = method.split('_', 1)[0]
        begun = self.clock()
        cutoff = self.search_cutoff(begun)
        modes = self._worlds(mask)
        weights = self.w.weights[modes]/self.mass[mask]
        initial = ([self.wait_tracking[k] for k in modes] if self.wait_tracking is not None
                   and self.propagate_wait else [status]*len(modes))
        self.w.clear_prediction_cache()
        self.windows_cache.clear()
        self.counts['queries'] += 1
        prefix_steps = round(self.c.prefix_s/self.c.dt)
        prefixes = dict(self._prefixes(state, t, mask))
        seed = self.memory.select(t, state, mask)
        if seed is not None:
            prefixes[100] = self._memory_prefix(seed, 'nominal')
        if not prefixes:
            raise RuntimeError('No executable prefix')
        prefix_times = t + np.arange(prefix_steps+1)*self.c.dt
        safe = self._admitted(np.asarray([p['states'] for p in prefixes.values()]), prefix_times, modes)
        admitted = {pid: prefix for (pid, prefix), valid in zip(prefixes.items(), safe) if valid}
        if not admitted:
            raise RuntimeError('No admitted executable prefix')
        fallback_id = 100 if 100 in admitted else next(iter(admitted))
        best = None
        best_key = None
        protected = np.zeros(len(modes), dtype=bool)
        commitment = np.full(len(modes), np.nan)
        rejected = 0
        evaluated = 0
        generated = 0
        intervals = 0

        def consider(pid, candidates, *, incumbent=False):
            nonlocal best, best_key, rejected, evaluated
            if not candidates:
                return
            values = self._evaluate_paths(np.asarray([c['full'] for c in candidates]), t, modes, initial, weights)
            evaluated += len(values)
            for candidate, value in zip(candidates, values):
                if value is None:
                    continue
                if incumbent and self.protect_window:
                    commitment[:] = value['recovery']
                    protected[:] = np.asarray([s.lost and not s.failed for s in initial]) & np.isfinite(commitment)
                if np.any(protected & (~np.isfinite(value['recovery']) | (value['recovery'] > commitment+1e-8))):
                    rejected += 1
                    continue
                key = (round(value['fail'], 12) if self.objective == 'timed' else 0.,
                       round(value['cost'], 9), not incumbent, pid, candidate['tail_id'])
                if best_key is None or key < best_key:
                    best, best_key = (pid, candidate, value, incumbent), key

        if 100 in admitted:
            full = self._padded_states(seed['states'], t, mask)
            consider(100, [dict(tail_id=seed['tail_id'], anchor=seed['anchor'], full=full)], incumbent=True)
        if best is None:
            consider(fallback_id, self._candidates(admitted[fallback_id], t, mask, coast_only=True))

        # Coarse window and visibility ranks share the same geometrical proxy.
        queues = []
        if self.clock() < cutoff-.004:
            ranked, intervals = self._coast_prefix_order(list(admitted.items()), t, mask, status)
            generation_time = .003
            for pid, prefix in ranked:
                if self.clock()+max(.002, 1.2*generation_time) >= cutoff:
                    break
                start = self.clock()
                candidates = self._candidates(prefix, t, mask)
                generated += len(candidates)
                score, coverage, slack, count = self._proxy_windows(
                    np.asarray([c['full'] for c in candidates]), t, mask, status)
                intervals += count
                order = sorted(range(len(candidates)), key=lambda i:
                    (score[i], -coverage[i], -slack[i], candidates[i]['tail_id']))
                ordered = [candidates[i] for i in order]
                generation_time = self.clock()-start
                if self.clock() < cutoff:
                    consider(pid, ordered[:3])
                    queues.append((pid, ordered[3:]))

        # Small batches avoid spending the remaining budget on one prefix.
        start_index = 0
        chunk = 4
        trial_time = .002
        while any(start_index < len(rows) for _, rows in queues):
            if self.clock()+max(.001, 1.3*trial_time) >= cutoff:
                break
            for pid, rows in queues:
                if self.clock()+max(.001, 1.3*trial_time) >= cutoff:
                    break
                if start_index < len(rows):
                    start = self.clock()
                    consider(pid, rows[start_index:start_index+chunk])
                    trial_time = self.clock()-start
            start_index += chunk

        policy = None
        recovery = {}
        if best is None:
            pid, value, incumbent = fallback_id, None, False
        else:
            pid, candidate, value, incumbent = best
            recovery = {str(k): float(at) if np.isfinite(at) else None
                        for k, at in zip(modes, value['recovery'])}
            policy = dict(creation_t=t, start_t=t+self.c.prefix_s, end_t=t+self.c.horizon_s,
                root_mask=mask, source_deadline=status.deadline, prefix_id=pid,
                branches=[dict(mask=mask, states=candidate['full'][prefix_steps:],
                               tail_id=candidate['tail_id'], anchor=candidate['anchor'])])
        elapsed = (self.clock()-begun)*1000
        return admitted[pid], dict(objective=self.objective, search_mode=self._search_mode,
            budget_ms=100, wall_ms=elapsed, prefix_id=pid, evaluated_policy=policy,
            fallback=best is None, retention_available=seed is not None, retention_kept=incumbent,
            retention_discard_reason=self.memory.discard_reason, generated_candidates=generated,
            search_completed_candidates=evaluated, window_intervals_considered=intervals,
            protected_modes=[k for k, keep in zip(modes, protected) if keep],
            protected_recovery_times={str(k):float(at) for k, keep, at in zip(modes, protected, commitment) if keep},
            protection_rejections=rejected, predicted_recovery_times=recovery,
            predicted_failure_probability=None if value is None else value['fail'],
            predicted_deadline_failure_probability=None if value is None else value['deadline_failure'],
            predicted_terminal_unconfirmed_probability=None if value is None else value['terminal_unconfirmed'],
            cost=None if value is None else value['cost'])
