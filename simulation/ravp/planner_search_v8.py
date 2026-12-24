"""V8: window-time guidance versus visibility and family-interleaved search.

Window scores order work. Admission and reported J use the frozen five-point
camera, swept geometry and full six-second visibility/motion objective.
"""
from __future__ import annotations

import hashlib
import math
import time

import numpy as np

from ravp.planner_shift_v6 import Planner as ShiftPlanner
from ravp.planner_v2 import Config, partition
from ravp.flow_candidates_v6 import flow_candidates, track_yaw_batch
from ravp.dynamics_v2 import connect
from ravp.windows_v2 import segment_aabb_intersects

BUDGETS_MS = (25, 50, 100, 200)
METHODS_V8 = ('interleaved_100', 'visibility_100', 'window_100', 'full_nominal')


def method_config(method):
    if method not in METHODS_V8:
        raise ValueError(method)
    if method == 'full_nominal':
        return 'full', None
    search, budget = method.split('_')
    return search, int(budget)


class Planner(ShiftPlanner):
    proxy_range_m = 25.

    def __init__(self, world, cfg=Config(), *, clock=None):
        super().__init__(world, cfg)
        self.clock = clock or time.perf_counter

    def prime_policy(self, method, policy):
        method_config(method)
        return super().prime_policy('closed_nominal', policy)

    def _proxy_windows(self, states, t, group, status):
        """Coarse central-ray windows, used exclusively to order exact work."""
        stride = 2
        ids = np.arange(0, states.shape[1], stride)
        poses = states[:, ids]
        target, bus = self.w.predict(t + ids*self.c.dt)
        worlds = np.flatnonzero([bool(group & (1 << k)) for k in range(6)])
        target, bus = target[:, worlds], bus[:, worlds]
        weight = self.w.weights[worlds]/self.mass[group]
        origin = np.concatenate((poses[:, :, :2],
            np.full(poses.shape[:2]+(1,), self.w.altitude)), axis=2)[:, :, None, :]
        endpoint = target[None]
        rays = endpoint-origin
        cy, sy = np.cos(poses[:, :, None, 4]), np.sin(poses[:, :, None, 4])
        horizontal = cy*rays[..., 0]+sy*rays[..., 1]
        forward = math.cos(-math.pi/6)*horizontal + math.sin(-math.pi/6)*rays[..., 2]
        right = -sy*rays[..., 0]+cy*rays[..., 1]
        up = -math.sin(-math.pi/6)*horizontal + math.cos(-math.pi/6)*rays[..., 2]
        visible = ((forward > 1e-10) & (np.abs(right) <= forward*math.tan(math.radians(50)))
            & (np.abs(up) <= forward*math.tan(math.radians(40)))
            & (np.linalg.norm(rays, axis=-1) <= self.proxy_range_m))
        if len(self.w.static):
            visible &= ~segment_aabb_intersects(origin[..., None, :], endpoint[..., None, :],
                self.w.static[:, 0], self.w.static[:, 1]).any(axis=-1)
        if self.w.bus_half.size:
            visible &= ~segment_aabb_intersects(origin[..., None, :], endpoint[..., None, :],
                bus[None]-self.w.bus_half, bus[None]+self.w.bus_half).any(axis=-1)
        confirm = visible[:, 1:] & visible[:, :-1]
        times = t + ids[1:]*self.c.dt
        misses = ~visible[:, 1:]
        predicted_loss = misses.any(axis=1)
        first_miss_index = misses.argmax(axis=1)
        origin_time = times[first_miss_index]
        if status.lost and status.deadline is not None:
            deadline = np.full_like(origin_time, status.deadline)
            origin_time = np.full_like(origin_time, t-self.c.dt)
            predicted_loss[:] = True
        else:
            deadline = origin_time+self.c.recovery_s
        eligible = (confirm & (times[None, :, None] <= deadline[:, None]+1e-8)
                    & (times[None, :, None] > origin_time[:, None]+1e-8))
        coverage = np.where(predicted_loss, eligible.any(axis=1), True) @ weight
        first = np.where(eligible, times[None, :, None], np.inf).min(axis=1)
        slack = np.where(predicted_loss & np.isfinite(first), deadline-first, 0.) @ weight
        approximate_loss = (~visible[:, 1:]).sum(axis=1)*(stride*self.c.dt) @ weight
        path = np.linalg.norm(np.diff(states[:, :, :2], axis=1), axis=-1).sum(axis=1)
        energy = np.sum(np.diff(states[:, :, 2:4], axis=1)**2, axis=(1, 2))/self.c.dt
        proxy_cost = approximate_loss+.01*path+.002*energy
        if getattr(self, '_search_mode', 'window') == 'visibility':
            return proxy_cost, visible[:, 1:].mean(axis=1) @ weight, np.zeros(len(states)), 0
        # When already lost, a deadline-capable observation comes first.
        priority = proxy_cost + (1.-coverage)*self.c.horizon_s
        interval_count = int(eligible[:, 0].sum() + (eligible[:, 1:] & ~eligible[:, :-1]).sum())
        return priority, coverage, slack, interval_count

    def _coast_prefix_order(self, prefixes, t, mask, status):
        """One batched reachable coast projection for ordering initial actions."""
        steps = int(round((self.c.horizon_s-self.c.prefix_s)/self.c.dt))
        tau = np.arange(steps+1)*self.c.dt
        ends = np.asarray([p['states'][-1] for _, p in prefixes])
        tails = np.repeat(ends[:, None], steps+1, axis=1)
        tails[:, :, :2] += ends[:, None, 2:4]*tau[None, :, None]
        target, _ = self.w.predict(t+self.c.prefix_s+tau)
        weight = self.w.weights*np.array([bool(mask & (1 << k)) for k in range(6)])
        mean = np.average(target[:, :, :2], axis=1, weights=weight)
        track_yaw_batch(tails, mean, self.d)
        states = np.asarray([np.vstack((p['states'], tail[1:]))
                             for (_, p), tail in zip(prefixes, tails)])
        score, _, slack, intervals = self._proxy_windows(states, t, mask, status)
        order = sorted(range(len(prefixes)), key=lambda j: (score[j], -slack[j], prefixes[j][0]))
        return [prefixes[j] for j in order], intervals

    @staticmethod
    def _interleaved_candidates(candidates):
        """Alternate motion families; cycle directions before phase duration.

        This ordering uses motion identities only, with no future visibility,
        target-path, window or candidate-score information.
        """
        rest = sorted((c for c in candidates if c['tail_id'] < 1000), key=lambda c:c['tail_id'])
        flow = sorted((c for c in candidates if c['tail_id'] >= 1000), key=lambda c:
            (-1, -1) if c['tail_id'] == 1000 else
            ((c['tail_id']-1001) % 4, (c['tail_id']-1001) // 4))
        result = []
        for i in range(max(len(rest), len(flow))):
            if i < len(flow): result.append(flow[i])
            if i < len(rest): result.append(rest[i])
        return result

    def decide(self, method, t, state, mask, status):
        search, budget = method_config(method)
        self._search_mode = search
        if search == 'full':
            record, info = super().decide('closed_nominal', t, state, mask, status)
            info.update(search_mode='full', budget_ms=None, budget_overrun_ms=None,
                search_elapsed_ms=info['wall_ms'], stop_reason='exhaustive',
                completed_candidate_ids=None, search_completed_candidates=info['evaluated_trajectories'],
                initial_cost=info.get('incumbent_cost'), initial_strategy_available=info.get('incumbent_cost') is not None,
                first_complete_policy_ms=None)
            return record, info

        begun = self.clock()
        end = begun + budget/1000.
        # Leave output construction and a final small atomic operation room.
        reserve = max(.002, budget*.00006)
        phase = dict(ranking_ms=0., seed_validation_ms=0., candidate_generation_ms=0.,
                     exact_evaluation_ms=0., finalization_ms=0.)
        recent = dict(generation=.004, evaluation=.003, ranking=.002)
        def room(kind):
            return self.clock()+max(.001, 1.25*recent[kind])+reserve < end
        self._decision_mask = int(mask)
        self.w.clear_prediction_cache(); self.windows_cache.clear()
        self.counts['queries'] += 1
        old_arrivals = self.counts['arrival_bound_candidates']
        old_connections = self.counts['constructed_connections']
        retained = self.memory.select(t, state, mask)
        input_nominal_mask = self.nominal_branch_mask
        discard = self.memory.discard_reason
        prefixes = [(pid, record) for pid, record in self._prefixes(state, t, mask)]
        for _, prefix in prefixes:
            prefix['prefix_kind'] = 'constant_acceleration'
        if retained is not None:
            prefixes.append((100, self._memory_prefix(retained, 'nominal')))
        prefix_steps = int(round(self.c.prefix_s/self.c.dt))
        completed, evaluated, plans = [], {}, []
        window_intervals = 0
        generated = 0
        best = None
        first_complete = None
        incumbent_cost = None
        initial_cost = None

        def evaluate(prefix_id, group, candidate):
            identity = candidate.get('candidate_key', candidate['tail_id'])
            key = f'p{prefix_id}:g{group}:t{identity}'
            if key in evaluated:
                return evaluated[key]
            started = self.clock()
            self._evaluation_groups = [group]
            ev = self._evaluate(candidate['full'][None], t, status)
            self._evaluation_groups = None
            alive = np.array([bool(group & (1 << k)) for k in range(6)])
            admitted = bool(np.all(ev['safe'][0, alive]))
            cost = float(np.sum(ev['long'][0]*self.w.weights*alive)/self.mass[group])
            success = float(np.sum(ev['success'][0]*self.w.weights*alive)/self.mass[group])
            result = dict(candidate, admitted=admitted, cost=cost, success=success)
            evaluated[key] = result; completed.append(key)
            elapsed = self.clock()-started
            recent['evaluation'] = max(elapsed, .0005)
            phase['exact_evaluation_ms'] += elapsed*1000
            return result

        def row_for(plan):
            if any(group not in plan['best'] for group in plan['groups']):
                return None
            tails = [dict(plan['best'][g], mask=g) for g in plan['groups']]
            value = sum(z['cost']*self.mass[z['mask']]/self.mass[mask] for z in tails)
            return dict(value=float(value), plan=plan, tails=tails, incumbent=False)

        def consider(row):
            nonlocal best, first_complete
            if row is None:
                return
            if first_complete is None:
                first_complete = (self.clock()-begun)*1000
            if best is None or row['value'] < best['value']-1e-9 or (
                    abs(row['value']-best['value']) <= 1e-9 and
                    (not row['incumbent'], row['plan']['prefix_id']) <
                    (not best['incumbent'], best['plan']['prefix_id'])):
                best = row

        def make_plan(pid, prefix):
            tokens, _, _ = self.w.observation_tokens(prefix['states'][1:],
                t+np.arange(1, prefix_steps+1)*self.c.dt)
            return dict(prefix_id=pid, prefix=prefix, tokens=tokens,
                        groups=partition(tokens, mask), best={}, queues={})

        mandatory = self.clock()
        if retained is not None:
            plan = make_plan(100, self._memory_prefix(retained, 'nominal'))
            full = self._padded_states(retained['states'], t, mask)
            candidate = dict(tail_id=retained['tail_id'], candidate_key='seed'+str(retained['tail_id']), anchor=retained['anchor'],
                duration=max(0., retained['origin_end_t']-t-self.c.prefix_s),
                tail_kind='retained_seed', states=full[prefix_steps:], full=full,
                arrival_time=retained['origin_end_t'])
            checked = evaluate(100, mask, candidate)
            if checked['admitted']:
                incumbent_cost = checked['cost']
                # Conditional costs are recomputed on the same physical curve.
                group_tails = []
                for g in plan['groups']:
                    ids = np.array([bool(g & (1 << k)) for k in range(6)])
                    # Re-evaluate only if observations actually distinguish worlds.
                    z = checked if g == mask else evaluate(100, g, candidate)
                    group_tails.append(dict(z, mask=g))
                consider(dict(value=incumbent_cost, plan=plan, tails=group_tails, incumbent=True))
        # A short admitted prefix is always available even if no six-second
        # continuation has yet completed evaluation.
        prefix_validation_started = self.clock()
        self._evaluation_groups = [mask]*len(prefixes)
        prefix_check = self._evaluate(np.asarray([p['states'] for _, p in prefixes]), t, status)
        self._evaluation_groups = None
        prefix_validation_ms = (self.clock()-prefix_validation_started)*1000
        alive = np.array([bool(mask & (1 << k)) for k in range(6)])
        safe_ids = [j for j in range(len(prefixes)) if np.all(prefix_check['safe'][j, alive])]
        if not safe_ids:
            raise RuntimeError('No admitted executable prefix')
        fallback_pid, fallback_prefix = prefixes[safe_ids[0]]
        fallback_plan = make_plan(fallback_pid, fallback_prefix)
        if best is None:
            for g in fallback_plan['groups']:
                flow = flow_candidates(fallback_prefix['states'][-1], t+self.c.prefix_s, g,
                    self.w, self.c.horizon_s-self.c.prefix_s, self.d, durations=())
                record = flow[0]
                candidate = dict(tail_id=1000, anchor=record['anchor'], duration=record['duration'],
                    tail_kind='coast_only', states=record['states'],
                    full=np.vstack((fallback_prefix['states'], record['states'][1:])),
                    arrival_time=t+self.c.horizon_s)
                z = evaluate(fallback_pid, g, candidate)
                if z['admitted']:
                    fallback_plan['best'][g] = z
            consider(row_for(fallback_plan))
        initial_cost = None if best is None else best['value']
        phase['seed_validation_ms'] = (self.clock()-mandatory)*1000

        ordering = self.clock()
        safe_prefixes = [prefixes[j] for j in safe_ids]
        if search in ('window', 'visibility') and room('ranking'):
            safe_prefixes, count = self._coast_prefix_order(safe_prefixes, t, mask, status)
            window_intervals += count
        phase['ranking_ms'] += (self.clock()-ordering)*1000
        stop = 'exhaustive'
        for pid, prefix in safe_prefixes:
            if not room('generation'):
                stop = 'budget_before_generation'; break
            started = self.clock()
            rank_before = phase['ranking_ms']
            plan = make_plan(pid, prefix)
            for g in plan['groups']:
                candidates = []
                remaining = self.c.horizon_s-self.c.prefix_s
                for rec in flow_candidates(prefix['states'][-1], t+self.c.prefix_s, g,
                                            self.w, remaining, self.d):
                    candidates.append(dict(tail_id=1000+rec['flow_id'], anchor=rec['anchor'],
                        duration=rec['duration'], tail_kind=rec['label'], states=rec['states'],
                        full=np.vstack((prefix['states'], rec['states'][1:])),
                        arrival_time=t+self.c.horizon_s))
                anchors, records = self._goal_records(prefix['states'][-1], t+self.c.prefix_s, g, remaining)
                for j, spec in enumerate(records):
                    if spec is None:
                        continue
                    record = connect(prefix['states'][-1], anchors[j], spec['goal_yaw'], spec['duration'], self.d)
                    self.counts['constructed_connections'] += 1
                    if not record['valid']:
                        continue
                    tail = self._hold(record, t+self.c.prefix_s, g, remaining)
                    candidates.append(dict(tail_id=j, anchor=anchors[j].tolist(), duration=spec['duration'],
                        tail_kind='rest_hermite', states=tail, full=np.vstack((prefix['states'], tail[1:])),
                        arrival_time=t+self.c.prefix_s+spec['duration']))
                generated += len(candidates)
                if search in ('window', 'visibility'):
                    rank_start = self.clock()
                    score, coverage, slack, count = self._proxy_windows(
                        np.asarray([c['full'] for c in candidates]), t, g, status)
                    window_intervals += count
                    order = sorted(range(len(candidates)), key=lambda j:
                        (score[j], -coverage[j], -slack[j], candidates[j]['tail_id']))
                    for j, candidate in enumerate(candidates):
                        candidate.update(proxy_priority=float(score[j]),
                            proxy_window_coverage=float(coverage[j]), proxy_window_slack_s=float(slack[j]))
                    candidates = [candidates[j] for j in order]
                    phase['ranking_ms'] += (self.clock()-rank_start)*1000
                else:
                    candidates = self._interleaved_candidates(candidates)
                plan['queues'][g] = candidates
            elapsed = self.clock()-started
            phase['candidate_generation_ms'] += elapsed*1000-(phase['ranking_ms']-rank_before)
            recent['generation'] = max(elapsed, .001)
            plans.append(plan)
            # Complete a policy before spending work improving one branch.
            for g in plan['groups']:
                queue = plan['queues'][g]
                while queue and room('evaluation'):
                    z = evaluate(pid, g, queue.pop(0))
                    if z['admitted']:
                        plan['best'][g] = z; break
            consider(row_for(plan))
            if not room('evaluation'):
                stop = 'budget_after_initial_layer'; break

        # Refine every observation group. A completed policy is available at
        # each interruption, independently of which branch is evaluated next.
        while room('evaluation'):
            worked = False
            for plan in plans:
                for g in plan['groups']:
                    if not room('evaluation'):
                        stop = 'budget_during_refinement'; break
                    queue = plan['queues'][g]
                    if not queue:
                        continue
                    worked = True
                    z = evaluate(plan['prefix_id'], g, queue.pop(0))
                    previous = plan['best'].get(g)
                    if z['admitted'] and (previous is None or (z['cost'], z['tail_id']) <
                                          (previous['cost'], previous['tail_id'])):
                        plan['best'][g] = z
                    consider(row_for(plan))
            if not worked:
                break
        if any(queue for plan in plans for queue in plan['queues'].values()):
            stop = 'budget_during_refinement'
        return self._finish_budget(method, t, mask, status, begun, budget, search, best,
            fallback_plan, retained, input_nominal_mask, discard, initial_cost,
            first_complete, incumbent_cost, prefixes, completed, generated, phase,
            stop, window_intervals, old_arrivals, old_connections, prefix_validation_ms)

    def _finish_budget(self, method, t, mask, status, begun, budget, search, best,
            fallback_plan, retained, input_nominal_mask, discard, initial_cost,
            first_complete, incumbent_cost, prefixes, completed, generated, phase,
            stop, window_intervals, old_arrivals, old_connections, prefix_validation_ms):
        started = self.clock()
        if best is None:
            best = dict(value=1e6, plan=fallback_plan, tails=[], incumbent=False)
        plan = best['plan']; prefix = plan['prefix']; kept = best['incumbent']
        policy = None
        tails = []
        for z in best['tails']:
            tails.append(dict(mask=z['mask'], tail_id=z['tail_id'], anchor=z['anchor'],
                arrival_s=z['duration'], arrival_time=z['arrival_time'], cost=z['cost'],
                tail_kind=z['tail_kind'], arrival_semantics='profile_end' if z['tail_id'] >= 1000 else 'rest_goal_arrival',
                predicted_windows=[], success=z['success'], states=z['states']))
            for key in ('proxy_priority', 'proxy_window_coverage', 'proxy_window_slack_s'):
                if key in z:
                    tails[-1][key] = z[key]
        if tails:
            policy = dict(creation_t=t, start_t=t+self.c.prefix_s, end_t=t+self.c.horizon_s,
                root_mask=int(mask), source_deadline=status.deadline, prefix_id=plan['prefix_id'],
                prefix_states=prefix['states'], branches=[dict(mask=z['mask'], states=z['states'],
                    tail_id=z['tail_id'], anchor=z['anchor'], cost=z['cost']) for z in tails])
        stored = dict(installed_policy=None, stored_seed=None)
        if policy is not None and not kept:
            stored = self._store_policy('closed_nominal', policy)
        target_only = [tuple((z[0], z[1], None) for z in h) for h in plan['tokens']]
        tail_records = [{k:v for k,v in z.items() if k != 'states'} for z in tails]
        phase['finalization_ms'] = (self.clock()-started)*1000
        elapsed = (self.clock()-begun)*1000
        return prefix, dict(library_revision='search_generalization_v8', library_mode='closed', memory_mode='nominal',
            search_mode=search, budget_ms=budget, search_elapsed_ms=elapsed, wall_ms=elapsed,
            budget_overrun_ms=max(0., elapsed-budget), stop_reason=stop,
            completed_candidate_ids=completed, search_completed_candidates=len(completed),
            generated_candidates=generated, initial_cost=initial_cost,
            initial_strategy_available=initial_cost is not None, first_complete_policy_ms=first_complete,
            prefix_id=plan['prefix_id'], cost=best['value'], observation_partition=plan['groups'],
            tails=tail_records, selected_tail_records=tail_records,
            target_only_partition=partition(target_only, mask),
            bus_refines_observation=len(plan['groups']) > len(partition(target_only, mask)),
            per_mode_observation_hash=[hashlib.sha256(repr(z).encode()).hexdigest() for z in plan['tokens']],
            cache_hit=False, fallback=best['value'] >= 1e6,
            evaluated_trajectories=len(completed), candidate_prefixes=len(prefixes),
            prefix_validation_ms=prefix_validation_ms, prefix_validation_count=len(prefixes),
            window_intervals_considered=window_intervals,
            constructed_connections=self.counts['constructed_connections']-old_connections,
            arrival_bound_candidates=self.counts['arrival_bound_candidates']-old_arrivals,
            retention_available=retained is not None, retention_kept=kept,
            incumbent_cost=incumbent_cost, installed_policy=None, stored_seed=stored.get('stored_seed'),
            evaluated_policy=policy, retention_discard_reason=discard,
            nominal_branch_mask=self.nominal_branch_mask,
            nominal_branch_probability=self.nominal_branch_probability,
            stored_branch_fraction=self.nominal_branch_probability,
            seed_belief_mismatch=bool(retained is not None and input_nominal_mask is not None and
                                      mask & input_nominal_mask != mask),
            seed_source_nominal_branch_mask=input_nominal_mask,
            evaluated_worlds=int(mask).bit_count(), prediction_cache_hits=self.w.cache_hits,
            prediction_evaluations=self.w.prediction_calls,
            **phase, **self._prefix_info(prefix))
