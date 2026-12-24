"""Preserve the common observation gate and shorten delayed branch continuations."""
from __future__ import annotations

import numpy as np

from ravp.bridged_windows_v27 import staged_paths
from ravp.joint_trunk_v24 import first_status
from ravp.planner_branch_translation_v23 import BRANCH_PREFIX, BRANCH_TAIL
from ravp.planner_bridged_windows_v27 import EXPERIMENT_CONTRACT as BASELINE, WORK_QUOTA, Planner as V27Planner
from ravp.window_margin_v28 import child_spec, gate_spec
from ravp.windows_v2 import safe_segments


PREFIX = 298
TAIL = 2980
CHILD_PROFILE = 'window_margin_child'
FIRST_DELAY_CAP = 2.6
EXPERIMENT_CONTRACT = dict(BASELINE, variant='observation_gate_window_margin_v28',
    mechanism='Adjust common position and speed around a forecast fork and re-time the continuation after observation.',
    budget='Each independently constructed common trajectory or continuation consumes one Q24 unit.')


class Planner(V27Planner):
    def decide(self, method, t, state, mask, status):
        trace = self._margin_trace = dict(charge=0, attempts=[], selected=False, retained=False)
        record, info = super().decide(method, t, state, mask, status)
        option = self._joint_current
        if option is not None and option.get('window_margin'):
            root = option['tail_id'] == TAIL
            retained = info['joint_trunk']['retained']
            trace.update(selected=root and not retained, retained=root and retained,
                         child_selected=not root and not retained, child_retained=not root and retained)
            offset = round((t-option['start_t'])/self.d.dt)
            head = round(self.c.prefix_s/self.d.dt)
            suffix = option['states'][offset:]
            policy = info['evaluated_policy']
            branch = policy['branches'][0]
            if len(suffix) > head+len(branch['states']):
                branch['states'] = suffix[head:]
                policy['end_t'] = t+(len(suffix)-1)*self.d.dt
        ledger = info['candidate_work']
        ledger['window_margin_charge'] = trace['charge']
        ledger['total'] += trace['charge']
        info['window_margin'] = trace
        return record, info

    def _coast_prefix_order(self, prefixes, t, mask, status):
        order, intervals = super()._coast_prefix_order(prefixes, t, mask, status)
        priority = self._margin_trace.get('priority_prefix')
        if priority is not None:
            order.sort(key=lambda row: row[0] != priority)
        return order, intervals

    def _credit_retained(self, state, t, mask):
        super()._credit_retained(state, t, mask)
        option = self._joint_current
        if option is None or not option.get('window_margin') or 'retained_from_t' not in self._joint:
            return
        seed = self.memory.select(t, state, mask)
        exact = self._padded_states(seed['states'], t, mask)
        slot = self._chain_values[-1]
        if np.allclose(exact, slot['states'], atol=1e-6, rtol=0.):
            slot['states'] = exact

    def _prefixes(self, state, t, mask):
        prefixes = super()._prefixes(state, t, mask)
        child = self._translation.get('matching_child')
        if child is not None and child['profile'] == CHILD_PROFILE:
            modes = self._worlds(mask)
            path = child['states']
            target, bus = self.w.predict(t+np.arange(len(path))*self.d.dt)
            seen = self.w.camera(path[:, None], target[:, modes], bus[:, modes])
            option = self._option(path, seen, [], modes, modes[0], child['corner'], t, BRANCH_PREFIX, BRANCH_TAIL)
            self._joint['options'].append(option)
            self._joint_value(option, t, mask, state)
            self._margin_trace['priority_prefix'] = BRANCH_PREFIX
            return prefixes
        if abs(t-1.1) > 1e-8 or mask.bit_count() < 3 or self._joint_current is not None:
            return prefixes
        if any(self._keeps_windows(option['outcomes']) for option in self._joint['options']):
            return prefixes
        remaining = self.work_quota - 9*int(self._continuation['attempted']) - 2
        if remaining < 2:
            return prefixes
        option = self._search_gate(state, t, mask, remaining)
        if option is None:
            return prefixes
        self._joint['options'].append(option)
        path = self._joint_value(option, t, mask, state)
        self._chain.update(corner=option['corner'], yaw_forecast_mode=option['preferred'])
        self._margin_trace.update(feasible=True, priority_prefix=PREFIX)
        head = round(self.c.prefix_s/self.d.dt)
        return prefixes+[(PREFIX, dict(states=path[:head+1], connector_candidates=[
            dict(tail_id=TAIL, full=path, anchor=path[-1,:2].tolist())]))]

    def _charge_margin(self, **attempt):
        self._margin_trace['charge'] += 1
        self._margin_trace['attempts'].append(attempt)
        self.work_quota -= 1
        return attempt

    def _search_gate(self, state, t, mask, remaining):
        dt = self.d.dt
        end = round((self.c.episode_s-t)/dt)+1
        horizon = round(self.c.horizon_s/dt)+1
        if end < horizon:
            return None
        times = t+np.arange(end)*dt
        modes = self._worlds(mask)
        targets, buses = self.w.predict(times)
        spec = gate_spec(self.w, state, times, modes, targets, buses, margin=self.c.margin, vmax=self.d.vmax)
        if spec is None:
            return None
        corner, preferred, route, normal, switches, intents = spec
        initial = [self.wait_tracking[m] for m in modes]
        trunk = staged_paths(state, targets[:,preferred,:2], self.d, switches, [intents])[0]
        self._margin_trace.update(kind='observation_gate', mask=int(mask), preferred=int(preferred),
                                  root_switches=tuple(map(int,switches)))
        receipt = self._charge_margin(kind='trunk')
        tokens, detected, _ = self.w.observation_tokens(trunk, times)
        detections = detected[:,modes].copy()
        primary_col = modes.index(preferred)
        primary = first_status(detections[:,primary_col], times, initial[primary_col], self.c)
        receipt['primary'] = primary
        if not self._keeps_windows([primary]):
            return None
        paths = np.repeat(trunk[:,None,:], len(modes), axis=1)
        children = []
        dispatched = set()
        cycle = round((self.c.prefix_s+.3)/dt)
        wait = round(.3/dt)
        for release in range(cycle, end-2, cycle):
            request = release-wait
            histories = {}
            for mode in modes:
                histories.setdefault(tokens[mode][:request+1], []).append(mode)
            for group in histories.values():
                if preferred in group or dispatched.intersection(group):
                    continue
                cols = [modes.index(m) for m in group]
                status = [first_status(detections[:,col], times, initial[col], self.c) for col in cols]
                if self._keeps_windows(status):
                    continue
                specs = child_spec(targets, times, group, preferred, release, route, normal, vmax=self.d.vmax)
                for phase, velocities in specs:
                    if self._margin_trace['charge'] >= remaining:
                        break
                    found = self._check_child(trunk, detections, times, group, cols, release,
                                              initial, phase, velocities, horizon)
                    if found is not None:
                        states, seen = found
                        detections[release+1:,cols] = seen[1:]
                        paths[release:,cols] = states[:end-release,None,:]
                        children.append(dict(release_step=release, request_step=request,
                            release_t=float(times[release]), request_t=float(times[request]),
                            mask=sum(1<<m for m in group), modes=list(group), root_mask=int(mask),
                            preferred=int(preferred), side_axis=corner[1], side_sign=corner[3],
                            profile=CHILD_PROFILE, corner=corner, states=states, first_failure_mass=0.))
                        dispatched.update(group)
                        break
        outcomes = [first_status(detections[:,i], times, task, self.c) for i,task in enumerate(initial)]
        self._margin_trace['outcomes'] = outcomes
        if not children or not self._keeps_windows(outcomes):
            return None
        inflation = (self.d.amax+self.w.bus_amax)*dt**2/8
        if not safe_segments(paths.transpose(1,0,2), buses[:,modes].transpose(1,0,2,3), self.w.static,
                             self.w.bus_half, altitude=self.w.altitude, margin=self.c.margin+inflation).all():
            return None
        option = self._option(trunk, detections, children, modes, preferred, corner, t, PREFIX, TAIL)
        option['outcomes'] = outcomes
        return option

    def _check_child(self, trunk, detections, times, group, cols, release, initial, phase, velocities, horizon):
        dt = self.d.dt
        end = len(times)-release
        clock = times[release]+np.arange(max(horizon,end))*dt
        target,bus = self.w.predict(clock)
        aim = np.average(target[:,group,:2], axis=1, weights=self.w.weights[group])
        child = staged_paths(trunk[release], aim, self.d, phase, [velocities], brake_after=end-1)[0]
        receipt = self._charge_margin(kind='child', release_t=float(times[release]), modes=list(group),
                                      safe=bool(self._admitted(child[None],clock,group)[0]))
        if not receipt['safe']:
            return None
        seen = self.w.camera(child[:end,None], target[:end,group], bus[:end,group])
        joined = np.vstack((detections[:release+1,cols], seen[1:]))
        outcomes = [first_status(joined[:,i], times, initial[col], self.c) for i,col in enumerate(cols)]
        receipt['outcomes'] = outcomes
        return (child,seen) if self._keeps_windows(outcomes) else None

    @staticmethod
    def _option(path, detection, children, modes, preferred, corner, t, prefix, tail):
        return dict(prefix_id=prefix, tail_id=tail, bank_id=0, start_t=t, corner=corner,
                    states=path, preferred=preferred, credited_modes=modes, modes=modes,
                    detections=detection, children=children, window_margin=True)

    @staticmethod
    def _keeps_windows(outcomes):
        return all(not (row['failed'] or row['terminal_unconfirmed'] or row['episodes'] > 1
                        or row['first_delay'] > FIRST_DELAY_CAP+1e-8) for row in outcomes)
