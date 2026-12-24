"""Reuse a reachable first-window row for an unresolved observation pair."""
from __future__ import annotations

from dataclasses import asdict
from time import perf_counter

import numpy as np

from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.planner_early_window_v39 import TAIL
from ravp.planner_natural_window_v35 import task_risk


PEERS = (3, 5)
PAIR_MASK = sum(1 << mode for mode in PEERS)


def admissible_dynamics(path, dynamics):
    """Verify the constant-acceleration segments and their yaw-rate limits."""
    dt = dynamics.dt
    velocity = path[:, 2:4]
    displacement = np.diff(path[:, :2], axis=0)
    return (np.all(np.isfinite(path))
            and np.allclose(displacement, .5*dt*(velocity[:-1]+velocity[1:]), rtol=0., atol=1.e-8)
            and np.all(np.linalg.norm(velocity, axis=1) <= dynamics.vmax)
            and np.all(np.linalg.norm(np.diff(velocity, axis=0), axis=1) <= dt*dynamics.amax)
            and np.all(np.abs(np.diff(path[:, 4])) <= dt*dynamics.yaw_rate))


def prepare(planner, tick, state, mask):
    contract = planner._early_contract
    if (contract is None or 'events' in contract or contract['cut'] <= 0
            or contract['origin']+contract['cut'] != tick or tick != planner._joint_first_cut
            or mask & PAIR_MASK != PAIR_MASK or planner.work_quota < 5):
        return None, None
    rows = contract['rows']
    if not all(mode in rows for mode in PEERS) or rows[PEERS[0]] == rows[PEERS[1]]:
        return None, None
    path = contract['bank'][rows[PEERS[1]], contract['cut']:].copy()
    if len(path) < 2 or not np.allclose(path[0], state, atol=1.e-8, rtol=0.):
        return None, None
    start = perf_counter()
    times = (tick+np.arange(len(path)))*planner.d.dt
    targets, _ = planner.w.predict(times)
    track_yaw_batch(path, targets[:, PEERS, :2].mean(axis=1), planner.d)
    safe, seen, profiles = planner._check_early(path[None], times, list(PEERS))
    valid = bool(safe[0].all() and seen[0, -1].all() and admissible_dynamics(path, planner.d)
                 and not any(map(task_risk, profiles[0])))
    note = dict(eligible=valid, cut_tick=tick, source_row=rows[PEERS[1]],
                request_mask=mask, prepare_ms=(perf_counter()-start)*1000.)
    if not valid:
        return None, note
    ready = dict(tick=tick, path=path, request_mask=mask, profile=profiles[0],
                 source_row=rows[PEERS[1]], expected={mode:asdict(planner.wait_tracking[mode]) for mode in PEERS})
    return ready, note


def with_shared_yaw(Base):
    """Add one both-hypothesis candidate at a joint first-contract release."""
    class SharedYawPlanner(Base):
        def reset_episode(self):
            super().reset_episode()
            self._joint_first_cut = None
            self._shared_yaw = None

        def decide(self, method, t, state, mask, status):
            tick = round(t/self.d.dt)
            self._shared_yaw, note = prepare(self, tick, state, mask)
            quota = self.work_quota
            self.work_quota -= int(note is not None)
            try:
                result, info = super().decide(method, t, state, mask, status)
            finally:
                self.work_quota = quota
            first = info['early_window']
            if first.get('issued') and first.get('corridor', {}).get('v63_joint_completion'):
                contract = self._early_contract
                self._joint_first_cut = contract['origin']+contract['cut']
            if note is not None:
                ledger = info['candidate_work']
                ledger.update(cap=quota, shared_yaw_charge=1, total=ledger['total']+1)
                info['shared_yaw_precheck'] = note
            return result, info

        def onboard_select(self, decision, state, mask, status):
            ready = self._shared_yaw
            self._shared_yaw = None
            template, branch, event = super().onboard_select(decision, state, mask, status)
            if branch is not None or ready is None or mask != PAIR_MASK or mask & ready['request_mask'] != mask:
                return template, branch, event
            tick = round(decision['release_t']/self.d.dt)
            path = ready['path']
            if tick != ready['tick'] or not np.allclose(path[0], state, atol=1.e-8, rtol=0.):
                return template, branch, event
            if not all(expected == asdict(status) for expected in ready['expected'].values()):
                return template, branch, event
            self._early_contract = dict(origin=tick, cut=0, bank=path[None], root=0,
                                        rows=dict.fromkeys(PEERS, 0))
            branch = dict(mask=mask, nominal_branch_mask=mask, tail_id=TAIL+2, anchor=path[-1, :2])
            return path, branch, dict(applied=True, common_peer35=True, shared_yaw_v64=True,
                release_support=mask, reason='shared_first_suffix_yaw', source_row=ready['source_row'],
                path=path, expected_profiles=ready['profile'])

    return SharedYawPlanner
