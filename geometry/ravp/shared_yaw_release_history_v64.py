"""Check a shared-yaw path against the tracking history observed in transit."""
from __future__ import annotations

from dataclasses import asdict

import numpy as np

from ravp.joint_trunk_v24 import first_status
from ravp.planner_natural_window_v35 import task_risk
from ravp.shared_yaw_v64 import PAIR_MASK, PEERS


def with_release_history(SharedYawPlanner):
    """Extend the V64 adapter to ordinary first contracts with late observations."""
    class ReleaseHistoryPlanner(SharedYawPlanner):
        def decide(self, method, t, state, mask, status):
            result, info = super().decide(method, t, state, mask, status)
            first = info['early_window']
            if first.get('issued') and first.get('corridor', {}).get('single_span'):
                contract = self._early_contract
                self._joint_first_cut = contract['origin']+contract['cut']
            if self._shared_yaw is not None:
                ready = self._shared_yaw
                path = ready['path']
                times = (ready['tick']+np.arange(len(path)))*self.d.dt
                target, buses = self.w.predict(times)
                ready['clock'] = times
                ready['seen'] = self.w.camera(path[:, None], target[:, PEERS], buses[:, PEERS])
            return result, info

        def onboard_select(self, decision, state, mask, status):
            ready = self._shared_yaw
            changed = False
            if (ready is not None and mask == PAIR_MASK and mask & ready['request_mask'] == mask
                    and round(decision['release_t']/self.d.dt) == ready['tick']
                    and np.allclose(ready['path'][0], state, atol=1.e-8, rtol=0.)):
                observed = asdict(status)
                if any(expected != observed for expected in ready['expected'].values()):
                    profiles = [first_status(seen, ready['clock'], status, self.c) for seen in ready['seen'].T]
                    if not any(map(task_risk, profiles)):
                        ready['expected'] = dict.fromkeys(PEERS, observed)
                        ready['profile'] = profiles
                        changed = True
            template, branch, event = super().onboard_select(decision, state, mask, status)
            if changed and event is not None and event.get('shared_yaw_v64'):
                event = dict(event, checked_release_history=True)
            return template, branch, event

    return ReleaseHistoryPlanner
