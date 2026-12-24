"""Rolling six-second visibility planning with phase completion and one retained path."""
from __future__ import annotations

from ravp.planner_recovery_resume_v19 import Planner as QuotaPlanner
from ravp.planner_window_v14 import Planner as TimedPlanner


class Planner(QuotaPlanner):
    """Use the native phase library, scorer, hard quota and nominal warm start."""

    def _prefixes(self, state, t, mask):
        self._connector_trace['reason'] = 'phase_library_only'
        return list(TimedPlanner._prefixes(self, state, t, mask))

    def decide(self, method, t, state, mask, status):
        record, info = super().decide(method, t, state, mask, status)
        policy = info['evaluated_policy']
        if policy is not None:
            branch, = policy['branches']
            assert branch['mask'] == mask and policy['root_mask'] == mask
        info['connector'].update(method='none', local_method='none')
        info['single_visibility'] = dict(horizon_s=self.c.horizon_s, retained_single_path=True,
                                         weight_support=mask, branch_count=0 if policy is None else 1)
        return record, info
