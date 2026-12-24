"""Add a dedicated recovery connector only after measured loss."""
from __future__ import annotations

from ravp.phase_single_v60 import Planner as PhasePlanner
from ravp.planner_recovery_resume_v19 import _WorkLimitedPlanner


class Planner(PhasePlanner):
    """Keep the original phase-single scorer and admit recovery only after loss."""

    def _prefixes(self, state, t, mask):
        # The request-time snapshot is measured. The wait forecast still limits
        # which connector candidates can execute by the original deadline.
        if self._snapshot_status.lost:
            return _WorkLimitedPlanner._prefixes(self, state, t, mask)
        return super()._prefixes(state, t, mask)

    def decide(self, method, t, state, mask, status):
        result, info = super().decide(method, t, state, mask, status)
        info['connector'].update(method='reactive_dense', local_method='dense',
                                 enabled_after_measured_loss=bool(status.lost))
        return result, info
