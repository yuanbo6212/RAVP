"""Pair the V64 midpoint planner with its release-history extension."""
from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import run_shared_yaw_v64 as paired
from ravp.planner_natural_window_v35 import task_risk
from ravp.shared_yaw_release_history_v64 import with_release_history


ARMS = ('shared_yaw_v64', 'release_history_v64')
FOCUS = {6102, 6103}
STOCK_EVALUATE = paired.evaluate
STOCK_AUDIT = paired.audit_shared
STOCK_PLANNER = paired.CONTINUOUS.planner_type
STOCK_ADAPTER = paired.shared_yaw_v64.with_shared_yaw


def base_planner(enable_contingencies):
    return STOCK_ADAPTER(STOCK_PLANNER(enable_contingencies))


def audit_shared(raw, requests, dt):
    report = STOCK_AUDIT(raw, requests, dt)
    used = [q for q in requests if q.get('onboard_release', {}).get('checked_release_history')]
    for q in used:
        event = q['onboard_release']
        assert event['shared_yaw_v64'] and not any(map(task_risk, event['expected_profiles']))
    return dict(report, checked_release_history=len(used),
                checked_release_ms=[q['onboard_select_ms'] for q in used])


def evaluate(job):
    with (patch.multiple(paired, ARMS=ARMS, audit_shared=audit_shared),
          patch.object(paired.CONTINUOUS, 'planner_type', base_planner),
          patch.object(paired.shared_yaw_v64, 'with_shared_yaw', with_release_history)):
        return STOCK_EVALUATE(job)


if __name__ == '__main__':
    files = (*paired.FILES, 'experiments/run_release_history_yaw_v64.py', 'ravp/shared_yaw_release_history_v64.py')
    with patch.multiple(paired, ARMS=ARMS, FOCUS=FOCUS, FILES=files, evaluate=evaluate):
        paired.main()
