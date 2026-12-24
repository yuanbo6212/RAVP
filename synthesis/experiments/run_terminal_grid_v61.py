"""Measure the bounded first-span experiment with the equivalent terminal grid."""
from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import run_first_span_budget_v61 as replay
from ravp import first_span_budget_v61, handover_search_v48, terminal_grid_v61


BASE_BUILDER = first_span_budget_v61.build_corridor
BASE_GRID = handover_search_v48.terminal_nodes


def compare_grid(*args, **kwargs):
    prior = BASE_GRID(*args, **kwargs)
    updated = terminal_grid_v61.terminal_nodes(*args, **kwargs)
    np.testing.assert_array_equal(updated, prior)
    return updated


def run_optimized(*args):
    with patch.object(handover_search_v48, 'terminal_nodes', terminal_grid_v61.terminal_nodes):
        return BASE_BUILDER(*args)


def run_checked(*args):
    with patch.object(handover_search_v48, 'terminal_nodes', compare_grid):
        return BASE_BUILDER(*args)


if __name__ == '__main__':
    validate = '--verify-grid' in sys.argv
    if validate:
        sys.argv.remove('--verify-grid')
    builder = run_checked if validate else run_optimized
    with patch.multiple(replay, FILES=replay.FILES + ('experiments/run_terminal_grid_v61.py', 'ravp/terminal_grid_v61.py')):
        with patch.object(first_span_budget_v61, 'build_corridor', builder):
            replay.main()
