"""Ablate the trigger under the same V27 checkpoint, delay and work protocol."""
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_window_margin_v28 as base


SCHEMA = 'matched_window_margin_targeted_v28'
ARM_BINDINGS = dict(base.ARM_BINDINGS,
    window_margin=dict(module='ravp.planner_window_margin_targeted_v28',planner_class='Planner',
                       role='v28_targeted_window_margin'))


def hashes():
    result = base.hashes()
    result['experiments/run_window_margin_targeted_v28.py'] = base.previous.parent.shared.sha(__file__)
    return result


if __name__ == '__main__':
    protocol = base.previous.parent.PROTOCOL.replace('V25 early reposition versus frozen V24',
                                                     'V28 targeted window margin versus frozen V27')
    with patch.multiple(base.previous, METHODS=base.METHODS, SCHEMA=SCHEMA, ARM_BINDINGS=ARM_BINDINGS, hashes=hashes), \
         patch.object(base.previous.parent,'PROTOCOL',protocol):
        base.previous.main()
