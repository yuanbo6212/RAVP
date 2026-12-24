"""Run V29, frozen V28 gate, and frozen V27 against identical source checkpoints."""
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_window_margin_targeted_v28 as targeted


METHODS = ('bridged_windows','window_margin','first_window')
SCHEMA = 'matched_first_window_v29'
ARM_BINDINGS = dict(targeted.ARM_BINDINGS,
    first_window=dict(module='ravp.planner_first_window_v29',planner_class='Planner',role='v29_first_window'))
V28_PATH = 'ravp/planner_window_margin_targeted_v28.py'
V28_SHA = '3fcf44474495cc4d271485194d5bd9bfefa8e781158a07d920a33d4b290d2d0f'


def hashes():
    files = targeted.hashes()
    if files[V28_PATH] != V28_SHA:
        raise ValueError('Frozen V28 gate source differs')
    files['experiments/run_first_window_v29.py'] = targeted.base.previous.parent.shared.sha(__file__)
    return files


if __name__ == '__main__':
    previous = targeted.base.previous
    protocol = previous.parent.PROTOCOL.replace('V25 early reposition versus frozen V24',
        'V29 first-confirmation windows versus frozen V28 gate and frozen V27')
    with patch.multiple(previous,METHODS=METHODS,SCHEMA=SCHEMA,ARM_BINDINGS=ARM_BINDINGS,hashes=hashes), \
         patch.object(previous.parent,'PROTOCOL',protocol):
        previous.main()
