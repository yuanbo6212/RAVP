"""Compare V28 window-margin planning with the frozen V27 on the same three queues."""
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_bridged_windows_v27 as previous

METHODS=('bridged_windows','window_margin')
SCHEMA='matched_window_margin_v28'
ARM_BINDINGS={
    'bridged_windows':dict(previous.ARM_BINDINGS['bridged_windows'],role='frozen_v27'),
    'window_margin':dict(module='ravp.planner_window_margin_v28',planner_class='Planner',role='v28_window_margin'),
}
BASE_PATH='ravp/planner_bridged_windows_v27.py'
BASE_SHA='28a63c620fcd755d653a2f00c6663dcc583b72a432dc59a338f917bf4842bc3b'
BASE_HASHES=previous.hashes


def hashes():
    files=BASE_HASHES()
    if files[BASE_PATH]!=BASE_SHA:
        raise ValueError('Frozen V27 source differs')
    files['experiments/run_window_margin_v28.py']=previous.parent.shared.sha(__file__)
    return files


if __name__=='__main__':
    protocol=previous.parent.PROTOCOL.replace('V25 early reposition versus frozen V24','V28 window margin versus frozen V27')
    with patch.multiple(previous,METHODS=METHODS,SCHEMA=SCHEMA,ARM_BINDINGS=ARM_BINDINGS,hashes=hashes), \
         patch.object(previous.parent,'PROTOCOL',protocol):
        previous.main()
