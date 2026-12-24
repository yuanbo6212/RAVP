"""Compare the frozen far-side approach, V30 and V29 on four fixed inventories."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_static_approach_v30 as base


METHODS = (*base.METHODS,'far_side')
ARMS = dict(base.ARMS,far_side=dict(module='ravp.planner_far_side_v30_pilot',planner_class='Planner',
                                   role='v31_far_side'))
SCHEMA = 'matched_far_side_v31'
PILOT_PATH = 'ravp/planner_far_side_v30_pilot.py'
PILOT_SHA = '6ea5956b027e6946e486105f9e69317ec5ee51550b20b27f1a0f928ea76f7dd9'
COHORTS = ('legacy','fresh','holdout','unseen')
PROTOCOL = '''V31 far-side approach versus frozen V29 and V30.
All arms use the same 0.8 s checkpoint, 100 ms modeled compute, 200 ms
transport, 24 candidate units and 10 s task endpoint. Every cohort is
run serially with balanced arm order. All four V30 rosters are replayed
exactly, including the formerly unseen 1051–1054 registered source group.
The far-side implementation is the exact frozen V30 technical pilot.
'''


def hashes():
    files = base.hashes()
    if files[PILOT_PATH]!=PILOT_SHA:
        raise ValueError('Far-side pilot source digest differs')
    files['experiments/run_far_side_v31.py'] = base.engine.shared.sha(__file__)
    return files


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cohort',choices=COHORTS,required=True)
    p.add_argument('--register',type=Path)
    p.add_argument('--cpu',type=int)
    a = p.parse_args()
    overrides = dict(METHODS=METHODS,ARM_BINDINGS=ARMS,SCHEMA=SCHEMA,PROTOCOL=PROTOCOL)
    if a.cohort in base.REGISTRATIONS:
        if a.register is None:
            p.error('This cohort requires its independently verified registration')
        digest,seeds = base.checked_registration(a.checkpoint_root,a.register,a.cohort)
        overrides.update(FRESH_MANIFEST_SHA256=digest,FRESH_SEEDS=seeds)
    with patch.multiple(base.engine,**overrides), patch.object(base.engine.shared,'source_hashes',hashes):
        result = base.engine.run(a.checkpoint_root,a.out,cohort='legacy' if a.cohort=='legacy' else 'fresh',cpu=a.cpu)
    print(json.dumps(result,ensure_ascii=False),flush=True)
