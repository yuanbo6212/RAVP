"""Re-run the fixed queues and a separately registered holdout with V26/V27."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_reposition_v25 as parent


SCHEMA = 'matched_bridged_windows_v27'
METHODS = ('shared_windows','bridged_windows')
ARM_BINDINGS = {
    'shared_windows': dict(module='ravp.planner_shared_windows_v26',planner_class='Planner',role='frozen_v26'),
    'bridged_windows': dict(module='ravp.planner_bridged_windows_v27',planner_class='Planner',role='v27_bridged_windows'),
}
BASE_SHA = 'b45549cb7837f6e92844000d58751400c0ae0111339282fe6909ba93fcd68242'
OLD_HASHES = parent.shared.source_hashes
HOLDOUT_SEEDS = {1041,1042,1043,1044}


def hashes():
    values = OLD_HASHES()
    if values['ravp/planner_shared_windows_v26.py'] != BASE_SHA:
        raise ValueError('Frozen V26 planner digest differs')
    values['experiments/run_bridged_windows_v27.py'] = parent.shared.sha(__file__)
    return values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint-root',type=Path,required=True)
    p.add_argument('--cohort',choices=('legacy','fresh','holdout'),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cpu',type=int)
    p.add_argument('--checkpoint-ids',nargs='+')
    p.add_argument('--register',type=Path)
    p.add_argument('--dry-run',action='store_true')
    a = p.parse_args()
    overrides = dict(METHODS=METHODS,SCHEMA=SCHEMA,ARM_BINDINGS=ARM_BINDINGS,
        PROTOCOL=parent.PROTOCOL.replace('V25 early reposition versus frozen V24','V27 bridged windows versus frozen V26'))
    if a.cohort=='holdout':
        if a.register is None:
            p.error('Holdout requires the independently registered source manifest digest')
        registration = parent.shared.read(a.register)
        digest = parent.shared.sha(a.checkpoint_root/'manifest.json')
        if registration['manifest_sha256'] != digest:
            raise ValueError('Locked holdout input digest differs')
        overrides.update(FRESH_MANIFEST_SHA256=digest,FRESH_SEEDS=HOLDOUT_SEEDS)
        overrides['PROTOCOL'] += '\nIndependent holdout V27 uses map seeds 1041–1044.\n'
    with patch.multiple(parent,**overrides), patch.object(parent.shared,'source_hashes',hashes):
        result = parent.run(a.checkpoint_root,a.out,cohort='fresh' if a.cohort=='holdout' else a.cohort,
            checkpoint_ids=a.checkpoint_ids,cpu=a.cpu,dry_run=a.dry_run)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
