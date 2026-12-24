"""Matched online tests of one shared suffix or observation-dependent suffixes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_far_side_v31 as previous


BASE = previous.base
METHODS = ('shared_suffix','conditional_window')
ARMS = {
    'shared_suffix':dict(module='ravp.planner_shared_suffix_v32',planner_class='Planner',role='v32_shared_suffix'),
    'conditional_window':dict(module='ravp.planner_window_policy_v32',planner_class='Planner',role='v32_conditional'),
}
SCHEMA = 'matched_window_policy_v32'
COHORTS = (*previous.COHORTS,'all_modes')
PROTOCOL = '''V32 budget-matched observation-conditioned continuation study.
Both methods generate the same far-side bank at a common release input and score
all candidate-by-supported-world combinations. One arm selects a single suffix
for all worlds and still receives observations and replans normally. The
conditional arm preserves the suffix chosen for each observed group. The
existence of observable partitions and physical bank construction rules are
common. Both use 100 ms modeled compute, 200 ms transport, Q24, a copied 0.8 s
source prefix, and a 10 s task. The 1061–1064 all-mode inventory includes all
144 dense-source prefixes, regardless of later source outcomes.
'''


def hashes():
    files = previous.hashes()
    files['experiments/run_window_policy_v32.py'] = BASE.engine.shared.sha(__file__)
    return files


def registered_input(root,registration,cohort):
    if cohort!='all_modes':
        return BASE.checked_registration(root,registration,cohort)
    receipt = BASE.engine.shared.read(registration)
    manifest = BASE.engine.shared.read(root/'manifest.json')
    seeds = set(range(1061,1065))
    digest = BASE.engine.shared.sha(root/'manifest.json')
    if (receipt['manifest_sha256']!=digest or receipt['coverage_sha256']!=manifest['coverage_sha256']
            or {row['seed'] for row in manifest['geometries']}!=seeds
            or len(manifest['checkpoints'])!=144 or len(manifest['geometries'])!=24):
        raise ValueError('The complete preregistered 1061–1064 inventory must be retained')
    return digest,seeds


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cohort',choices=COHORTS,required=True)
    p.add_argument('--register',type=Path)
    p.add_argument('--cpu',type=int)
    p.add_argument('--checkpoint-ids',nargs='+')
    a = p.parse_args()
    overrides = dict(METHODS=METHODS,ARM_BINDINGS=ARMS,SCHEMA=SCHEMA,PROTOCOL=PROTOCOL)
    if a.cohort in (*BASE.REGISTRATIONS,'all_modes'):
        if a.register is None:
            p.error('Use the frozen source registration for this inventory')
        digest,seeds = registered_input(a.checkpoint_root,a.register,a.cohort)
        overrides.update(FRESH_MANIFEST_SHA256=digest,FRESH_SEEDS=seeds)
    with patch.multiple(BASE.engine,**overrides), patch.object(BASE.engine.shared,'source_hashes',hashes):
        result = BASE.engine.run(a.checkpoint_root,a.out,cohort='legacy' if a.cohort=='legacy' else 'fresh',
                                 cpu=a.cpu,checkpoint_ids=a.checkpoint_ids)
    print(json.dumps(result,ensure_ascii=False),flush=True)
