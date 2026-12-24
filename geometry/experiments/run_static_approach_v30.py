"""Compare the static-corner approach against frozen V29 on fixed and fresh cohorts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_reposition_v25 as engine
from experiments.run_first_window_v29 import ARM_BINDINGS as V29_ARMS, hashes as v29_hashes


METHODS = ('first_window','static_approach')
SCHEMA = 'matched_static_approach_v30'
ARMS = dict(first_window=V29_ARMS['first_window'],
    static_approach=dict(module='ravp.planner_static_approach_v29',planner_class='Planner',role='v30_static_approach'))
LOCKS = {
    'ravp/planner_first_window_v29.py':'1e451e2c3372d2368db3f6372db9a5b69ffbe9d9f2eda10ebf69ad3b4957ab34',
    'ravp/first_window_v29.py':'ccde6d8b261e118a2807593b22e102a9ae6ddbd9b4377b83275536e110ba0f65',
    'ravp/planner_static_approach_v29.py':'d5ffff77e7c20d0947c8e4cc75ceea8ae28010cc96545989a98288a1e327b339',
    'ravp/static_approach_v29.py':'ffe082dec96aff1dd5c4e93a85d10afaa7a96dedf6024d996f30c54ea6726b4f',
}
REGISTRATIONS = {
    'holdout': ('unseen_uniform_dense_source_v27', set(range(1041,1045))),
    'unseen': ('unseen_uniform_dense_source_v30', set(range(1051,1055))),
}
PROTOCOL = '''V30 paired static-corner approach against frozen V29.
Every selected case uses the same 0.8 s physical and observation checkpoint,
100 ms modeled compute, 200 ms transport, Q24, and the original 10 s endpoint.
Trials run sequentially within each cohort, with alternating arm order.
The two treatments are locked before opening any V30 cohort outcomes.
The unseen roster uses all eligible dense-source outcomes on the registered seeds.
'''


def hashes():
    files = v29_hashes()
    if any(files[name]!=checksum for name,checksum in LOCKS.items()):
        raise ValueError('Frozen V29 or static-pilot source differs')
    files['experiments/run_static_approach_v30.py'] = engine.shared.sha(__file__)
    return files


def checked_registration(root, receipt_path, cohort):
    revision,seeds = REGISTRATIONS[cohort]
    receipt = engine.shared.read(receipt_path)
    digest = engine.shared.sha(root/'manifest.json')
    metadata = engine.shared.read(root/'manifest.json')
    if (receipt['status']!='passed' or receipt['revision']!=revision or receipt['manifest_sha256']!=digest
            or receipt['coverage_sha256']!=metadata['coverage_sha256']
            or receipt['source_tasks']!=144 or receipt['maps']!=24
            or receipt['eligible_tasks']!=len(metadata['checkpoints'])
            or {row['seed'] for row in metadata['geometries']}!=seeds):
        raise ValueError(f'Locked {cohort} registration differs')
    return digest,seeds


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cohort',choices=('legacy','fresh','holdout','unseen'),required=True)
    p.add_argument('--register',type=Path)
    p.add_argument('--cpu',type=int)
    a = p.parse_args()
    overrides = dict(METHODS=METHODS,ARM_BINDINGS=ARMS,SCHEMA=SCHEMA,PROTOCOL=PROTOCOL)
    if a.cohort in REGISTRATIONS:
        if a.register is None:
            p.error('This cohort requires its independently verified registration')
        digest,seeds = checked_registration(a.checkpoint_root,a.register,a.cohort)
        overrides.update(FRESH_MANIFEST_SHA256=digest,FRESH_SEEDS=seeds)
    with patch.multiple(engine,**overrides), patch.object(engine.shared,'source_hashes',hashes):
        result = engine.run(a.checkpoint_root,a.out,cohort='legacy' if a.cohort=='legacy' else 'fresh',cpu=a.cpu)
    print(json.dumps(result,ensure_ascii=False),flush=True)
