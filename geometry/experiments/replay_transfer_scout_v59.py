"""Measure a public early-scout repair on the diagnosed vehicle-phase scenarios."""
from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments import replay_late_replan_v55 as old, replay_staggered_policy_v58 as stag
from experiments import staggered_execution_v58 as policy
from experiments.extract_recovery_checkpoints_v19 import write
from experiments.probe_staggered_transfer_v59 import classify, compiler
from experiments.verify_reposition_physics_v25 import clean, read, sha
from ravp import single_release_span_v58 as single


ARMS=('stock','adjusted_view')
ADJUST=(-.07,-.06,-.07,-.06,0.,0.,0.,0.)


def adaptive(original,adjusted):
    def build(search,candidate,optics,swept,clock,state):
        try:
            return original(search,candidate,optics,swept,clock,state)
        except ValueError as error:
            if classify(error)!='early_scout':
                raise
        return adjusted(search,candidate,optics,swept,clock,state,ADJUST)
    return build


def run(job):
    root,case,mode,cfg,out=job
    name=case['geometry']
    prefix=root/'sources'/f'{name}_{mode}_anchor.json'
    anchor=read(prefix)
    loop=stag.measured_runtime(True)(0.,0.)
    builders=dict(stock=policy.direct,adjusted_view=adaptive(policy.direct,compiler()))
    result={}
    for arm in ARMS if mode%2==0 else ARMS[::-1]:
        with (patch.object(old.runtime,'resume_episode',loop),patch.object(policy,'direct',builders[arm])):
            raw=clean(old.execute(single.build_corridor,case['world'],cfg,anchor))
        stats=old.retention.prior.wall.audit(old.normalize(raw),case['world'],anchor,cfg,'wall_clock')
        q=raw['decisions'][raw['resume']['inherited_requests']+1]
        proof=stag.inspect_tree(raw,case['world'],cfg,mode) if mode%2 else dict(used=False)
        confirmation=raw['recovery_events']
        file=out/f'{name}_{mode}_{arm}.json.gz'
        with gzip.open(file,'wt',encoding='utf8') as f:
            json.dump(raw,f,separators=(',',':'),allow_nan=False)
        result[arm]=dict(pass_task=stats['success'],secondary=stats['secondary'],cubic=len(stats['cubic_failures']),
            forecast_state=q['planned_state'],tree=proof,confirmation=stats['first_confirm_s'],
            miss_to_confirm=stats['first_confirmation_delay_s'],
            miss_start=confirmation[0]['first_miss'] if confirmation else None,
            first_ms=stats['requests'][0]['counted_wall_ms'],second_ms=stats['requests'][1]['counted_wall_ms'],
            q_peak=max(x['candidate_units'] for x in stats['requests'] if x['candidate_units'] is not None),
            file=file.name,sha256=sha(file))
    print(name,mode,[(a,result[a]['pass_task'],result[a]['confirmation'],result[a]['tree']['used']) for a in ARMS],
          flush=True)
    return dict(geometry=name,mode=mode,source_anchor=sha(prefix),**result)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--lock',type=Path,required=True)
    cli.add_argument('--original',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    frozen=read(args.lock)
    assert read(args.original/'summary.json')['lock_sha256']==sha(args.lock)
    args.out.mkdir()
    tasks=[(args.original,c,m,frozen['config'],args.out) for c in frozen['cases']
           if c['group']=='vehicle_early' for m in c['modes']]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(run,tasks))
    totals={}
    for arm in ARMS:
        a=[r[arm] for r in rows]
        totals[arm]=dict(success=sum(x['pass_task'] for x in a),trees=sum(x['tree']['used'] for x in a),
                         secondary=sum(x['secondary'] for x in a),first_p95_ms=np.quantile([x['first_ms'] for x in a],.95),
                         second_p95_ms=np.quantile([x['second_ms'] for x in a],.95))
    write(args.out/'summary.json',clean(dict(schema='v59_development_scout_repair',source_sha256=sha(__file__),
          original_transfer_sha256=sha(args.original/'summary.json'),public_guide_shift_m=ADJUST,
          diagnosed_before_selection=True,summary=totals,rows=rows)))
    print(clean(totals),flush=True)
