"""Matched pre-loss natural-boundary resume on the same40 dense-source tasks.

V20 anticipatory_view versus before_recovery, fixedQ24 and100+200ms release.
The initial real Tracking/history/control transaction is preserved,not reset.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.run_generalization_v8 import balanced_method_orders
from experiments.run_shift_v6 import save
from ravp.planner_v2 import Config
from ravp.scenes_v2 import World

METHODS=('anticipatory_view','before_recovery')
WORK_QUOTA=24
ORDER_SEED=20261118
PROTOCOL='''V21 earlier intervention from a fixed original source boundary.
Use the same40 dense-source V19 task IDs and original144-task coverage; do not
select tasks by a resumed method's result. Anchor is the latest original V18
dense request snapshot t<=the source first_miss-2.4s, fixed before V21 outcomes.
Keep the actual sensor through that tick and its Tracking/raw misses/mask/history.
Exclude the just-open source request at the same timestamp. Retain earlier issued
controls and any unfinished transaction; first new request occurs at the common
natural boundary and first fresh release is anchor+.3s. No synthetic recovery,
Tracking reset,deadline restart or post-anchor actual source observation is used.
The original first-miss/confirmation/recovery event remains retrospective alignment
metadata only and is not an already occurred episode event or planner observation.
Compare frozen V20 anticipatory_view with before_recovery, withQ24 candidate-work,
100ms modeled compute slot and200ms transport; actual wall time is recorded
separately and does not alter the simulated fixed release. The absolute task
endpoint remains10s. Runtime experiment contract is serialized verbatim.
Two arms times40 common anchors gives80 formal episodes,one repetition. A technical
subset is separately labelled and never changes the formal roster. Keep all actual
loss/confirmation/deadline outcomes,including first-loss avoidance,late unresolved
loss and task-end censoring; avoidance is not counted as an operational recovery.
Single serial worker,balanced method order seed20261118, fresh planner per episode.
'''


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_world(metadata):
    values=copy.deepcopy(metadata)
    for key in ('initial','anchors','static','weights','bus_half'):
        values[key]=np.asarray(values[key],float)
    values['static']=values['static'].reshape((-1,2,3))
    return World(**values)


def source_hashes():
    files=list((ROOT/'ravp').glob('*.py'))+[ROOT/name for name in (
        'experiments/run_recovery_resume_v21.py','experiments/extract_recovery_checkpoints_v21.py',
        'experiments/extract_recovery_checkpoints_v19.py',
        'experiments/run_generalization_v8.py','experiments/run_shift_v6.py')]
    return {path.relative_to(ROOT).as_posix():sha(path) for path in sorted(files)}


def set_affinity(cpu):
    if cpu is not None:
        if not hasattr(os,'sched_setaffinity'):
            raise RuntimeError('--cpu requires OS affinity support')
        if cpu not in os.sched_getaffinity(0):
            raise ValueError('Requested CPU is not allowed')
        os.sched_setaffinity(0,{cpu})
    return dict(requested_cpu=cpu,effective_cpus=sorted(os.sched_getaffinity(0))
        if hasattr(os,'sched_getaffinity') else None,pid=os.getpid())


def run(checkpoint_root,out,*,cohort='dense',split='both',methods=METHODS,work_quota=WORK_QUOTA,
        repeats=1,technical=False,checkpoint_ids=None,limit=None,order_seed=ORDER_SEED,
        cpu=None,timing_note='',dry_run=False):
    checkpoint_root,out=Path(checkpoint_root),Path(out)
    manifest=read(checkpoint_root/'manifest.json')
    if manifest['schema']!='before_first_recovery_checkpoints_v21':
        raise ValueError('Require prespecified V21 before-recovery checkpoint manifest')
    if sha(checkpoint_root/'coverage.json')!=manifest['coverage_sha256']:
        raise ValueError('Source coverage hash differs')
    selected=[row for row in manifest['checkpoints'] if row['source_arm']==cohort and
        (split=='both' or row['split']==split)]
    if checkpoint_ids is not None:
        allowed=set(checkpoint_ids)
        if not allowed<={row['checkpoint_id'] for row in selected}:
            raise ValueError('Requested checkpoint absent from selected cohort')
        selected=[row for row in selected if row['checkpoint_id'] in allowed]
    if limit is not None:
        selected=selected[:limit]
    if not selected:
        raise ValueError('No V21 checkpoints in this split')
    if len(manifest['checkpoints'])!=40 or {r['checkpoint_id'] for r in manifest['checkpoints']}!=set(manifest['parent_checkpoint_ids']):
        raise ValueError('V21 original40 task IDs changed')
    runtime=importlib.import_module('ravp.planner_recovery_resume_v21')
    contract=copy.deepcopy(runtime.EXPERIMENT_CONTRACT)
    engine=importlib.import_module('ravp.execution_recovery_resume_v21')
    if runtime.WORK_QUOTA!=WORK_QUOTA or engine.COMPUTE_SLOT_MS!=100 or engine.TRANSPORT_MS!=200:
        raise ValueError('V21 formal allocation/clock constants differ from locked runner')
    affinity=set_affinity(cpu)
    out.mkdir(parents=True,exist_ok=False)
    (out/'protocol.md').write_text(PROTOCOL,encoding='utf-8')
    (out/'inputs').mkdir()
    (out/'inputs/checkpoint_manifest.json').write_bytes((checkpoint_root/'manifest.json').read_bytes())
    (out/'inputs/coverage.json').write_bytes((checkpoint_root/'coverage.json').read_bytes())
    for name in ('parent_manifest.json','parent_coverage.json'):
        (out/'inputs'/name).write_bytes((checkpoint_root/name).read_bytes())
    roster=[]
    copied=set()
    for row in selected:
        cp_src=checkpoint_root/row['checkpoint_file']
        if sha(cp_src)!=row['checkpoint_sha256']:
            raise ValueError('Checkpoint file hash mismatch')
        cp=read(cp_src)
        if cp['input_sha256']!=row['input_sha256']:
            raise ValueError('Checkpoint input identity differs')
        cp_dst=out/'inputs'/row['checkpoint_file']
        cp_dst.parent.mkdir(parents=True,exist_ok=True)
        cp_dst.write_bytes(cp_src.read_bytes())
        world_src=checkpoint_root/row['world_file']
        if sha(world_src)!=row['world_sha256']:
            raise ValueError('Checkpoint world hash mismatch')
        if row['world_file'] not in copied:
            world_dst=out/row['world_file']
            world_dst.parent.mkdir(parents=True,exist_ok=True)
            world_dst.write_bytes(world_src.read_bytes())
            copied.add(row['world_file'])
        roster.append(dict(row,input_checkpoint_file=cp_dst.relative_to(out).as_posix()))
    cases=[]
    for row in roster:
        for repeat in range(repeats):
            cases.append((row,repeat))
    orders=balanced_method_orders(len(cases),list(methods),order_seed)
    files=[]
    for (row,repeat),order in zip(cases,orders):
        for method in order:
            relative=Path('cases')/row['split']/row['geometry_id']/f'mode{row["source_mode"]}'/f'{method}_repeat{repeat}.json'
            files.append(dict(checkpoint_id=row['checkpoint_id'],method=method,repeat=repeat,file=relative.as_posix()))
    purpose='Fixed40 dense-source before-first-recovery matched resume'
    if technical:
        purpose+='; filtered/quota/repeat technical run, excluded from primary table'
    plan=dict(revision='matched_recovery_resume_v21',schema='matched_recovery_resume_v21',
        cohort=cohort,primary=cohort=='dense',split=split,technical=technical,purpose=purpose,
        checkpoint_root=str(checkpoint_root.resolve()),checkpoint_manifest_file='inputs/checkpoint_manifest.json',
        checkpoint_manifest_sha256=sha(checkpoint_root/'manifest.json'),preloss_lead_s=manifest['preloss_lead_s'],anchor_rule=manifest['anchor_rule'],parent_manifest_sha256=manifest['parent_manifest_sha256'],coverage_file='inputs/coverage.json',
        parent_manifest_file='inputs/parent_manifest.json',parent_coverage_file='inputs/parent_coverage.json',
        parent_coverage_sha256=manifest['parent_coverage_sha256'],
        coverage_sha256=manifest['coverage_sha256'],coverage_summary=manifest['coverage_summary'],
        checkpoints=roster,geometries=manifest['geometries'],source_batches=manifest['source_batches'],
        config=manifest['config'],methods=list(methods),work_quota=work_quota,repeats=repeats,
        expected_episodes=len(files),matched_checkpoints=len(roster),episode_files=files,
        case_method_orders=[dict(checkpoint_id=row['checkpoint_id'],repeat=repeat,methods=order)
            for (row,repeat),order in zip(cases,orders)],
        experiment_contract=contract,transport_ms=200,compute_slot_ms=100,task_end_absolute_s=manifest['config']['episode_s'],
        execution='Preserve actual pre-loss source state and issued controls; no synthetic recovery; fixed modeled release for fresh requests',
        workers=1,order_seed=order_seed,process_affinity=affinity,timing_note=timing_note,
        thread_environment={key:os.environ.get(key) for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},
        host=platform.node(),python=sys.version,numpy=np.__version__,source_sha256=source_hashes(),
        protocol_sha256=sha(out/'protocol.md'),
        statistical_unit='Map and original mode priors; preserve the original40-task eligibility and zero-eligible map coverage',
        exclusions='Original V19 dense-source task eligibility unchanged; no resumed-arm outcome filtering')
    save(out/'plan.json',plan)
    progress=dict(status='prepared',cohort=cohort,completed_episodes=0,expected_episodes=len(files))
    (out/'progress.json').write_text(json.dumps(progress),encoding='utf-8')
    print(json.dumps(progress),flush=True)
    if dry_run:
        save(out/'prepared.json',progress)
        return progress
    begun=time.perf_counter()
    metrics=[]
    completed=[]
    lookup={(entry['checkpoint_id'],entry['method'],entry['repeat']):entry for entry in files}
    try:
        with (out/'metrics.jsonl').open('x',encoding='utf-8') as journal:
            for (row,repeat),order in zip(cases,orders):
                for method in order:
                    checkpoint=read(out/row['input_checkpoint_file'])
                    world=load_world(read(out/row['world_file']))
                    result=engine.resume_episode(world,Config(**manifest['config']),method,checkpoint,work_quota=work_quota)
                    entry=lookup[(row['checkpoint_id'],method,repeat)]
                    path=out/entry['file']
                    path.parent.mkdir(parents=True,exist_ok=True)
                    save(path,result)
                    metric=dict(checkpoint_id=row['checkpoint_id'],split=row['split'],geometry_id=row['geometry_id'],
                        family=row['family'],source_arm=cohort,source_mode=row['source_mode'],anchor_t=row['anchor_t'],source_first_miss_t=row['source_first_miss_t'],source_first_confirmation_t=row['source_first_confirmation_t'],
                        weight=row['mode_prior'],repeat=repeat,work_quota=work_quota,**result['metrics'])
                    metrics.append(metric)
                    record=dict(entry,sha256=sha(path),metrics=metric)
                    journal.write(json.dumps(record)+'\n')
                    journal.flush()
                    completed.append({key:value for key,value in record.items() if key!='metrics'})
                    progress=dict(status='running',cohort=cohort,completed_episodes=len(metrics),expected_episodes=len(files),
                        checkpoint_id=row['checkpoint_id'],method=method,repeat=repeat,elapsed_s=time.perf_counter()-begun)
                    (out/'progress.json').write_text(json.dumps(progress),encoding='utf-8')
                    (out/'checkpoint.json').write_text(json.dumps(dict(progress,completed_files=completed)),encoding='utf-8')
                print(json.dumps(progress),flush=True)
        if not all(sha(ROOT/name)==value for name,value in plan['source_sha256'].items()):
            raise RuntimeError('A frozen source changed during the resume run')
        save(out/'summary.json',dict(status='completed',cohort=cohort,rows=metrics,episodes=len(metrics)))
        save(out/'complete.json',dict(status='completed',episodes=len(metrics),elapsed_s=time.perf_counter()-begun,
            frozen_sources_unchanged=True))
    except Exception as exc:
        save(out/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),episodes=len(metrics)))
        raise
    return dict(root=str(out.resolve()),cohort=cohort,episodes=len(metrics),checkpoints=len(roster))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--cohort',choices=('dense',),default='dense')
    parser.add_argument('--split',choices=('development','heldout','both'),default='both')
    parser.add_argument('--methods',nargs='+',default=list(METHODS))
    parser.add_argument('--work-quota',type=int,default=WORK_QUOTA)
    parser.add_argument('--repeats',type=int,default=1)
    parser.add_argument('--technical',action='store_true')
    parser.add_argument('--checkpoint-ids',nargs='+')
    parser.add_argument('--limit',type=int)
    parser.add_argument('--order-seed',type=int,default=ORDER_SEED)
    parser.add_argument('--cpu',type=int)
    parser.add_argument('--timing-note',default='One serial worker; actual wall time measured independently of modeled release')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    if not args.methods or len(set(args.methods))!=len(args.methods) or any(m not in METHODS for m in args.methods):
        parser.error('Invalid method roster')
    if args.work_quota<1 or args.repeats<1 or (args.limit is not None and args.limit<1):
        parser.error('Quota/repeats/limit must be positive')
    if not args.technical and (set(args.methods)!=set(METHODS) or args.work_quota!=WORK_QUOTA or
        args.repeats!=1 or args.checkpoint_ids is not None or args.limit is not None):
        parser.error('Quota,repeat or roster changes require a separate --technical run')
    output=run(args.checkpoint_root,args.out,cohort=args.cohort,split=args.split,methods=args.methods,
        work_quota=args.work_quota,repeats=args.repeats,technical=args.technical,checkpoint_ids=args.checkpoint_ids,
        limit=args.limit,order_seed=args.order_seed,cpu=args.cpu,timing_note=args.timing_note,dry_run=args.dry_run)
    print(json.dumps(output,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
