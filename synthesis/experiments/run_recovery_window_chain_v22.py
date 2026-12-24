"""Matched V22 window-chain trial against the frozen phase-switch planner.

Raw names retain V21 analyzer compatibility. Both actual planners execute via
the unchanged V21 before_recovery closure; explicit bindings disambiguate them.
"""
from __future__ import annotations
import argparse
import copy
import importlib
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_recovery_resume_v21 as frozen

METHODS=('anticipatory_view','before_recovery')
WORK_QUOTA=24
ARM_BINDINGS={
    'anticipatory_view':dict(display_name='phase_switch_spare_bank',module='ravp.planner_phase_switch_v21',
        planner_class='Planner',execution_method='before_recovery',role='frozen_phase_switch_baseline'),
    'before_recovery':dict(display_name='recovery_window_chain',module='ravp.planner_window_chain_v22',
        planner_class='Planner',execution_method='before_recovery',role='window_chain_v22'),
}
PROTOCOL='''V22 matched recovery-window-chain trial on the original40 tasks.
The raw anticipatory_view alias denotes ravp.planner_phase_switch_v21.Planner,
not the older V20 planner. Raw before_recovery denotes the new
ravp.planner_window_chain_v22.Planner. Both use executor method before_recovery,
the same declared physical Tracking/history/command closure and original40
dense-source task IDs with144-task coverage. Each separate output declares its
input scheme: original V21 boundary, uniform real .8s boundary, or true t0.
Warm inputs use frozen V21 closure. True t0 uses the separate V22 bootstrap,
with zero inherited observations/commands and the original initial coast.
Never pool different input schemes as identical initial conditions. Source
first-miss/confirmation data remain retrospective metadata, not planner input.
All80 formal episodes run once in one serial worker with balanced source-method
order. Q24 candidate-work and fixed100ms modeled compute+200ms transport remain
identical. Actual caller wall time is recorded separately and never changes the
modeled physical release. Absolute task end stays10s. No task is selected using
a V22 outcome; technical subsets are explicitly separate directories.
The scoped process-local executor Planner reference is restored after each
episode, including exceptions. No frozen source file is edited. Raw metrics
and fresh connector method labels use the public alias; internal execution
method and actual module/class/display name are preserved explicitly.
Plan records both actual contracts, bindings, all source/input hashes and the
unchanged executor semantics. All failures, censoring, first-loss avoidance,
true recovery events and clock overruns are retained. The frozen V21 analyzer
can read the aliases, but reports must use the explicit V22 display names.
'''

def input_scheme(manifest):
    if manifest.get('cold_start'):return 'cold_t0'
    if (manifest.get('anchor_rule_v22') or {}).get('revision')=='uniform_first_committed_boundary_v22':return 'uniform_08'
    return 'original_v21'

def validate_setup(checkpoint_root,scheme='auto'):
    """Independently validate the immutable source, not controller outcomes."""
    checkpoint_root=Path(checkpoint_root);manifest=frozen.read(checkpoint_root/'manifest.json')
    coverage=frozen.read(checkpoint_root/'coverage.json')
    detected=input_scheme(manifest)
    if scheme!='auto' and scheme!=detected:raise ValueError('Declared input scheme differs from frozen manifest')
    scheme=detected
    if manifest['schema']!='before_first_recovery_checkpoints_v21':raise ValueError('Require original V21 boot manifest')
    if frozen.sha(checkpoint_root/'coverage.json')!=manifest['coverage_sha256']:raise ValueError('Coverage bytes differ')
    entries=manifest['checkpoints'];ids=[e['checkpoint_id'] for e in entries]
    if len(ids)!=40 or len(set(ids))!=40 or set(ids)!=set(manifest['parent_checkpoint_ids']):raise ValueError('Original40 source tasks differ')
    primary=[r for r in coverage['rows'] if r['source_arm']=='dense']
    if len(primary)!=144 or sum(r['eligible'] for r in primary)!=40:raise ValueError('Original144/40 coverage differs')
    cfg=manifest['config'];receipts=[]
    for entry in entries:
        path=checkpoint_root/entry['checkpoint_file'];world_path=checkpoint_root/entry['world_file']
        if frozen.sha(path)!=entry['checkpoint_sha256'] or frozen.sha(world_path)!=entry['world_sha256']:
            raise ValueError('Checkpoint/world bytes differ')
        cp=frozen.read(path);world=frozen.read(world_path);anchor=cp['anchor_t']
        if cp['input_sha256']!=entry['input_sha256'] or cp['checkpoint_id']!=entry['checkpoint_id']:raise ValueError('Causal boot identity differs')
        if abs(world['weights'][entry['source_mode']]-entry['mode_prior'])>1e-12:raise ValueError('Mode prior differs')
        if abs(anchor-entry['anchor_t'])>1e-8:raise ValueError('Declared anchor differs')
        if scheme=='original_v21' and anchor>entry['source_first_miss_t']-2.4+1e-8:raise ValueError('Prespecified pre-loss lead differs')
        if scheme=='uniform_08' and abs(anchor-.8)>1e-8:raise ValueError('Uniform anchor differs')
        sensors=cp['prefix_sensors'];decisions=cp['prefix_decisions'];index=cp['anchor_sensor_index']
        if len(sensors)!=index+1 or len(decisions)!=cp['request_id']+1:raise ValueError('Source cut differs')
        if scheme=='cold_t0':
            if (not cp.get('cold_start') or anchor!=0. or index!=-1 or cp['request_id']!=-1
                or cp['phase']!='initial' or sensors or decisions):raise ValueError('Cold input contains a synthetic inherited transaction')
            if cp['state']!=world['initial'] or cp['initial_pending_buffer']!=[cp['state']] or cp['initial_pending_start_t']!=0.:
                raise ValueError('Cold initial physical state/buffer differs')
            blank=dict(misses=0,first_miss=None,lost=False,deadline=None,reid_run=0,recovered=False,failed=False,loss_trigger=None)
            if cp['tracking']!=blank or cp['raw_miss_count']!=0 or cp['raw_miss_age']!=0.:raise ValueError('Cold original t0 Tracking differs')
            original=cp['source_initial_snapshot']
            if any(original[k]!=cp[k] for k in ('state','mask','history_key','tracking')) or original['t']!=0.:
                raise ValueError('Cold source t0 provenance differs')
            obj=frozen.load_world(world)
            tokens,_,_=obj.observation_tokens(obj.initial[None],np.array([0.]))
            mode=cp['source_mode'];mask=sum(1<<k for k,row in enumerate(tokens) if row==tokens[mode])
            history=hashlib.sha256(repr(tokens[mode]).encode()).hexdigest()
            if cp['mask']!=mask or cp['history_key']!=history:raise ValueError('Cold t0 observation-derived belief/history differs')
        else:
            if not sensors:raise ValueError('Warm boot must contain its real anchor sensor')
            last=sensors[-1]
            if (abs(last['t']-anchor)>1e-8 or last['state']!=cp['state'] or last['mask_after']!=cp['mask']
                or last['history_key']!=cp['history_key'] or last['tracking']!=cp['tracking']):raise ValueError('Actual boot state/belief/tracking differs')
        if any(s['reset_after_recovery'] for s in sensors) or cp['tracking']['recovered'] or cp['tracking']['failed']:
            raise ValueError('Boot must precede first real recovery without synthetic reset')
        if any(d['t']>=anchor-1e-8 for d in decisions):raise ValueError('Just-open source request was not excluded')
        if abs(cp['first_fresh_request_t']-anchor)>1e-8 or abs(cp['first_fresh_release_t']-anchor-.3)>1e-8:
            raise ValueError('Natural boundary/fresh release differs')
        receipts.append(dict(checkpoint_id=entry['checkpoint_id'],checkpoint_sha256=frozen.sha(path),
            world_sha256=frozen.sha(world_path),input_sha256=cp['input_sha256'],anchor_t=anchor,
            inherited_sensors=len(sensors),inherited_requests=len(decisions),tracking_preserved=True))
    for file_key,hash_key in (('anchor_rule_v22_file','anchor_rule_v22_sha256'),('request0_feasibility_file','request0_feasibility_sha256')):
        if file_key in manifest and frozen.sha(checkpoint_root/manifest[file_key])!=manifest[hash_key]:raise ValueError('V22 anchor contract receipt differs')
    return dict(status='passed',input_scheme=scheme,source_tasks=144,eligible_sources=40,excluded_sources=104,
        manifest_sha256=frozen.sha(checkpoint_root/'manifest.json'),coverage_sha256=frozen.sha(checkpoint_root/'coverage.json'),
        checkpoints=receipts)

def relabel_result(result,alias):
    """Keep operational metadata while making the public raw label explicit."""
    result['metrics']=dict(result['metrics'],method=alias+'_d200',arm=alias,connector=alias,
        raw_alias=alias,actual_planner_module=ARM_BINDINGS[alias]['module'],
        actual_planner_class=ARM_BINDINGS[alias]['planner_class'],planner_display_name=ARM_BINDINGS[alias]['display_name'],
        execution_method='before_recovery')
    result['resume'].update(raw_alias=alias,actual_planner_module=ARM_BINDINGS[alias]['module'],
        execution_method='before_recovery')
    for d in result['decisions'][result['resume']['inherited_requests']:]:
        trace=(d.get('info') or {}).get('connector')
        if trace is not None:
            trace['internal_method']=trace.get('method');trace['method']=alias
            trace['actual_planner_module']=ARM_BINDINGS[alias]['module']
    return result

def execute_episode(engine,planner_type,world,cfg,alias,checkpoint,*,work_quota=24):
    """Synchronous serial scoped injection, never a frozen file modification."""
    original=engine.V21Planner
    try:
        with patch.object(engine,'V21Planner',planner_type):
            result=engine.resume_episode(world,cfg,'before_recovery',checkpoint,work_quota=work_quota)
    finally:
        if engine.V21Planner is not original:raise RuntimeError('Executor planner reference was not restored')
    return relabel_result(result,alias)

def run(checkpoint_root,out,*,technical=False,checkpoint_ids=None,limit=None,methods=METHODS,
        cpu=None,timing_note='',dry_run=False,scheme='auto'):
    checkpoint_root,out=Path(checkpoint_root),Path(out)
    setup=validate_setup(checkpoint_root,scheme);scheme=setup['input_scheme']
    manifest=frozen.read(checkpoint_root/'manifest.json')
    modules={alias:importlib.import_module(ARM_BINDINGS[alias]['module']) for alias in METHODS}
    engine_name='ravp.execution_recovery_window_chain_v22' if scheme=='cold_t0' else 'ravp.execution_recovery_resume_v21'
    engine=importlib.import_module(engine_name)
    if engine.COMPUTE_SLOT_MS!=100 or engine.TRANSPORT_MS!=200:raise ValueError('Frozen physical clock differs')
    for alias,module in modules.items():
        if not hasattr(module,'Planner') or not hasattr(module,'EXPERIMENT_CONTRACT'):raise ValueError('Missing planner/contract: '+alias)
        if getattr(module,'WORK_QUOTA',WORK_QUOTA)!=WORK_QUOTA:raise ValueError('Planner allocation differs')
    contract=dict(variant='recovery_window_chain_v22',raw_alias_bindings=copy.deepcopy(ARM_BINDINGS),
        baseline_contract=copy.deepcopy(modules['anticipatory_view'].EXPERIMENT_CONTRACT),
        new_contract=copy.deepcopy(modules['before_recovery'].EXPERIMENT_CONTRACT),
        work_quota=24,compute_slot_ms=100,transport_ms=200,source_roster='original40 task IDs; input_scheme recorded separately',
        input_scheme=scheme,executor_module=engine_name,
        execution_contract=copy.deepcopy(getattr(engine,'EXECUTION_CONTRACT',{'parent':'frozenV21'})))
    original_hashes=frozen.source_hashes;original_save=frozen.save;real_import=importlib.import_module
    def hashes():
        values=original_hashes()
        for name in ('experiments/run_recovery_window_chain_v22.py','experiments/run_recovery_phase_switch_v21.py'):
            values[name]=frozen.sha(ROOT/name)
        return dict(sorted(values.items()))
    def episode(world,cfg,alias,checkpoint,*,work_quota):
        return execute_episode(engine,modules[alias].Planner,world,cfg,alias,checkpoint,work_quota=work_quota)
    facade=SimpleNamespace(COMPUTE_SLOT_MS=100,TRANSPORT_MS=200,resume_episode=episode)
    runtime=SimpleNamespace(WORK_QUOTA=24,EXPERIMENT_CONTRACT=contract)
    def select_module(name):
        if name=='ravp.planner_recovery_resume_v21':return runtime
        if name=='ravp.execution_recovery_resume_v21':return facade
        return real_import(name)
    def save(path,value):
        if Path(path).name=='plan.json':
            extra={}
            for file_key,hash_key in (('anchor_rule_v22_file','anchor_rule_v22_sha256'),('request0_feasibility_file','request0_feasibility_sha256')):
                if file_key in manifest:
                    relative=Path('inputs')/manifest[file_key];target=out/relative;target.parent.mkdir(parents=True,exist_ok=True)
                    target.write_bytes((checkpoint_root/manifest[file_key]).read_bytes())
                    if frozen.sha(target)!=manifest[hash_key]:raise ValueError('V22 input contract changed during preparation')
                    extra[file_key]=relative.as_posix();extra[hash_key]=manifest[hash_key]
            value.update(revision='matched_recovery_window_chain_v22',schema='matched_recovery_window_chain_v22',
                stage='technical' if technical else 'formal',arm_bindings=copy.deepcopy(ARM_BINDINGS),
                actual_method_names=[ARM_BINDINGS[m]['display_name'] for m in methods],
                purpose='Phase-switch baseline versus window-chain planner on identical original40 tasks',
                setup_validation=setup,baseline_reference_batch='recovery_phase_switch_v21_exploratory',
                input_scheme=scheme,executor_module=engine_name,anchor_rule_v22=manifest.get('anchor_rule_v22'),
                input_contract_receipts=extra,
                execution='Both aliases use the same declared executor/bootstrap and before_recovery method; only the scoped Planner binding changes')
        return original_save(path,value)
    with patch.object(frozen,'PROTOCOL',PROTOCOL),patch.object(frozen,'source_hashes',hashes), \
            patch.object(frozen,'importlib',SimpleNamespace(import_module=select_module)),patch.object(frozen,'save',save):
        result=frozen.run(checkpoint_root,out,cohort='dense',split='both',methods=methods,
            work_quota=24,repeats=1,technical=technical,checkpoint_ids=checkpoint_ids,limit=limit,
            order_seed=frozen.ORDER_SEED,cpu=cpu,timing_note=timing_note,dry_run=dry_run)
    original_save(out/'setup_validation.json',setup)
    return dict(result,actual_method_names=[ARM_BINDINGS[m]['display_name'] for m in methods])

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--checkpoint-root',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--cpu',type=int);ap.add_argument('--dry-run',action='store_true')
    ap.add_argument('--technical',action='store_true');ap.add_argument('--checkpoint-ids',nargs='+');ap.add_argument('--limit',type=int)
    ap.add_argument('--input-scheme',choices=('auto','original_v21','uniform_08','cold_t0'),default='auto')
    ap.add_argument('--methods',nargs='+',default=list(METHODS));ap.add_argument('--timing-note',default='V22 matched Q24; serial worker; fixed300ms physical release and actual wall timing separate')
    a=ap.parse_args(argv)
    if not a.methods or len(set(a.methods))!=len(a.methods) or any(m not in METHODS for m in a.methods):ap.error('Invalid raw alias roster')
    if a.limit is not None and a.limit<1:ap.error('Positive limit required')
    if not a.technical and (set(a.methods)!=set(METHODS) or a.checkpoint_ids is not None or a.limit is not None):ap.error('Filtered roster requires a separate --technical output')
    result=run(a.checkpoint_root,a.out,technical=a.technical,checkpoint_ids=a.checkpoint_ids,limit=a.limit,
        methods=a.methods,cpu=a.cpu,timing_note=a.timing_note,dry_run=a.dry_run,scheme=a.input_scheme)
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
