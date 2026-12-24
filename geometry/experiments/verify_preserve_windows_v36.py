"""Verify V36 release revalidation against scalar sensing and issued controls."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.verify_far_side_v30_pilot import fold_work
from experiments.verify_natural_window_v35 import bank_audit, decision_key, risk
from experiments.verify_reposition_physics_v25 import (
    case, chord_clearance_reference, clean, dynamics_reference, read, same, sha,
)
from experiments.verify_window_margin_v28 import audit_execution, validate_files
from experiments.verify_window_policy_v32 import first_and_task
from experiments.verify_windows_v2 import (
    _equal, _fresh_tracking, observation_tokens_scalar, predict_world_scalar, visible_scalar,
)


ARMS = ('rolling_v35','preserve_v36')
PRESERVE_PREFIX = 392
EPS = 1e-8


def root_contract(decision,trace):
    _,root,rows,cut = trace['alternatives']
    if cut is None:
        return None
    return dict(created=decision['planned_t'],mask=decision['mask'],root=root,
                rows=dict(zip(trace['modes'],rows,strict=True)),states=np.asarray(trace['paths']),
                split=cut,bank_sha256=trace['bank_sha256'])


def expected_proof(contract,decision,meta,cfg):
    """Independently reconstruct the eligibility, clock and outcome proof."""
    output = dict(charge=0,stage='idle',applied=False)
    if contract is None:
        return output
    dt = cfg['dt']
    mask = decision['mask']
    modes = [m for m in range(6) if mask&(1<<m)]
    tick = round(decision['planned_t']/dt)
    origin = round(contract['created']/dt)
    offset = tick-origin
    cut = contract['split']
    if not 0<offset<=cut or (mask&contract['mask'])!=mask:
        return dict(output,stage='expired')
    bank = contract['states']
    nominal = bank[contract['root']]
    assignment = [contract['rows'][m] for m in modes]
    output.update(created_t=contract['created'],split_t=(origin+cut)*dt,
                  mask=mask,assignment=assignment,bank_sha256=contract['bank_sha256'])
    if not np.allclose(nominal[offset],decision['planned_state'],rtol=0.,atol=EPS):
        return dict(output,stage='state_mismatch')
    before = offset<cut
    if not before and len(set(assignment))!=1:
        return dict(output,stage='observations_unresolved')
    if before:
        wait = decision['wait_steps']
        first,last = offset-wait,cut-wait
        poses = nominal[first:last+1]
        times = (origin+np.arange(first,last+1))*dt
        same(times[0],decision['t'],'earliest forecast token time is the current request')
        same(times[-1],output['split_t']-wait*dt,'last token precedes the delayed release')
        if len(poses)>=wait+1:
            same(poses[:wait+1],decision['waiting_states'],'retained path uses the issued pending prefix')
        tokens,_,_ = observation_tokens_scalar(meta,poses.tolist(),times.tolist())
        matching = defaultdict(set)
        for m,k in zip(modes,assignment,strict=True):
            matching[repr(tokens[m])].add(k)
        if any(len(indices)>1 for indices in matching.values()):
            return dict(output,stage='projected_observations_unresolved')
    count = len(nominal)-offset
    times = (tick+np.arange(count))*dt
    end = round((cfg['episode_s']-decision['planned_t'])/dt)+1
    forecast = [predict_world_scalar(meta,float(t)) for t in times]
    outcomes,safety = [],[]
    for m,k in zip(modes,assignment,strict=True):
        states = bank[k,offset:]
        if before:
            same(states[:cut-offset+1],nominal[offset:cut+1],'branches retain a common prefix to release')
        same(states[0],decision['planned_state'],'revalidation does not reset position, velocity or yaw')
        assert all(dynamics_reference(a,b,dt)['valid'] for a,b in zip(states,states[1:]))
        admitted = all(chord_clearance_reference(meta,cfg,a,b,float(t0),float(t1),m)
                       for a,b,t0,t1 in zip(states,states[1:],times,times[1:]))
        det = [visible_scalar(s,f[0][m],meta['static'],[f[1][m]],meta['bus_half'],meta['altitude'])
               for s,f in zip(states[:end],forecast)]
        status = decision['planned_mode_tracking'][m]
        profile,_,_ = first_and_task(det,times[:end],status,cfg)
        outcomes.append(profile)
        safety.append(admitted)
    output.update(charge=len(set(assignment)),safety=safety,outcomes=outcomes)
    if not all(safety) or any(map(risk,outcomes)):
        return dict(output,stage='continuation_invalid')
    if count<=round(cfg['prefix_s']/dt)+decision['wait_steps']:
        return dict(output,stage='insufficient_command_buffer')
    issued = contract['root'] if before else assignment[0]
    stage = 'common_prefix' if before else 'observed_nominal' if issued==contract['root'] else 'observed_suffix'
    return dict(output,stage=stage,retained_row=issued,path=bank[issued,offset:].tolist(),
                compatible_observation=not before)


def outcome(raw,rebuilt,cfg):
    last = raw['sensors'][-1]
    final = _fresh_tracking() if last['reset_after_recovery'] else last['tracking']
    complete = not (final['failed'] or final['lost'] or final['misses'])
    assert raw['final_tracking']==final and raw['metrics']['mission_success']==complete
    assert raw['metrics']['execution_failure'] is None
    assert raw['metrics']['clearance_violations']==raw['metrics']['dynamics_violations']==0
    first = rebuilt['events'][0] if rebuilt['events'] else None
    triggers = rebuilt['triggers']
    return dict(complete=complete,uninterrupted=not triggers,losses=len(triggers),
                first=first,events=rebuilt['events'],triggers=triggers,secondary=len(triggers)>1,
                secondary_3s=len(triggers)>1 and first is not None and triggers[1]['trigger']<=first['recovered_at']+3+EPS,
                missed_frames=sum(not f['target_detection'] for f in raw['sensors']),
                path_m=raw['metrics']['path_m'])


def audit_arm(raw,arm,anchor,meta,cfg):
    inherited = len(anchor['prefix_decisions'])
    assert inherited==raw['resume']['inherited_requests']
    assert raw['decisions'][:inherited]==anchor['prefix_decisions']
    assert raw['sensors'][:len(anchor['prefix_sensors'])]==anchor['prefix_sensors']
    assert raw['metrics']['planner_display_name']==arm
    counts = Counter()
    timings = []
    events = []
    folded = raw['decisions'][:inherited].copy()
    inputs = []
    contract = None
    for decision in raw['decisions'][inherited:]:
        info = decision['info']
        work = info['candidate_work']
        trace = info['natural_window']
        proof = info['window_preservation']
        expected = expected_proof(contract,decision,meta,cfg)
        fields = {'same_command','normal_prefix_id','applied'}
        observed = {k:v for k,v in proof.items() if k not in fields}
        _equal(observed,{k:v for k,v in expected.items() if k!='applied'},'independent release proof')
        assert proof['charge']==work['window_preserve_charge']
        assert work['cap']==24 and work['exact_evaluated']==len(work['units'])
        charges = [v for k,v in work.items() if k.endswith('_charge')]
        assert all(type(v) is int and v>=0 for v in charges)
        assert work['total']==work['exact_evaluated']+sum(charges)<=24
        counts['window_preserve_units']+=proof['charge']
        counts[f"{arm}_{proof['stage']}_requests"]+=1
        if proof['applied'] or proof.get('same_command'):
            assert arm=='preserve_v36' and expected['stage'] in ('common_prefix','observed_suffix')
            assert not (proof['applied'] and proof.get('same_command'))
            issued = decision['execution_states']
            recorded = expected['path']
            if proof['applied']:
                assert info['prefix_id']==PRESERVE_PREFIX
                assert not trace['selected'] and not trace['retained']
                same(issued,recorded,'issued command equals the scalar-validated saved path')
                counts[f"applied_{proof['stage']}"]+=1
            else:
                used = round(cfg['prefix_s']/cfg['dt'])+decision['wait_steps']+1
                same(issued[:used],recorded[:used],'same command through the next delayed release')
                counts[f"same_{proof['stage']}_commands"]+=1
            events.append(dict(request=decision['t'],release=decision['release_t'],
                               split=proof['split_t'],mask=decision['mask'],stage=proof['stage'],
                               applied=proof['applied']))
        elif arm=='preserve_v36':
            assert expected['stage'] not in ('common_prefix','observed_suffix')
        if arm=='rolling_v35':
            assert not proof['applied'] and not proof.get('same_command')
        if trace['charge']:
            assert trace['charge']==work['natural_window_charge']
            counts.update(bank_audit(decision,trace,meta,cfg))
        context = None if contract is None else [contract[k] for k in ('created','mask','root','split','rows','bank_sha256')]
        key = [decision_key(decision),context]
        inputs.append(dict(key=key,proof=observed,bank=trace.get('bank_sha256'),
                           issued=decision['execution_states'],applied=proof['applied']))
        if proof['stage']!='common_prefix':
            contract = None
        if trace['selected']:
            assert info['prefix_id']==391 and trace['alternatives'] is not None
            k = trace['alternatives'][1]
            actual = decision['execution_states']
            same(actual,trace['paths'][k][:len(actual)],'new common root is applied before being cached')
            candidate = root_contract(decision,trace)
            if candidate is not None:
                contract = candidate
                counts[f'{arm}_cached_roots']+=1
        d = fold_work(decision)
        ledger = d['info']['candidate_work']
        ledger['nominal_bank_charge']+=ledger.pop('natural_window_charge')+ledger.pop('window_preserve_charge')
        folded.append(d)
        timings.append(decision['external_total_ms'])
    rebuilt,histories = case(dict(raw,decisions=folded),meta,cfg,'early_reposition')
    counts.update(rebuilt['counts'])
    counts.update(audit_execution(raw,meta,cfg))
    causal = []
    for decision,ctx in zip(raw['decisions'][inherited:],inputs,strict=True):
        tick = round(decision['t']/cfg['dt'])
        payload = [histories[:tick+1],*ctx['key']]
        key = hashlib.sha256(json.dumps(clean(payload),sort_keys=True,separators=(',',':')).encode()).hexdigest()
        command = None if ctx['issued'] is None else hashlib.sha256(np.asarray(ctx['issued'],dtype='<f8').tobytes()).hexdigest()
        causal.append((key,command))
    return dict(metrics=outcome(raw,rebuilt,cfg),times_ms=timings,preservation=events),counts,inputs,causal


def verify_pair(job):
    folder,checkpoint,rows,cfg = job
    meta = read(folder/checkpoint['world_file'])
    anchor = read(folder/checkpoint['input_checkpoint_file'])
    counts = Counter()
    raw,records,inputs,causal = {},{},{},{}
    for arm in ARMS:
        p = folder/rows[arm]['file']
        assert sha(p)==rows[arm]['sha256']
        raw[arm] = read(p)
        assert raw[arm]['metrics']['mode']==checkpoint['source_mode']
        records[arm],local,inputs[arm],causal[arm] = audit_arm(raw[arm],arm,anchor,meta,cfg)
        counts.update(local)
    assert inputs[ARMS[0]][0]['key']==inputs[ARMS[1]][0]['key']
    other = {json.dumps(r['key'],sort_keys=True):r for r in inputs[ARMS[1]]}
    for ref in inputs[ARMS[0]]:
        match = other.get(json.dumps(ref['key'],sort_keys=True))
        if match is None:
            continue
        _equal(ref['proof'],match['proof'],'same input and contract have same revalidation')
        assert ref['bank']==match['bank']
        counts['same_input_same_proof_and_bank']+=1
        if not match['applied']:
            same(ref['issued'],match['issued'],'same input without application')
    first = next((b['t'] for a,b in zip(raw[ARMS[0]]['sensors'],raw[ARMS[1]]['sensors'])
                  if not np.allclose(a['state'],b['state'],atol=EPS,rtol=0)),None)
    return dict(checkpoint_id=checkpoint['checkpoint_id'],geometry_id=checkpoint['geometry_id'],
                mode=checkpoint['source_mode'],arms=records,counts=dict(counts),
                first_physical_divergence=first,causal=causal)


def verify_roster(folder,plan):
    register = folder/'registration_v36.json'
    receipt = read(folder/'roster_v36.json')
    lock = read(register)
    assert receipt['schema']=='preserve_windows_v36_roster_receipt'
    assert receipt['complete_registration_sha256']==sha(register)
    assert receipt['plan_sha256']==sha(folder/'plan.json')
    cohort,selection = receipt['cohort'],receipt['selection']
    assert lock['bindings']==plan['arm_bindings']
    assert receipt['selected_conditions']==lock['selected_rosters'][cohort][selection]
    fields = ('geometry_id','source_mode','checkpoint_id','checkpoint_sha256','world_sha256')
    selected = sorted([{k:r[k] for k in fields} for r in plan['checkpoints']],
                      key=lambda r:(r['geometry_id'],r['source_mode']))
    assert selected==receipt['selected_conditions']
    assert f'Registration SHA-256 {sha(register)}. {cohort}, {selection}.' in (folder/'protocol.md').read_text(encoding='utf8')
    manifest = read(folder/plan['checkpoint_manifest_file'])
    coverage = read(folder/plan['coverage_file'])
    assert not manifest['enrollment_uses_dense_future_outcomes']
    assert not manifest['new_treatment_outcomes_used_for_selection']
    assert all(row['eligible'] for row in coverage['rows'])
    assert len(manifest['checkpoints'])==len(coverage['rows'])==144
    return dict(cohort=cohort,selection=selection,registration_sha256=sha(register))


def summarize(records):
    output = {}
    for arm in ARMS:
        rows = [r['arms'][arm] for r in records]
        metrics = [r['metrics'] for r in rows]
        times = [v for r in rows for v in r['times_ms']]
        confirmed = [r['first']['recovery_time_s'] for r in metrics if r['first'] is not None]
        output[arm] = dict(tasks=len(rows),complete=sum(r['complete'] for r in metrics),
                           uninterrupted=sum(r['uninterrupted'] for r in metrics),
                           secondary=sum(r['secondary'] for r in metrics),
                           secondary_3s=sum(r['secondary_3s'] for r in metrics),
                           first_confirmed=len(confirmed),
                           initial_losses=sum(r['losses']>0 for r in metrics),
                           first_p95_s=None if not confirmed else np.percentile(confirmed,95),
                           mean_path_m=np.mean([r['path_m'] for r in metrics]),
                           plan_p95_ms=np.percentile(times,95),plan_above_100ms=sum(ms>100 for ms in times))
    return output


def evaluate(folder,workers):
    plan = read(folder/'plan.json')
    complete = read(folder/'complete.json')
    assert plan['schema']=='matched_preserve_window_policy_v36' and tuple(plan['methods'])==ARMS
    assert (plan['work_quota'],plan['compute_slot_ms'],plan['transport_ms'])==(24,100,200)
    cfg = plan['config']
    assert cfg['episode_s']==10 and cfg['dt']==.1 and cfg['prefix_s']==.5
    assert complete['status']=='completed' and complete['frozen_sources_unchanged']
    assert plan['protocol_sha256']==sha(folder/'protocol.md')
    validate_files(folder,plan)
    registration = verify_roster(folder,plan)
    checkpoints = {r['checkpoint_id']:r for r in plan['checkpoints']}
    expected = {(key,arm) for key in checkpoints for arm in ARMS}
    files = {(r['checkpoint_id'],r['method']):r for r in complete['completed_files']}
    assert files.keys()==expected and len(files)==complete['episodes']==plan['expected_episodes']
    assert {(r['checkpoint_id'],r['method']) for r in plan['episode_files']}==expected
    jobs = [(folder,c,{arm:files[key,arm] for arm in ARMS},cfg) for key,c in checkpoints.items()]
    if workers==1:
        records = list(map(verify_pair,jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records = list(pool.map(verify_pair,jobs))
    counts,commands = Counter(),{}
    for row in records:
        counts.update(row['counts'])
        for arm,request in row.pop('causal').items():
            for key,command in request:
                identity = (row['geometry_id'],arm,key)
                if identity in commands:
                    assert commands[identity]==command
                    counts['same_sensor_history_same_command']+=1
                else:
                    commands[identity] = command
    return dict(schema='preserve_windows_v36_independent_audit',status='passed',
                plan_sha256=sha(folder/'plan.json'),episodes=len(files),checkpoints=len(records),
                registration=registration,counts=dict(counts),metrics=summarize(records),records=records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=1)
    a = p.parse_args()
    result = clean(evaluate(a.folder,a.workers))
    with a.out.open('x',encoding='utf8') as f:
        json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({k:result[k] for k in ('registration','counts','metrics')},indent=2))
