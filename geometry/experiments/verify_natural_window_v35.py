"""Verify natural-window commands, candidate costs, release causality and pairing."""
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
sys.path.insert(0, str(ROOT))
from experiments.verify_execution_delay_v12 import pending_reference
from experiments.verify_far_side_v30_pilot import fold_work
from experiments.verify_joint_runtime_v24 import audit_delayed_policy
from experiments.verify_reposition_physics_v25 import (
    case, chord_clearance_reference, clean, dynamics_reference, read, same, sha,
)
from experiments.verify_window_margin_v28 import audit_execution, validate_files
from experiments.verify_window_policy_v32 import first_and_task
from experiments.verify_windows_v2 import (
    _fresh_tracking, observation_tokens_scalar, predict_world_scalar, visible_scalar,
)


METHODS = ('frozen_v32','single_bank','window_state')
PREFIX = 391
EPS = 1e-8


def risk(profile):
    return profile['failed'] or profile['terminal_unconfirmed'] or profile['episodes']>1


def mode_partition(meta,cfg,decision,root,release,modes):
    """Recompute the evidence ending at request, excluding new pending frames."""
    wait = decision['wait_steps']
    cutoff = release-wait
    waiting = np.asarray(decision['waiting_states'])
    samples = np.concatenate((waiting,root[1:cutoff+1]))
    times = decision['t']+np.arange(len(samples))*cfg['dt']
    same(times[-1],decision['planned_t']+cutoff*cfg['dt'],'predicted evidence clock')
    histories,_,_ = observation_tokens_scalar(meta,samples.tolist(),times.tolist())
    groups = defaultdict(list)
    for mode in modes:
        groups[repr(histories[mode])].append(mode)
    cycle = wait+round(cfg['prefix_s']/cfg['dt'])
    for earlier in range(cycle,release,cycle):
        assert len({repr(histories[m][:earlier+1]) for m in modes})==1
    return sorted(tuple(g) for g in groups.values())


def options_for(cost,eligible,safe,blocks,modes,weights,conditional):
    """Find the optimum in the verified finite bank without importing the planner."""
    candidates = [(float(cost[k]@weights),int(k),[int(k)]*len(modes),None)
                  for k in np.flatnonzero(eligible.all(axis=1))]
    if conditional:
        for block in blocks:
            release = block['release_step']
            if release is None or not safe[block['rows'][0]].all():
                continue
            assignment = {}
            for group in block['groups']:
                columns = [modes.index(m) for m in group]
                choices = [k for k in block['rows'] if eligible[k,columns].all()]
                if not choices:
                    break
                index = min(choices,key=lambda k:(cost[k,columns]@weights[columns],k))
                assignment.update({m:index for m in group})
            if set(assignment)==set(modes) and len(set(assignment.values()))>1:
                indices = [assignment[m] for m in modes]
                candidates.append((float(cost[indices,list(range(len(modes)))]@weights),
                                   block['rows'][0],indices,release))
    return min(candidates,key=lambda v:(round(v[0],9),v[3] is not None,v[1]),default=None)


def bank_audit(decision,trace,meta,cfg):
    mode_ids = [m for m in range(6) if decision['mask']&(1<<m)]
    assert trace['modes']==mode_ids and len(mode_ids) in (2,3)
    start = decision['planned_t']
    dt = cfg['dt']
    assert 1.8-EPS<=start<=5.15+EPS
    bank = np.asarray(trace['paths'],float)
    assert len(bank)==trace['charge']
    assert bank.ndim==3 and bank.shape[-1]==5 and np.isfinite(bank).all()
    for row in bank:
        same(row[0],decision['planned_state'],'charged candidate starts at delayed physical state')
        assert all(dynamics_reference(prev,nxt,dt)['valid'] for prev,nxt in zip(row,row[1:]))
    assert hashlib.sha256(np.asarray(bank,dtype='<f8').tobytes()).hexdigest()==trace['bank_sha256']
    times = (round(start/dt)+np.arange(bank.shape[1]))*dt
    end = round((cfg['episode_s']-start)/dt)+1
    assert len(times)>=end
    # The source tail is the already applied command until renewed, coasting
    # only when that command buffer ends.
    previous = pending_reference(decision['pending_buffer'],round(decision['pending_start_t']/dt),
                                 round(start/dt),end-1,dt)
    same(previous[0],decision['planned_state'],'risk gate incumbent at scheduled release')
    pred = [predict_world_scalar(meta,float(t)) for t in times]
    status = [decision['planned_mode_tracking'][m] for m in mode_ids]
    def profile(path,column,mode):
        detection = [visible_scalar(q,x[0][mode],meta['static'],[x[1][mode]],meta['bus_half'],
                                   meta['altitude']) for q,x in zip(path[:end],pred)]
        return first_and_task(detection,times[:end],status[column],cfg)
    def verify_profile(expected, actual):
        assert actual.keys()==expected.keys()
        for key,value in expected.items():
            if value is None or isinstance(value,bool):
                assert actual[key]==value,(key,actual,expected)
            else:
                same(actual[key],value,f'forecast tracking {key}')
    before = [profile(previous,i,m)[0] for i,m in enumerate(mode_ids)]
    for estimated,recorded in zip(before,trace['before'],strict=True):
        verify_profile(estimated,recorded)
    assert any(risk(p) for p in before),'Every evaluated bank requires predicted incumbent risk'

    shape = (len(bank),len(mode_ids))
    cost = np.zeros(shape)
    safe = np.zeros(shape,dtype=bool)
    valid = np.zeros(shape,dtype=bool)
    for k,row in enumerate(bank):
        movement = .01*np.linalg.norm(np.diff(row[:end,:2],axis=0),axis=1).sum()
        movement += .002*np.square(np.diff(row[:end,2:4],axis=0)).sum()/dt
        for i,m in enumerate(mode_ids):
            admitted = all(chord_clearance_reference(meta,cfg,q0,q1,float(t0),float(t1),m)
                           for q0,q1,t0,t1 in zip(row,row[1:],times,times[1:]))
            forecast,_,missed = profile(row,i,m)
            verify_profile(forecast,trace['profiles'][k][i])
            safe[k,i] = admitted
            valid[k,i] = admitted and not risk(forecast)
            cost[k,i] = missed+movement
    same(safe,np.asarray(trace['admitted'],float),'independent full candidate safety matrix')
    same(cost,np.asarray(trace['cost'],float),'independent full candidate cost matrix')
    flattened = [k for block in trace['blocks'] for k in block['rows']]
    assert len(set(flattened))==len(flattened) and all(0<=k<len(bank) for k in flattened)
    assert [b['rows'][0] for b in trace['blocks']]==trace['metadata']['roots']
    assert len(trace['metadata']['candidate_labels'])==len(bank)
    cuts = 0
    for block in trace['blocks']:
        release = block['release_step']
        if release is None:
            continue
        cycle = round(cfg['prefix_s']/dt)+decision['wait_steps']
        assert 0<release<len(times) and release%cycle==0
        root = bank[block['rows'][0]]
        for k in block['rows']:
            same(bank[k,:release+1],root[:release+1],'common prefix through observation-specific release')
        actual = mode_partition(meta,cfg,decision,root,release,mode_ids)
        assert actual==sorted(tuple(g) for g in block['groups'])
        assert len(actual)>1
        cuts += 1

    weights = np.asarray(meta['weights'])[mode_ids]
    weights = weights/weights.sum()
    # Validate exact deterministic tie-breaking against the logged costs, which
    # have already been independently verified above.
    optimum = options_for(np.asarray(trace['cost']),valid,safe,trace['blocks'],
                          mode_ids,weights,trace['rule']=='conditioned')
    observed = trace['alternatives']
    if optimum is None:
        assert observed is None
    else:
        same(optimum[0],observed[0],'minimum finite-bank objective')
        assert list(optimum[1:])==observed[1:]
    for option in decision['info']['joint_trunk']['options']:
        if option.get('natural_window'):
            assert observed is not None and option['prefix_id']==PREFIX and not option['children']
            same(option['states'],bank[observed[1]],'only nominal physical path is stored')
    if observed is not None and observed[3] is not None:
        assignment = {m:bank[observed[2][i]] for i,m in enumerate(mode_ids)}
        cut = audit_delayed_policy(decision,assignment,meta,cfg,consume_pending=True)
        assert any(r['release_step']==observed[3] for r in cut['releases'])
    return Counter(natural_candidate_units=len(bank),natural_candidate_world_pairs=len(bank)*len(mode_ids),
                   natural_split_partitions=cuts,natural_risk_checks=1,
                   natural_scalar_camera_frames=(1+len(bank))*end*len(mode_ids))


def decision_key(d):
    return json.dumps([d[k] for k in ('t','history_key','state','tracking','mask','planned_state',
                                      'pending_start_t','pending_buffer','waiting_states')],separators=(',',':'))


def audit_pair(job):
    folder,cp,entries,cfg,method_order = job
    meta = read(folder/cp['world_file'])
    anchor = read(folder/cp['input_checkpoint_file'])
    inherited = len(anchor['prefix_decisions'])
    counts = Counter()
    raw_arms = {}
    arm_results,causal_requests = {},[]
    banks = {}
    for method in method_order:
        item = entries[method]
        path = folder/item['file']
        assert sha(path)==item['sha256']
        raw = read(path)
        raw_arms[method] = raw
        assert raw['metrics']['mode']==cp['source_mode'] and raw['metrics']['method']==method+'_d200'
        assert raw['decisions'][:inherited]==anchor['prefix_decisions']
        assert raw['sensors'][:len(anchor['prefix_sensors'])]==anchor['prefix_sensors']
        assert raw['resume']['inherited_requests']==inherited
        folded = list(raw['decisions'][:inherited])
        bank_inputs = {}
        events = []
        bank_times = []
        first_route_request = None
        active = None
        for decision in raw['decisions'][inherited:]:
            info = decision['info']
            work = info['candidate_work']
            trace = info.get('natural_window',{})
            if method=='frozen_v32':
                assert not trace
            else:
                assert trace['rule']==('single' if method=='single_bank' else 'conditioned')
            assert all(type(v) is int and v>=0 for k,v in work.items() if k.endswith('_charge'))
            assert work['cap']==24 and work['exact_evaluated']==len(work['units'])
            assert work['total']==work['exact_evaluated']+sum(v for k,v in work.items() if k.endswith('_charge'))<=24
            charge = work.get('natural_window_charge',0)
            assert charge==trace.get('charge',0) and 0<=charge<=8
            if charge:
                counts.update(bank_audit(decision,trace,meta,cfg))
                bank_inputs[decision_key(decision)] = trace
                bank_times.append(decision['external_total_ms'])
            if first_route_request is None and len({m//2 for m in range(6) if decision['mask']&(1<<m)})==1:
                first_route_request = decision['t']
            new = fold_work(decision)
            ledger = new['info']['candidate_work']
            ledger['nominal_bank_charge'] += ledger.pop('natural_window_charge',0)
            folded.append(new)
            if trace.get('selected'):
                choice = trace['alternatives']
                assert info['prefix_id']==PREFIX and choice is not None
                active = (decision['planned_t'],np.asarray(trace['paths'][choice[1]]))
                actual = np.asarray(decision['execution_states'])
                same(actual,active[1][:len(actual)],'applied nominal common root')
                events.append(dict(request=decision['t'],release=decision['release_t'],
                                   projected_split=None if choice[3] is None else active[0]+choice[3]*cfg['dt'],
                                   conditioned=choice[3] is not None,mask=decision['mask']))
                counts['selected_natural_roots']+=1
                counts['selected_conditioned_natural_roots']+=int(choice[3] is not None)
            elif trace.get('retained'):
                assert active is not None and info['prefix_id']==100
                i = round((decision['release_t']-active[0])/cfg['dt'])
                coverage = min(len(decision['execution_states']),round((cfg['episode_s']-decision['release_t'])/cfg['dt'])+1)
                same(decision['execution_states'][:coverage],active[1][i:i+coverage],'retained natural path')
                counts['retained_natural_roots']+=1
            else:
                active = None
        rebuilt,observed = case(dict(raw,decisions=folded),meta,cfg,'early_reposition')
        counts.update(rebuilt['counts'])
        counts.update(audit_execution(raw,meta,cfg))
        for d in raw['decisions'][inherited:]:
            tick = round(d['t']/cfg['dt'])
            # Physical state, in-flight controls and full observed tokens are
            # included; a matching belief mask alone is insufficient.
            information = [tick,observed[:tick+1],d['state'],d['tracking'],
                           d['pending_start_t'],d['pending_buffer'],d['waiting_states']]
            key = hashlib.sha256(json.dumps(clean(information),separators=(',',':')).encode()).hexdigest()
            states = d['execution_states']
            command = None if states is None else hashlib.sha256(np.asarray(states,dtype='<f8').tobytes()).hexdigest()
            causal_requests.append((method,key,command))
        last = raw['sensors'][-1]
        final = _fresh_tracking() if last['reset_after_recovery'] else last['tracking']
        assert raw['final_tracking']==final
        assert raw['metrics']['execution_failure'] is None
        assert raw['metrics']['mission_success']==(not final['failed'] and not final['lost'] and not final['misses'])
        assert raw['metrics']['clearance_violations']==raw['metrics']['dynamics_violations']==0
        actual_path = np.asarray([meta['initial'],*[f['state'] for f in raw['sensors']]])[:,:2]
        path_m = np.linalg.norm(np.diff(actual_path,axis=0),axis=1).sum()
        same(raw['metrics']['path_m'],path_m,'fly distance from issued physical positions')
        banks[method] = bank_inputs
        arm_results[method] = dict(complete=raw['metrics']['mission_success'],losses=len(rebuilt['triggers']),
            miss_seconds=sum(not f['target_detection'] for f in raw['sensors'])*cfg['dt'],
            first=rebuilt['events'][0] if rebuilt['events'] else None, roots=events,
            triggers=rebuilt['triggers'],recoveries=rebuilt['events'],first_route_request=first_route_request,
            natural_attempt_qms=bank_times,
            candidate_calls=len(bank_inputs),path_m=raw['metrics']['path_m'],
            times_ms=[d['external_total_ms'] for d in raw['decisions'][inherited:]])
    initial = [decision_key(raw['decisions'][inherited]) for raw in raw_arms.values()]
    assert len(set(initial))==1
    assert abs(raw_arms[method_order[0]]['decisions'][inherited]['t']-.8)<EPS
    for key in banks['single_bank'].keys() & banks['window_state'].keys():
        a,b = [banks[m][key] for m in ('single_bank','window_state')]
        assert all(a[k]==b[k] for k in ('bank_sha256','modes','blocks','before','cost','admitted'))
        counts['same_input_same_natural_bank']+=1
    contrasts = {}
    for reference,other in (('frozen_v32','single_bank'),('single_bank','window_state'),
                            ('frozen_v32','window_state')):
        sa,sb = [raw_arms[m]['sensors'] for m in (reference,other)]
        different = next(((a,b) for a,b in zip(sa,sb)
                          if not np.allclose(a['state'],b['state'],atol=1e-8,rtol=0)),None)
        ta,tb = [arm_results[m] for m in (reference,other)]
        first_changed = None if different is None else different[1]['t']
        issuing = []
        if first_changed is not None:
            for name in (reference,other):
                issued = max((d for d in raw_arms[name]['decisions']
                              if d['execution_states'] is not None and d['release_t']<first_changed-EPS),
                             key=lambda d:d['release_t'])
                trace = issued['info'].get('natural_window',{})
                issuing.append(dict(method=name,request=issued['t'],release=issued['release_t'],
                                    select_natural=bool(trace.get('selected')),
                                    retain_natural=bool(trace.get('retained'))))
        contrasts[f'{reference}_to_{other}'] = dict(first_pose_difference=first_changed,
            complete_change=int(tb['complete'])-int(ta['complete']),
            uninterrupted_change=int(tb['losses']==0)-int(ta['losses']==0),
            secondary_change=int(tb['losses']>1)-int(ta['losses']>1),
            first_changed_issuing_commands=issuing,
            first_changed_follows_natural_root=first_changed is not None and any(
                 r['release']<first_changed for r in tb['roots']))
    return dict(checkpoint_id=cp['checkpoint_id'],geometry_id=cp['geometry_id'],mode=cp['source_mode'],
                causal_requests=causal_requests,
                counts=dict(counts),arms=arm_results,contrasts=contrasts)


def evaluate(folder,workers):
    plan = read(folder/'plan.json')
    complete = read(folder/'complete.json')
    cfg = plan['config']
    methods = tuple(plan['methods'])
    assert methods==METHODS and plan['schema']=='matched_natural_window_policy_v35'
    assert plan['work_quota']==24 and plan['compute_slot_ms']==100 and plan['transport_ms']==200
    assert cfg['episode_s']==10 and cfg['dt']==.1 and cfg['prefix_s']==.5
    assert complete['status']=='completed' and complete['frozen_sources_unchanged']
    validate_files(folder,plan)
    assert plan['protocol_sha256']==sha(folder/'protocol.md')
    lock_file = folder/'registration_v35.json'
    lock = read(lock_file)
    assert lock['schema']=='natural_windows_v35_registration'
    assert lock['bindings']==plan['arm_bindings']
    assert lock['wrapper_sha256']==plan['source_sha256']['experiments/run_natural_windows_v35.py']
    manifest = read(folder/plan['checkpoint_manifest_file'])
    cohort = next(name for name,cohort in lock['cohorts'].items() if cohort['manifest']==plan['checkpoint_manifest_sha256'])
    coverage = read(folder/plan['coverage_file'])
    assert manifest['enrollment_uses_dense_future_outcomes'] is False
    assert manifest['new_treatment_outcomes_used_for_selection'] is False
    assert len(coverage['rows'])==len(manifest['checkpoints'])==144
    assert all(r['eligible'] for r in coverage['rows'])
    roster = {r['checkpoint_id']:r for r in plan['checkpoints']}
    fields = ('geometry_id','source_mode','checkpoint_id','checkpoint_sha256','world_sha256')
    observed = [{field:r[field] for field in fields} for r in roster.values()]
    observed = sorted(observed,key=lambda r:(r['geometry_id'],r['source_mode']))
    shard_file = folder/'shard_v35.json'
    shard = None
    if shard_file.exists():
        shard = read(shard_file)
        full = lock['full_rows'][cohort]
        names = sorted({r['geometry_id'] for r in full})
        assert shard['parity'] in (0,1) and shard['cohort']==cohort
        assert shard['schema']=='natural_windows_v35_full_cohort_shard'
        selected = names[shard['parity']::2]
        expected_rows = [r for r in full if r['geometry_id'] in selected]
        assert len(full)==144 and len(expected_rows)==72 and len(selected)==12
        assert shard['registered_geometry_order']==names and shard['selected_geometries']==selected
        assert shard['checkpoint_ids']==[r['checkpoint_id'] for r in expected_rows]
        assert shard['complete_registration_sha256']==sha(lock_file)
        assert shard['plan_sha256']==sha(folder/'plan.json')
        options = {'full':expected_rows}
    else:
        options = lock['pilot_rows'] if plan['technical'] else {'full':lock['full_rows'][cohort]}
    selection = next(name for name,rows in options.items() if observed==rows)
    protocol = (folder/'protocol.md').read_text(encoding='utf8')
    assert f'Roster SHA-256 {sha(lock_file)}. Selection {selection} on {cohort}.' in protocol
    expected = {(key,m) for key in roster for m in methods}
    assert len(expected)==plan['expected_episodes']==len(complete['completed_files'])
    products = {(r['checkpoint_id'],r['method']):r for r in complete['completed_files']}
    assert products.keys()==expected
    assert {(r['checkpoint_id'],r['method']) for r in plan['episode_files']}==expected
    jobs = [(folder,cp,{m:products[key,m] for m in methods},cfg,methods) for key,cp in roster.items()]
    if workers==1:
        records=list(map(audit_pair,jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records=list(pool.map(audit_pair,jobs))
    counts=Counter()
    metrics={}
    verified_commands={}
    for each in records:
        counts.update(each['counts'])
        for method,key,command in each.pop('causal_requests'):
            identity=(each['geometry_id'],method,key)
            if identity in verified_commands:
                assert verified_commands[identity]==command,(each['checkpoint_id'],method,key)
                counts['same_history_same_issued_command']+=1
            else:
                verified_commands[identity]=command
    for m in methods:
        outcomes=[r['arms'][m] for r in records]
        timing=np.array([v for r in outcomes for v in r['times_ms']])
        metrics[m]=dict(tasks=len(records),complete=sum(x['complete'] for x in outcomes),
                        uninterrupted=sum(x['losses']==0 for x in outcomes),
                        secondary=sum(x['losses']>1 for x in outcomes),
                        plan_p95_ms=float(np.percentile(timing,95)),
                        plan_above_100ms=int(np.count_nonzero(timing>100)),
                        mean_misses_s=float(np.mean([x['miss_seconds'] for x in outcomes])),
                        roots=sum(len(x['roots']) for x in outcomes),bank_calls=sum(x['candidate_calls'] for x in outcomes))
    return dict(schema='natural_window_v35_independent_audit',status='passed',plan_sha256=sha(folder/'plan.json'),
                cohort=cohort,selection=selection,registration_sha256=sha(lock_file),
                shard_parity=None if shard is None else shard['parity'],
                episodes=len(expected),checkpoints=len(records),counts=dict(counts),metrics=metrics,records=records)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=1)
    a=p.parse_args()
    report=clean(evaluate(a.folder,a.workers))
    with a.out.open('x',encoding='utf8') as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(dict(counts=report['counts'],metrics=report['metrics']),indent=2))
