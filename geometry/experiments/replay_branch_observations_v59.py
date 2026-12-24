"""Replay real V58 branch states with one late or missed camera report."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,dataclass
import gzip
from inspect import getsource
import json
import multiprocessing as mp
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments.audit_late_replan_release_v55 import episode, fresh
from experiments.extract_recovery_checkpoints_v19 import write
from experiments.replay_integrated_bridge_v53 import source_cases
from experiments.replay_reachable_split_v43 import execute
from experiments.replay_release_span_v56 import worker_pin
from experiments.replay_staggered_policy_v58 import stage_runtime
from experiments.staggered_execution_v58 import PEERS, StaggeredPlanner, peer_extension
from experiments.verify_reposition_physics_v25 import clean,read,sha
from experiments.verify_windows_v2 import observation_tokens_scalar
from experiments.verify_windows_v4 import audit_committed_cubic_safety,audit_cubic_segment
from ravp import execution_recovery_resume_v21 as runtime, planner_corridor_v40, shared_prescreen_v55
from ravp.planner_early_window_v39 import TAIL
from ravp.planner_natural_window_v35 import task_risk


ARMS = ('request_selection','release_selection')
OBS_WINDOW = (67,68)


@dataclass(frozen=True)
class Condition:
    name: str
    tolerant: bool = True
    delay_tick: int | None = None
    miss_tick: int | None = None


CHANNELS = {c.name:c for c in (
    Condition('archived_exact',tolerant=False),Condition('tolerant_clean'),
    Condition('late_6p7',delay_tick=67),Condition('late_6p8',delay_tick=68),
    Condition('false_negative_6p7',miss_tick=67),Condition('false_negative_6p8',miss_tick=68),
)}


class Sensor:
    """Allow one unknown target miss across two frames for every hypothesis."""
    def __init__(self, condition):
        self.condition = condition
        self.queue = []
        self.penalties = np.zeros(6,dtype=int)
        self.log = []

    def update(self,tokens,mask,actual,tick):
        physical = tokens[actual]
        seen,location,bus = physical
        missed = tick==self.condition.miss_tick and seen
        observed = (False,None,bus) if missed else (seen,location,bus)
        arrival = tick+int(tick==self.condition.delay_tick)
        self.queue.append((arrival,tick,tuple(tokens),observed))
        due = []
        prior = mask
        next_queue = []
        for delivery,capture,prediction,measurement in self.queue:
            if delivery>tick:
                next_queue.append((delivery,capture,prediction,measurement))
                continue
            candidate = 0
            for mode,token in enumerate(prediction):
                if not mask&(1<<mode):
                    continue
                exact = token==measurement
                admissible_extra_miss = (self.condition.tolerant and capture in OBS_WINDOW and
                    not measurement[0] and token[0] and token[2]==measurement[2] and self.penalties[mode]<1)
                if exact or admissible_extra_miss:
                    candidate |= 1<<mode
                    self.penalties[mode] += int(not exact)
            mask = candidate
            due.append(dict(source=capture,delivery=delivery,observed=measurement,posterior=mask))
        self.queue = next_queue
        assert mask&(1<<actual), (tick,actual,mask,due)
        self.log.append(dict(tick=tick,physical=physical,reported=observed,actual_false_negative=bool(missed),
                             prior=prior,posterior=mask,received=due))
        return mask,observed


def planner_type(arm,contract):
    class BoundaryPlanner(StaggeredPlanner):
        def reset_episode(self):
            super().reset_episode()
            self._early_seen = True
            self._early_contract = contract
            self.armed = None

        def decide(self,method,t,state,mask,status):
            self.armed = None
            policy = self._early_contract
            if arm!='release_selection' or policy is None:
                return super().decide(method,t,state,mask,status)
            tick = round(t/self.d.dt)
            origin = policy['origin']
            cut = tick-origin
            scheduled = tick==origin+policy['cut']
            events = policy.get('events')
            if events is not None:
                scheduled = scheduled or (tick==events['peer_release'] and not mask&~PEERS)
            if not scheduled:
                return super().decide(method,t,state,mask,status)
            modes = self._worlds(mask)
            assignment = policy['rows']
            if any(m not in assignment for m in modes):
                return super().decide(method,t,state,mask,status)
            candidates = sorted({assignment[m] for m in modes})
            paths = policy['bank'][candidates,cut:]
            if len(candidates)<=1 or not np.allclose(paths[:,0],state,atol=1.e-8,rtol=0.):
                return super().decide(method,t,state,mask,status)
            times = (tick+np.arange(paths.shape[1]))*self.d.dt
            clear,_,profiles = self._check_early(paths,times,modes)
            eligible = {row:sum(1<<m for m,s,p in zip(modes,c,trial,strict=True) if s and not task_risk(p))
                        for row,c,trial in zip(candidates,clear,profiles,strict=True)}
            expected = {m:asdict(self.wait_tracking[m]) for m in modes}
            cap = self.work_quota
            charge = len(candidates)
            self.work_quota -= charge
            try:
                record,info = super().decide(method,t,state,mask,status)
            finally:
                self.work_quota = cap
            work = info['candidate_work']
            work.update(cap=cap,onboard_suffix_charge=charge,total=work['total']+charge)
            info['onboard_precheck'] = dict(validated_row_support=eligible,request_mask=mask,cut_tick=tick)
            self.armed = dict(policy=policy,tick=tick,cut=cut,request_mask=mask,valid=eligible,expected=expected)
            return record,info

        def onboard_select(self,decision,state,mask,status):
            live = self.armed
            base = decision['template_states']
            if live is None or round(decision['release_t']/self.d.dt)!=live['tick']:
                return base,None,None
            self.armed = None
            assert mask and mask&live['request_mask']==mask
            policy = live['policy']
            modes = self._worlds(mask)
            rows = [row for row,support in live['valid'].items() if mask&support==mask]
            note = dict(applied=False,release_support=mask,reason='no_shared_valid_row')
            if not rows:
                return base,None,note
            pick = min(rows,key=lambda r:(-sum(policy['rows'][m]==r for m in modes),r))
            path = policy['bank'][pick,live['cut']:]
            if not np.allclose(path[0],state,atol=1.e-8,rtol=0.):
                return base,None,dict(note,reason='release_state_mismatch')
            if not all(live['expected'][m]==asdict(status) for m in modes):
                return base,None,dict(note,reason='release_tracking_mismatch')
            self._early_contract = dict(policy,rows={m:pick for m in modes})
            branch = dict(mask=mask,nominal_branch_mask=mask,tail_id=TAIL+1,anchor=path[-1,:2])
            return path,branch,dict(note,applied=True,selected_row=pick,reason='received_support_covered')

    return BoundaryPlanner


def sensor_runtime(channel,planner):
    source = stage_runtime(getsource(runtime.resume_episode))
    replace = {
        '            mask = mask_update(current,mask,mode)':
            '            mask,reported = SENSOR.update(current,mask,mode,tick+1)\n            current[mode] = reported',
        '            seen = bool(det[0,mode])': '            seen = bool(reported[0])',
        "        buffer = replay(np.asarray(decision['template_states'],float),state,c.dt)":
            '''        template,conditional,event = planner.onboard_select(decision,state,mask,status)
        if event is not None:
            decision['onboard_release'] = event
        if conditional is not None:
            decision['selected_branch'] = conditional
        buffer = replay(np.asarray(template,float),state,c.dt)''',
        "            mask_at_issue = decision['mask']":
            '''            event = decision.get('onboard_release',{})
            mask_at_issue = event['release_support'] if event.get('applied') else decision['mask']''',
    }
    for old,new in replace.items():
        assert source.count(old)==1
        source = source.replace(old,new)
    bindings = dict(vars(runtime),V21Planner=planner,SENSOR=channel,PEER_EXTENSION=peer_extension)
    exec(compile(source,__file__,'exec'),bindings)
    return bindings['resume_episode']


def boundary(reference,cfg):
    dt = cfg['dt']
    r0,r1 = fresh(reference)[:2]
    turn = r1['info'].get('traffic_turn',{})
    repair = r0['info'].get('late_replan',{})
    receipt = turn if turn.get('used') else repair
    if receipt.get('used'):
        detail = receipt['attempts'][-1]
        origin = round(detail['assumed_release_s']/dt)
        cut = round(detail['split_s']/dt)-origin
        contract = dict(origin=origin,cut=cut,root=0,bank=np.asarray(detail['paths']),
                        rows={int(m):i for m,i in detail['assignments'].items()})
        if 'events' in detail:
            contract['events'] = detail['events']
    else:
        trace = r0['info']['early_window']
        assert trace['issued']
        chosen = trace['selection']
        contract = dict(origin=round(r0['planned_t']/dt),cut=chosen['cut'],root=chosen['root'],
                        bank=np.asarray(trace['paths']),rows=dict(zip(trace['modes'],chosen['assignment'],strict=True)))
    assert contract['origin']+contract['cut'] in (70,71)
    frozen = reference['sensors'][:66]
    last = frozen[-1]
    inherited = reference['decisions'][:last['request_id']+1]
    waiting = inherited[-1]
    assert round(last['t']/dt)==66 and last['phase']=='waiting'
    assert round(waiting['t']/dt)==64 and round(waiting['release_t']/dt)==67
    inherited[-1] = dict(waiting,template_states=waiting.get('applied_template',waiting['template_states']))
    miss = 0
    for sample in reversed(frozen):
        if sample['target_detection']:
            break
        miss += 1
    anchor = dict(anchor_t=last['t'],anchor_sensor_index=len(frozen)-1,request_id=last['request_id'],
        source_mode=reference['metrics']['mode'],phase=last['phase'],tracking=last['tracking'],state=last['state'],
        mask=last['mask_after'],history_key=last['history_key'],raw_miss_count=miss,prefix_sensors=frozen,
        prefix_decisions=inherited,source_recovery_event=None,checkpoint_id='v59@6.6')
    return anchor,contract


def audit(raw,reference,meta,cfg,anchor,sensor,contract):
    dt = cfg['dt']
    true_mode = raw['metrics']['mode']
    assert true_mode==anchor['source_mode']
    fresh = raw['decisions'][raw['resume']['inherited_requests']:]
    assert fresh and round(fresh[0]['t']/dt) in (67,68)
    q = fresh[0]
    all_states = np.asarray([meta['initial'],*[s['state'] for s in raw['sensors']]])
    clock = np.arange(len(all_states))*dt
    predictions,detected,_ = observation_tokens_scalar(meta,all_states,clock)
    charge = []
    for record in fresh:
        assert record['transport_ms']==200 and record['modeled_compute_ms']==100
        work = record['info'].get('candidate_work')
        if work is not None:
            assert work['total']==work['exact_evaluated']+sum(v for k,v in work.items() if k.endswith('_charge'))<=24
            charge.append(work['total'])

    independent = Sensor(sensor.condition)
    posterior = int(anchor['mask'])
    first_singleton = None
    target = 1<<true_mode
    for tick in range(67,len(clock)):
        tokens = [m[tick] for m in predictions]
        assert bool(tokens[true_mode][0])==detected[tick][true_mode]
        posterior,reported = independent.update(tokens,posterior,true_mode,tick)
        sample = raw['sensors'][tick-1]
        assert sample['mask_after']==posterior and sample['target_detection']==bool(reported[0])
        assert sample['observation']==clean(reported)
        if posterior==target and first_singleton is None:
            first_singleton = tick
    assert clean(sensor.log)==clean(independent.log)
    lookup = {row['tick']:row for row in independent.log}
    request_tick,release_tick = (round(q[k]/dt) for k in ('t','release_t'))
    assert q['mask']==lookup[request_tick]['posterior'] and q['release_mask']==lookup[release_tick]['posterior']
    sealed_cut = contract['origin']+contract['cut']
    assert all(a['state']==b['state'] for a,b in zip(raw['sensors'][:sealed_cut],reference['sensors'][:sealed_cut],strict=True))
    failures = []
    for k,(a,b) in enumerate(zip(all_states,all_states[1:])):
        try:
            audit_cubic_segment(a,b,dt)
            audit_committed_cubic_safety(meta,cfg,a,b,clock[k],clock[k+1],target)
        except AssertionError as reason:
            failures.append(dict(tick=k+1,error=str(reason)))
    native = q['info']['early_window']
    release = q.get('onboard_release',{})
    applied = release.get('applied',False)
    if applied:
        valid = q['info']['onboard_precheck']['validated_row_support'][release['selected_row']]
        assert valid&release['release_support']==release['release_support']==q['release_mask']
        expected = contract['bank'][release['selected_row'],release_tick-contract['origin']:]
        np.testing.assert_allclose(q['execution_states'][:len(expected)],expected,atol=1.e-8,rtol=0.)
    if sensor.condition.name=='archived_exact':
        assert raw['recovery_events']==reference['recovery_events']
        assert [s['state'] for s in raw['sensors']]==[s['state'] for s in reference['sensors']]
    losses = [s['t'] for s in raw['sensors'] if s['tracking']['loss_trigger']==s['t']]
    confirmations = [e['recovered_at'] for e in raw['recovery_events']]
    native_suffix = native.get('stage') in ('suffix','staggered_suffix') and native.get('issued',False)
    original_release = 70 if contract.get('events') and true_mode==5 else 71
    equivalent_cut = bool((applied or native_suffix) and release_tick<=original_release)
    if equivalent_cut:
        row = contract['bank'][contract['rows'][true_mode],release_tick-contract['origin']:]
        execution = q['execution_states']
        length = min(len(row),len(execution))
        equivalent_cut = bool(np.allclose(execution[:length],row[:length],atol=1.e-8,rtol=0.))
    return dict(success=raw['metrics']['mission_success'],secondary=len(losses)>1,losses=losses,confirmed=confirmations,
        physical_failure=raw['metrics']['execution_failure'],cubic_failures=failures,peak_q=max(charge),
        hinted_false_negative=any(e['actual_false_negative'] for e in sensor.log),
        request_s=q['t'],release_s=q['release_t'],request_mask=q['mask'],release_mask=q['release_mask'],
        source_branch_release_s=original_release*dt,source_tree=bool(contract.get('events')),
        first_singleton_s=None if first_singleton is None else first_singleton*dt,
        planned_suffix=native_suffix,onboard_suffix=applied,original_cut_suffix=equivalent_cut,
        reason=release.get('reason',native.get('reason',native.get('stage'))),
        cut_planning_ms=q['external_total_ms'],all_planning_ms=[r['external_total_ms'] for r in fresh],
        packet_window=[row for row in independent.log if row['tick']<=72])


def pair(job):
    seed,folder,source,source_arm,channels,out = job
    entry,cfg,paths,_ = seed
    meta = read(paths[1])
    name,mode = entry['geometry_id'],entry['source_mode']
    source_code = source['condition']
    raw = episode(folder,source[source_arm])
    anchor,contract = boundary(raw,cfg)
    outputs = []
    for channel in channels:
        row = dict(geometry=name,mode=mode,source_condition=source_code,channel=channel,
                   source_trial_sha256=source[source_arm]['sha256'])
        for arm in ARMS if mode%2==0 else ARMS[::-1]:
            sensor = Sensor(CHANNELS[channel])
            planner = planner_type(arm,contract)
            resumer = sensor_runtime(sensor,planner)
            with (patch.object(runtime,'resume_episode',resumer),patch.object(planner_corridor_v40,'Planner',planner)):
                result = clean(execute(shared_prescreen_v55.build_corridor,meta,cfg,anchor))
            info = audit(result,raw,meta,cfg,anchor,sensor,contract)
            result['sensor_delivery'] = clean(sensor.log)
            file = out/f'{name}_{mode}_{source_code}_{channel}_{arm}.json.gz'
            with gzip.open(file,'wt',encoding='utf8') as stream:
                json.dump(result,stream,separators=(',',':'),allow_nan=False)
            row[arm] = dict(info,file=file.name,sha256=sha(file))
        outputs.append(row)
    print(name,mode,source_code,[(r['channel'],r['request_selection']['success'],r['release_selection']['success'])
                                for r in outputs],flush=True)
    return outputs


def summarize(rows,channels):
    by_channel = {}
    for channel in channels:
        selected = [r for r in rows if r['channel']==channel]
        paired = Counter((p['request_selection']['success'],p['release_selection']['success']) for p in selected)
        group = by_channel[channel] = dict(paired={f'{int(a)}->{int(b)}':v for (a,b),v in paired.items()})
        for arm in ARMS:
            samples = [r[arm] for r in selected]
            group[arm] = dict(trials=len(samples),success=sum(s['success'] for s in samples),
                suffix_at_cut=sum(s['original_cut_suffix'] for s in samples),request_suffix=sum(s['planned_suffix'] for s in samples),
                onboard_suffix=sum(s['onboard_suffix'] for s in samples),secondary=sum(s['secondary'] for s in samples),
                first_singleton_s=Counter(s['first_singleton_s'] for s in samples),
                observed_false_negatives=sum(s['hinted_false_negative'] for s in samples),
                physical_failures=sum(bool(s['physical_failure']) for s in samples),
                cubic_failures=sum(len(s['cubic_failures']) for s in samples),peak_q=max(s['peak_q'] for s in samples),
                cut_p95_ms=np.quantile([s['cut_planning_ms'] for s in samples],.95))
    return by_channel


def run(args):
    seeds,pins = source_cases(args.folders,('hard_5612','hard_5613'),'shared_prescreen_v55','development_v55')
    archived = read(args.source/'summary.json')
    by_case = {(r['geometry'],r['mode'],r['condition']):r for r in archived['rows']}
    args.out.mkdir(parents=True,exist_ok=False)
    jobs = [(s,args.source,by_case[s[0]['geometry_id'],s[0]['source_mode'],condition],args.source_arm,args.channels,args.out)
            for s in seeds for condition in args.conditions]
    context = mp.get_context('fork')
    assigned = context.Value('i',0)
    with ProcessPoolExecutor(max_workers=len(args.cpus),mp_context=context,initializer=worker_pin,
                             initargs=(assigned,args.cpus)) as pool:
        rows = [row for values in pool.map(pair,jobs) for row in values]
    assert len(rows)==len(jobs)*len(args.channels)
    summary = summarize(rows,args.channels)
    write(args.out/'summary.json',clean(dict(schema='v59_recorded_branch_causal_observation_replay',
        source_sha256=sha(__file__),frozen_v58_receipt=sha(args.source/'summary.json'),pins=pins,
        arm=args.source_arm,conditions=args.conditions,channels={k:asdict(CHANNELS[k]) for k in args.channels},
        fixed_transport_ms=200,fixed_compute_slot_ms=100,candidate_cap=24,
        scope='Resume with V58 physical states and pending control at 6.6; early and peer/common branches use the archived bank. '
        'Transport delays only support evidence; an injected negative also reaches the local tracking automaton. '
        'Measured wall time is recorded but does not shift the frozen slot.',summary=summary,rows=rows)))
    print(json.dumps(clean(summary)),flush=True)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('folders',type=Path,nargs=2)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--source-arm',default='staggered_v58')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cpus',type=int,nargs='+',default=(22,23))
    p.add_argument('--channels',nargs='+',choices=CHANNELS,default=tuple(CHANNELS))
    p.add_argument('--conditions',nargs='+',choices=('natural','two_overruns','long_second'),default=('natural','two_overruns'))
    run(p.parse_args())
