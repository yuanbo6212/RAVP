"""Measure corridor rebuilding and retention in the physical release loop."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from importlib import import_module
from inspect import getsource
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments import replay_retained_overrun_v54 as retention
from experiments.analyze_corridor_v40 import check_baseline
from experiments.replay_reachable_split_v43 import execute
from experiments.verify_reposition_physics_v25 import chamber, clean, read, sha
from experiments.verify_windows_v2 import observation_tokens_scalar
from experiments.verify_windows_v4 import audit_committed_cubic_safety, audit_cubic_segment
from ravp import execution_recovery_resume_v21 as runtime, planner_corridor_v40
from ravp.late_replan_v55 import LateSurveyReplan
from ravp.observation_aligned_cadence_v47 import Planner
from ravp.retained_common_v54 import release_common, stage_common


ARMS = ('fixed_slot','wall_clock','retention_v54','replan_v55')
STRESS = {'first_only':(35.,0.),'second_only':(0.,105.),'two_overruns':(35.,105.)}


def rebuilding_runtime(first_ms,second_ms):
    source = getsource(runtime.resume_episode)
    replacements = {
        '        elapsed = (time.perf_counter()-started)*1000':
        '''        caller_only_ms = (time.perf_counter()-started)*1000
        ordinal = request_id-source_request
        imposed_ms = FIRST_MS if ordinal==1 else SECOND_MS if ordinal==2 else 0.
        if imposed_ms:
            time.sleep(imposed_ms/1000)
        elapsed = (time.perf_counter()-started)*1000 if imposed_ms else caller_only_ms
        initial_wait = release_steps(TRANSPORT_MS+max(COMPUTE_SLOT_MS,elapsed),c.dt)
        forecast_pending = pending
        base_template,base_branch = template,branch
        contract = planner._early_contract
        late_contract,retained = None,None
        if template is not None and ordinal==1 and initial_wait>reserved:
            attempts = []
            note = dict(attempts=attempts,used=False,reason='recipe_unavailable')
            info['late_replan'] = note
            ledger = info['candidate_work']
            recipe = PREPARE(planner,info['early_window'],pending,t,planner._worlds(snapshot_mask))
            if recipe is not None:
                predicted = release_steps(TRANSPORT_MS+max(COMPUTE_SLOT_MS,
                                          (time.perf_counter()-started)*1000),c.dt)
                note['reason'] = 'outside_certified_release_clock'
                ledger['late_replan_charge'] = 0
                while reserved<predicted<=reserved+2 and len(attempts)<2:
                    late = buffer_slice(buffer,buffer_start,tick,predicted,c.dt)
                    result,detail = recipe.solve(planner,late,snapshot_mask,snapshot_status,run,
                                                 ledger['cap']-ledger['total'])
                    attempts.append(detail)
                    ledger['late_replan_charge'] += detail['row_charge']
                    ledger['total'] += detail['row_charge']
                    note['reason'] = detail['reason']
                    if result is None:
                        break
                    proposed,proposed_contract = result
                    staged,stamp = STAGE_COMMON(planner,info,proposed,proposed_contract,tick+predicted,
                                                reserved,snapshot_mask)
                    now = (time.perf_counter()-started)*1000
                    finished = release_steps(TRANSPORT_MS+max(COMPUTE_SLOT_MS,now),c.dt)
                    detail['completed_wait_steps'] = finished
                    detail['completed_compute_ms'] = now
                    if finished==predicted:
                        template,late_contract,retained = staged,proposed_contract,stamp
                        if branch is not None:
                            branch = dict(branch,anchor=template[-1,:2])
                        note['reason'] = 'awaiting_release_state'
                        break
                    ledger['replan_stage_probe_charge'] = ledger.get('replan_stage_probe_charge',0) + ledger.pop(
                        'retained_common_charge',0)
                    note['reason'] = 'replan_changed_release_clock'
                    predicted = finished
        else:
            template,retained = STAGE_COMMON(planner,info,template,contract,round(solve_t/c.dt),reserved,snapshot_mask)
            if retained is not None and branch is not None:
                branch = dict(branch,anchor=template[-1,:2])
        if retained is not None or 'late_replan' in info:
            elapsed = (time.perf_counter()-started)*1000
        spent = max(COMPUTE_SLOT_MS,elapsed)
        actual_wait = release_steps(TRANSPORT_MS+spent,c.dt)
        release_t = (tick+actual_wait)*c.dt
        if late_contract is not None and late_contract['origin']!=tick+actual_wait:
            template,branch,late_contract,retained = base_template,base_branch,None,None
            info['late_replan']['reason'] = 'replan_changed_release_clock'
        if actual_wait!=reserved:
            pending = buffer_slice(buffer,buffer_start,tick,actual_wait,c.dt)''',
        "            release_t=solve_t,wait_steps=reserved,quantization_ms=reserved*c.dt*1000-COMPUTE_SLOT_MS-TRANSPORT_MS,":
        '''            release_t=release_t,wait_steps=actual_wait,quantization_ms=actual_wait*c.dt*1000-spent-TRANSPORT_MS,
            planner_only_ms=caller_only_ms,compute_wall_used_ms=spent,extra_initial_ms=imposed_ms,
            forecast_waiting_states=forecast_pending,unslipped_template=base_template,
            unslipped_branch=base_branch,retained_common=retained,''',
        '            continuous_arrival_t=t+(COMPUTE_SLOT_MS+TRANSPORT_MS)/1000,':
        '            continuous_arrival_t=t+(spent+TRANSPORT_MS)/1000,',
        "        buffer = replay(np.asarray(decision['template_states'],float),state,c.dt)":
        '''        cut_template = np.asarray(decision['template_states'],float)
        rebuilt_contract = decision.pop('_prepared_replan',None)
        if rebuilt_contract is not None:
            note = decision['info']['late_replan']
            oldmask = decision['mask']
            if (tick==rebuilt_contract['origin'] and 0<mask and mask&oldmask==mask and
                    set(planner._worlds(mask)).issubset(rebuilt_contract['rows']) and
                    np.allclose(state,cut_template[0],atol=1.e-9,rtol=0.)):
                planner._early_contract = rebuilt_contract
                note.update(used=True,reason='applied',realized_mask=mask)
            else:
                cut_template = decision['unslipped_template']
                decision['retained_common'] = None
                decision['selected_branch'] = decision['unslipped_branch']
                note['reason'] = 'release_state_or_support_changed'
        if decision['request_id']>source_request:
            if decision.get('retained_common') is not None:
                cut_template = RELEASE_COMMON(planner,decision,state,tick,mask)
            elif rebuilt_contract is not None and decision['info']['late_replan']['used']:
                decision['retained_commit_cap'] = note['attempts'][-1]['common_commit_steps']
            decision['applied_template'] = cut_template
        buffer = replay(cut_template,state,c.dt)''',
        "        commit = min(prefix_steps,max(0,len(buffer)-1-decision['reserved_steps']))":
        """        commit = min(prefix_steps,max(0,len(buffer)-1-decision['reserved_steps']),
                     decision.get('retained_commit_cap',prefix_steps))""",
        "        decisions.append(decision)":
        "        if late_contract is not None:\n            decision['_prepared_replan'] = late_contract\n        decisions.append(decision)",
    }
    for old,new in replacements.items():
        assert source.count(old)==1
        source = source.replace(old,new)
    bindings = dict(vars(runtime),V21Planner=Planner,FIRST_MS=first_ms,SECOND_MS=second_ms,
                    PREPARE=LateSurveyReplan.prepare,STAGE_COMMON=stage_common,RELEASE_COMMON=release_common)
    exec(compile(source,__file__,'exec'),bindings)
    return bindings['resume_episode']


def verify_rebuild(raw,meta,cfg):
    fresh = raw['decisions'][raw['resume']['inherited_requests']:]
    first = fresh[0]
    note = first['info'].get('late_replan',{})
    result = dict(reason=note.get('reason','not_required'),used=bool(note.get('used')),
                  attempts=[{k:v for k,v in d.items() if k not in ('paths','mode_tracking')}
                            for d in note.get('attempts',())],checked_intervals=0)
    if not result['used']:
        return result
    certified = note['attempts'][-1]
    dt = cfg['dt']
    origin = round(certified['assumed_release_s']/dt)
    cut = round(certified['split_s']/dt)-origin
    request_tick = round(certified['request_split_s']/dt)
    assert first['release_t']==origin*dt
    assert first['committed_steps']==certified['common_commit_steps']
    assert note['realized_mask']==first['release_mask']
    paths = np.asarray(certified['paths'])
    assignments = {int(mode):row for mode,row in certified['assignments'].items()}
    clock = (origin+np.arange(paths.shape[1]))*dt
    past = np.vstack((first['waiting_states'],paths[0,1:request_tick-origin+1]))
    ticks = (round(first['t']/dt)+np.arange(len(past)))*dt
    tokens,_,_ = observation_tokens_scalar(meta,past,ticks)
    groups = {}
    for mode in range(6):
        groups.setdefault(tokens[mode],[]).append(mode)
    assert list(groups.values())==certified['groups']
    assert all(len({assignments[m] for m in g})==1 for g in groups.values())
    for mode in range(6):
        row = paths[assignments[mode]]
        assert np.array_equal(row[:cut+1],paths[0,:cut+1])
        for a,b,t0,t1 in zip(row,row[1:],clock,clock[1:]):
            audit_cubic_segment(a,b,dt)
            audit_committed_cubic_safety(meta,cfg,a,b,t0,t1,1<<mode)
            result['checked_intervals'] += 1
        trace,loss,events,status,prior = chamber(meta,cfg,row,clock[0],mode,
                                                 task=certified['mode_tracking'][mode])
        assert len(loss)+int(prior)==len(events)<=1 and trace[-1][1]
        assert not any(status[k] for k in ('lost','failed','misses'))
    np.testing.assert_allclose(first['release_state'],paths[0,0],atol=1.e-9,rtol=0.)
    assert first['info']['early_window']['corridor']['split_release_s']==certified['split_s']
    result.update(released_s=first['release_t'],expected_split_s=certified['split_s'],
                  retention_used=sum(q.get('retained_release',{}).get('used',False) for q in fresh),
                  actual_split_issued=any(q['release_t']==certified['split_s'] and
                      q['info']['early_window']['issued'] and q['info']['early_window']['stage']=='suffix' for q in fresh))
    return result


def replay(job):
    sample,builder_module,conditions,out,run_modes = job
    entry,cfg,files,digest = sample
    anchor,meta,archive = map(read,files)
    name,mode = entry['geometry_id'],entry['source_mode']
    if run_modes and mode not in run_modes:
        return []
    prior = retention.prior
    method = import_module(builder_module).build_corridor
    rows = []
    for condition in conditions:
        first,second = STRESS[condition]
        control = retention.with_second_dwell(prior.wall.adapted_runtime,second)
        loops = dict(fixed_slot=control('fixed_slot',first),wall_clock=control('wall_clock',first),
                     retention_v54=retention.retained_runtime(first,second),replan_v55=rebuilding_runtime(first,second))
        raw = {}
        offset = mode%len(ARMS)
        for arm in ARMS[offset:]+ARMS[:offset]:
            with (patch.object(runtime,'resume_episode',loops[arm]),patch.object(planner_corridor_v40,'Planner',Planner)):
                raw[arm] = clean(execute(method,meta,cfg,anchor))
        fixed = raw['fixed_slot']
        check_baseline(fixed,archive)
        counts = {}
        for arm,episode in raw.items():
            normalized = normalize(episode)
            audit = prior.wall.audit(normalized,meta,anchor,cfg,'fixed_slot' if arm=='fixed_slot' else 'wall_clock')
            if arm in ('retention_v54','replan_v55'):
                audit['absorbed_slips'] = sum(q.get('retained_release',{}).get('used',False) for q in episode['decisions'])
            if arm=='replan_v55':
                audit['rebuild'] = verify_rebuild(episode,meta,cfg)
            comparison = episode['decisions'][episode['resume']['inherited_requests']]
            nominal = fixed['decisions'][fixed['resume']['inherited_requests']]
            assert comparison.get('unslipped_template',comparison['template_states'])==nominal['template_states']
            fn = out/f'{name}_mode{mode}_{condition}_{arm}.json.gz'
            with gzip.open(fn,'wt',encoding='utf8') as stream:
                json.dump(episode,stream,ensure_ascii=False,allow_nan=False,separators=(',',':'))
            counts[arm] = dict(audit,file=fn.name,sha256=sha(fn))
        rows.append(dict(geometry=name,mode=mode,condition=condition,archive_sha256=digest,**counts))
        counts54,counts55 = counts['retention_v54'],counts['replan_v55']
        print(name,mode,condition,'old',counts54['success'],'new',counts55['success'],counts55['rebuild']['reason'],
              [round(q['actual_release_s'],1) for q in counts55['requests'][:2]],flush=True)
    return rows


def normalize(data):
    first = data['resume']['inherited_requests']
    return dict(data,decisions=data['decisions'][:first]+[
        dict(q,template_states=q.get('applied_template',q['template_states'])) for q in data['decisions'][first:]])


def summarize(rows):
    result = {}
    for condition in sorted({r['condition'] for r in rows}):
        cases = [r for r in rows if r['condition']==condition]
        report = result[condition] = {}
        for arm in ARMS:
            group = [r[arm] for r in cases]
            calls = [q for r in group for q in r['requests']]
            early = [r['requests'][0] for r in group]
            second = [r['requests'][1] for r in group]
            rebuild = [r['rebuild'] for r in group if 'rebuild' in r]
            lp_timings = [d['lp_ms'] for r in rebuild for d in r['attempts'] if 'lp_ms' in d]
            report[arm] = dict(tasks=len(group),success=sum(r['success'] for r in group),
                secondary_losses=sum(r['secondary'] for r in group),
                physical_failures=sum(r['physical_execution_failure'] is not None for r in group),
                cubic_failures=sum(len(r['cubic_failures']) for r in group),
                postcut_checked_intervals=sum(r['checked_intervals'] for r in rebuild),
                rebuilt=sum(r['used'] for r in rebuild),rebuild_reasons=Counter(r['reason'] for r in rebuild),
                absolute_split_preserved=sum(r.get('actual_split_issued',False) for r in rebuild),
                retained_slips=sum(r.get('absorbed_slips',0) for r in group),
                first_release_s=Counter(round(q['actual_release_s'],1) for q in early),
                second_release_s=Counter(round(q['actual_release_s'],1) for q in second),
                first_p95_ms=float(np.quantile([q['counted_wall_ms'] for q in early],.95)),
                all_p95_ms=float(np.quantile([q['counted_wall_ms'] for q in calls],.95)),
                lp_p95_ms=float(np.quantile(lp_timings,.95)) if lp_timings else None,
                q_peak=max(q['candidate_units'] for q in calls if q['candidate_units'] is not None),
                confirmations_s=Counter(r['first_confirm_s'] for r in group if r['first_confirm_s'] is not None))
    return result


def run(args):
    seeds,pins = retention.prior.source_cases(args.folders,args.maps,args.archive_arm,args.cohort)
    args.out.mkdir(parents=True,exist_ok=False)
    jobs = [(s,args.builder,args.conditions,args.out,args.modes) for s in seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for group in pool.map(replay,jobs) for r in group]
    assert len(rows)==len(args.maps)*(len(args.modes) if args.modes else 6)*len(args.conditions)
    rows.sort(key=lambda r:(r['geometry'],r['mode'],r['condition']))
    payload = dict(schema='v55_late_replan_measured_release',source_sha256=sha(__file__),
                   solver_sha256=sha(ROOT/'ravp/late_replan_v55.py'),base_runtime_sha256=sha(runtime.__file__),
                   builder_sha256=sha(import_module(args.builder).__file__),pin=pins,conditions=args.conditions,
                   transport_ms=200,compute_floor_ms=100,candidate_cap=24,summary=summarize(rows),rows=rows)
    with (args.out/'summary.json').open('x',encoding='utf8') as stream:
        json.dump(clean(payload),stream,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps(clean(payload['summary']),ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--folders',type=Path,nargs=2,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--maps',nargs='+',default=('hard_5612','hard_5613'))
    parser.add_argument('--modes',nargs='+',type=int,choices=range(6))
    parser.add_argument('--cohort',default='development_v54')
    parser.add_argument('--archive-arm',default='prescreen_candidates_v54')
    parser.add_argument('--builder',default='ravp.prescreen_candidates_v54')
    parser.add_argument('--conditions',nargs='+',choices=STRESS,default=tuple(STRESS))
    parser.add_argument('--workers',type=int,default=2)
    run(parser.parse_args())
