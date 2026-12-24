"""Pair two observed-turn planners with and without synthetic caller dwell."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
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

from experiments import replay_late_replan_v55 as prior, replay_observed_turn_v56 as observed
from experiments import replay_release_span_v56 as span
from experiments.extract_recovery_checkpoints_v19 import write
from experiments.probe_release_slack_v56 import verify_intervals
from experiments.verify_windows_v2 import observation_tokens_scalar
from ravp import shared_prescreen_v55
from ravp.traffic_turn_v57 import prepare_turn


ARMS = ('observed_v56','observed_v57')
CONDITIONS = {'natural':(0.,0.),'two_overruns':(35.,105.)}


def measured_runtime():
    source = getsource(span.span_runtime)
    marker = '        release_t = (tick+actual_wait)*c.dt\n'
    extra = '''        if ordinal==2 and actual_wait<=reserved+1 and info.get('early_window',{}).get('issued'):
            first = decisions[-1]
            if first['info'].get('early_window',{}).get('issued') and len(planner._worlds(snapshot_mask))==3:
                earlier = time.perf_counter()
                end = buffer_slice(buffer,buffer_start,tick,reserved+1,c.dt)
                ledger = info['candidate_work']
                turn,turn_note = PREPARE_TURN(planner,first,end,t,snapshot_mask,snapshot_status,run,
                                              ledger['cap']-ledger['total'],reserved)
                ledger['traffic_turn_charge'] = turn_note['row_charge']
                ledger['total'] += turn_note['row_charge']
                turn_note.update(used=False,turn_wall_ms=(time.perf_counter()-earlier)*1000)
                info['traffic_turn'] = turn_note
                elapsed = (time.perf_counter()-started)*1000
                spent = max(COMPUTE_SLOT_MS,elapsed)
                actual_wait = release_steps(TRANSPORT_MS+spent,c.dt)
                if turn is not None:
                    chosen = turn.select(tick+actual_wait)
                    elapsed = (time.perf_counter()-started)*1000
                    spent = max(COMPUTE_SLOT_MS,elapsed)
                    completed_wait = release_steps(TRANSPORT_MS+spent,c.dt)
                    if completed_wait!=actual_wait:
                        actual_wait = completed_wait
                        chosen = turn.select(tick+actual_wait)
                    if chosen is None:
                        turn_note['reason'] = 'missed_turn_release_span'
                    else:
                        template,late_contract,retained,attempt = chosen
                        branch = dict(branch,anchor=template[-1,:2])
                        turn_note.update(reason='awaiting_release_state',attempts=[attempt])
                        info['late_replan'] = turn_note
'''
    assert source.count(marker)==1
    source = source.replace(marker,extra+marker).replace('PREPARE_SPAN=prepare_span,STAGE_COMMON=stage_common',
        'PREPARE_SPAN=prepare_span,PREPARE_TURN=prepare_turn,STAGE_COMMON=stage_common')
    cache_marker = '    bindings = dict(vars(prior),prepare_span=prepare_span)'
    assert source.count(cache_marker)==1
    source = source.replace(cache_marker,'    bindings = dict(vars(prior),prepare_span=prepare_span,prepare_turn=prepare_turn)')

    # Reuse a recipe prepared by the first late-release solve within this episode.
    prepare_source = getsource(span.prepare_span)
    cache_site = '    world,cfg,d = planner.w,planner.c,planner.d\n'
    assert prepare_source.count(cache_site)==1
    prepared = dict(vars(sys.modules[span.prepare_span.__module__]))
    exec(compile(prepare_source.replace(cache_site,'    planner._vehicle_turn_recipe = recipe\n'+cache_site),
                 __file__,'exec'),prepared)
    bindings = dict(vars(span),prepare_span=prepared['prepare_span'],prepare_turn=prepare_turn)
    exec(compile(source,__file__,'exec'),bindings)
    return bindings['span_runtime']


def audit_fast_turn(raw, meta, cfg, mode):
    decisions = raw['decisions'][raw['resume']['inherited_requests']:]
    first,second = decisions[:2]
    note = second['info'].get('traffic_turn',{})
    report = dict(used=bool(note.get('used')),reason=note.get('reason','unreached'),
                  turn_wall_ms=note.get('turn_wall_ms'))
    if not report['used']:
        return report
    detail, = note['attempts']
    dt = cfg['dt']
    origin = round(second['release_t']/dt)
    solver = round(detail['solver_release_s']/dt)
    assert origin in (solver-1,solver)
    assert solver==round((second['t']+.4)/dt)
    assert second['committed_steps']==detail['common_commit_steps']
    assert detail['assumed_release_s']==second['release_t']
    full = np.asarray(detail['paths'])
    np.testing.assert_allclose(second['release_state'],full[0,0],atol=1.e-9,rtol=0.)
    held = prior.retention.prior.wall.continuation(second['pending_buffer'],second['pending_start_t'],second['t'],
                                                  solver-round(second['t']/dt),dt)[-2:]
    np.testing.assert_allclose([raw['sensors'][j-1]['state'] for j in (solver-1,solver)],held,atol=1.e-9,rtol=0.)
    cut = round(detail['split_s']/dt)-origin
    request = round(detail['request_split_s']/dt)
    past = np.vstack((second['waiting_states'],full[0,1:request-origin+1]))
    stamps = (round(second['t']/dt)+np.arange(len(past)))*dt
    tokens,_,_ = observation_tokens_scalar(meta,past,stamps)
    assignments = detail['assignments']
    assert sorted(assignments)==[m for m in range(6) if second['mask'] & (1<<m)]
    assert len({tokens[m] for m in assignments})==len(assignments)
    clock = (origin+np.arange(full.shape[1]))*dt
    for m,row in assignments.items():
        assert np.array_equal(full[row,:cut+1],full[0,:cut+1])
        verify_intervals(full[row],clock,meta,cfg,1<<m)
        samples,loss,events,status,was_lost = prior.chamber(meta,cfg,full[row],clock[0],m,
                                                         task=detail['mode_tracking'][m])
        assert samples[-1][1] and len(events)==len(loss)+int(was_lost)<=1
        assert not any(status[k] for k in ('lost','failed','misses'))
    fork, = [q for q in decisions if q['release_t']==detail['split_s']]
    assert fork['mask']==1<<mode and fork['info']['early_window']['active_rows']==[assignments[mode]]
    assert fork['info']['early_window']['stage']=='suffix'
    np.testing.assert_allclose(fork['execution_states'][:len(full[0,cut:])],full[assignments[mode],cut:],atol=1.e-9,rtol=0.)
    return dict(report,release_s=second['release_t'],split_s=fork['release_t'],observed_mask=second['mask'],
                attempts=1,rows=len(full),row=assignments[mode])


def pair(job):
    case,conditions,out = job
    entry,cfg,files,digest = case
    anchor,meta,archived = map(prior.read,files)
    pinned = archived['decisions'][archived['resume']['inherited_requests']]
    geometry,mode = entry['geometry_id'],entry['source_mode']
    result = []
    for i,condition in enumerate(conditions):
        setting = CONDITIONS[condition]
        arms = {'observed_v56':observed.observed_runtime(True)(*setting),'observed_v57':measured_runtime()(*setting)}
        order = ARMS if (mode+i)%2==0 else ARMS[::-1]
        row = dict(geometry=geometry,mode=mode,condition=condition,input_sha256=digest,order=order)
        q2 = []
        for name in order:
            with (patch.object(prior.runtime,'resume_episode',arms[name]),
                  patch.object(prior.planner_corridor_v40,'Planner',prior.Planner)):
                raw = prior.clean(prior.execute(shared_prescreen_v55.build_corridor,meta,cfg,anchor))
            fresh = raw['decisions'][raw['resume']['inherited_requests']:]
            assert all(fresh[0][key]==pinned[key] for key in ('state','mask','t','history_key','tracking','planned_state'))
            assert fresh[0]['unslipped_template']==pinned['template_states']
            measured = prior.retention.prior.wall.audit(prior.normalize(raw),meta,anchor,cfg,'wall_clock')
            timing = audit_fast_turn(raw,meta,cfg,mode) if name=='observed_v57' else observed.audit_turn(raw,meta,cfg,mode)
            q2.append((fresh[1]['t'],fresh[1]['state'],fresh[1]['mask'],fresh[1]['tracking']))
            file = out/f'{geometry}_mode{mode}_{condition}_{name}.json.gz'
            with gzip.open(file,'wt',encoding='utf8') as stream:
                json.dump(raw,stream,separators=(',',':'),allow_nan=False)
            row[name] = dict(measured,turn=timing,file=file.name,sha256=prior.sha(file))
        row['matched_second_request'] = q2[0]==q2[1]
        result.append(row)
        print(geometry,mode,condition,row['matched_second_request'],
              [(a,row[a]['success'],row[a]['first_confirm_s'],row[a]['turn']['reason']) for a in ARMS],flush=True)
    return result


def summarize(rows, conditions):
    result = {}
    for condition in conditions:
        cases = [r for r in rows if r['condition']==condition]
        table = result[condition] = {'matched_second_request':sum(p['matched_second_request'] for p in cases)}
        for arm in ARMS:
            trials = [r[arm] for r in cases]
            first = [r['requests'][0] for r in trials]
            second = [r['requests'][1] for r in trials]
            turns = [r['turn'] for r in trials if r['turn']['used']]
            calls = [q for p in trials for q in p['requests']]
            table[arm] = dict(success=sum(r['success'] for r in trials),secondary=sum(r['secondary'] for r in trials),
                cubic_failures=sum(len(r['cubic_failures']) for r in trials),physical_failures=sum(bool(r['physical_execution_failure']) for r in trials),
                turns=len(turns),turn_status=Counter(t['turn']['reason'] for t in trials),
                releases=Counter(round(t['release_s'],1) for t in turns),
                first_p95_ms=np.quantile([q['counted_wall_ms'] for q in first],.95),
                second_p95_ms=np.quantile([q['counted_wall_ms'] for q in second],.95),
                pooled_p95_ms=np.quantile([q['counted_wall_ms'] for q in calls],.95),
                q_peak=max(q['candidate_units'] for q in calls if q['candidate_units'] is not None),
                confirmation_s=[(r['geometry'],r['mode'],r[arm]['first_confirm_s']) for r in cases])
    return result


def run(args):
    cases,pins = prior.retention.prior.source_cases(args.folders,('hard_5612','hard_5613'),
                                                   'shared_prescreen_v55','development_v55')
    args.out.mkdir(parents=True,exist_ok=False)
    context = mp.get_context('fork')
    assigned, stop = context.Value('i',0), context.Event()
    loads = []
    try:
        for cpu in args.contention_cpus:
            ready = context.Event()
            worker = context.Process(target=span.maintain_contention,args=(cpu,ready,stop))
            worker.start()
            loads.append(worker)
            assert ready.wait(10)
        with ProcessPoolExecutor(max_workers=len(args.worker_cpus),mp_context=context,initializer=span.worker_pin,
                                 initargs=(assigned,args.worker_cpus)) as pool:
            rows = [r for pack in pool.map(pair,[(s,args.conditions,args.out) for s in cases]) for r in pack]
    finally:
        stop.set()
        for worker in loads:
            worker.join(10)
            assert worker.exitcode==0
    summary = summarize(rows,args.conditions)
    write(args.out/'summary.json',prior.clean(dict(schema='v57_observed_turn_measured_comparison',
        source_sha256=prior.sha(__file__),turn_sha256=prior.sha(ROOT/'ravp/traffic_turn_v57.py'),
        input=pins,conditioning=CONDITIONS,contention=args.contention_cpus,cpus=args.worker_cpus,
        transport_ms=200,quota=24,summary=summary,rows=rows)))
    print(json.dumps(prior.clean(summary)),flush=True)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('folders',nargs=2,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--conditions',nargs='+',choices=CONDITIONS,default=tuple(CONDITIONS))
    p.add_argument('--worker-cpus',nargs=2,type=int,default=(22,23))
    p.add_argument('--contention-cpus',nargs='*',type=int,default=())
    run(p.parse_args())
