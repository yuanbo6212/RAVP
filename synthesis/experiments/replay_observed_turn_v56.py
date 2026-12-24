"""Pair the observed-vehicle turn with the stock V56 measured closed loop."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from inspect import getsource
import json
import multiprocessing as mp
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import replay_late_replan_v55 as prior
from experiments import replay_release_span_v56 as span
from experiments.extract_recovery_checkpoints_v19 import write
from experiments.probe_release_slack_v56 import verify_intervals
from experiments.verify_windows_v2 import observation_tokens_scalar
from ravp import shared_prescreen_v55
from ravp.traffic_turn_v56 import earlier_turn


def observed_runtime(early_optics):
    prepare_source = getsource(span.prepare_span)
    cache_site = "    world,cfg,d = planner.w,planner.c,planner.d\n"
    assert prepare_source.count(cache_site)==1
    prepared = dict(vars(sys.modules[span.prepare_span.__module__]))
    exec(compile(prepare_source.replace(cache_site,"    planner._vehicle_turn_recipe = recipe\n"+cache_site),
                 __file__,'exec'),prepared)
    source = getsource(span.span_runtime)
    before = "        release_t = (tick+actual_wait)*c.dt\n"
    extra = '''        if ordinal==2 and actual_wait==reserved+1 and info.get('early_window',{}).get('issued'):
            first = decisions[-1]
            if first['info'].get('late_replan',{}).get('used') and len(planner._worlds(snapshot_mask))==3:
                ledger = info['candidate_work']
                delayed = buffer_slice(buffer,buffer_start,tick,actual_wait,c.dt)
                result,attempt = EARLIER_TURN(planner,first,delayed,t,snapshot_mask,snapshot_status,run,
                                              ledger['cap']-ledger['total'],reserved)
                ledger['traffic_turn_charge'] = attempt['row_charge']
                ledger['total'] += attempt['row_charge']
                spent = max(COMPUTE_SLOT_MS,(time.perf_counter()-started)*1000)
                elapsed = spent
                actual_wait = release_steps(TRANSPORT_MS+spent,c.dt)
                info['traffic_turn'] = dict(reason=attempt['reason'],used=False)
                if result is not None and tick+actual_wait==result[1]['origin']:
                    template,late_contract = result
                    retained = None
                    branch = dict(branch,anchor=template[-1,:2])
                    info['late_replan'] = info['traffic_turn']
                    info['late_replan']['attempts'] = [attempt]
                elif result is not None:
                    info['traffic_turn']['reason'] = 'missed_turn_release_frame'
'''
    assert source.count(before)==1
    source = source.replace(before,extra+before).replace('PREPARE_SPAN=prepare_span,STAGE_COMMON=stage_common',
        'PREPARE_SPAN=prepare_span,EARLIER_TURN=earlier_turn,STAGE_COMMON=stage_common')
    source = source.replace('bindings = dict(vars(prior),prepare_span=prepare_span)',
                             'bindings = dict(vars(prior),prepare_span=prepare_span,earlier_turn=earlier_turn)')
    bindings = dict(vars(span),earlier_turn=partial(earlier_turn,early_optics=early_optics),
                    prepare_span=prepared['prepare_span'])
    exec(compile(source,__file__,'exec'),bindings)
    return bindings['span_runtime']


def audit_turn(raw, meta, config, mode):
    decisions = raw['decisions'][raw['resume']['inherited_requests']:]
    first, second = decisions[:2]
    turn = second['info'].get('traffic_turn',{})
    if not turn.get('used'):
        return dict(used=False, reason=turn.get('reason','joint_stage_unreached'))
    check = turn['attempts'][0]
    chosen = np.asarray(check['paths'])
    dt = config['dt']
    origin = round(second['release_t']/dt)
    cut = round(check['split_s']/dt)-origin
    sense = round(check['request_split_s']/dt)
    stamps = (origin + np.arange(chosen.shape[1]))*dt
    assert second['t']==1.6 and second['mask']==21 and second['committed_steps']==check['common_commit_steps']
    assert first['info']['late_replan']['used'] and first['release_mask']==63
    assert round(check['assumed_release_s']/dt)==origin and sense==68
    np.testing.assert_allclose(second['release_state'],first['execution_states'][origin-round(first['release_t']/dt)],
                               atol=1.e-9,rtol=0.)
    assert raw['sensors'][round(second['t']/dt)-1]['mask_after']==second['mask']
    previous = np.asarray(second['waiting_states'])
    past = np.vstack((previous,chosen[0,1:sense-origin+1]))
    times = (round(second['t']/dt)+np.arange(len(past)))*dt
    measurements,_,_ = observation_tokens_scalar(meta,past,times)
    assert len({measurements[m] for m in (0,2,4)})==3
    for m,row in check['assignments'].items():
        np.testing.assert_array_equal(chosen[row,:cut+1],chosen[0,:cut+1])
        verify_intervals(chosen[row],stamps,meta,config,1<<int(m))
    fork, = [q for q in decisions if q['release_t']==check['split_s']]
    represented = check['assignments'][mode]
    assert fork['mask']==1<<mode and fork['info']['early_window']['active_rows']==[represented]
    assert fork['info']['early_window']['stage']=='suffix'
    expected = chosen[represented,cut:]
    np.testing.assert_allclose(fork['execution_states'][:len(expected)],expected,atol=1.e-9,rtol=0.)
    return dict(used=True, reason='applied', release_s=second['release_t'], split_s=fork['release_t'],
                traffic_support=second['mask'], row=represented, native_second_ms=second['external_total_ms'])


def pair(job):
    entry,config,files,digest,out,early_optics = job
    anchor,meta,archive = map(prior.read,files)
    geometry,mode = entry['geometry_id'],entry['source_mode']
    schedulers = {'release_span':span.span_runtime(35.,105.), 'observed_turn':observed_runtime(early_optics)(35.,105.)}
    if mode%2:
        schedulers = dict(reversed(tuple(schedulers.items())))
    result = dict(geometry=geometry, mode=mode, source_sha256=digest)
    for arm,loop in schedulers.items():
        with (patch.object(prior.runtime,'resume_episode',loop),
              patch.object(prior.planner_corridor_v40,'Planner',prior.Planner)):
            raw = prior.clean(prior.execute(shared_prescreen_v55.build_corridor,meta,config,anchor))
        fresh = raw['decisions'][raw['resume']['inherited_requests']:]
        pinned = archive['decisions'][archive['resume']['inherited_requests']]
        assert all(fresh[0][key]==pinned[key] for key in ('t','state','mask','tracking','history_key','planned_t'))
        measured = prior.retention.prior.wall.audit(prior.normalize(raw),meta,anchor,config,'wall_clock')
        turn = audit_turn(raw,meta,config,mode)
        file = out/f'{geometry}_mode{mode}_{arm}.json.gz'
        with gzip.open(file,'wt',encoding='utf8') as stream:
            json.dump(raw,stream,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        result[arm] = dict(measured,turn=turn,file=file.name,sha256=prior.sha(file))
    print(geometry,mode,[(arm,result[arm]['success'],result[arm]['first_confirm_s'], result[arm]['turn']['reason'])
                        for arm in schedulers],flush=True)
    return result


def summarize(rows):
    values = {}
    for arm in ('release_span','observed_turn'):
        data = [row[arm] for row in rows]
        calls = [q for row in data for q in row['requests']]
        values[arm] = dict(completed=sum(x['success'] for x in data),secondary=sum(x['secondary'] for x in data),
                           turns_used=sum(x['turn']['used'] for x in data),
                           turn_status=Counter(x['turn']['reason'] for x in data),
                           first_planning_p95_ms=np.quantile([x['requests'][0]['counted_wall_ms'] for x in data],.95),
                           second_planning_p95_ms=np.quantile([x['requests'][1]['counted_wall_ms'] for x in data],.95),
                           any_planning_p95_ms=np.quantile([q['counted_wall_ms'] for q in calls],.95),
                           quota_peak=max(q['candidate_units'] for q in calls if q['candidate_units'] is not None))
    return values


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folders',nargs=2,type=Path)
    cli.add_argument('--out',required=True,type=Path)
    cli.add_argument('--early-optics',action='store_true')
    cli.add_argument('--worker-cpus',nargs=2,type=int,default=(18,19))
    cli.add_argument('--contention-cpus',nargs='*',type=int,default=())
    args = cli.parse_args()
    jobs,pins = prior.retention.prior.source_cases(args.folders,('hard_5612','hard_5613'),
                                                  'shared_prescreen_v55','development_v55')
    args.out.mkdir()
    context = mp.get_context('fork')
    assigned, stop = context.Value('i',0), context.Event()
    loads = []
    try:
        for cpu in args.contention_cpus:
            ready = context.Event()
            work = context.Process(target=span.maintain_contention,args=(cpu,ready,stop))
            work.start()
            loads.append(work)
            assert ready.wait(10)
        with ProcessPoolExecutor(max_workers=2,mp_context=context,initializer=span.worker_pin,
                                 initargs=(assigned,args.worker_cpus)) as executor:
            rows = list(executor.map(pair,[(*job,args.out,args.early_optics) for job in jobs]))
    finally:
        stop.set()
        for work in loads:
            work.join(10)
            assert work.exitcode==0
    summary = prior.clean(summarize(rows))
    write(args.out/'summary.json',prior.clean(dict(schema='v56_observed_traffic_measured_pairing',
          source_sha256=prior.sha(__file__),turn_sha256=prior.sha(ROOT/'ravp/traffic_turn_v56.py'),
          archive_receipts=pins,early_optics=args.early_optics,worker_cpus=args.worker_cpus,
          contention_cpus=args.contention_cpus,summary=summary,rows=rows)))
    print(summary,flush=True)
