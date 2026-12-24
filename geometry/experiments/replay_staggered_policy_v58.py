"""Pair measured staggered execution against the V57 observed turn."""
from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import gzip
from inspect import getsource
import json
import multiprocessing as mp
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments import replay_late_replan_v55 as prior, replay_observed_turn_v57 as reference
from experiments import replay_release_span_v56 as span
from experiments.extract_recovery_checkpoints_v19 import write
from experiments.probe_release_slack_v56 import verify_intervals
from experiments.staggered_execution_v58 import (PEERS, StaggeredPlanner, peer_extension, prepare_turn,
                                               release_extended, stage_extended)
from ravp import shared_prescreen_v55, single_release_span_v58


CONDITIONS={'natural':(0.,0.),'two_overruns':(35.,105.),'long_second':(35.,145.)}
ARMS=('observed_v57','staggered_v58')


class CombinedPlanner(StaggeredPlanner,single_release_span_v58.SingleSpanPlanner):
    """Use the first-span builder and the verified staged continuation."""


def replace(source,old,new):
    assert source.count(old)==1, old
    return source.replace(old,new)


def stage_runtime(source):
    marker='        request_id = len(decisions)\n'
    wait='''        extended = PEER_EXTENSION(planner,buffer,buffer_start,tick,mask,state)
        if extended is not None:
            buffer = extended
            last = decisions[-1]
            last['peer_wait'] = dict(read_t=tick*c.dt, mask=mask,
                                     through_release_s=(buffer_start+len(buffer)-1)*c.dt)
            advance(buffer_slice(buffer,buffer_start,tick,1,c.dt),'committed',last['request_id'])
            if failure or status.failed:
                break
'''
    return replace(source,marker,wait+marker)


def stage_rebuild(source):
    source=replace(source,'source = getsource(runtime.resume_episode)',
                   'source = STAGE_RUNTIME(getsource(runtime.resume_episode))')
    return replace(source,'V21Planner=Planner,FIRST_MS=first_ms',
                   'V21Planner=STAGGERED_PLANNER,PEER_EXTENSION=PEER_EXTENSION,FIRST_MS=first_ms')


def stage_span(source):
    source=replace(source,'factory = getsource(prior.rebuilding_runtime)',
                   'factory = STAGE_REBUILD(getsource(prior.rebuilding_runtime))')
    source=replace(source,'end = buffer_slice(buffer,buffer_start,tick,reserved+1,c.dt)',
                   '''stamp = first.get('retained_common')
                wide = (snapshot_mask==42 and actual_wait>reserved and stamp is not None
                        and stamp['certified_extra_tick']>=tick+reserved+2)
                end = buffer_slice(buffer,buffer_start,tick,reserved+(2 if wide else 1),c.dt)''')
    return replace(source,'prepare_turn=prepare_turn)\n    exec',
                   'prepare_turn=prepare_turn,STAGE_RUNTIME=STAGE_RUNTIME,'
                   'STAGGERED_PLANNER=STAGGERED_PLANNER,PEER_EXTENSION=PEER_EXTENSION,'
                   'stage_common=STAGE_EXTENDED,release_common=RELEASE_EXTENDED)\n    exec')


def measured_runtime(single_span=False):
    source=getsource(reference.measured_runtime)
    insert='    bindings = dict(vars(span),prepare_span=prepared[\'prepare_span\'],prepare_turn=prepare_turn)'
    first=insert.replace("prepared['prepare_span']","PREPARE_FIRST") if single_span else insert
    source=replace(source,insert,"    prepared['stage_common'] = STAGE_EXTENDED\n"
                   "    source = STAGE_SPAN(source)\n"+
                   first[:-1]+",STAGE_REBUILD=STAGE_REBUILD,STAGE_RUNTIME=STAGE_RUNTIME,"
                   "STAGGERED_PLANNER=STAGGERED_PLANNER,PEER_EXTENSION=PEER_EXTENSION,"
                   "STAGE_EXTENDED=STAGE_EXTENDED,RELEASE_EXTENDED=RELEASE_EXTENDED)")
    plan=dict(vars(single_release_span_v58),stage_common=stage_extended)
    exec(compile(getsource(single_release_span_v58.prepare_existing),__file__,'exec'),plan)
    bindings=dict(vars(reference),prepare_turn=prepare_turn,STAGE_SPAN=stage_span,
                  STAGE_REBUILD=stage_rebuild,STAGE_RUNTIME=stage_runtime,
                  STAGGERED_PLANNER=CombinedPlanner if single_span else StaggeredPlanner,
                  PREPARE_FIRST=plan['prepare_existing'],PEER_EXTENSION=peer_extension,
                  STAGE_EXTENDED=stage_extended,RELEASE_EXTENDED=release_extended)
    exec(compile(source,__file__,'exec'),bindings)
    return bindings['measured_runtime']()


def inspect_tree(raw, meta, cfg, mode):
    fresh=raw['decisions'][raw['resume']['inherited_requests']:]
    second=fresh[1]
    info=second['info'].get('traffic_turn',{})
    if not info.get('used') or 'events' not in info:
        return dict(used=False,reason=info.get('reason','unreached'))
    detail,=info['attempts']
    events=detail['events']
    dt=cfg['dt']
    origin=round(second['release_t']/dt)
    bank=np.asarray(detail['paths'])
    safe_clock=(origin+np.arange(bank.shape[1]))*dt
    ix=detail['assignments'][mode]
    assert second['mask']==42 and sorted(detail['assignments'])==[1,3,5]
    assert second['committed_steps']==detail['common_commit_steps']
    expected_cut=events['early_release'] if mode==5 else events['peer_release']
    expected_request=events['early_request'] if mode==5 else events['peer_request']
    for m,row in detail['assignments'].items():
        verify_intervals(bank[row],safe_clock,meta,cfg,1<<m)
    np.testing.assert_array_equal(bank[0,:events['early_release']-origin+1],
                                  bank[2,:events['early_release']-origin+1])
    np.testing.assert_array_equal(bank[0,:events['peer_release']-origin+1],
                                  bank[1,:events['peer_release']-origin+1])
    measurements=raw['sensors']
    early=measurements[events['early_request']-1]['mask_after']
    assert early==(32 if mode==5 else PEERS)
    assert measurements[expected_request-1]['mask_after']==1<<mode
    fork,=[q for q in fresh if round(q['t']/dt)==expected_request]
    assert round(fork['release_t']/dt)==expected_cut
    assert fork['mask']==1<<mode and fork['info']['early_window']['active_rows']==[ix]
    assert fork['info']['early_window']['stage']=='staggered_suffix'
    expected=bank[ix,expected_cut-origin:]
    used=fork['execution_states'][:len(expected)]
    np.testing.assert_allclose(used,expected[:len(used)],atol=1.e-9,rtol=0.)
    end=np.asarray([s['state'] for s in measurements[origin-1:]])
    np.testing.assert_allclose(end,bank[ix,:len(end)],atol=1.e-9,rtol=0.)
    if mode!=5:
        wait,=[d['peer_wait'] for d in fresh if 'peer_wait' in d]
        assert wait['mask']==PEERS and round(wait['through_release_s']/dt)==expected_cut
    return dict(used=True,reason='applied',first_partition=early,request_s=fork['t'],
                release_s=fork['release_t'],second_origin_s=second['release_t'],
                planner_lp_ms=detail['solver_ms'],turn_wall_ms=info['turn_wall_ms'])


def pair(job):
    source,conditions,out,single_span=job
    entry,settings,files,digest=source
    anchor,meta,archive=map(prior.read,files)
    name,mode=entry['geometry_id'],entry['source_mode']
    origin=archive['decisions'][archive['resume']['inherited_requests']]
    records=[]
    for i,condition in enumerate(conditions):
        delay=CONDITIONS[condition]
        clocked=(reference.measured_runtime()(*delay),measured_runtime(single_span)(*delay))
        arm_order=ARMS if (mode+i)%2==0 else ARMS[::-1]
        row=dict(geometry=name,mode=mode,condition=condition,source_sha256=digest,order=arm_order)
        paired=[]
        for arm in arm_order:
            builder=single_release_span_v58.build_corridor if arm=='staggered_v58' and single_span else shared_prescreen_v55.build_corridor
            with patch.object(prior.runtime,'resume_episode',clocked[ARMS.index(arm)]):
                raw=prior.execute(builder,meta,settings,anchor)
            raw=prior.clean(raw)
            fresh=raw['decisions'][raw['resume']['inherited_requests']:]
            assert all(fresh[0][k]==origin[k] for k in ('state','mask','t','history_key','tracking','planned_state'))
            audit=prior.retention.prior.wall.audit(prior.normalize(raw),meta,anchor,settings,'wall_clock')
            audit['turn']=inspect_tree(raw,meta,settings,mode) if arm=='staggered_v58' and mode%2 else dict(used=False)
            paired.append({k:fresh[1][k] for k in ('t','state','mask','tracking','history_key','planned_state')})
            if audit['turn']['used']:
                assert audit['success'] and not audit['secondary'] and not audit['physical_execution_failure']
            out_file=out/f'{name}_{mode}_{condition}_{arm}.json.gz'
            with gzip.open(out_file,'wt',encoding='utf8') as stream:
                json.dump(raw,stream,separators=(',',':'),allow_nan=False)
            row[arm]=dict(audit,file=out_file.name,sha256=prior.sha(out_file))
        row['matched_second_request']=paired[0]==paired[1]
        print(name,mode,condition,row['matched_second_request'],
              [(a,row[a]['success'],row[a]['first_confirm_s'],row[a]['turn']) for a in ARMS],flush=True)
        records.append(row)
    return records


def summary(rows,conditions):
    values={}
    for condition in conditions:
        subset=[r for r in rows if r['condition']==condition]
        metrics=values[condition]=dict(matched_second=sum(r['matched_second_request'] for r in subset))
        for arm in ARMS:
            outcomes=[r[arm] for r in subset]
            starts=[r['requests'][0] for r in outcomes]
            seconds=[r['requests'][1] for r in outcomes]
            all_calls=[q for r in outcomes for q in r['requests']]
            metrics[arm]=dict(completed=sum(r['success'] for r in outcomes),
                secondary=sum(r['secondary'] for r in outcomes),
                staged=sum(r['turn']['used'] for r in outcomes),
                confirmations=[(r['geometry'],r['mode'],r[arm]['first_confirm_s']) for r in subset],
                first_plan_p95=np.quantile([q['counted_wall_ms'] for q in starts],.95),
                second_plan_p95=np.quantile([q['counted_wall_ms'] for q in seconds],.95),
                all_plan_p95=np.quantile([q['counted_wall_ms'] for q in all_calls],.95),
                q_peak=max(q['candidate_units'] for q in all_calls if q['candidate_units'] is not None))
    return values


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folders',nargs=2,type=Path)
    cli.add_argument('--out',required=True,type=Path)
    cli.add_argument('--conditions',nargs='+',choices=CONDITIONS,default=('natural','two_overruns'))
    cli.add_argument('--modes',nargs='+',type=int,choices=range(6),default=tuple(range(6)))
    cli.add_argument('--worker-cpus',nargs=2,type=int,default=(18,19))
    cli.add_argument('--contention-cpus',nargs='*',type=int,default=())
    cli.add_argument('--single-span',action='store_true')
    args=cli.parse_args()
    jobs,pins=prior.retention.prior.source_cases(args.folders,('hard_5612','hard_5613'),
                                                 'shared_prescreen_v55','development_v55')
    args.out.mkdir()
    context=mp.get_context('fork')
    assigned,stop=context.Value('i',0),context.Event()
    loads=[]
    try:
        for cpu in args.contention_cpus:
            ready=context.Event()
            work=context.Process(target=span.maintain_contention,args=(cpu,ready,stop))
            work.start()
            loads.append(work)
            assert ready.wait(10)
        work=[(r,args.conditions,args.out,args.single_span) for r in jobs if r[0]['source_mode'] in args.modes]
        with ProcessPoolExecutor(max_workers=2,mp_context=context,initializer=span.worker_pin,
                                 initargs=(assigned,args.worker_cpus)) as pool:
            rows=[r for some in pool.map(pair,work) for r in some]
    finally:
        stop.set()
        for thread in loads:
            thread.join(10)
            assert thread.exitcode==0
    figures=summary(rows,args.conditions)
    write(args.out/'summary.json',prior.clean(dict(schema='v58_measured_staggered_observation_pairs',
          source_sha256=prior.sha(__file__),solver_sha256=prior.sha(ROOT/'experiments/staggered_execution_v58.py'),
          archives=pins,worker_cpus=args.worker_cpus,contention_cpus=args.contention_cpus,
          single_first_span=args.single_span,summary=figures,rows=rows)))
    print(figures,flush=True)
