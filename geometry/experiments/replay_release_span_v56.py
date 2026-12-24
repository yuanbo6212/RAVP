"""Pair release-span and retry schedulers under measured resource conditions."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from importlib import import_module
from inspect import getsource
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments import replay_late_replan_v55 as prior
from experiments.extract_recovery_checkpoints_v19 import write
from ravp.release_span_v56 import prepare_span


ARMS = ('replan_v55','release_span_v56')
STRESS = prior.STRESS


def span_runtime(first_ms,second_ms):
    factory = getsource(prior.rebuilding_runtime)
    start = factory.index('        forecast_pending = pending')
    end = factory.index("        if actual_wait!=reserved:\n",start)
    transaction = '''        forecast_pending = pending
        base_template,base_branch = template,branch
        span,late_contract,retained = None,None,None
        if template is not None and ordinal==1 and initial_wait>reserved:
            note = dict(attempts=[],used=False,reason='outside_certified_release_clock')
            if initial_wait<=reserved+2:
                latest = buffer_slice(buffer,buffer_start,tick,reserved+2,c.dt)
                span,note = PREPARE_SPAN(planner,info,pending,latest,t,snapshot_mask,snapshot_status,run,reserved)
            info['late_replan'] = note
        else:
            template,retained = STAGE_COMMON(planner,info,template,planner._early_contract,round(solve_t/c.dt),
                                             reserved,snapshot_mask)
            if retained is not None and branch is not None:
                branch = dict(branch,anchor=template[-1,:2])
        if retained is not None or 'late_replan' in info:
            elapsed = (time.perf_counter()-started)*1000
        spent = max(COMPUTE_SLOT_MS,elapsed)
        actual_wait = release_steps(TRANSPORT_MS+spent,c.dt)
        if span is not None:
            prepared = span.select(tick+actual_wait)
            spent = max(COMPUTE_SLOT_MS,(time.perf_counter()-started)*1000)
            completed_wait = release_steps(TRANSPORT_MS+spent,c.dt)
            if completed_wait!=actual_wait:
                prepared = span.select(tick+completed_wait)
                spent = max(COMPUTE_SLOT_MS,(time.perf_counter()-started)*1000)
                actual_wait = release_steps(TRANSPORT_MS+spent,c.dt)
                if completed_wait!=actual_wait:
                    prepared = None
            if prepared is None:
                note['reason'] = 'outside_certified_release_clock'
            else:
                template,late_contract,retained,attempt = prepared
                note['attempts'][-1] = attempt
                if branch is not None:
                    branch = dict(branch,anchor=template[-1,:2])
            elapsed = spent
        release_t = (tick+actual_wait)*c.dt
'''
    patched = (factory[:start]+transaction+factory[end:]).replace(
        'PREPARE=LateSurveyReplan.prepare,STAGE_COMMON=stage_common',
        'PREPARE_SPAN=prepare_span,STAGE_COMMON=stage_common')
    assert 'PREPARE_SPAN=prepare_span' in patched
    bindings = dict(vars(prior),prepare_span=prepare_span)
    exec(compile(patched,__file__,'exec'),bindings)
    return bindings['rebuilding_runtime'](first_ms,second_ms)


def worker_pin(assigned, cpus):
    with assigned.get_lock():
        cpu = cpus[assigned.value]
        assigned.value += 1
    os.sched_setaffinity(0,{cpu})


def maintain_contention(cpu, ready, stop):
    os.sched_setaffinity(0,{cpu})
    ready.set()
    value = 1
    while not stop.is_set():
        for _ in range(16_384):
            value = (1_664_525*value+1_013_904_223)&0xffff_ffff


def audit_span(raw, cfg, mode):
    fresh = raw['decisions'][raw['resume']['inherited_requests']:]
    first = fresh[0]
    note = first['info'].get('late_replan',{})
    if not note.get('used'):
        return None
    dt = cfg['dt']
    pair = note['certified_release_frames_s']
    tick = round(first['release_t']/dt)
    start = round(pair[0]/dt)
    assert tick-start in (0,1) and round(pair[1]/dt)==start+1
    expected_hold = prior.retention.prior.wall.continuation(first['pending_buffer'],first['pending_start_t'],
        first['t'],start+1-round(first['t']/dt),dt)[-2:]
    np.testing.assert_allclose(note['issued_hold_states'],expected_hold,atol=1.e-9,rtol=0.)
    np.testing.assert_allclose([raw['sensors'][j-1]['state'] for j in (start,start+1)],
                               expected_hold,atol=1.e-9,rtol=0.)
    actual = note['attempts'][0]
    assert actual['solver_release_s']==pair[1]
    target = actual['split_s']
    selected, = [q for q in fresh if q['release_t']==target]
    fork = selected['info']['early_window']
    assert fork['issued'] and fork['stage']=='suffix' and selected['mask']==1<<mode
    assert selected['t']==actual['request_split_s']
    row = actual['assignments'][mode]
    assert fork['active_rows']==[row]
    expected = actual['paths'][row][round(target/dt)-tick:]
    np.testing.assert_allclose(selected['execution_states'][:len(expected)],expected,atol=1.e-9,rtol=0.)
    assert first['committed_steps']==round(cfg['prefix_s']/dt)-(tick-round(first['planned_t']/dt))
    return dict(actual_start_frame=tick,solver_start_frame=start+1,hold_checked=True,split_row=row,
                split_request_s=selected['t'],split_release_s=target,split_mask=selected['mask'])


def replay(spec):
    sample,builder,conditions,out = spec
    entry,cfg,files,digest = sample
    anchor,meta,archive = map(prior.read,files)
    name,mode = entry['geometry_id'],entry['source_mode']
    origin = archive['decisions'][archive['resume']['inherited_requests']]
    build = import_module(builder).build_corridor
    result = []
    for j,condition in enumerate(conditions):
        first,second = STRESS[condition]
        armed = {'replan_v55':prior.rebuilding_runtime(first,second),
                 'release_span_v56':span_runtime(first,second)}
        order = ARMS if (mode+j)%2==0 else ARMS[::-1]
        runs = {}
        for arm in order:
            with (patch.object(prior.runtime,'resume_episode',armed[arm]),
                  patch.object(prior.planner_corridor_v40,'Planner',prior.Planner)):
                runs[arm] = prior.clean(prior.execute(build,meta,cfg,anchor))
        row = dict(geometry=name,mode=mode,condition=condition,source_sha256=digest,order=order,
                   cpu=next(iter(os.sched_getaffinity(0))))
        for arm,raw in runs.items():
            fresh = raw['decisions'][raw['resume']['inherited_requests']:]
            for key in ('t','state','mask','tracking','history_key','planned_state','planned_mode_tracking'):
                assert fresh[0][key]==origin[key], key
            assert fresh[0]['unslipped_template']==origin['template_states']
            measured = prior.retention.prior.wall.audit(prior.normalize(raw),meta,anchor,cfg,'wall_clock')
            rebuilt = prior.verify_rebuild(raw,meta,cfg)
            measured.update(rebuild=rebuilt,absorbed_slips=sum(q.get('retained_release',{}).get('used',False) for q in fresh))
            if arm=='release_span_v56':
                measured['release_span'] = audit_span(raw,cfg,mode)
                assert bool(measured['release_span'])==rebuilt['used']
            file = out/f'{name}_mode{mode}_{condition}_{arm}.json.gz'
            with gzip.open(file,'wt',encoding='utf8') as stream:
                json.dump(raw,stream,ensure_ascii=False,allow_nan=False,separators=(',',':'))
            row[arm] = dict(measured,file=file.name,sha256=prior.sha(file))
        result.append(row)
        print(name,mode,condition,[(arm,row[arm]['success'],row[arm]['rebuild']['reason'],
              round(row[arm]['requests'][0]['actual_release_s'],1)) for arm in ARMS],flush=True)
    return result


def aggregate(rows, conditions):
    summary = {}
    for condition in conditions:
        cases = [r for r in rows if r['condition']==condition]
        outcomes = {arm:[r[arm] for r in cases] for arm in ARMS}
        report = summary[condition] = {}
        for arm,group in outcomes.items():
            starts = [r['requests'][0] for r in group]
            calls = [q for r in group for q in r['requests']]
            rebuilds = [r['rebuild'] for r in group]
            total_attempts = [len(r['attempts']) for r in rebuilds]
            report[arm] = dict(success=sum(r['success'] for r in group),trials=len(group),
                applied_rebuilds=sum(r['used'] for r in rebuilds),
                exact_original_splits=sum(r.get('actual_split_issued',False) for r in rebuilds),
                unused_attempts=sum(n-int(r['used']) for n,r in zip(total_attempts,rebuilds)),
                reconstruction_calls=sum(total_attempts),
                retained=sum(r['absorbed_slips'] for r in group),
                first_release_s=Counter(round(q['actual_release_s'],1) for q in starts),
                reasons=Counter(r['reason'] for r in rebuilds),
                first_wall_p95_ms=float(np.quantile([q['counted_wall_ms'] for q in starts],.95)),
                planner_p95_ms=float(np.quantile([q['counted_wall_ms'] for q in calls],.95)),
                q24_peak=max(q['candidate_units'] for q in calls if q['candidate_units'] is not None),
                secondary=sum(r['secondary'] for r in group),
                cubic_failures=sum(len(r['cubic_failures']) for r in group),
                dynamic_failures=sum(r['physical_execution_failure'] is not None for r in group))
        paired = Counter((a['success'],b['success']) for a,b in zip(*(outcomes[arm] for arm in ARMS)))
        report['paired'] = {('success' if a else 'miss')+'_to_'+('success' if b else 'miss'):n for (a,b),n in paired.items()}
    return summary


def run(args):
    seeds,pins = prior.retention.prior.source_cases(args.folders,args.maps,args.archive_arm,args.cohort)
    args.out.mkdir(parents=True,exist_ok=False)
    ctx = mp.get_context('fork')
    assigned = ctx.Value('i',0)
    stop = ctx.Event()
    load = []
    try:
        for cpu in args.contention_cpus:
            ready = ctx.Event()
            work = ctx.Process(target=maintain_contention,args=(cpu,ready,stop))
            work.start()
            load.append(work)
            assert ready.wait(10)
        jobs = [(s,args.builder,args.conditions,args.out) for s in seeds]
        with ProcessPoolExecutor(max_workers=len(args.worker_cpus),mp_context=ctx,
                                 initializer=worker_pin,initargs=(assigned,args.worker_cpus)) as pool:
            rows = [r for group in pool.map(replay,jobs) for r in group]
    finally:
        stop.set()
        for work in load:
            work.join(10)
            assert work.exitcode==0
    assert len(rows)==len(seeds)*len(args.conditions)
    rows.sort(key=lambda r:(r['geometry'],r['mode'],r['condition']))
    report = dict(schema='v56_measured_release_span_pairing',source_sha256=prior.sha(__file__),
                  release_span_sha256=prior.sha(ROOT/'ravp/release_span_v56.py'),
                  baseline_sha256=prior.sha(prior.__file__),builder_sha256=prior.sha(import_module(args.builder).__file__),
                  archive=pins,transport_ms=200,compute_floor_ms=100,quota=24,workers=args.worker_cpus,
                  contention=args.contention_cpus,stress=STRESS,summary=aggregate(rows,args.conditions),rows=rows)
    write(args.out/'summary.json',prior.clean(report))
    print(json.dumps(report['summary']),flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--folders',nargs=2,type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--maps',nargs='+',default=('hard_5612','hard_5613'))
    parser.add_argument('--cohort',default='development_v55')
    parser.add_argument('--archive-arm',default='shared_prescreen_v55')
    parser.add_argument('--builder',default='ravp.shared_prescreen_v55')
    parser.add_argument('--conditions',nargs='+',choices=STRESS,default=tuple(STRESS))
    parser.add_argument('--worker-cpus',nargs='+',type=int,default=(22,23))
    parser.add_argument('--contention-cpus',nargs='*',type=int,default=())
    run(parser.parse_args())
