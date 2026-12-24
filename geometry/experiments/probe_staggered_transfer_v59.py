"""Attribute local transfer failures and test a bounded public geometry repair."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from inspect import getsource
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments.audit_late_replan_release_v55 import episode, fresh
from experiments.diagnose_prospective_survey_v46 import inputs
from experiments.extract_recovery_checkpoints_v19 import write
from experiments import profile_direct_staggered_v58 as template
from experiments.probe_staggered_contacts_v58 import verify
from experiments.verify_reposition_physics_v25 import clean, read, sha
from ravp import online_handover_v52 as survey
from ravp.execution_schedule_v13 import buffer_slice
from ravp.execution_window_v14 import predict_wait_tracking
from ravp.joint_survey_v47 import Handover


def compiler():
    source=getsource(template.direct)
    changes={
        'swept,clock,state):':'swept,clock,state,adjust):',
        'local+[-.085,-.15]':'local+np.array([-.085,-.15])+np.asarray(adjust[:2])',
        'local+[-.015,-.05]':'local+np.array([-.015,-.05])+np.asarray(adjust[2:4])',
        'handover.upper+.05,lower=handover.lower-.10':'handover.upper+.05+adjust[4],lower=handover.lower-.10+adjust[5]',
        'lower=handover.lower-.15,lower_wall=handover.lower_wall-.15':
            'lower=handover.lower-.15+adjust[6],lower_wall=handover.lower_wall-.15+adjust[7]',
    }
    for old,new in changes.items():
        assert source.count(old)==1,old
        source=source.replace(old,new)
    namespace=dict(vars(template))
    exec(compile(source,__file__,'exec'),namespace)
    return namespace['direct']


def classify(error):
    reason=error.args[0]
    if isinstance(reason,tuple) and len(reason)==3 and all(isinstance(x,bool) for x in reason):
        return '+'.join(k for k,present in zip(('early_scout','peer_scout','terminal_rays'),reason,strict=True)
                        if not present)
    if isinstance(reason,tuple) and reason[0]=='infeasible':
        return 'joint_lp'
    raise error


def perturbations():
    yield (0.,)*8
    shifts=((-.07,-.06),(-.07,.06),(.07,-.06),(.07,.06),(0.,-.10),(0.,.10),(.10,0.),(-.10,0.),(0.,0.))
    clocks=((0.,0.,0.,0.),(.05,-.05,-.05,0.),(-.05,.05,.05,-.05),(.10,0.,-.10,-.05),
            (0.,.05,-.10,.05),(-.10,-.05,.10,.05),(.05,.05,-.15,-.10))
    for (x,y),contacts in product(shifts,clocks):
        if x or y or any(contacts):
            yield (x,y,x,y,*contacts)


def investigate(job):
    root,row,meta,cfg=job
    data=episode(root,row['staggered_v58'])
    fresh_requests=fresh(data)
    first,second=fresh_requests[:2]
    base=first['info'].get('early_window',{})
    trace=base.get('corridor',{})
    record=dict(geometry=row['geometry'],group=row['group'],receipt=row['staggered_v58']['sha256'],
                present_first=bool(base.get('issued')),first_route=trace.get('v48_dispatch'),
                first_single=bool(trace.get('single_span')),second_mask=second['mask'],nominal='unavailable')
    if not base.get('issued') or second['mask']!=42 or not trace.get('split_release_s'):
        return record
    req=inputs(meta,cfg,dict(first,waiting_states=first['forecast_waiting_states']))
    world,_,clock,_,_,config,d=req
    geom=survey.frozen.corridor_geometry(*req)
    if geom is None:
        record['nominal']='geometry_scope'
        return record
    search=survey.frozen.LateSurvey(*req,geom)
    seed=search.primary()
    if seed is None:
        record['nominal']='initial_scout_unavailable'
        return record
    base_tick=round(clock[0]/d.dt)
    cut=round(trace['split_release_s']/d.dt)-base_tick
    if cut!=seed.step+search.wait:
        record['nominal']='initial_scout_cadence'
        return record
    seed=replace(seed,cut=cut,ranks=tuple(trace['terminal_support_index']),
                 handover=Handover(*trace['v47_schedule']) if 'v47_schedule' in trace else seed.handover)
    prepared=survey.ready(search,seed)
    if prepared is None:
        record['nominal']='initial_recipe_geometry'
        return record
    t=round(second['t']/d.dt)
    start=t+second['reserved_steps']+1
    hold=buffer_slice(np.asarray(second['pending_buffer']),round(second['pending_start_t']/d.dt),t,start-t,d.dt)
    local=clock[start-base_tick:]
    q=dict(second,waiting_states=hold)
    forecast,_=predict_wait_tracking(world,config,hold,second['t'],second['mask'],second['tracking'],0)
    fit=compiler()
    tally=Counter()
    winner=None
    for i,setting in enumerate(perturbations()):
        try:
            recipe=fit(search,seed,*prepared,local,hold[-1],setting)
        except ValueError as exc:
            result=classify(exc)
        else:
            result,proof=verify(recipe['physical'],geom['basis'],hold[-1],local,(1,3,5),d,meta,cfg,world,q,
                                forecast,recipe['split1'],recipe['split2'])
            if result=='early':
                winner=dict(offsets=setting,abs_release_s=local[0],outcomes=proof['outcomes'],paths=proof['paths'])
        if i==0:
            record['nominal']=result
        tally[result]+=1
        if winner is not None:
            break
    record.update(tried=sum(tally.values()),results=tally,winner=winner)
    print(row['geometry'],record['nominal'],dict(tally),flush=True)
    return record


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--lock',required=True,type=Path)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    locked=read(args.lock)
    output=read(args.run/'summary.json')
    assert output['lock_sha256']==sha(args.lock)
    worlds={x['geometry']:x['world'] for x in locked['cases']}
    jobs=[(args.run/'episodes',row,worlds[row['geometry']],locked['config']) for row in output['rows'] if row['mode']==5]
    with ProcessPoolExecutor(max_workers=2) as pool:
        diagnostics=list(pool.map(investigate,jobs))
    write(args.out,clean(dict(schema='v59_transfer_diagnostic_posthoc',source_sha256=sha(__file__),
        lock_sha256=sha(args.lock),group_summary=Counter(r['nominal'] for r in diagnostics),rows=diagnostics)))
