"""Compile and carry a measured observation tree in the planar tracking pilot."""
from __future__ import annotations

from dataclasses import dataclass
from inspect import getsource

import numpy as np

from experiments.profile_direct_staggered_v58 import direct
from ravp import traffic_turn_v57
from ravp.execution_schedule_v13 import interval_dynamics
from ravp.execution_window_v14 import predict_wait_tracking
from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.late_replan_v55 import LateSurveyReplan
from ravp.observation_aligned_cadence_v47 import Planner
from ravp.planner_early_window_v39 import PREFIX, TAIL
from ravp.planner_natural_window_v35 import task_risk
from ravp.retained_common_v54 import release_common, stage_common
from ravp.windows_v2 import safe_segments


MODES=(1,3,5)
PEERS=10
EARLY=32
EPS=1.e-9


def motion_bank(model,world,basis,state,d):
    raw=model['physical']
    first,peer=model['split1'],model['split2']
    paths=np.zeros((*raw.shape[:2],5))
    paths[:,:,:2],paths[:,:,2:4]=raw[:,:,:2]@basis,raw[:,:,2:4]@basis
    paths[:,0]=state
    goal,_=world.predict(model['times'])
    mean=np.average(goal[:,MODES,:2],axis=1,weights=world.weights[list(MODES)])
    track_yaw_batch(paths[:,:first+1],mean[:first+1],d)
    paths[:,:first+1]=paths[0,:first+1]
    paired=np.average(goal[first:peer+1,(1,3),:2],axis=1,weights=world.weights[[1,3]])
    track_yaw_batch(paths[:2,first:peer+1],paired,d)
    paths[1,:peer+1]=paths[0,:peer+1]
    for i,mode in enumerate(MODES):
        split=first if mode==5 else peer
        track_yaw_batch(paths[i,split:],goal[split:,mode,:2],d)
    return paths


def staged_near(planner, first, pending, t, mask, tracking, misses, room, reserved, *, early_optics):
    if mask != (PEERS|EARLY):
        return traffic_turn_v57._solve_turn(planner,first,pending,t,mask,tracking,misses,room,reserved,
                                           early_optics=early_optics)
    note=dict(row_charge=0,reason='near_stage_unavailable')
    if room<3:
        return None,note
    recipe=getattr(planner,'_vehicle_turn_recipe',None)
    if recipe is None or recipe.request_s!=first['t']:
        recipe=LateSurveyReplan.prepare(planner,first['info']['early_window'],
                                       np.asarray(first['forecast_waiting_states']),first['t'],
                                       planner._worlds(first['mask']))
    if recipe is None or not all(m in recipe.search.near for m in MODES):
        return None,note
    search=recipe.search
    dt=planner.d.dt
    origin=round(t/dt)+len(pending)-1
    clock=search.times[origin-round(search.times[0]/dt):]
    try:
        group=direct(search,recipe.candidate,recipe.optical,recipe.swept,clock,pending[-1])
    except ValueError:
        return None,dict(note,reason='staggered_recipe_infeasible')
    bank=motion_bank(group,planner.w,search.basis,pending[-1],planner.d)
    early,peer=group['split1'],group['split2']
    begin=early-reserved
    latter=peer-reserved
    probes=np.vstack((pending,bank[0,1:latter+1]))
    times=t+np.arange(len(probes))*dt
    tokens,_,_=planner.w.observation_tokens(probes,times)
    before=len(pending)+begin
    if tokens[1][:before]!=tokens[3][:before] or tokens[1][:before]==tokens[5][:before] or tokens[1]==tokens[3]:
        return None,dict(row_charge=3,reason='staggered_observations_unresolved')
    forecast,log=predict_wait_tracking(planner.w,planner.c,pending,t,mask,tracking,misses)
    previous=planner.wait_tracking
    planner.wait_tracking=forecast
    try:
        safe,seen,profiles=planner._check_early(bank,clock,list(MODES))
    finally:
        planner.wait_tracking=previous
    expected=[profiles[i][i] for i in range(3)]
    margin=clock[-2]
    if not all(safe[i,i] and seen[i,-1,i] and not task_risk(p) for i,p in enumerate(expected)):
        return None,dict(row_charge=3,reason='staggered_task_rejected')
    if expected[-1]['first'] is not None and expected[-1]['first'] > margin+EPS:
        return None,dict(row_charge=3,reason='staggered_mode5_late')
    commit=round(planner.c.prefix_s/dt)-(len(pending)-1-reserved)
    if not 1 <= commit < begin:
        return None,dict(row_charge=3,reason='staggered_release_cadence')
    slots=dict(early_release=origin+early,peer_release=origin+peer,
               early_request=origin+begin,peer_request=origin+latter)
    assignments=dict(zip(MODES,range(len(MODES)),strict=True))
    contract=dict(origin=origin,cut=early,bank=bank,root=0,rows=assignments,events=slots)
    note=dict(row_charge=3,reason='staggered_ready',events=slots,assignments=assignments,paths=bank,
              profiles=expected,common_commit_steps=commit,mode_tracking=log['planned_mode_tracking'],
              assumed_release_s=clock[0],split_s=clock[early],request_split_s=clock[begin],
              solver_ms=group['solver_ms'],optical_slack_m=group['slack'])
    return (bank[0,:commit+reserved+1],contract),note


_bindings=dict(vars(traffic_turn_v57),_solve_turn=staged_near)
exec(compile(getsource(traffic_turn_v57.prepare_turn),__file__,'exec'),_bindings)
_short_turn=_bindings['prepare_turn']


@dataclass
class ThreeReleaseFrames:
    first: int
    dt: float
    command: np.ndarray
    contract: dict
    attempt: dict
    tracking: list

    def select(self,tick):
        shift=tick-self.first
        if not 0<=shift<=2:
            return None
        row=dict(self.contract,origin=tick,cut=self.contract['cut']-shift,bank=self.contract['bank'][:,shift:])
        proof=dict(self.attempt,solver_release_s=self.attempt['assumed_release_s'],assumed_release_s=tick*self.dt,
                   paths=row['bank'],mode_tracking=self.tracking[shift],
                   common_commit_steps=self.attempt['common_commit_steps']+2-shift)
        return self.command[shift:],row,None,proof


def prepare_turn(planner,first,pending,t,mask,status,misses,room,reserved):
    if len(pending)==reserved+2:
        return _short_turn(planner,first,pending,t,mask,status,misses,room,reserved)
    assert mask==(PEERS|EARLY) and len(pending)==reserved+3
    cfg,d,world=planner.c,planner.d,planner.w
    first_tick=round(t/d.dt)+reserved
    previous=first.get('retained_common')
    if previous is None or previous['certified_extra_tick']<first_tick+2:
        return None,dict(row_charge=0,reason='no_extended_pending_hold')
    hold=pending[-3:]
    _,traffic=world.predict((first_tick+np.arange(3))*d.dt)
    guard=cfg.margin+(d.amax+world.bus_amax)*d.dt**2/8
    if (not all(interval_dynamics(hold[i:i+2],d.dt,d)['valid'] for i in range(2)) or
            not safe_segments(hold[None,None],traffic[:,MODES].transpose(1,0,2,3)[None],
                              world.static,world.bus_half,altitude=world.altitude,margin=guard).all()):
        return None,dict(row_charge=0,reason='extended_pending_hold_rejected')
    candidate,note=staged_near(planner,first,pending,t,mask,status,misses,room,reserved,early_optics=True)
    if candidate is None:
        return None,note
    command,contract=candidate
    bank=contract['bank']
    head=np.broadcast_to(hold[:2],(len(bank),2,hold.shape[1]))
    assert contract['origin']==first_tick+2
    assert np.allclose(bank[:,0],hold[-1],atol=EPS,rtol=0.)
    contract=dict(contract,origin=first_tick,cut=contract['cut']+2,bank=np.concatenate((head,bank),axis=1))
    latest=np.concatenate((hold[:2],command))
    fore=[]
    for i in range(3):
        _,log=predict_wait_tracking(world,cfg,pending[:len(pending)+i-2],t,mask,status,misses)
        fore.append(log['planned_mode_tracking'])
    return ThreeReleaseFrames(first_tick,d.dt,latest,contract,note,fore),note


def stage_extended(planner,info,template,contract,base_tick,reserved,request_mask):
    """Keep two already verified samples available with the same commit duration."""
    tail,stamp=stage_common(planner,info,template,contract,base_tick,reserved,request_mask)
    ledger=info.get('candidate_work',{})
    if stamp is None or ledger['total']>=ledger['cap']:
        return tail,stamp
    end=stamp['certified_extra_tick']+1
    if end>stamp['split_tick']:
        return tail,stamp
    root=contract['bank'][contract['root']]
    if end-contract['origin']>=len(root):
        return tail,stamp
    span_end=max(end,base_tick+len(tail)-1)
    expanded=root[base_tick-contract['origin']:span_end-contract['origin']+1]
    if not np.allclose(tail,expanded[:len(tail)],atol=EPS,rtol=0.):
        return tail,stamp
    ledger['total']+=1
    ledger['retained_common_charge']+=1
    return expanded,dict(stamp,certified_extra_tick=end,prepared_rows=len(expanded),
                         extra_samples_added=len(expanded)-stamp['original_rows'],max_trim=2)


def release_extended(planner,decision,actual,tick,mask):
    stamp=decision.get('retained_common')
    if stamp is None or stamp.get('max_trim')!=2 or tick-stamp['base_tick']!=2:
        return release_common(planner,decision,actual,tick,mask)
    template=np.asarray(decision['template_states'])
    contract=planner._early_contract
    valid=(tick<stamp['split_tick'] and 0<mask and mask&stamp['request_mask']==mask and contract is not None and
           contract['origin']+contract['cut']==stamp['split_tick'] and
           set(planner._worlds(mask)).issubset(contract['rows']) and len(template)>2
           and np.allclose(template[2],actual,atol=EPS,rtol=0.))
    if not valid:
        return release_common(planner,decision,actual,tick,mask)
    capped=max(0,stamp['original_commit']-2)
    decision['retained_commit_cap']=capped
    decision['retained_release']=dict(used=True,elapsed_ticks=2,realized_mask=mask,actual_tick=tick,
                                     reason='extended_common_state',committed_after_trim=capped)
    return template[2:]


def peer_extension(planner,buffer,buffer_start,tick,mask,state):
    """Extend an already issued common command only after the actual peer outcome."""
    contract=planner._early_contract
    if contract is None or 'events' not in contract:
        return None
    events=contract['events']
    if tick!=events['early_request'] or not mask or mask&~PEERS:
        return None
    origin=contract['origin']
    offset=buffer_start-origin
    ending=events['peer_release']-origin+1
    peer=contract['bank'][0]
    if not 0<=offset<=tick-origin or offset+len(buffer)>ending:
        return None
    if not np.allclose(buffer,peer[offset:offset+len(buffer)],atol=EPS,rtol=0.):
        return None
    if not np.allclose(state,peer[tick-origin],atol=EPS,rtol=0.):
        return None
    return peer[offset:ending].copy()


class StaggeredPlanner(Planner):
    def decide(self,method,t,state,mask,status):
        contract=self._early_contract
        if contract is None or 'events' not in contract:
            return super().decide(method,t,state,mask,status)
        d=self.d
        tick=round(t/d.dt)
        modes=self._worlds(mask)
        bank=contract['bank']
        offset=tick-contract['origin']
        events=contract['events']
        assigned=[contract['rows'].get(m) for m in modes]
        if not assigned or None in assigned or not 0 <= offset < bank.shape[1]:
            self._early_contract=None
            return super().decide(method,t,state,mask,status)
        if len(assigned)==1:
            final=contract['origin']+bank.shape[1]-1
            next_request=final
        elif not mask&EARLY:
            final=events['peer_release']
            next_request=events['peer_request']
        else:
            final=events['early_release']
            next_request=events['early_request']
        path=bank[assigned[0],offset:final-contract['origin']+1]
        if not len(path) or not np.allclose(path[0],state,atol=EPS,rtol=0.):
            self._early_contract=None
            return super().decide(method,t,state,mask,status)
        origin=contract['origin']
        ticks=np.arange(tick,origin+bank.shape[1])*d.dt
        safe,_,profiles=self._check_early(bank[assigned,offset:],ticks,modes)
        if not all(safe[i,i] and not task_risk(profiles[i][i]) for i in range(len(modes))):
            self._early_contract=None
            return super().decide(method,t,state,mask,status)
        cap=round(self.c.prefix_s/d.dt)
        wait=round(.3/d.dt)
        commit=min(cap,max(0,next_request-tick),max(0,len(path)-wait-1))
        template=path[:commit+wait+1]
        if len(assigned)==1 and len(template)<wait+2:
            template=self._finish_buffer(template)
            commit=min(cap,max(0,len(template)-wait-1))
        charge=len(assigned)
        branch=dict(mask=mask,states=template[commit:],tail_id=TAIL+2,anchor=template[-1,:2])
        policy=dict(creation_t=t,start_t=t+commit*d.dt,end_t=t+(len(template)-1)*d.dt,
                    root_mask=mask,source_deadline=status.deadline,prefix_id=PREFIX,branches=[branch])
        selected='staggered_suffix' if len(assigned)==1 and tick>=(
            events['early_release'] if mask==EARLY else events['peer_release']) else 'staggered_common'
        info=dict(prefix_id=PREFIX,fallback=False,evaluated_policy=policy,
                  early_window=dict(issued=True,stage=selected,active_rows=assigned,request_mask=mask,events=events),
                  candidate_work=dict(cap=self.work_quota,exact_evaluated=0,units=[],early_window_charge=charge,
                                      total=charge,stop_reason='observation_tree'))
        return dict(states=template[:commit+1]),info
