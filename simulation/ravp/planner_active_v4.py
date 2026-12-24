"""Trajectory observation, window slack, and retained recovery policies.

Frozen V2/V3 modules remain unchanged. Baseline aliases delegate to V3 exactly.
"""
from dataclasses import asdict
import hashlib,time
import numpy as np
from ravp.planner_refined_v3 import Planner as RefinedPlanner
from ravp.planner_v2 import Config,Tracking,partition
from ravp.dynamics_v2 import connect
from ravp.recovery_memory_v4 import RecoveryMemory
from ravp.trajectory_features_v4 import trajectory_features

METHODS_V4=('baseline_long','baseline_window_v3','active_no_retention',
            'active_no_margin','active_endpoint_only','long_retained','active_full')


class Planner(RefinedPlanner):
    def __init__(self,world,cfg=Config()):
        super().__init__(world,cfg)
        self.memory=RecoveryMemory(dt=cfg.dt,prefix_s=cfg.prefix_s)

    def reset_episode(self):
        self.memory.reset()

    def _values(self,evaluation,states,t,status,method):
        if method=='long_retained':return evaluation['long'],None
        times=t+np.arange(states.shape[1])*self.c.dt
        history=asdict(status)
        for name in ('raw_miss_count','raw_miss_age'):
            if hasattr(status,name):history[name]=getattr(status,name)
        f=trajectory_features(evaluation['det'],times,history,self.c)
        motion=(evaluation['long']-evaluation['loss'])
        B=self.c.recovery_s
        cost=(10*f['deadline_failure'].astype(float)+f['loss_time']+
              f['loss_age_integral']/B+motion+
              (f['terminal_loss_age']/B)**2*f['pending_lost'].astype(float))
        if method!='active_no_margin':cost=cost+f['window_margin_penalty']
        return cost,f

    def _padded_states(self,states,t,mask):
        return self._hold({'states':np.asarray(states)},t,mask,self.c.horizon_s)

    def _prefix_info(self,prefix):
        names=('prefix_kind','origin_policy_id','origin_creation_t','origin_start_t','origin_end_t',
               'branch_mask','slice_start_index','tail_id','anchor','source_deadline')
        return {k:prefix[k] for k in names if k in prefix}

    def decide(self,method,t,state,mask,status):
        if method in ('baseline_long','baseline_window_v3'):
            delegate={'baseline_long':'visibility_long','baseline_window_v3':'window_feedback'}[method]
            r,info=super().decide(delegate,t,state,mask,status)
            return r,dict(info,baseline_delegate=delegate,prefix_kind='constant_acceleration',
                          retention_kept=False,retention_available=False,installed_policy=None,
                          selected_tail_records=[],incumbent_cost=None)
        if method not in METHODS_V4:raise ValueError(method)
        begun=time.perf_counter();self.counts['queries']+=1
        old_arrivals=self.counts['arrival_bound_candidates'];old_conn=self.counts['constructed_connections']
        # Reuse geometry only across prefixes of this same decision, never from
        # another method's rollout or a different hidden-world episode.
        self.windows_cache.clear()
        alive=np.array([bool(mask&(1<<k)) for k in range(6)])
        weights=self.w.weights*alive;weights/=weights.sum()
        retention_enabled=method!='active_no_retention'
        retained=self.memory.select(t,state,mask) if retention_enabled else None
        discard_reason=self.memory.discard_reason if retention_enabled else 'ablation_disabled'
        prefix_list=[(pid,r) for pid,r in self._prefixes(state,t,mask)]
        for _,p in prefix_list:p['prefix_kind']='constant_acceleration'
        if retained is not None:prefix_list.append((100,self.memory.prefix(retained)))
        prefix_steps=int(round(self.c.prefix_s/self.c.dt))
        plans=[];paths=[];window_count=0
        for pid,prefix in prefix_list:
            tokens,_,_=self.w.observation_tokens(prefix['states'][1:],
                t+np.arange(1,prefix_steps+1)*self.c.dt)
            groups=partition(tokens,mask)
            candidates=[]
            for g in groups:
                anchors,records=self._goal_records(prefix['states'][-1],t+self.c.prefix_s,
                    g,self.c.horizon_s-self.c.prefix_s)
                details=[[] for _ in records]
                if method=='active_endpoint_only':
                    branch_statuses=[]
                    for k in range(6):
                        ss=Tracking(**asdict(status))
                        for j,z in enumerate(tokens[k],1):
                            ss.update(z[0],t+j*self.c.dt,self.c)
                            if ss.recovered:ss=Tracking()
                        branch_statuses.append(ss)
                    order,details=self._window_ranking(anchors,records,t+self.c.prefix_s,g,
                        self.c.horizon_s-self.c.prefix_s,branch_statuses)
                    chosen=order[:self.c.top_windows]
                    window_count+=sum(len(d.get('windows',[])) for ds in details for d in ds)
                else:chosen=list(range(len(records)))
                for j in chosen:
                    spec=records[j]
                    if spec is None:continue
                    record=connect(prefix['states'][-1],anchors[j],spec['goal_yaw'],spec['duration'],self.d)
                    self.counts['constructed_connections']+=1
                    if not record['valid']:continue
                    tail=self._hold(record,t+self.c.prefix_s,g,self.c.horizon_s-self.c.prefix_s)
                    full=np.vstack((prefix['states'],tail[1:]))
                    index=len(paths);paths.append(full)
                    candidates.append(dict(index=index,mask=g,tail_id=j,anchor=anchors[j].tolist(),
                        duration=float(record['duration']),states=tail,windows=details[j]))
            plans.append(dict(prefix_id=pid,prefix=prefix,tokens=tokens,groups=groups,candidates=candidates))
        incumbent_index=None
        if retained is not None:
            incumbent_index=len(paths)
            paths.append(self._padded_states(retained['states'],t,mask))
        # Still admit a safe short prefix when no complete continuation exists.
        # This placeholder is not inserted into any continuation candidate pool.
        if not paths:paths.append(plans[0]['prefix']['states'])
        states=np.asarray(paths)
        evaluation=self._evaluate(states,t,status)
        costs,features=self._values(evaluation,states,t,status,method)
        rows=[]
        for plan in plans:
            value=0.;tail_rows=[];good=True
            for g in plan['groups']:
                active=np.array([bool(g&(1<<k)) for k in range(6)])
                pool=[x for x in plan['candidates'] if x['mask']==g and np.all(evaluation['safe'][x['index'],active])]
                if not pool:good=False;break
                best=min(pool,key=lambda z:(float(np.sum(costs[z['index']]*self.w.weights*active)/self.mass[g]),z['tail_id']))
                q=float(np.sum(costs[best['index']]*self.w.weights*active)/self.mass[g])
                value+=self.mass[g]/self.mass[mask]*q
                row=dict(mask=g,tail_id=best['tail_id'],anchor=best['anchor'],arrival_s=best['duration'],
                    arrival_time=t+self.c.prefix_s+best['duration'],cost=q,
                    predicted_windows=best['windows'],
                    success=float(np.sum(evaluation['success'][best['index']]*self.w.weights*active)/self.mass[g]),
                    states=best['states'])
                if features is not None:
                    row['trajectory_features']={name:float(np.sum(np.asarray(arr[best['index']],float)*self.w.weights*active)/self.mass[g])
                        for name,arr in features.items() if np.asarray(arr).shape==evaluation['safe'].shape}
                tail_rows.append(row)
            if good:rows.append(dict(value=value,plan=plan,tails=tail_rows,incumbent=False))
        incumbent_cost=None
        if incumbent_index is not None and np.all(evaluation['safe'][incumbent_index,alive]):
            incumbent_cost=float(np.sum(costs[incumbent_index]*weights))
            prefix=self.memory.prefix(retained)
            tokens,_,_=self.w.observation_tokens(prefix['states'][1:],
                t+np.arange(1,prefix_steps+1)*self.c.dt)
            groups=partition(tokens,mask)
            tail=states[incumbent_index,prefix_steps:]
            rows.append(dict(value=incumbent_cost,incumbent=True,
                plan=dict(prefix_id=100,prefix=prefix,tokens=tokens,groups=groups,candidates=[]),
                tails=[dict(mask=g,tail_id=retained['tail_id'],anchor=retained['anchor'],
                    arrival_s=max(0.,retained['origin_end_t']-t-self.c.prefix_s),
                    arrival_time=retained['origin_end_t'],cost=incumbent_cost,predicted_windows=[],
                    success=float(np.sum(evaluation['success'][incumbent_index]*self.w.weights*
                        np.array([bool(g&(1<<k)) for k in range(6)]))/self.mass[g]),states=tail) for g in groups]))
        if not rows:
            for plan in plans:
                check=self._evaluate(plan['prefix']['states'][None],t,status)
                if np.all(check['safe'][0,alive]):
                    rows.append(dict(value=1e6,plan=plan,tails=[],incumbent=False));break
        if not rows:raise RuntimeError('No safe active or retained prefix')
        best_value=min(z['value'] for z in rows)
        tied=[z for z in rows if z['value']<=best_value+1e-9]
        selected=min(tied,key=lambda z:(not z['incumbent'],z['plan']['prefix_id']))
        plan=selected['plan'];kept=selected['incumbent']
        installed=None
        if retention_enabled and selected['tails'] and not kept:
            branches=[dict(mask=z['mask'],states=z['states'],tail_id=z['tail_id'],anchor=z['anchor']) for z in selected['tails']]
            policy_id=self.memory.install(creation_t=t,start_t=t+self.c.prefix_s,branches=branches,
                                         source_deadline=status.deadline)
            installed=dict(policy_id=policy_id,creation_t=t,start_t=t+self.c.prefix_s,
                end_t=t+self.c.horizon_s,source_deadline=status.deadline,branches=branches)
        prefix=plan['prefix'];tokens=plan['tokens']
        target_only=[tuple((z[0],z[1],None) for z in h) for h in tokens]
        target_groups=partition(target_only,mask)
        hashes=[hashlib.sha256(repr(z).encode()).hexdigest() for z in tokens]
        tail_records=[{k:v for k,v in z.items() if k!='states'} for z in selected['tails']]
        info=dict(prefix_id=plan['prefix_id'],cost=selected['value'],observation_partition=plan['groups'],
            tails=tail_records,selected_tail_records=tail_records,target_only_partition=target_groups,
            bus_refines_observation=len(plan['groups'])>len(target_groups),
            per_mode_observation_hash=hashes,cache_hit=False,fallback=selected['value']>=1e6,
            evaluated_trajectories=len(paths),candidate_prefixes=len(prefix_list),
            window_intervals_considered=window_count,constructed_connections=self.counts['constructed_connections']-old_conn,
            arrival_bound_candidates=self.counts['arrival_bound_candidates']-old_arrivals,
            retention_available=retained is not None,retention_kept=kept,incumbent_cost=incumbent_cost,
            installed_policy=installed,retention_discard_reason=discard_reason,
            **self._prefix_info(prefix),wall_ms=(time.perf_counter()-begun)*1000)
        return prefix,info
