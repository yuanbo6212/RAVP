"""E1 candidate-phase completion and cross-tick continuation comparisons.

Six methods share the same forecast, feedback partition, long visibility
objective and geometry. The two factors are acceleration phase durations and
which previous solution branches are retained as candidates.
"""
import hashlib,time
import numpy as np
from ravp.planner_flow_v5 import Planner as FlowPlanner
from ravp.planner_v2 import Config,partition
from ravp.scenes_v2 import World
from ravp.dynamics_v2 import connect
from ravp.windows_v2 import safe_segments
from ravp.flow_candidates_v6 import flow_candidates

METHODS_V6=tuple(library+'_'+memory for library in ('open','closed')
                 for memory in ('none','nominal','conditional'))

def method_config(method):
    if method not in METHODS_V6:raise ValueError(method)
    return tuple(method.split('_',1))

class PredictionCacheWorld:
    """Exact timestamp-keyed forecasts, reset at every actual decision."""
    def __init__(self,world):
        self.base=world;self.clear_prediction_cache()
    def __getattr__(self,name):return getattr(self.base,name)
    def clear_prediction_cache(self):
        self._predictions={};self.cache_hits=0;self.prediction_calls=0
    def predict(self,times):
        times=np.asarray(times,dtype=np.float64)
        key=(times.shape,times.tobytes())
        if key not in self._predictions:
            value=self.base.predict(times)
            for array in value:array.flags.writeable=False
            self._predictions[key]=value;self.prediction_calls+=1
        else:self.cache_hits+=1
        return self._predictions[key]
    def observation_tokens(self,states,times):
        return World.observation_tokens(self,states,times)

class Planner(FlowPlanner):
    def __init__(self,world,cfg=Config()):
        super().__init__(PredictionCacheWorld(world),cfg)
        self._decision_mask=63
        self._evaluation_groups=None
        self.evaluation_batch_size=64
        self.nominal_branch_mask=None;self.nominal_branch_probability=None
        self.counts['geometry_world_trajectories']=0

    def reset_episode(self):
        super().reset_episode()
        self.nominal_branch_mask=None;self.nominal_branch_probability=None
        self.w.clear_prediction_cache()

    def _values(self,evaluation,states,t,status,method):
        return evaluation['long'],None

    def _memory_prefix(self,record,memory_mode):
        prefix=self.memory.prefix(record)
        if memory_mode=='nominal':prefix['prefix_kind']='nominal_warmstart'
        return prefix

    def _store_policy(self,method,policy):
        library_mode,memory_mode=method_config(method)
        result=dict(memory_mode=memory_mode,library_mode=library_mode,
                    installed_policy=None,stored_seed=None,
                    nominal_branch_mask=None,nominal_branch_probability=None)
        if memory_mode=='none':return result
        source=[dict(mask=int(b['mask']),states=np.asarray(b['states'],float),
                     tail_id=int(b['tail_id']),anchor=b['anchor']) for b in policy['branches']]
        if memory_mode=='nominal':
            chosen=min(source,key=lambda b:(-self.mass[b['mask']],b['mask']))
            self.nominal_branch_mask=chosen['mask']
            self.nominal_branch_probability=float(self.mass[chosen['mask']]/self.mass[policy['root_mask']])
            branches=[dict(chosen,mask=int(policy['root_mask']))]
        else:
            branches=source;self.nominal_branch_mask=None;self.nominal_branch_probability=None
        key=self.memory.install(policy['creation_t'],policy['start_t'],branches,
                                source_deadline=policy.get('source_deadline'))
        record=dict(policy_id=key,creation_t=float(policy['creation_t']),start_t=float(policy['start_t']),
                    end_t=float(policy['end_t']),source_deadline=policy.get('source_deadline'),branches=branches)
        if memory_mode=='nominal':
            record.update(root_mask=int(policy['root_mask']),nominal_branch_mask=self.nominal_branch_mask)
            result['stored_seed']=record
        else:result['installed_policy']=record
        result.update(nominal_branch_mask=self.nominal_branch_mask,
                      nominal_branch_probability=self.nominal_branch_probability)
        return result

    def prime_policy(self,method,policy):
        """Initialize a benchmark from a common, causally computed checkpoint."""
        self.memory.reset()
        self.nominal_branch_mask=None;self.nominal_branch_probability=None
        return self._store_policy(method,policy)

    def _evaluate(self,states,t,status):
        """Evaluate path groups in bounded batches with shared forecasts."""
        groups=self._evaluation_groups
        if groups is None or len(groups)!=len(states):groups=[self._decision_mask]*len(states)
        groups=np.asarray(groups,int)
        output=None
        for mask in dict.fromkeys(groups.tolist()):
            indexes=np.flatnonzero(groups==mask)
            for start in range(0,len(indexes),self.evaluation_batch_size):
                ids=indexes[start:start+self.evaluation_batch_size]
                part=self._evaluate_group(states[ids],t,status,int(mask))
                if output is None:
                    output={key:np.empty((len(states),)+value.shape[1:],dtype=value.dtype)
                            for key,value in part.items()}
                for key,value in part.items():output[key][ids]=value
        return output

    def _evaluate_group(self,states,t,status,world_mask):
        """Same scalar costs as V5, evaluating only currently possible worlds."""
        B,T,_=states.shape
        ids=np.array([k for k in range(6) if world_mask&(1<<k)],int)
        K=len(ids);times=t+np.arange(T)*self.c.dt
        target,bus=self.w.predict(times)
        selected_target=target[:,ids];selected_bus=bus[:,ids]
        detection=self.w.camera(states[:,:,None,:],selected_target[None],selected_bus[None])
        inflation=(self.d.amax+self.w.bus_amax)*self.c.dt**2/8
        admitted=safe_segments(states[:,None,:,:],np.transpose(selected_bus,(1,0,2,3))[None],
            self.w.static,self.w.bus_half,altitude=self.w.altitude,margin=self.c.margin+inflation)
        self.counts['geometry_trajectories']+=B
        self.counts['geometry_world_trajectories']+=B*K
        failed=np.zeros((B,K),bool)
        lost=np.full((B,K),status.lost,bool);miss=np.full((B,K),status.misses,int)
        first=np.full((B,K),status.first_miss if status.first_miss is not None else np.nan)
        deadline=np.full((B,K),status.deadline if status.deadline is not None else np.nan)
        seen=np.full((B,K),status.reid_run,int)
        for j in range(1,T):
            d=detection[:,j,:];active=~failed
            start=active&(~lost)&(~d)&(miss==0);first=np.where(start,times[j],first)
            miss=np.where(active&(~lost),np.where(d,0,miss+1),miss)
            first=np.where(active&(~lost)&d,np.nan,first)
            trigger=active&(~lost)&(miss>=self.c.loss_frames)
            deadline=np.where(trigger,first+self.c.recovery_s,deadline)
            lost|=trigger
            seen=np.where(active&lost,np.where(d,seen+1,0),seen)
            completed=active&lost&(seen>=self.c.reid_frames)&(times[j]<=deadline+1e-8)
            failed|=active&lost&(times[j]>deadline+1e-8)&(~completed)
            lost=np.where(completed,False,lost)
            miss=np.where(completed,0,miss);seen=np.where(completed,0,seen)
            first=np.where(completed,np.nan,first);deadline=np.where(completed,np.nan,deadline)
        det=np.zeros((B,T,6),bool);det[:,:,ids]=detection
        safe=np.ones((B,6),bool);safe[:,ids]=admitted
        success=np.zeros((B,6),bool);success[:,ids]=(~failed)&(~lost)&(miss==0)
        loss=np.zeros((B,6));loss[:,ids]=np.sum(~detection[:,1:,:],axis=1)*self.c.dt
        path=np.linalg.norm(np.diff(states[:,:,:2],axis=1),axis=-1).sum(axis=1)
        energy=np.sum(np.diff(states[:,:,2:4],axis=1)**2,axis=(1,2))/self.c.dt
        motion=.01*path+.002*energy
        return dict(det=det,safe=safe,success=success,loss=loss,long=loss+motion[:,None])

    def decide(self,method,t,state,mask,status):
        library_mode,memory_mode=method_config(method)
        self._decision_mask=mask
        self.w.clear_prediction_cache()
        begun=time.perf_counter();self.counts['queries']+=1
        old_arrivals=self.counts['arrival_bound_candidates'];old_conn=self.counts['constructed_connections']
        # Reuse geometry only across prefixes of this same decision, never from
        # another method's rollout or a different hidden-world episode.
        self.windows_cache.clear()
        alive=np.array([bool(mask&(1<<k)) for k in range(6)])
        weights=self.w.weights*alive;weights/=weights.sum()
        retention_enabled=memory_mode!='none'
        retained=self.memory.select(t,state,mask) if retention_enabled else None
        input_nominal_mask=self.nominal_branch_mask
        discard_reason=self.memory.discard_reason if retention_enabled else 'ablation_disabled'
        prefix_list=[(pid,r) for pid,r in self._prefixes(state,t,mask)]
        for _,p in prefix_list:p['prefix_kind']='constant_acceleration'
        if retained is not None:prefix_list.append((100,self._memory_prefix(retained,memory_mode)))
        prefix_steps=int(round(self.c.prefix_s/self.c.dt))
        plans=[];paths=[];path_groups=[];fresh_indices=[];window_count=0
        for pid,prefix in prefix_list:
            tokens,_,_=self.w.observation_tokens(prefix['states'][1:],
                t+np.arange(1,prefix_steps+1)*self.c.dt)
            groups=partition(tokens,mask)
            candidates=[]
            for g in groups:
                anchors,records=self._goal_records(prefix['states'][-1],t+self.c.prefix_s,
                    g,self.c.horizon_s-self.c.prefix_s)
                details=[[] for _ in records]
                chosen=list(range(len(records)))
                for j in chosen:
                    spec=records[j]
                    if spec is None:continue
                    record=connect(prefix['states'][-1],anchors[j],spec['goal_yaw'],spec['duration'],self.d)
                    self.counts['constructed_connections']+=1
                    if not record['valid']:continue
                    tail=self._hold(record,t+self.c.prefix_s,g,self.c.horizon_s-self.c.prefix_s)
                    full=np.vstack((prefix['states'],tail[1:]))
                    index=len(paths);paths.append(full);path_groups.append(g)
                    if pid!=100:fresh_indices.append(index)
                    candidates.append(dict(index=index,mask=g,tail_id=j,anchor=anchors[j].tolist(),
                        duration=float(record['duration']),states=tail,windows=details[j],
                        tail_kind='rest_hermite'))
                # A window can be crossed at nonzero velocity. These tails
                # are sampled control policies, shared by their observable group.
                flowing=flow_candidates(prefix['states'][-1],t+self.c.prefix_s,g,self.w,
                                        self.c.horizon_s-self.c.prefix_s,self.d,
                                        durations=(1.5,2.) if library_mode=='open' else (.5,1.,1.5,2.))
                for record in flowing:
                    tail=record['states']
                    full=np.vstack((prefix['states'],tail[1:]))
                    index=len(paths);paths.append(full);path_groups.append(g)
                    if pid!=100:fresh_indices.append(index)
                    candidates.append(dict(index=index,mask=g,tail_id=1000+record['flow_id'],
                        anchor=tail[-1,:2].tolist(),duration=float(record['duration']),
                        states=tail,windows=[],tail_kind=record['label']))
            plans.append(dict(prefix_id=pid,prefix=prefix,tokens=tokens,groups=groups,candidates=candidates))
        incumbent_index=None
        if retained is not None:
            incumbent_index=len(paths)
            paths.append(self._padded_states(retained['states'],t,mask))
            path_groups.append(mask)
        # Still admit a safe short prefix when no complete continuation exists.
        # This placeholder is not inserted into any continuation candidate pool.
        if not paths:
            paths.append(plans[0]['prefix']['states']);path_groups.append(mask)
        states=np.asarray(paths)
        self._evaluation_groups=path_groups
        evaluation=self._evaluate(states,t,status)
        self._evaluation_groups=None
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
                    tail_kind=best['tail_kind'],
                    arrival_semantics='profile_end' if best['tail_id']>=1000 else 'rest_goal_arrival',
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
            prefix=self._memory_prefix(retained,memory_mode)
            tokens,_,_=self.w.observation_tokens(prefix['states'][1:],
                t+np.arange(1,prefix_steps+1)*self.c.dt)
            groups=partition(tokens,mask)
            tail=states[incumbent_index,prefix_steps:]
            rows.append(dict(value=incumbent_cost,incumbent=True,
                plan=dict(prefix_id=100,prefix=prefix,tokens=tokens,groups=groups,candidates=[]),
                tails=[dict(mask=g,tail_id=retained['tail_id'],anchor=retained['anchor'],
                    arrival_s=max(0.,retained['origin_end_t']-t-self.c.prefix_s),
                    arrival_time=retained['origin_end_t'],cost=float(np.sum(costs[incumbent_index]*self.w.weights*
                        np.array([bool(g&(1<<k)) for k in range(6)]))/self.mass[g]),predicted_windows=[],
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
        policy=None
        if selected['tails']:
            policy=dict(creation_t=t,start_t=t+self.c.prefix_s,end_t=t+self.c.horizon_s,
                root_mask=int(mask),source_deadline=status.deadline,prefix_id=plan['prefix_id'],
                prefix_states=plan['prefix']['states'],branches=[dict(mask=z['mask'],states=z['states'],
                    tail_id=z['tail_id'],anchor=z['anchor'],cost=z['cost']) for z in selected['tails']])
        stored=dict(installed_policy=None,stored_seed=None)
        if retention_enabled and policy is not None and not kept:
            stored=self._store_policy(method,policy)
        seed_mismatch=bool(retained is not None and memory_mode=='nominal' and
                           (int(mask)&int(input_nominal_mask))!=int(mask))
        pv_match=full_match=prefix_pv_match=prefix_full_match=None
        if retained is not None and fresh_indices:
            reference=states[incumbent_index]
            fresh=states[np.asarray(fresh_indices)]
            pv_match=bool(np.any(np.all(np.abs(fresh[:,:,:4]-reference[None,:,:4])<=1e-8,axis=(1,2))))
            full_match=bool(np.any(np.all(np.abs(fresh-reference[None])<=1e-8,axis=(1,2))))
            count=prefix_steps+1
            prefix_pv_match=bool(np.any(np.all(np.abs(fresh[:,:count,:4]-reference[None,:count,:4])<=1e-8,axis=(1,2))))
            prefix_full_match=bool(np.any(np.all(np.abs(fresh[:,:count]-reference[None,:count])<=1e-8,axis=(1,2))))
        prefix=plan['prefix'];tokens=plan['tokens']
        target_only=[tuple((z[0],z[1],None) for z in h) for h in tokens]
        target_groups=partition(target_only,mask)
        hashes=[hashlib.sha256(repr(z).encode()).hexdigest() for z in tokens]
        tail_records=[{k:v for k,v in z.items() if k!='states'} for z in selected['tails']]
        info=dict(library_revision='phase_completion_v6',memory_mode=memory_mode,library_mode=library_mode,prefix_id=plan['prefix_id'],cost=selected['value'],observation_partition=plan['groups'],
            tails=tail_records,selected_tail_records=tail_records,target_only_partition=target_groups,
            bus_refines_observation=len(plan['groups'])>len(target_groups),
            per_mode_observation_hash=hashes,cache_hit=False,fallback=selected['value']>=1e6,
            evaluated_trajectories=len(paths),candidate_prefixes=len(prefix_list),
            window_intervals_considered=window_count,constructed_connections=self.counts['constructed_connections']-old_conn,
            arrival_bound_candidates=self.counts['arrival_bound_candidates']-old_arrivals,
            retention_available=retained is not None,retention_kept=kept,incumbent_cost=incumbent_cost,
            installed_policy=stored.get('installed_policy'),stored_seed=stored.get('stored_seed'),
            evaluated_policy=policy,retention_discard_reason=discard_reason,
            nominal_branch_mask=self.nominal_branch_mask if memory_mode=='nominal' else None,
            nominal_branch_probability=self.nominal_branch_probability if memory_mode=='nominal' else None,
            stored_branch_fraction=(self.nominal_branch_probability if memory_mode=='nominal' else 1. if memory_mode=='conditional' else 0.),
            seed_belief_mismatch=seed_mismatch,
            seed_source_nominal_branch_mask=input_nominal_mask,
            fresh_remainder_match_pv=pv_match,fresh_remainder_match_full=full_match,
            fresh_prefix_match_pv=prefix_pv_match,fresh_prefix_match_full=prefix_full_match,
            evaluated_worlds=int(self._decision_mask).bit_count(),
            evaluation_batch_size=self.evaluation_batch_size,
            prediction_cache_hits=self.w.cache_hits,prediction_evaluations=self.w.prediction_calls,
            **self._prefix_info(prefix),wall_ms=(time.perf_counter()-begun)*1000)
        return prefix,info
