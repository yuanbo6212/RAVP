"""Two-stage, observation-contingent window planning with continuous trajectories.

Each policy shares a 0.5s acceleration prefix. Only measured observations at its
end may select different continuation trajectories. Window ranking restricts the
continuation library; dense feedback evaluates the same library without ranking.
"""
from dataclasses import dataclass,asdict
import hashlib,json,time
import numpy as np
from ravp.dynamics_v2 import DynamicsConfig,batch_arrival_times,connect,make_prefix
from ravp.windows_v2 import safe_segments,extract_windows

METHODS=('visibility_short','visibility_long','reactive_recovery','window_openloop',
         'window_feedback','feedback_dense','feedback_uniform')

@dataclass
class Config:
    dt:float=.1
    prefix_s:float=.5
    horizon_s:float=6.
    short_s:float=2.
    loss_frames:int=3
    reid_frames:int=2
    recovery_s:float=4.
    top_windows:int=3
    margin:float=.35
    episode_s:float=10.

@dataclass
class Tracking:
    misses:int=0
    first_miss:float|None=None
    lost:bool=False
    deadline:float|None=None
    reid_run:int=0
    recovered:bool=False
    failed:bool=False
    loss_trigger:float|None=None

    def update(self,det,t,cfg):
        if self.recovered or self.failed:return
        if not self.lost:
            if det:self.misses=0;self.first_miss=None
            else:
                if self.first_miss is None:self.first_miss=float(t)
                self.misses+=1
                if self.misses>=cfg.loss_frames:
                    self.lost=True;self.deadline=self.first_miss+cfg.recovery_s;self.loss_trigger=float(t)
                    self.reid_run=0
        else:
            self.reid_run=self.reid_run+1 if det else 0
            if self.reid_run>=cfg.reid_frames and t<=self.deadline+1e-8:self.recovered=True
        if self.deadline is not None and t>self.deadline+1e-8 and not self.recovered:self.failed=True


def partition(tokens,mask):
    groups={}
    for k in range(len(tokens)):
        if mask&(1<<k):groups[tokens[k]]=groups.get(tokens[k],0)|(1<<k)
    return list(groups.values())

def mask_update(tokens,mask,actual):
    key=tokens[actual]
    return sum(1<<k for k,t in enumerate(tokens) if mask&(1<<k) and t==key)


class Planner:
    def __init__(self,world,cfg=Config()):
        self.w=world;self.c=cfg;self.d=DynamicsConfig(dt=cfg.dt)
        self.mass=np.array([sum(world.weights[k] for k in range(6) if m&(1<<k)) for m in range(64)])
        self.cache={};self.windows_cache={};self.counts=dict(queries=0,cache_hits=0,geometry_trajectories=0,
            arrival_bound_candidates=0,constructed_connections=0)

    def _prefixes(self,state,t,mask):
        goals,_=self.w.predict(np.array([t+self.c.prefix_s]))
        weight=self.w.weights*np.array([bool(mask&(1<<k)) for k in range(6)])
        mean=np.average(goals[0,:,:2],weights=weight,axis=0)
        aim=np.arctan2(mean[1]-state[1],mean[0]-state[0])
        diff=np.arctan2(np.sin(aim-state[4]),np.cos(aim-state[4]))
        omega=float(np.clip(diff/self.c.prefix_s,-self.d.yaw_rate*.95,self.d.yaw_rate*.95))
        # 0 plus 8 acceleration directions; no mode-conditioned initial action.
        accelerations=[np.zeros(2)]+[self.d.amax*.9*np.array([np.cos(x),np.sin(x)]) for x in np.arange(8)*np.pi/4]
        prefixes=[]
        for i,a in enumerate(accelerations):
            r=make_prefix(state,a,omega,self.c.prefix_s,self.d)
            if r['valid']:prefixes.append((i,r))
        return prefixes

    def _hold(self,record,start_t,mask,remaining):
        """Pad a rest-terminal connection with bounded body-yaw target following."""
        count=int(round(remaining/self.c.dt))+1
        a=record['states'][:count].copy()
        if len(a)<count:
            pad=np.repeat(a[-1:],count-len(a),axis=0);a=np.vstack((a,pad))
            first=len(record['states'])
            times=start_t+np.arange(count)*self.c.dt
            target,_=self.w.predict(times)
            ww=self.w.weights*np.array([bool(mask&(1<<k)) for k in range(6)])
            mean=np.average(target[:,:,:2],weights=ww,axis=1)
            for j in range(first,count):
                bearing=np.arctan2(mean[j,1]-a[j,1],mean[j,0]-a[j,0])
                diff=np.arctan2(np.sin(bearing-a[j-1,4]),np.cos(bearing-a[j-1,4]))
                a[j,4]=a[j-1,4]+np.clip(diff,-self.d.yaw_rate*.95*self.c.dt,self.d.yaw_rate*.95*self.c.dt)
        return a

    def _goal_records(self,state,t,mask,remaining):
        target,_=self.w.predict(np.array([t+remaining*.5]))
        ww=self.w.weights*np.array([bool(mask&(1<<k)) for k in range(6)])
        mean=np.average(target[0,:,:2],weights=ww,axis=0)
        anchors=np.vstack((self.w.anchors,state[:2],mean+np.array([-3.,-2.*self.w.mirror])))
        yaws=np.arctan2(mean[1]-anchors[:,1],mean[0]-anchors[:,0])
        durations=batch_arrival_times(state,anchors,yaws,self.d,max_duration=remaining,min_duration=.5)
        rr=[None if not np.isfinite(duration) else dict(duration=float(duration),goal_yaw=float(yaw))
            for duration,yaw in zip(durations,yaws)]
        self.counts['arrival_bound_candidates']+=len(rr)
        return anchors,rr

    def _window_ranking(self,anchors,records,t,mask,remaining,status_by_mode):
        times=t+np.arange(int(round(remaining/self.c.dt))+1)*self.c.dt
        target,bus=self.w.predict(times)
        ww=self.w.weights*np.array([bool(mask&(1<<k)) for k in range(6)]);ww/=ww.sum()
        mean=np.average(target[:,:,:2],weights=ww,axis=1)
        def query(points):
            poses=np.zeros((len(points),len(times),5));poses[:,:,:2]=points[:,None,:]
            poses[:,:,4]=np.arctan2(mean[None,:,1]-points[:,None,1],mean[None,:,0]-points[:,None,0])
            return self.w.camera(poses[:,:,None,:],target[None],bus[None])
        base=len(self.w.anchors);cachekey=(round(t,7),mask,round(remaining,7))
        if cachekey not in self.windows_cache:self.windows_cache[cachekey]=query(anchors[:base])
        det=np.concatenate((self.windows_cache[cachekey],query(anchors[base:])),axis=0)
        # Score all arrival/window overlaps in one array operation. Intervals
        # are materialized only for selected continuations, not every ray query.
        arrival=np.array([t+r['duration'] if r is not None else np.inf for r in records])
        n=self.c.reid_frames
        confirms=np.logical_and.reduce([det[:,j:len(times)-n+1+j,:] for j in range(n)])
        start_times=times[:len(times)-n+1]
        end_times=times[n-1:]
        allowed=(start_times[None,:]>=arrival[:,None]-1e-8)
        deadlines=np.array([s.deadline if s.deadline is not None else t+remaining for s in status_by_mode])
        eligible=confirms&allowed[:,:,None]&(end_times[None,:,None]<=deadlines[None,None,:]+1e-8)
        coverage=eligible.any(axis=1)@ww
        usable_time=(eligible.sum(axis=1)*self.c.dt)@ww
        ranks=[];window_details=[[] for _ in records]
        for j,r in enumerate(records):
            if r is not None:
                ranks.append((-coverage[j],-usable_time[j],r['duration'],j))
            else:ranks.append((1.,100.,100.,j))
        order=[r[-1] for r in sorted(ranks)]
        for j in order[:self.c.top_windows]:
            r=records[j];detail=[]
            if r is not None:
                for k in range(6):
                    if not mask&(1<<k):continue
                    windows=extract_windows(det[j,:,k],dt=self.c.dt,min_dwell=self.c.reid_frames*self.c.dt,start_time=t)
                    usable=[]
                    for op,cl in windows:
                        start=t+np.ceil((max(op,arrival[j])-t)/self.c.dt-1e-9)*self.c.dt
                        end=min(cl,deadlines[k])
                        confirmation=start+(self.c.reid_frames-1)*self.c.dt
                        if confirmation<cl-1e-8 and confirmation<=end+1e-8:usable.append((start,end))
                    detail.append(dict(mode=k,windows=windows,usable=usable))
                window_details[j]=detail
        return order,window_details

    def _evaluate(self,states,t,status):
        """Vectorized forward sensor model; no hidden mode enters policy choice."""
        B,T,_=states.shape
        times=t+np.arange(T)*self.c.dt
        target,bus=self.w.predict(times)
        det=self.w.camera(states[:,:,None,:],target[None],bus[None])
        # Cubic curves and accelerated bus paths are covered by chord inflation.
        inflation=(self.d.amax+self.w.bus_amax)*self.c.dt**2/8
        poses=states[:,None,:,:]
        centres=np.transpose(bus,(1,0,2,3))[None]
        safe=safe_segments(poses,centres,self.w.static,self.w.bus_half,altitude=self.w.altitude,
                           margin=self.c.margin+inflation)
        self.counts['geometry_trajectories']+=B
        failed=np.zeros((B,6),bool)
        lost=np.full((B,6),status.lost,bool);miss=np.full((B,6),status.misses,int)
        first=np.full((B,6),status.first_miss if status.first_miss is not None else np.nan)
        deadline=np.full((B,6),status.deadline if status.deadline is not None else np.nan)
        seen=np.full((B,6),status.reid_run,int)
        for j in range(1,T):
            d=det[:,j,:];active=~failed
            start=active&(~lost)&(~d)&(miss==0);first=np.where(start,times[j],first)
            miss=np.where(active&(~lost),np.where(d,0,miss+1),miss)
            first=np.where(active&(~lost)&d,np.nan,first)
            trigger=active&(~lost)&(miss>=self.c.loss_frames)
            deadline=np.where(trigger,first+self.c.recovery_s,deadline)
            # Trigger frame is unobserved, so a zero seen-run is appropriate.
            lost|=trigger
            seen=np.where(active&lost,np.where(d,seen+1,0),seen)
            completed=active&lost&(seen>=self.c.reid_frames)&(times[j]<=deadline+1e-8)
            failed|=active&lost&(times[j]>deadline+1e-8)&(~completed)
            lost=np.where(completed,False,lost)
            miss=np.where(completed,0,miss);seen=np.where(completed,0,seen)
            first=np.where(completed,np.nan,first);deadline=np.where(completed,np.nan,deadline)
        # An unsettled loss at horizon end is a failure-valued tail, never a
        # fresh recovery budget. Even sub-trigger misses incur loss-time cost.
        success=(~failed)&(~lost)&(miss==0)
        loss=np.sum(~det[:,1:,:],axis=1)*self.c.dt
        shortn=min(T,int(round(self.c.short_s/self.c.dt))+1)
        shortloss=np.sum(~det[:,1:shortn,:],axis=1)*self.c.dt
        path=np.linalg.norm(np.diff(states[:,:,:2],axis=1),axis=-1)
        energy=np.sum(np.diff(states[:,:,2:4],axis=1)**2,axis=-1)/self.c.dt
        motion=.01*path.sum(axis=1)+.002*energy.sum(axis=1)
        shortmotion=.01*path[:,:shortn-1].sum(axis=1)+.002*energy[:,:shortn-1].sum(axis=1)
        return dict(det=det,safe=safe,success=success,loss=loss,
                    recovery=10*(1-success)+.15*loss+motion[:,None],
                    long=loss+motion[:,None],short=shortloss+shortmotion[:,None])

    def decide(self,method,t,state,mask,status):
        begun=time.perf_counter();self.counts['queries']+=1
        old_arrivals=self.counts['arrival_bound_candidates'];old_connections=self.counts['constructed_connections']
        key=(method,round(t,6),tuple(np.round(state,7)),mask,status.misses,status.first_miss,status.lost,status.deadline,status.reid_run,status.recovered,status.failed)
        if key in self.cache:
            self.counts['cache_hits']+=1
            prefix,info=self.cache[key]
            return prefix,dict(info,cache_hit=True,wall_ms=(time.perf_counter()-begun)*1000)
        work_method=method
        if method=='reactive_recovery':work_method='window_feedback' if status.lost else 'visibility_short'
        prefixes=self._prefixes(state,t,mask)
        alive=np.array([bool(mask&(1<<k)) for k in range(6)])
        ww=self.w.weights.copy();ww[~alive]=0.;ww/=ww.sum()
        options=[];pred_cost=[];window_count=0;prefix_samples=int(round(self.c.prefix_s/self.c.dt))
        for pid,prefix in prefixes:
            toks,_,_=self.w.observation_tokens(prefix['states'][1:],t+np.arange(1,prefix_samples+1)*self.c.dt)
            groups=partition(toks,mask) if work_method in ('window_feedback','feedback_dense','feedback_uniform') else [mask]
            # Tail heading may depend on actual prefix observations only.
            branch_options=[]
            for g in groups:
                branch_statuses=[]
                for scenario in range(6):
                    branch_status=Tracking(**asdict(status))
                    for sensor_index,token in enumerate(toks[scenario],1):
                        branch_status.update(token[0],t+sensor_index*self.c.dt,self.c)
                        if branch_status.recovered:branch_status=Tracking()
                    branch_statuses.append(branch_status)
                anchors,records=self._goal_records(prefix['states'][-1],t+self.c.prefix_s,g,self.c.horizon_s-self.c.prefix_s)
                if work_method in ('window_feedback','window_openloop'):
                    order,details=self._window_ranking(anchors,records,t+self.c.prefix_s,g,self.c.horizon_s-self.c.prefix_s,branch_statuses)
                    window_count+=sum(len(d.get('windows',[])) for ds in details for d in ds)
                    chosen=order[:self.c.top_windows]
                else:
                    details=[[] for _ in records]
                    if work_method=='feedback_uniform':
                        chosen=np.linspace(0,len(records)-1,self.c.top_windows,dtype=int).tolist()
                    else:chosen=list(range(len(records)))
                for j in chosen:
                    r=records[j]
                    if r is None:continue
                    r=connect(prefix['states'][-1],anchors[j],r['goal_yaw'],r['duration'],self.d)
                    self.counts['constructed_connections']+=1
                    if not r['valid']:continue
                    tail=self._hold(r,t+self.c.prefix_s,g,self.c.horizon_s-self.c.prefix_s)
                    full=np.vstack((prefix['states'],tail[1:]))
                    options.append(full)
                    branch_options.append((len(options)-1,g,j,anchors[j].tolist(),float(r['duration']),details[j]))
            pred_cost.append(dict(prefix_id=pid,prefix=prefix,groups=groups,branches=branch_options,tokens=toks))
        if not options:
            raise RuntimeError('No dynamically feasible tail candidate')
        evaluated=self._evaluate(np.asarray(options),t,status)
        metric='short' if work_method=='visibility_short' else 'long' if work_method=='visibility_long' else 'recovery'
        root_rows=[]
        for item in pred_cost:
            total=0.;selected=[];allvalid=True
            for g in item['groups']:
                active=np.array([bool(g&(1<<k)) for k in range(6)])
                pool=[b for b in item['branches'] if b[1]==g and np.all(evaluated['safe'][b[0],active])]
                if not pool:allvalid=False;break
                best=min(pool,key=lambda b:(float(np.sum(evaluated[metric][b[0]]*self.w.weights*active)/self.mass[g]),b[2]))
                q=float(np.sum(evaluated[metric][best[0]]*self.w.weights*active)/self.mass[g])
                total+=self.mass[g]/self.mass[mask]*q
                selected.append(dict(mask=g,tail_id=best[2],anchor=best[3],arrival_s=best[4],cost=q,
                                     arrival_time=t+self.c.prefix_s+best[4],predicted_windows=best[5],
                                     success=float(np.sum(evaluated['success'][best[0]]*self.w.weights*active)/self.mass[g])))
            if allvalid:root_rows.append((total,item['prefix_id'],item,selected))
        if not root_rows:
            # A verified safe finite prefix remains available even when no
            # full continuation is admitted. Do not execute an unsafe fallback.
            for item in pred_cost:
                check=self._evaluate(item['prefix']['states'][None],t,status)
                if np.all(check['safe'][0,alive]):
                    root_rows.append((1e6,item['prefix_id'],item,[]));break
        if not root_rows:raise RuntimeError('No safe candidate prefix')
        value,pid,item,tails=min(root_rows,key=lambda r:(r[0],r[1]))
        token_hash=[hashlib.sha256(repr(z).encode()).hexdigest() for z in item['tokens']]
        target_only=[tuple((z[0],z[1],None) for z in hist) for hist in item['tokens']]
        target_groups=partition(target_only,mask)
        info=dict(prefix_id=pid,cost=value,observation_partition=item['groups'],tails=tails,
                  target_only_partition=target_groups,
                  bus_refines_observation=(len(partition(item['tokens'],mask))>len(target_groups)),
                  per_mode_observation_hash=token_hash,window_intervals_considered=window_count,
                  evaluated_trajectories=len(options),candidate_prefixes=len(prefixes),cache_hit=False,
                  arrival_bound_candidates=self.counts['arrival_bound_candidates']-old_arrivals,
                  constructed_connections=self.counts['constructed_connections']-old_connections,
                  wall_ms=(time.perf_counter()-begun)*1000,
                  fallback=(value>=1e6))
        self.cache[key]=(item['prefix'],info)
        return item['prefix'],info
