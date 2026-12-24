"""V14 exact task scoring under a deterministic candidate-work quota."""
from __future__ import annotations

import math
import time

import numpy as np

from ravp.planner_connector_v16 import CONNECTOR_PREFIX_ID, NominalForecast, extend_recovery
from ravp.planner_connector_v17 import Planner as V17Planner
from ravp.planner_connector_v18 import OBSERVED_CONTINUATION_S, RELATIVE_BANK, Planner as V18Planner
from ravp.planner_v2 import Config
from ravp.planner_window_v14 import Planner as TimedPlanner
from ravp.window_connector_v15 import ConnectorConfig
from ravp.window_connector_v17 import solve_connection


METHODS = ('dense', 'interval_view', 'continuation_full')
WORK_QUOTA = 48
COMPUTE_SLOT_MS = 100
TRANSPORT_MS = 200
NOMINAL_BANK_COUNT = len(RELATIVE_BANK)+1
EXPERIMENT_CONTRACT = dict(
    methods=METHODS, transport_ms=TRANSPORT_MS, compute_slot_ms=COMPUTE_SLOT_MS,
    work_quota=WORK_QUOTA, nominal_bank_charge=NOMINAL_BANK_COUNT,
    quota_unit='one complete candidate passed to the V14 scorer, including rejected candidates; a generated V18 nominal bank consumes nine units',
    relay='after the first measured confirmation, finish the in-flight transaction, then each fresh release uses the same modeled compute slot plus transport',
    connector='V17 or dense65 finite nominal search at the same physical deadline, with no wall-time truncation',
    score='frozen V14 loss, task deadline and motion score; shared visibility ordering',
)


class _WorkLimitedPlanner(V17Planner):
    """Replace V17 time cutoffs while retaining its candidate and memory hooks."""

    def _prefixes(self,state,t,mask):
        prefixes = list(TimedPlanner._prefixes(self,state,t,mask))
        pending = self.wait_tracking
        active = [k for k in self._worlds(mask) if self._at_risk(pending[k] if pending is not None else self._snapshot_status)]
        if not active:
            return prefixes
        mode = min(active,key=lambda k:(-float(self.w.weights[k]),k))
        status = pending[mode] if pending is not None else self._snapshot_status
        deadline = status.deadline if status.deadline is not None else status.first_miss+self.c.recovery_s
        end = min(self.c.episode_s,deadline,t+2.)
        steps = math.floor((end-t)/self.c.dt+1e-8)
        if steps < 2:
            self._connector_trace.update(reason='less_than_two_future_samples',mode=mode,deadline=deadline)
            return prefixes
        cfg = ConnectorConfig(dt=self.c.dt,vmax=self.d.vmax,amax=self.d.amax,
                              yaw_rate=self.d.yaw_rate,margin=self.c.margin,deadline_s=steps*self.c.dt)
        result = solve_connection(NominalForecast(self.w,t,mode),state,self.connector,cfg,clock=self.clock)
        self._connector_trace.update(result,attempted=True,reason='searched',mode=mode,deadline=deadline,horizon_s=cfg.deadline_s)
        if result['witness'] is None:
            return prefixes

        steps = round(self.c.horizon_s/self.c.dt)
        target,_ = self.w.predict(t+np.arange(steps+1)*self.c.dt)
        modes = self._worlds(mask)
        mean = np.average(target[:,modes,:2],axis=1,weights=self.w.weights[modes])
        witness = result['witness']['states']
        prefix_steps = round(self.c.prefix_s/self.c.dt)
        groups = []
        for tail,brake in ((2000,False),(2001,True)):
            full = extend_recovery(witness,mean,self.d,brake=brake)
            prefix = full[:prefix_steps+1]
            candidate = dict(tail_id=tail,anchor=full[len(witness)-1,:2].tolist(),full=full)
            if groups and np.array_equal(prefix,groups[0]['states']):
                groups[0]['connector_candidates'].append(candidate)
            else:
                groups.append(dict(states=prefix,connector_candidates=[candidate]))
        self._connector_trace['prefixes_proposed'] = len(groups)
        return prefixes+[(CONNECTOR_PREFIX_ID+i,row) for i,row in enumerate(groups)]

    def decide(self,method,t,state,mask,status):
        if method!='visibility_100' or t>self.c.episode_s+1e-8:
            raise ValueError('Planning request outside the V19 task contract')
        begun = self.clock()
        self._snapshot_status = status
        self._connector_trace = dict(method=self.connector,attempted=False,budget_ms=None,reason='tracking')
        self._search_mode = 'visibility'
        modes = self._worlds(mask)
        weights = self.w.weights[modes]/self.mass[mask]
        initial = [self.wait_tracking[k] for k in modes] if self.wait_tracking is not None else [status]*len(modes)
        self.w.clear_prediction_cache()
        self.windows_cache.clear()
        self.counts['queries'] += 1
        prefix_steps = round(self.c.prefix_s/self.c.dt)
        prefixes = dict(self._prefixes(state,t,mask))
        bank_charge = NOMINAL_BANK_COUNT if self._continuation['attempted'] else 0
        seed = self.memory.select(t,state,mask)
        if seed is not None:
            prefixes[100] = self._memory_prefix(seed,'nominal')
        if not prefixes:
            raise RuntimeError('No executable prefix')
        times = t+np.arange(prefix_steps+1)*self.c.dt
        valid = self._admitted(np.asarray([p['states'] for p in prefixes.values()]),times,modes)
        admitted = {pid:p for (pid,p),ok in zip(prefixes.items(),valid) if ok}
        if not admitted:
            raise RuntimeError('No admitted executable prefix')
        fallback = 100 if 100 in admitted else next(iter(admitted))
        evaluated = []
        generated,intervals = 0,0
        best = best_key = None

        def remaining():
            return self.work_quota-bank_charge-len(evaluated)

        def consider(pid, candidates, stage):
            nonlocal best,best_key
            batch = candidates[:remaining()]
            if not batch:
                return
            incumbent = stage=='incumbent'
            values = self._evaluate_paths(np.asarray([row['full'] for row in batch]),t,modes,initial,weights)
            for row,value in zip(batch,values):
                evaluated.append(dict(prefix_id=pid,tail_id=row['tail_id'],stage=stage,admitted=value is not None))
                if value is None:
                    continue
                key = (round(value['fail'],12),round(value['cost'],9),not incumbent,pid,row['tail_id'])
                if best_key is None or key<best_key:
                    best,best_key = (pid,row,value,incumbent),key

        if 100 in admitted:
            full = self._padded_states(seed['states'],t,mask)
            consider(100,[dict(tail_id=seed['tail_id'],anchor=seed['anchor'],full=full)],'incumbent')
        if best is None:
            consider(fallback,self._candidates(admitted[fallback],t,mask,coast_only=True),'fallback')

        ranked,intervals = self._coast_prefix_order(list(admitted.items()),t,mask,status)
        queues = []
        for pid,prefix in ranked:
            if not remaining():
                break
            candidates = self._candidates(prefix,t,mask)
            generated += len(candidates)
            if not candidates:
                continue
            score,coverage,slack,count = self._proxy_windows(np.asarray([row['full'] for row in candidates]),t,mask,status)
            intervals += count
            order = sorted(range(len(candidates)),key=lambda i:(score[i],-coverage[i],-slack[i],candidates[i]['tail_id']))
            ordered = [candidates[i] for i in order]
            consider(pid,ordered[:3],'prefix_priority')
            queues.append((pid,ordered[3:]))
        for start in range(0,max((len(q) for _,q in queues),default=0),4):
            if not remaining():
                break
            for pid,rows in queues:
                if not remaining():
                    break
                consider(pid,rows[start:start+4],'round_robin')

        policy,recovery = None,{}
        if best is None:
            pid,value,incumbent = fallback,None,False
        else:
            pid,row,value,incumbent = best
            recovery = {str(k):float(at) if np.isfinite(at) else None for k,at in zip(modes,value['recovery'])}
            policy = dict(creation_t=t,start_t=t+self.c.prefix_s,end_t=t+self.c.horizon_s,
                          root_mask=mask,source_deadline=status.deadline,prefix_id=pid,
                          branches=[dict(mask=mask,states=row['full'][prefix_steps:],tail_id=row['tail_id'],anchor=row['anchor'])])
        self._connector_trace['selected'] = pid >= CONNECTOR_PREFIX_ID
        return admitted[pid],dict(objective='timed',search_mode='visibility',budget_ms=COMPUTE_SLOT_MS,
            wall_ms=(self.clock()-begun)*1000,prefix_id=pid,evaluated_policy=policy,fallback=best is None,
            retention_available=seed is not None,retention_kept=incumbent,retention_discard_reason=self.memory.discard_reason,
            generated_candidates=generated,search_completed_candidates=len(evaluated),window_intervals_considered=intervals,
            protected_modes=[],protected_recovery_times={},protection_rejections=0,predicted_recovery_times=recovery,
            predicted_failure_probability=None if value is None else value['fail'],
            predicted_deadline_failure_probability=None if value is None else value['deadline_failure'],
            predicted_terminal_unconfirmed_probability=None if value is None else value['terminal_unconfirmed'],
            cost=None if value is None else value['cost'],connector=self._connector_trace,
            candidate_work=dict(cap=self.work_quota,nominal_bank_charge=bank_charge,exact_evaluated=len(evaluated),
                                total=bank_charge+len(evaluated),stop_reason='quota' if not remaining() else 'candidate_pool',units=evaluated))


class Planner(V18Planner,_WorkLimitedPlanner):
    # V18's original continuation and observation hooks wrap the new quota search.
    def __init__(self,world,cfg=Config(),*,connector,work_quota=WORK_QUOTA,clock=time.perf_counter):
        if connector not in METHODS or not isinstance(work_quota,int) or work_quota<=NOMINAL_BANK_COUNT:
            raise ValueError('Invalid V19 method or candidate quota')
        super().__init__(world,cfg,connector=connector,clock=clock)
        self.work_quota = work_quota

    def restore_confirmation(self,t):
        self._continue_until = float(t)+OBSERVED_CONTINUATION_S
