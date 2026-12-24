"""V17 interval-view candidate in the unchanged V16 nominal integration.

The two baseline arms execute the frozen V16 method directly. Only the new
interval_view arm changes the local connector; mode choice, 18 ms allocation,
extension, full-mask evaluation and the outer V14 clock remain identical.
"""
from __future__ import annotations

import math

import numpy as np

from ravp.planner_connector_v16 import (
    Planner as V16Planner,NominalForecast,extend_recovery,
    CONNECTOR_BUDGET_MS,CONNECTOR_PREFIX_ID,
)
from ravp.planner_window_v14 import Planner as TimedPlanner
from ravp.planner_v2 import Config
from ravp.window_connector_v15 import ConnectorConfig
from ravp.window_connector_v17 import solve_connection


METHODS=('dense','view_window','interval_view')


class Planner(V16Planner):
    def __init__(self,world,cfg=Config(),*,connector,clock=None):
        if connector not in METHODS:
            raise ValueError('V17 pilot compares dense, view_window and interval_view')
        super().__init__(world,cfg,connector='view_window' if connector=='interval_view' else connector,clock=clock)
        self.connector=connector

    def _prefixes(self,state,t,mask):
        if self.connector!='interval_view':
            return super()._prefixes(state,t,mask)
        # This is the frozen V16 integration with the V17 local solver only.
        prefixes=list(TimedPlanner._prefixes(self,state,t,mask))
        states=self.wait_tracking
        active=[k for k in self._worlds(mask) if self._at_risk(states[k] if states is not None
            else self._snapshot_status)]
        if not active:
            return prefixes
        mode=min(active,key=lambda k:(-float(self.w.weights[k]),k))
        status=states[mode] if states is not None else self._snapshot_status
        deadline=status.deadline if status.deadline is not None else status.first_miss+self.c.recovery_s
        end=min(self.c.episode_s,deadline,t+2.)
        steps=math.floor((end-t)/self.c.dt+1e-8)
        if steps<2:
            self._connector_trace.update(reason='less_than_two_future_samples',mode=mode,deadline=deadline)
            return prefixes
        cfg=ConnectorConfig(dt=self.c.dt,vmax=self.d.vmax,amax=self.d.amax,
            yaw_rate=self.d.yaw_rate,margin=self.c.margin,deadline_s=steps*self.c.dt)
        started=self.clock()
        result=solve_connection(NominalForecast(self.w,t,mode),state,self.connector,cfg,
            stop_at=started+CONNECTOR_BUDGET_MS/1000,clock=self.clock)
        self._connector_trace.update(result,attempted=True,reason='searched',mode=mode,
            deadline=deadline,horizon_s=cfg.deadline_s)
        if result['witness'] is None:
            return prefixes
        steps=round(self.c.horizon_s/self.c.dt)
        target,_=self.w.predict(t+np.arange(steps+1)*self.c.dt)
        modes=self._worlds(mask)
        mean_target=np.average(target[:,modes,:2],axis=1,weights=self.w.weights[modes])
        prefix_steps=round(self.c.prefix_s/self.c.dt)
        witness=result['witness']['states']
        batches=[]
        for tail_id,brake in ((2000,False),(2001,True)):
            full=extend_recovery(witness,mean_target,self.d,brake=brake)
            prefix=full[:prefix_steps+1]
            candidate=dict(tail_id=tail_id,anchor=full[len(witness)-1,:2].tolist(),full=full)
            if batches and np.array_equal(prefix,batches[0]['states']):
                batches[0]['connector_candidates'].append(candidate)
            else:
                batches.append(dict(states=prefix,connector_candidates=[candidate]))
        self._connector_trace['prefixes_proposed']=len(batches)
        return prefixes+[(CONNECTOR_PREFIX_ID+i,prefix) for i,prefix in enumerate(batches)]
