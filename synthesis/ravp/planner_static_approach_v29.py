"""Supplemental V29 planner with a causal static-corner approach candidate."""
from __future__ import annotations

import numpy as np

from ravp.execution_schedule_v13 import buffer_slice
from ravp.planner_first_window_v29 import EXPERIMENT_CONTRACT as BASELINE, Planner as V29Planner, WORK_QUOTA
from ravp.planner_window_margin_v28 import CHILD_PROFILE, PREFIX, TAIL
from ravp.static_approach_v29 import static_handoff
from ravp.window_margin_v28 import gate_spec


EXPERIMENT_CONTRACT = dict(BASELINE, variant='static_corner_approach_technical_v29',
    gate='A predicted late first confirmation on the straight branch opens a common facade approach.',
    branch='Use the already-issued pending controls and divide trajectories only by request-snapshot observations.',
    budget='One common approach and up to three continuations are charged to the fixed Q24 total.')


class Planner(V29Planner):
    def reset_episode(self):
        super().reset_episode()
        self._static_tail = None

    def prime_policy(self, method, policy):
        self._static_tail = policy['start_t'], np.asarray(policy['branches'][0]['states'],float).copy()
        return super().prime_policy(method,policy)

    def decide(self,method,t,state,mask,status):
        trace = self._static_trace = dict(charge=0, selected=False, retained=False)
        record,info = super().decide(method,t,state,mask,status)
        option = self._joint_current
        if option is not None and option.get('static_approach'):
            trace.update(selected=info['joint_trunk']['selected_trunk_id']==PREFIX,
                         retained=info['joint_trunk']['retained'])
        ledger = info['candidate_work']
        ledger['static_approach_charge'] = trace['charge']
        ledger['total'] += trace['charge']
        info['static_approach'] = trace
        return record,info

    def _prefixes(self,state,t,mask):
        prefixes = super()._prefixes(state,t,mask)
        remaining = self.work_quota-9*int(self._continuation['attempted'])-2
        if (mask.bit_count()!=3 or self._static_tail is None or self._joint_current is not None
                or self._joint['options'] or remaining<4):
            return prefixes
        dt = self.d.dt
        tail_start,tail = self._static_tail
        now, start, wait = round(t/dt), round(tail_start/dt), round(.3/dt)
        if now-wait<start:
            return prefixes
        pending = buffer_slice(tail,start,now-wait,wait,dt)
        incumbent = buffer_slice(tail,start,now,round((self.c.episode_s-t)/dt),dt)
        supported = self._worlds(mask)
        result = static_handoff(self.w,state,t,supported,pending,self.wait_tracking,self.c,self.d,incumbent=incumbent,budget=remaining)
        self._static_trace.update({key:value for key,value in result.items()
            if key in ('charge','reason','incumbent','outcome')})
        self.work_quota -= result['charge']
        if not result.get('selected'):
            return prefixes
        dt = self.d.dt
        times = t+np.arange(len(result['detections']))*dt
        targets,buses = self.w.predict(times)
        corner,preferred,*_ = gate_spec(self.w,state,times,supported,targets,buses,margin=self.c.margin,vmax=self.d.vmax)
        children = []
        for child in result['children']:
            if preferred in child['modes']:
                continue
            children.append(dict(child,root_mask=int(mask),preferred=preferred,side_axis=corner[1],
                side_sign=corner[3],profile=CHILD_PROFILE,corner=corner,first_failure_mass=0.))
        option = self._option(result['paths'][preferred],result['detections'],children,supported,preferred,corner,t,PREFIX,TAIL)
        option.update(static_approach=True,outcomes=[result['outcome'][m] for m in supported])
        self._joint['options'].append(option)
        path = self._joint_value(option,t,mask,state)
        self._chain.update(corner=corner,yaw_forecast_mode=preferred)
        self._margin_trace['priority_prefix'] = PREFIX
        self._static_trace.update(certified=True, branch_groups=[dict(mask=child['mask'],request_t=child['request_t'],
            release_t=child['release_t']) for child in result['children']])
        head=round(self.c.prefix_s/dt)
        return prefixes+[(PREFIX,dict(states=path[:head+1],connector_candidates=[
            dict(tail_id=TAIL,full=path,anchor=path[-1,:2].tolist())]))]
