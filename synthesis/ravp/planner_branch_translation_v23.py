"""Two-window plans with translational alternatives at observed belief splits."""
from __future__ import annotations

import numpy as np

from ravp.branch_translation_v23 import (
    PROFILES, choose_continuation, delayed_splits, motion_cost, tracking_at,
)
from ravp.planner_recovery_resume_v21 import tracking_profile
from ravp.window_chain_task_fast_v22 import EXPERIMENT_CONTRACT as V22_CONTRACT, Planner as V22Planner


BRANCH_PREFIX = 290
BRANCH_TAIL = 2900
BRANCH_RESERVE = len(PROFILES)
EXPERIMENT_CONTRACT = dict(V22_CONTRACT,variant='observation_delayed_translation_v23',
    timing_trial='Prediction and execution use the same request/release grid.',
    trigger='A post-request history can separate a group from the preferred target-motion forecast.',
    generator='A common two-window trajectory followed by a bounded turn/coast or outward-braking alternative, scored on the whole group that shares the observations.',
    budget='Each constructed full translation alternative consumes one unit from Q24. At most six additional units per call, with the original nine-unit parent bank and exact scorer using the remaining units.')


class Planner(V22Planner):
    def reset_episode(self):
        super().reset_episode()
        self._available_children = []

    def decide(self,method,t,state,mask,status):
        cap = self.work_quota
        self._translation = dict(nominal_budget=cap,branch_charge=0,considered=[],execution_candidates=[])
        self._continuation_cache = {}
        try:
            record,info = super().decide(method,t,state,mask,status)
        finally:
            self.work_quota = cap
        policy = info['evaluated_policy']
        tail = policy['branches'][0]['tail_id'] if policy else -1
        selected = None
        if policy:
            scored = np.vstack((record['states'],policy['branches'][0]['states'][1:]))
            selected = next((row for row in self._chain_values
                             if np.array_equal(row['states'],scored[:len(row['states'])])),None)
        if self._issued_chain is not None and self._chain['selected']:
            self._issued_chain['corner'] = self._chain['corner']
        self._available_children = [] if selected is None else selected.get('children',[])
        self._translation.update(selected_branch=info['prefix_id']==BRANCH_PREFIX and tail==BRANCH_TAIL,
            used_child=self._translation.get('matching_child') if info['prefix_id']==BRANCH_PREFIX else None,
            selected_policy_children=self._available_children,
            selected_motion_adjustment=0. if selected is None else selected.get('motion_adjustment',0.))
        ledger = info['candidate_work']
        charge = self._translation['branch_charge']
        ledger.update(cap=cap,branch_charge=charge,total=ledger['total']+charge)
        info['branch_translation'] = self._translation
        return record,info

    def _prefixes(self,state,t,mask):
        prefixes = super()._prefixes(state,t,mask)
        matches = [row for row in self._available_children
                   if abs(t-row['release_t'])<1e-8 and mask & row['mask']==mask and
                   np.allclose(state,row['states'][0],atol=1e-6,rtol=0)]
        if len(matches)==1:
            child = matches[0]
            steps = round(self.c.prefix_s/self.c.dt)
            path = self._padded_states(child['states'],t,mask)
            prefixes.append((BRANCH_PREFIX,dict(states=path[:steps+1],connector_candidates=[
                dict(tail_id=BRANCH_TAIL,full=path,anchor=path[-1,:2].tolist())])))
            self._translation['matching_child'] = child
            self._translation['execution_candidates'].append(dict(prefix_id=BRANCH_PREFIX,tail_id=BRANCH_TAIL))
        self.work_quota -= self._translation['branch_charge']
        return prefixes

    def _evaluate_paths(self,trajectories,t,modes,initial,weights):
        results = super()._evaluate_paths(trajectories,t,modes,initial,weights)
        for path,value in zip(trajectories,results):
            if value is None:
                continue
            for candidate in self._chain_values:
                if np.array_equal(candidate['states'],path):
                    value['cost'] += candidate.get('motion_adjustment',0.)
                    break
        return results

    def _value_candidate(self,path,t,mask,credit,preferred):
        super()._value_candidate(path,t,mask,credit,preferred)
        value = self._chain_values[-1]
        corner = self._chain.get('corner')
        if corner is None and self._issued_chain is not None:
            corner = self._issued_chain.get('corner')
        if corner is None:
            return
        side_axis,side_sign = corner[1],corner[3]
        modes = self._worlds(mask)
        dt = self.c.dt
        times = t+np.arange(len(path))*dt
        cycle,wait = round((self.c.prefix_s+.3)/dt),round(.3/dt)
        nominal,splits = delayed_splits(self.w,path,times,modes,preferred,cycle,wait)
        nominal = nominal[:,modes]
        statuses = [self.wait_tracking[k] for k in modes]
        end = int(np.searchsorted(times,self.c.episode_s+1e-8,side='right'))
        base_motion = motion_cost(path[:end],dt)
        initial_profiles = [tracking_profile(nominal[:end,j],times[:end],state,self.c,k in self._wait_confirmed)
                            for j,(k,state) in enumerate(zip(modes,statuses))]
        available = []
        for step,group in splits:
            js = [modes.index(k) for k in group]
            if step+2>=end:
                continue
            priority = sum(self.w.weights[k]*(initial_profiles[j]['first_unresolved'] or
                           initial_profiles[j]['second'] is not None)
                           for k,j in zip(group,js))
            if priority:
                available.append((-priority,step,group,js))
        children = []
        correction = 0.
        conditional = nominal.copy()
        for _,step,group,js in sorted(available,key=lambda row:row[:3]):
            initial = [tracking_at(statuses[j],nominal[:step+1,j],times[:step+1],self.c) for j in js]
            key = (round(times[step],8),group,path[step].tobytes(),side_axis,side_sign,
                   tuple((state.misses,state.first_miss,state.deadline,state.reid_run,state.failed) for state in initial))
            count = BRANCH_RESERVE-self._translation['branch_charge']
            if key not in self._continuation_cache:
                if count<=0:
                    continue
                self._translation['branch_charge'] += count
                self._continuation_cache[key] = choose_continuation(self.w,path[step],times[step:],group,
                    initial,self.c,self.d,side_axis,side_sign,count)
            result = self._continuation_cache[key]
            if result is None:
                continue
            continued = result['states']
            if np.max(np.abs(continued[1:,:2]-path[step+1:,:2]))<1e-7:
                continue
            history_mask = sum(1<<k for k in group)
            node = dict(release_step=step,request_step=step-wait,
                release_t=float(times[step]),request_t=float(times[step-wait]),mask=history_mask,
                modes=list(group),root_mask=int(mask),preferred=int(preferred),side_axis=side_axis,side_sign=side_sign,
                profile=result['profile'],states=continued,first_failure_mass=result['failure'])
            conditional[step+1:,js] = result['detections'][1:]
            joined = np.vstack((path[:step],continued[:end-step]))
            correction += (motion_cost(joined,dt)-base_motion)*self.mass[history_mask]/self.mass[mask]
            children.append(node)
        if children:
            value.update(children=children,motion_adjustment=correction,detections=conditional,branches=[])
            self._translation['considered'].append(dict(t=t,root_mask=int(mask),preferred=int(preferred),
                nominal_states=path,conditioned_detections=value['detections'].copy(),children=children,
                motion_adjustment=correction))
