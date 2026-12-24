"""Score common future observation windows on a shared natural-scene bank."""
from __future__ import annotations

import hashlib

import numpy as np

from ravp.branch_translation_v23 import motion_cost
from ravp.execution_schedule_v13 import buffer_slice
from ravp.joint_trunk_v24 import first_status
from ravp.natural_window_bank_v35 import build_bank
from ravp.planner_window_policy_v32 import EXPERIMENT_CONTRACT as BASE, Planner as V32Planner, WORK_QUOTA
from ravp.window_chain_task_fast_v22 import evaluate_small_batch
from ravp.windows_v2 import safe_segments


PREFIX, TAIL = 391, 3910
MAX_PATHS = 8
EXPERIMENT_CONTRACT = dict(BASE, variant='natural_observation_window_v35',
    gate='At an early delayed release, the in-flight continuation threatens tracking in a supported mode.',
    scoring='Select one path for all modes or a common prefix with observation-specific continuations.',
    execution='Only the nominal physical path is issued. Replan with real observations at the next request.',
    quota='Every new full path, including an inadmissible path, consumes one unit from Q24.')


def task_risk(outcome):
    return bool(outcome['failed'] or outcome['terminal_unconfirmed'] or outcome['episodes']>1)


def forecast_cost(seen, times, status, config, paths):
    task = evaluate_small_batch(seen, times, status, config)
    end = np.searchsorted(times, config.episode_s+1e-8, side='right')
    profiles = [[first_status(seen[row,:end,col],times[:end],initial,config)
                 for col,initial in enumerate(status)] for row in range(len(paths))]
    move = np.array([motion_cost(path[:end],config.dt) for path in paths])
    return task['loss_seconds']+move[:,None], profiles


def select_path(cost, admissible, profiles, blocks, modes, weights, conditional):
    """Choose over one full bank. Returns the issued path and forecast assignment."""
    eligible = admissible & ~np.array([[task_risk(value) for value in row] for row in profiles])
    cols = np.arange(len(modes))
    candidates = [(float(cost[index]@weights),int(index),np.full(len(modes),index),None)
                  for index in np.flatnonzero(eligible.all(axis=1))]
    if conditional:
        for block in blocks:
            release = block['release_step']
            if release is None:
                continue
            rows = block['rows']
            root = rows[0]
            # A safe common path is executable even if no future split occurs.
            if not admissible[root].all():
                continue
            assignments = np.full(len(modes),-1)
            for group in block['groups']:
                relevant = [modes.index(mode) for mode in group]
                if not relevant:
                    continue
                best = min((row for row in rows if eligible[row,relevant].all()),
                           key=lambda row:(cost[row,relevant]@weights[relevant],row),default=None)
                if best is not None:
                    assignments[relevant] = best
            if (assignments>=0).all() and np.unique(assignments).size>1:
                total = float(cost[assignments,cols]@weights)
                candidates.append((total,root,assignments,release))
    return min(candidates,key=lambda row:(round(row[0],9),row[3] is not None,row[1]),default=None)


class Planner(V32Planner):
    use_conditional_bank = True

    def reset_episode(self):
        super().reset_episode()
        self._natural_attempts = 0

    def decide(self,method,t,state,mask,status):
        self._natural_trace = dict(charge=0,selected=False,retained=False,
                                   rule='conditioned' if self.use_conditional_bank else 'single')
        record,info = super().decide(method,t,state,mask,status)
        option = self._joint_current
        if option is not None and option.get('natural_window'):
            self._natural_trace.update(selected=info['prefix_id']==PREFIX,
                                       retained=info['joint_trunk']['retained'])
        ledger = info['candidate_work']
        ledger['natural_window_charge'] = self._natural_trace['charge']
        ledger['total'] += self._natural_trace['charge']
        info['natural_window'] = self._natural_trace
        return record,info

    def _prefixes(self,state,t,mask):
        prefixes = super()._prefixes(state,t,mask)
        capacity = self.work_quota-9*int(self._continuation['attempted'])-3
        if (not 1.8<=t<=5.15 or mask.bit_count() not in (2,3)
                or self._static_tail is None or self._joint_current is not None
                or self._joint['options'] or self._natural_attempts>=4 or capacity<3):
            return prefixes
        dt = self.d.dt
        prior_t,prior = self._static_tail
        now,begin = round(t/dt),round(prior_t/dt)
        wait = round(.3/dt)
        if now-wait<begin:
            return prefixes
        pending = buffer_slice(prior,begin,now-wait,wait,dt)
        if not np.allclose(pending[-1],state,rtol=0,atol=1e-8):
            return prefixes
        modes = self._worlds(mask)
        end = round((self.c.episode_s-t)/dt)+1
        horizon = round(self.c.horizon_s/dt)+1
        times = (now+np.arange(max(end,horizon)))*dt
        targets,buses = self.w.predict(times)
        status = [self.wait_tracking[mode] for mode in modes]
        incumbent = buffer_slice(prior,begin,now,end-1,dt)
        seen = self.w.camera(incumbent[:,None],targets[:end,modes],buses[:end,modes])
        before = [first_status(seen[:,i],times[:end],track,self.c) for i,track in enumerate(status)]
        if not any(map(task_risk,before)):
            return prefixes
        paths,blocks,metadata = build_bank(self.w,state,times,pending,modes,self.c,self.d,min(MAX_PATHS,capacity))
        if not len(paths):
            return prefixes
        charge = len(paths)
        assert charge<=min(MAX_PATHS,capacity)
        self._natural_attempts += 1
        self.work_quota -= charge
        inflation = (self.d.amax+self.w.bus_amax)*dt*dt/8
        admitted = safe_segments(paths[:,None],buses[:,modes].transpose(1,0,2,3)[None],self.w.static,
                                 self.w.bus_half,altitude=self.w.altitude,margin=self.c.margin+inflation)
        detections = self.w.camera(paths[:,:,None],targets[None,:,modes],buses[None,:,modes])
        cost,profiles = forecast_cost(detections,times,status,self.c,paths)
        weights = self.w.weights[modes]/self.mass[mask]
        alternative = select_path(cost,admitted,profiles,blocks,modes,weights,self.use_conditional_bank)
        self._natural_trace.update(charge=charge,modes=modes,before=before,metadata=metadata,blocks=blocks,
            paths=paths,admitted=admitted,profiles=profiles,cost=cost,
            bank_sha256=hashlib.sha256(np.asarray(paths,dtype='<f8').tobytes()).hexdigest(),
            alternatives=alternative)
        if alternative is None:
            return prefixes
        _,row,assignment,release = alternative
        path = paths[row]
        if release is not None:
            assert release>=wait+round(self.c.prefix_s/dt)
            assert all(np.array_equal(path[:release+1],paths[k,:release+1]) for k in assignment)
        nominal = detections[row]
        preferred = max(modes,key=lambda mode:self.w.weights[mode])
        option = self._option(path,nominal,[],modes,preferred,None,t,PREFIX,TAIL)
        option.update(natural_window=True,window_margin=False,credited_modes=[],outcomes=profiles[row])
        self._joint['options'].append(option)
        # Evaluate the full contingent forecast for this proposal only. A later
        # incumbent evaluation uses its physical nominal detections again.
        scored = self._joint_value(option,t,mask,state)
        task_len = min(end,horizon)
        prediction = detections[assignment,np.arange(task_len)[:,None],np.arange(len(modes))]
        self._chain_values[-1]['detections'][:task_len] = prediction
        self._margin_trace['priority_prefix'] = PREFIX
        head = round(self.c.prefix_s/dt)
        return prefixes+[(PREFIX,dict(states=scored[:head+1],connector_candidates=[
            dict(tail_id=TAIL,full=scored,anchor=scored[-1,:2].tolist())]))]


class SingleBankPlanner(Planner):
    use_conditional_bank = False
