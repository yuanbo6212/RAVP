"""Revalidate a common approach and dispatch only an observation-compatible suffix."""
from __future__ import annotations

import numpy as np

from ravp.joint_trunk_v24 import first_status
from ravp.planner_natural_window_v35 import EXPERIMENT_CONTRACT as BASE, Planner as V35Planner, task_risk
from ravp.window_chain_task_fast_v22 import evaluate_small_batch
from ravp.windows_v2 import safe_segments


PREFIX, TAIL = 392, 3920
EXPERIMENT_CONTRACT = dict(BASE, variant='revalidated_observation_window_v36',
    continuation='Recheck prior window continuations from compensated state and current observation support.',
    budget='Charge each revalidated full physical continuation within Q24 in both V36 arms.')


class RollingPlanner(V35Planner):
    """Use the same revalidation work, then issue the normal rolling solution."""
    preserve_window = False

    def reset_episode(self):
        super().reset_episode()
        self._window_contract = None

    def _remember_contract(self, t, mask, trace):
        cost,root,rows,release = trace['alternatives']
        if release is None:
            return
        self._window_contract = dict(created=t,mask=mask,root=root,
            rows=dict(zip(trace['modes'],rows)),states=trace['paths'],split=release,
            expected_cost=cost,bank_sha256=trace['bank_sha256'])

    def _revalidate(self, t, state, mask):
        contract = self._window_contract
        proof = dict(charge=0, stage='idle', applied=False)
        if contract is None:
            return proof,None
        dt = self.d.dt
        now = round(t/dt)
        origin = round(contract['created']/dt)
        offset = now-origin
        split = contract['split']
        if not 0<offset<=split or mask & contract['mask']!=mask:
            return dict(proof,stage='expired'),None
        bank = contract['states']
        root = contract['root']
        modes = self._worlds(mask)
        assignment = np.array([contract['rows'][m] for m in modes])
        proof.update(created_t=contract['created'],split_t=(origin+split)*dt,
                     mask=int(mask),assignment=assignment.tolist(),
                     bank_sha256=contract['bank_sha256'])
        if not np.allclose(bank[root,offset],state,rtol=0.,atol=1e-8):
            return dict(proof,stage='state_mismatch'),None
        before = offset<split
        if not before and len(set(assignment))!=1:
            return dict(proof,stage='observations_unresolved'),None
        if before:
            # Current mask uses only request-time evidence. Verify that
            # continuing this root can separate all different suffix choices.
            wait = round(.3/dt)
            first,last = offset-wait,split-wait
            tokens,_,_ = self.w.observation_tokens(bank[root,first:last+1],(origin+np.arange(first,last+1))*dt)
            labels = {}
            for mode,index in zip(modes,assignment):
                previous = labels.setdefault(tokens[mode],index)
                if previous!=index:
                    return dict(proof,stage='projected_observations_unresolved'),None
        rows = np.unique(assignment)
        paths = bank[rows,offset:]
        target,bus = self.w.predict((now+np.arange(paths.shape[1]))*dt)
        times = (now+np.arange(paths.shape[1]))*dt
        inflation = (self.d.amax+self.w.bus_amax)*dt*dt/8
        safe = safe_segments(paths[:,None],bus[:,modes].transpose(1,0,2,3)[None],self.w.static,
                             self.w.bus_half,altitude=self.w.altitude,margin=self.c.margin+inflation)
        index = np.searchsorted(rows,assignment)
        columns = np.arange(len(modes))
        detection = self.w.camera(paths[:,:,None],target[None,:,modes],bus[None,:,modes])
        initial = [self.wait_tracking[m] for m in modes]
        end = np.searchsorted(times,self.c.episode_s+1e-8,side='right')
        outcomes = [first_status(detection[i,:end,j],times[:end],status,self.c)
                    for j,(i,status) in enumerate(zip(index,initial))]
        proof.update(charge=len(rows),safety=safe[index,columns].tolist(),outcomes=outcomes)
        if not (safe[index,columns].all() and not any(map(task_risk,outcomes))):
            return dict(proof,stage='continuation_invalid'),None
        row = root if before else int(assignment[0])
        chosen = bank[row,offset:]
        if len(chosen)<=round(self.c.prefix_s/dt)+round(.3/dt):
            return dict(proof,stage='insufficient_command_buffer'),None
        proof.update(stage='common_prefix' if before else 'observed_nominal' if row==root else 'observed_suffix',
                     retained_row=int(row),path=chosen,compatible_observation=not before)
        return proof,chosen

    def decide(self, method, t, state, mask, status):
        proof,path = self._revalidate(t,state,mask)
        budget = self.work_quota
        self.work_quota -= proof['charge']
        try:
            record,info = super().decide(method,t,state,mask,status)
        finally:
            self.work_quota = budget
        ledger = info['candidate_work']
        ledger.update(cap=budget,window_preserve_charge=proof['charge'])
        ledger['total'] += proof['charge']
        info['window_preservation'] = proof
        if proof['stage']!='common_prefix':
            self._window_contract = None
        if self.preserve_window and path is not None and proof['stage']!='observed_nominal':
            record,info = self._issue_preserved(record,info,path,t,mask,status,proof)
        trace = info['natural_window']
        if trace['selected']:
            self._remember_contract(t,mask,trace)
        return record,info

    def _issue_preserved(self,record,info,path,t,mask,status,proof):
        dt = self.d.dt
        head = round(self.c.prefix_s/dt)
        policy = info['evaluated_policy']
        if policy is not None:
            normal = np.vstack((record['states'],policy['branches'][0]['states'][1:]))
            commit = head+round(.3/dt)+1
            if np.array_equal(normal[:commit],path[:commit]):
                proof['same_command'] = True
                return record,info
        info['window_preservation']['normal_prefix_id'] = info['prefix_id']
        info['window_preservation']['applied'] = True
        chosen_tail = TAIL + int(proof['stage']=='observed_suffix')
        info.update(prefix_id=PREFIX,retention_kept=False,fallback=False,
            evaluated_policy=dict(creation_t=t,start_t=t+self.c.prefix_s,end_t=t+(len(path)-1)*dt,
                root_mask=mask,source_deadline=status.deadline,prefix_id=PREFIX,
                branches=[dict(mask=mask,states=path[head:],tail_id=chosen_tail,anchor=path[-1,:2].tolist())]))
        # The ordinary search remains logged. Its speculative memory is
        # superseded by the actually issued plan, which the executor primes.
        info['natural_window']['selected'] = info['natural_window']['retained'] = False
        self._joint_current = self._issued_chain = None
        self._available_children = []
        return dict(states=path[:head+1]),info


class Planner(RollingPlanner):
    preserve_window = True
