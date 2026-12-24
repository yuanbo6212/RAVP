"""Plan and execute a shared first approach with observation-selected continuations."""
from __future__ import annotations

import numpy as np

from ravp.branch_translation_v23 import motion_cost
from ravp.execution_schedule_v13 import buffer_slice
from ravp.joint_trunk_v24 import first_status
from ravp.planner_natural_window_v35 import task_risk
from ravp.planner_window_seed_v37 import EXPERIMENT_CONTRACT as BASE, Planner as V37Planner
from ravp.windows_v2 import safe_segments


PREFIX = 397
TAIL = 3970
MAX_EARLY_UNITS = 14
EPS = 1e-8
EXPERIMENT_CONTRACT = dict(BASE, variant='early_two_window_policy_v39',
    bank='At the first scheduled release, construct road-relative common approaches and delayed observation-specific suffixes.',
    quota='Charge each complete bank row and each retained continuation against Q24.',
    issue='Use one validated common command up to the split. Actual request-time support selects a suffix.')


def terminal_run(detections):
    """Length of the visible run ending at the task deadline."""
    missed = np.flatnonzero(~detections)
    return len(detections) if not len(missed) else len(detections)-1-int(missed[-1])


class Planner(V37Planner):
    allow_early = True

    def reset_episode(self):
        super().reset_episode()
        self._early_seen = False
        self._early_contract = None

    def _check_early(self, paths, times, modes):
        target,bus = self.w.predict(times)
        dt = self.d.dt
        margin = self.c.margin+(self.d.amax+self.w.bus_amax)*dt**2/8
        safe = safe_segments(paths[:,None],bus[:,modes].transpose(1,0,2,3)[None],
                             self.w.static,self.w.bus_half,altitude=self.w.altitude,margin=margin)
        seen = self.w.camera(paths[:,:,None],target[None,:,modes],bus[None,:,modes])
        profiles = [[first_status(row[:,i],times,self.wait_tracking[m],self.c) for i,m in enumerate(modes)]
                    for row in seen]
        return safe,seen,profiles

    def _score(self, paths, seen, profiles, columns, assignment, modes):
        chosen = [profiles[row][col] for row,col in zip(assignment,columns)]
        terminal = [terminal_run(seen[row,:,col]) for row,col in zip(assignment,columns)]
        weights = self.w.weights[[modes[col] for col in columns]]
        costs = [(~seen[row,:,col]).sum()*self.d.dt+motion_cost(paths[row],self.d.dt)
                 for row,col in zip(assignment,columns)]
        return (max(p['episodes'] for p in chosen),round(max(p['first_delay'] for p in chosen),9),
                -min(terminal),round(float(np.asarray(costs)@weights/weights.sum()),9))

    def _start_early(self, t, state, mask):
        from ravp.early_suffix_v39 import suffix_paths
        from ravp.early_trunk_v39 import build_roots

        trace = dict(stage='idle',charge=0,issued=False)
        if self._early_seen:
            return trace,None
        self._early_seen = True
        if self._static_tail is None or mask.bit_count()<3:
            return trace,None
        dt = self.d.dt
        start,tail = self._static_tail
        begin,now,wait = round(start/dt),round(t/dt),round(.3/dt)
        if now-wait<begin:
            return trace,None
        pending = buffer_slice(tail,begin,now-wait,wait,dt)
        if not np.allclose(pending[-1],state,rtol=0.,atol=EPS):
            return trace,None
        end = round(self.c.episode_s/dt)
        times = np.arange(now,end+1)*dt
        modes = self._worlds(mask)
        roots = build_roots(self.w,state,times,pending,modes,self.c,self.d)
        if not roots:
            return trace,None
        cap = min(MAX_EARLY_UNITS,self.work_quota-10)
        paths,blocks = [],[]
        for root_number,root in enumerate(roots):
            room = (cap-len(paths))//(len(roots)-root_number)
            if room<1:
                break
            root_index = len(paths)
            path = np.asarray(root['path'])
            paths.append(path)
            cut,groups = root['release_step'],root['groups']
            rows = [root_index]
            if cut is not None:
                slots = max(1,min(2,(room-1)//len(groups)))
                for group in groups:
                    remaining = room-len(rows)
                    if remaining<=0:
                        break
                    candidates = suffix_paths(self.w,path[cut],times[cut:],group,self.c,self.d,
                                              root['road'],root['lateral'],limit=slots)
                    for candidate in candidates[:remaining]:
                        rows.append(len(paths))
                        paths.append(np.vstack((path[:cut],candidate)))
            blocks.append(dict(rows=rows,release_step=cut,groups=groups))
        if not paths:
            return trace,None
        bank = np.asarray(paths)
        safe,seen,profiles = self._check_early(bank,times,modes)
        valid = safe & ~np.array([[task_risk(p) for p in row] for row in profiles])
        choices = []
        for block in blocks:
            rows = block['rows']
            root,cut = rows[0],block['release_step']
            if cut is None:
                continue
            assignment = np.full(len(modes),-1,dtype=int)
            for group in block['groups']:
                columns = [modes.index(mode) for mode in group]
                eligible = [i for i in rows if valid[i,columns].all()]
                if eligible:
                    assignment[columns] = min(eligible,key=lambda i:(
                        self._score(bank,seen,profiles,columns,[i]*len(columns),modes),i))
            if (assignment>=0).all():
                assert all(np.array_equal(bank[root,:cut+1],bank[i,:cut+1]) for i in assignment)
                score = self._score(bank,seen,profiles,list(range(len(modes))),assignment,modes)
                choices.append((score,cut,root,assignment.tolist()))
        trace.update(stage='initial',charge=len(bank),paths=bank,modes=modes,blocks=blocks,
                     safe=safe,profiles=profiles,selection=None,proposed_path=None)
        if not choices:
            return trace,None
        score,cut,root,assigned = min(choices)
        trace['selection'] = dict(root=root,assignment=assigned,cut=cut,score=score)
        trace['proposed_path'] = bank[root,:cut+1]
        contract = dict(origin=now,cut=cut,bank=bank,root=root,rows=dict(zip(modes,assigned)))
        return trace,contract

    def _carry_early(self, t, state, mask):
        contract = self._early_contract
        trace = dict(stage='idle',charge=0,issued=False)
        if contract is None:
            return trace,None
        dt = self.d.dt
        clock = round(t/dt)
        offset = clock-contract['origin']
        cut = contract['cut']
        modes = self._worlds(mask)
        bank, root = contract['bank'],contract['root']
        rows = contract['rows']
        if any(m not in rows for m in modes) or not 0<offset<bank.shape[1]:
            return dict(trace,stage='rejected',reason='outside_committed_support'),None
        assignment = [rows[m] for m in modes]
        active = sorted(set(assignment))
        if offset>=cut and len(active)!=1:
            return dict(trace,stage='rejected',reason='observations_unresolved'),None
        common = offset<cut
        path = bank[root if common else active[0],offset:]
        if not np.allclose(path[0],state,rtol=0.,atol=EPS):
            return dict(trace,stage='rejected',reason='state_mismatch'),None
        times = (clock+np.arange(len(path)))*dt
        checked = bank[active,offset:]
        safe,_,profiles = self._check_early(checked,times,modes)
        selector = [active.index(i) for i in assignment]
        valid = all(safe[i,col] and not task_risk(profiles[i][col]) for col,i in enumerate(selector))
        trace.update(stage='common' if common else 'suffix',charge=len(active),paths=checked,
                     modes=modes,safe=safe,profiles=profiles,assignment=assignment,active_rows=active,
                     origin=contract['origin'],cut=cut,proposed_path=None)
        if not valid:
            return dict(trace,stage='rejected',reason='continuation_invalid'),None
        trace['proposed_path'] = path[:cut-offset+1] if common else path
        return trace,contract

    def _finish_buffer(self, path):
        """Fill the last command to the scheduler's commit length."""
        minimum = round((self.c.prefix_s+.3)/self.d.dt)+1
        if len(path)>=minimum:
            return path
        states = list(path)
        dt = self.d.dt
        for _ in range(minimum-len(path)):
            prev = states[-1]
            speed = np.linalg.norm(prev[2:4])
            velocity = prev[2:4]*max(0.,1.-.98*self.d.amax*dt/max(speed,1e-12))
            states.append(np.r_[prev[:2]+.5*dt*(prev[2:4]+velocity),velocity,prev[4]])
        return np.asarray(states)

    def decide(self, method, t, state, mask, status):
        if not self._early_seen:
            trace,contract = self._start_early(t,state,mask)
        else:
            trace,contract = self._carry_early(t,state,mask)
        cap = self.work_quota
        self._early_contract = contract if self.allow_early else None
        if self._early_contract is None:
            self.work_quota -= trace['charge']
            try:
                record,info = super().decide(method,t,state,mask,status)
            finally:
                self.work_quota = cap
            ledger = info['candidate_work']
            ledger.update(cap=cap,early_window_charge=trace['charge'])
            ledger['total'] += trace['charge']
            info['early_window'] = trace
            return record,info
        proposed = self._finish_buffer(trace['proposed_path'])
        head = round(self.c.prefix_s/self.d.dt)
        tail = TAIL+int(trace['stage']=='suffix')
        policy = dict(creation_t=t,start_t=t+self.c.prefix_s,end_t=t+(len(proposed)-1)*self.d.dt,
                      root_mask=mask,source_deadline=status.deadline,prefix_id=PREFIX,
                      branches=[dict(mask=mask,states=proposed[head:],tail_id=tail,anchor=proposed[-1,:2])])
        ledger = dict(cap=cap,exact_evaluated=0,units=[],nominal_bank_charge=0,
                      natural_window_charge=0,window_seed_charge=0,window_preserve_charge=0,
                      early_window_charge=trace['charge'],
                      total=trace['charge'],stop_reason='verified_window_policy')
        trace.update(issued=True,issued_path=proposed)
        info = dict(prefix_id=PREFIX,fallback=False,retention_kept=False,
                    evaluated_policy=policy,candidate_work=ledger,early_window=trace,
                    natural_window=dict(charge=0,selected=False,retained=False),
                    window_seed=dict(charge=0,selected=False,retained=False),
                    window_preservation=dict(charge=0,stage='idle',applied=False))
        return dict(states=proposed[:head+1]),info


class ShadowPlanner(Planner):
    """Run and charge the same first-request search without switching policy."""
    allow_early = False
