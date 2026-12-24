"""Use the same prefixes to reach first and downstream observation windows."""
from __future__ import annotations

import numpy as np

from ravp.joint_trunk_v24 import first_status
from ravp.planner_recovery_resume_v20 import loss_start
from ravp.planner_recovery_resume_v21 import tracking_profile
from ravp.planner_reposition_v25 import EXPERIMENT_CONTRACT as BASELINE, Planner as V25Planner
from ravp.window_chain_v22 import _limit
from ravp.window_reposition_v26 import velocity_paths


WORK_QUOTA = 24
PREFIX = 296
TAIL = 2960
EXPERIMENT_CONTRACT = dict(BASELINE,variant='shared_first_and_followup_windows_v26',
    candidate_generation='The predicted time between the two windows sets the advance-to-return transition and return speed; exact continuous admission is charged to Q24.',
    belief='Each candidate is a common path for all modes supported by the snapshot. Exact scoring preserves first-window timing and downstream visibility.')


class Planner(V25Planner):
    def reset_episode(self):
        super().reset_episode()
        self._window_plan = None

    def decide(self,method,t,state,mask,status):
        self._two = dict(charge=0,attempted=False)
        record,info = super().decide(method,t,state,mask,status)
        policy = info['evaluated_policy']
        branch = policy['branches'][0] if policy else {}
        selected = info['prefix_id']==PREFIX and branch.get('tail_id')==TAIL
        retained = info['prefix_id']==100 and branch.get('tail_id')==TAIL and self._two.get('compatible',False)
        if selected:
            self._window_plan = self._two['option']
            full = self._window_plan['full']
            head = round(self.c.prefix_s/self.c.dt)
            if len(full)>head+len(branch['states']):
                branch['states'] = full[head:]
                policy['end_t'] = t+(len(full)-1)*self.c.dt
        elif not retained:
            self._window_plan = None
        self._two.update(selected=selected,retained=retained)
        ledger = info['candidate_work']
        ledger['shared_windows_charge'] = self._two['charge']
        ledger['total'] += self._two['charge']
        info['shared_windows'] = self._two
        return record,info

    def _padded_states(self,states,t,mask):
        plan = self._window_plan
        full = round(self.c.horizon_s/self.c.dt)+1
        if plan is None or len(states)>=full:
            return super()._padded_states(states,t,mask)
        offset = round((t-plan['start'])/self.c.dt)
        common = min(len(states),len(plan['full'])-offset)
        if offset<0 or common<1 or not np.allclose(states[:common],plan['full'][offset:offset+common],atol=1e-6,rtol=0):
            return super()._padded_states(states,t,mask)
        padding = np.empty((full,5))
        padding[:len(states)] = states
        dt = self.c.dt
        for j in range(len(states),full):
            old = padding[j-1]
            new = old[2:4]-_limit(old[2:4],.98*self.d.amax*dt)
            padding[j,:2] = old[:2]+.5*dt*(old[2:4]+new)
            padding[j,2:4] = new
            padding[j,4] = old[4]
        return padding

    def _register_window(self,path,detection,mode,credit):
        self._chain_values.append(dict(states=path,credit_s=credit,preferred=mode,
            detections=detection,branches=[],children=[]))

    def _credit_retained(self,state,t,mask):
        plan = self._window_plan
        seed = self.memory.select(t,state,mask) if plan is not None else None
        if seed is None or seed['tail_id']!=TAIL or not np.allclose(seed['states'][0],state,atol=1e-6,rtol=0):
            return super()._credit_retained(state,t,mask)
        path = self._padded_states(seed['states'],t,mask)
        modes = self._worlds(mask)
        times = t+np.arange(len(path))*self.d.dt
        target,buses = self.w.predict(times)
        visible = self.w.camera(path[:,None],target[:,modes],buses[:,modes])
        stop = min(len(times),np.searchsorted(times,self.c.episode_s+1e-8,side='right'))
        profiles = [first_status(visible[:stop,k],times[:stop],self.wait_tracking[m],self.c) for k,m in enumerate(modes)]
        first_cap = max(t,plan['first_cap'])
        if any(p['failed'] or p['terminal_unconfirmed'] or p['episodes']>int(self._actual_confirmation is None) or
               (p['first'] is not None and p['first']>first_cap+1e-8) for p in profiles):
            return super()._credit_retained(state,t,mask)
        self._register_window(path,visible,modes[0],plan['credit'])
        self._two['compatible'] = True

    def _coast_prefix_order(self,prefixes,t,mask,status):
        order,intervals = super()._coast_prefix_order(prefixes,t,mask,status)
        if self._two.get('option') is not None:
            order.sort(key=lambda p:p[0]!=PREFIX)
        return order,intervals

    def _prefixes(self,state,t,mask):
        prefixes = super()._prefixes(state,t,mask)
        if (not self._early.get('attempted') or self._two.get('compatible') or
                self._early.get('option') is not None or self._early.get('compatible')):
            return prefixes
        dt = self.d.dt
        full = round(self.c.horizon_s/dt)+1
        end = round((self.c.episode_s-t)/dt)+1
        times = t+np.arange(max(end,full))*dt
        modes = self._worlds(mask)
        targets,buses = self.w.predict(times)
        seed = self.memory.select(t,state,mask)
        if seed is None:
            return prefixes
        reference_path = self._padded_states(seed['states'],t,mask)
        preview = min(len(reference_path),end)
        refs = self.w.camera(reference_path[:preview,None],targets[:preview,modes],buses[:preview,modes])
        initial = [self.wait_tracking[m] for m in modes]
        profiles = [tracking_profile(refs[:,i],times[:preview],s,self.c,m in self._wait_confirmed)
                    for i,(m,s) in enumerate(zip(modes,initial))]
        after = self._actual_confirmation is not None or all(m in self._wait_confirmed for m in modes)
        if after and any(s.lost or s.failed or s.misses for s in initial):
            return prefixes
        risks = []
        for i,p in enumerate(profiles):
            second = loss_start(refs[:,i],self.c.loss_frames) if after else p['second']
            first = 0 if after else p['first']
            if first is not None and second is not None and second>max(2,first):
                risks.append((second,i,first))
        if not risks:
            return prefixes
        second,index,first = min(risks,key=lambda r:(-self.w.weights[modes[r[1]]],r[0]))
        selected_count = max(0,min(9,self.work_quota-9*int(self._continuation['attempted'])-2))
        if not selected_count:
            return prefixes
        mode = modes[index]
        close_windows = 10<=first<=22 and second-first<=7
        if self._early.get('attempted') and len(modes)==1 and close_windows and not after:
            advance = targets[-1,mode,:2]-targets[first,mode,:2]
            axis = int(np.argmax(abs(advance)))
            advance = np.eye(2)[axis]*np.sign(advance[axis])
            across = np.eye(2)[1-axis]*np.sign(targets[first,mode,1-axis]-state[1-axis])
            tilt = np.pi/12
            forward = .98*self.d.vmax*(np.cos(tilt)*advance+np.sin(tilt)*across)
            gap = second-first
            speed = min(.94,.70+.034*gap)*self.d.vmax
            reverse = speed*(-np.cos(tilt)*advance+np.sin(tilt)*across)
            specs = np.array([[max(1,first-5-gap),*forward,*reverse]])
        else:
            return prefixes
        if not len(specs):
            return prefixes
        self.work_quota -= len(specs)
        self._two.update(attempted=True,charge=len(specs),mask=int(mask),aim_mode=mode,
                         expected_first=float(times[first]),expected_second=float(times[second]),specs=specs)
        headings = np.average(targets[:,modes,:2],axis=1,weights=self.w.weights[modes])
        paths = velocity_paths(state,headings,self.d,specs,end=end-3)
        ids = np.flatnonzero(self._admitted(paths,times,modes))
        detection = self.w.camera(paths[ids,:,None],targets[None,:,modes],buses[None,:,modes])
        original = [first_status(refs[:,i],times[:preview],s,self.c) for i,s in enumerate(initial)]
        wins = []
        for bank,seen in zip(ids,detection):
            next_profiles = [tracking_profile(seen[:end,j],times[:end],s,self.c,m in self._wait_confirmed)
                             for j,(m,s) in enumerate(zip(modes,initial))]
            current = [first_status(seen[:end,j],times[:end],s,self.c) for j,s in enumerate(initial)]
            if any(p['failed'] or p['terminal_unconfirmed'] or p['episodes']>int(not after) for p in current):
                continue
            if any((new['first'] is not None and old['first'] is not None and new['first']>old['first'])
                   or (a['first'] is not None and b['first'] is not None and a['first_delay']>b['first_delay']+1e-8)
                   or (not old['lost'] and new['lost']) for new,old,a,b in zip(next_profiles,profiles,current,original)):
                continue
            if next_profiles[index]['second'] is None:
                wins.append((int((~seen[:end]).sum()),int(bank),seen))
        self._two['admitted'] = ids.tolist()
        self._two['eligible'] = [i for _,i,_ in wins]
        if not wins:
            return prefixes
        _,bank,seen = min(wins,key=lambda r:r[:2])
        credit = .5*self.c.recovery_s
        path = paths[bank]
        self._register_window(path[:full],seen[:full],mode,credit)
        # The cached common path carries the window guarantees across releases.
        confirmed = [p['first'] for p in original if p['first'] is not None]
        self._two['option'] = dict(start=t,full=path,first_cap=max(confirmed,default=t),credit=credit,bank=bank)
        head = round(self.c.prefix_s/dt)
        return prefixes+[(PREFIX,dict(states=path[:head+1],connector_candidates=[
            dict(tail_id=TAIL,full=path[:full],anchor=path[end-1,:2].tolist())]))]
