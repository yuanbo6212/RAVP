"""Promote geometrically reachable first-confirmation windows in a long loss."""
from __future__ import annotations

import numpy as np

from ravp.bridged_windows_v27 import staged_paths
from ravp.first_window_v29 import fork_brake, slot_approach
from ravp.joint_trunk_v24 import first_status
from ravp.planner_window_margin_targeted_v28 import EXPERIMENT_CONTRACT as BASELINE, WORK_QUOTA, Planner as V28Planner


PREFIX = 299
TAIL = 2990
EXPERIMENT_CONTRACT = dict(BASELINE, variant='first_confirmation_window_v29',
    trigger_first_window='After the first observed fork and projected loss, use a gap before a second wall or brake cross-track overrun.',
    first_window_budget='One additional evaluated trajectory per triggered request, within the same Q24.',
    first_window_admission='The full path must shorten the forecast first loss, avoid recurrence and retain terminal confirmation.')


class Planner(V28Planner):
    def decide(self, method, t, state, mask, status):
        trace = self._first_window = dict(attempts=[],charge=0)
        record,info = super().decide(method,t,state,mask,status)
        trace.update(selected=info['joint_trunk']['selected_trunk_id']==PREFIX,
            retained=bool(info['joint_trunk']['retained'] and self._joint_current is not None and
                          self._joint_current['tail_id']==TAIL))
        ledger = info['candidate_work']
        ledger['first_window_charge'] = trace['charge']
        ledger['total'] += trace['charge']
        info['first_window'] = trace
        return record,info

    def _credit_retained(self,state,t,mask):
        super()._credit_retained(state,t,mask)
        option = self._joint_current
        if option is None or option['tail_id']!=TAIL or 'retained_from_t' not in self._joint:
            return
        seed = self.memory.select(t,state,mask)
        exact = self._padded_states(seed['states'],t,mask)
        matched = self._chain_values[-1]
        if np.allclose(exact,matched['states'],atol=1e-6,rtol=0.):
            matched['states'] = exact

    def _prefixes(self,state,t,mask):
        prefixes = super()._prefixes(state,t,mask)
        if (mask.bit_count()!=1 or self._actual_confirmation is not None or self._joint_current is not None or
                self._joint['options'] or self._translation.get('matching_child') is not None or
                self._continuation['attempted'] or self.work_quota<4):
            return prefixes
        mode = self._worlds(mask)[0]
        task = self.wait_tracking[mode]
        if not task.lost or task.failed:
            return prefixes
        dt = self.d.dt
        end = round((self.c.episode_s-t)/dt)+1
        horizon = round(self.c.horizon_s/dt)+1
        if end<5 or task.deadline-t<.3:
            return prefixes
        times = t+np.arange(max(end,horizon))*dt
        targets,bus = self.w.predict(times)
        target = targets[:,mode,:2]
        displacement = target[1]-target[0]
        axis = int(np.argmax(abs(displacement)))
        if abs(displacement[axis]) < .05 or abs(displacement[1-axis])>1e-6:
            return prefixes
        direction = np.eye(2)[axis]*np.sign(displacement[axis])
        elapsed = t-task.first_miss
        spec = (slot_approach(self.w,state,target[:end],direction,self.d,self.c.margin) or
                fork_brake(state,target[:end],direction,self.d,elapsed))
        if spec is None:
            return prefixes
        seed = self.memory.select(t,state,mask)
        if seed is None:
            return prefixes
        reference = self._padded_states(seed['states'],t,mask)[:end]
        if len(reference)!=end:
            return prefixes
        visible = self.w.camera(reference, targets[:end,mode], bus[:end,mode])
        old = first_status(visible, times[:end],task,self.c)
        if old['first'] is not None and old['first_delay']<3.2-1e-8:
            return prefixes
        name,switches,intents = spec
        if max(switches)>=end-1:
            return prefixes
        path = staged_paths(state,target,self.d,switches,[intents],brake_after=end-1)[0]
        seen = self.w.camera(path, targets[:,mode],bus[:,mode])
        outcome = first_status(seen[:end],times[:end],task,self.c)
        trace = self._first_window
        receipt = dict(kind=name,switches=switches,velocities=intents,reference=old,outcome=outcome)
        trace['attempts'].append(receipt)
        trace['charge'] += 1
        self.work_quota -= 1
        cap = task.deadline if old['first'] is None else min(task.deadline,old['first']-.2)
        if (outcome['episodes']!=1 or outcome['failed'] or outcome['terminal_unconfirmed'] or
                outcome['first'] is None or outcome['first']>cap+1e-8 or outcome['first_delay']>3.+1e-8):
            return prefixes
        if not self._admitted(path[None],times,[mode])[0]:
            return prefixes
        option = self._option(path,seen[:,None],[],[mode],mode,None,t,PREFIX,TAIL)
        option.pop('window_margin')
        option.update(outcomes=[outcome], primitive=name)
        self._joint['options'].append(option)
        self._joint_value(option,t,mask,state)
        self._margin_trace['priority_prefix'] = PREFIX
        trace['certified'] = True
        head = round(self.c.prefix_s/dt)
        return prefixes+[(PREFIX,dict(states=path[:head+1],connector_candidates=[
            dict(tail_id=TAIL,full=path[:horizon],anchor=path[end-1,:2].tolist())]))]
