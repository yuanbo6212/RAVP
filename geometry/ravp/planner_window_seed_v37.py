"""Spend a bounded number of Q24 candidates on an observed recovery window."""
from __future__ import annotations

import numpy as np

from ravp.joint_trunk_v24 import first_status
from ravp.planner_natural_window_v35 import task_risk
from ravp.planner_preserve_window_v36 import EXPERIMENT_CONTRACT as BASE, Planner as V36Planner
from ravp.window_seed_v37 import build
from ravp.windows_v2 import safe_segments


PREFIX,TAIL = 396,3960
WORK_QUOTA = 24
EXPERIMENT_CONTRACT = dict(BASE, variant='finite_window_seed_v37',
    seed='For a tracked direction with a pending loss, sample poses in a two-frame observation window and generate a bounded moving continuation.',
    quota='At most six full seed trajectories; all are charged to the shared Q24 budget.')


class Planner(V36Planner):
    def decide(self,method,t,state,mask,status):
        self._seed_trace = dict(charge=0,selected=False,retained=False)
        record,info = super().decide(method,t,state,mask,status)
        trace = self._seed_trace
        trace['selected'] = info['prefix_id']==PREFIX
        option = self._joint_current
        trace['retained'] = bool(option is not None and option.get('window_seed') and info['joint_trunk']['retained'])
        ledger = info['candidate_work']
        ledger['window_seed_charge'] = trace['charge']
        ledger['total'] += trace['charge']
        info['window_seed'] = trace
        return record,info

    def _prefixes(self,state,t,mask):
        prefixes = super()._prefixes(state,t,mask)
        capacity = self.work_quota-9*int(self._continuation['attempted'])-3
        if (mask.bit_count()!=1 or self._joint['options'] or self._joint_current is not None
                or self._translation.get('matching_child') is not None or capacity<2):
            return prefixes
        mode = self._worlds(mask)[0]
        task = self.wait_tracking[mode]
        if not task.lost or task.failed:
            return prefixes
        deadline = min(task.deadline,self.c.episode_s)
        if deadline-t<.899999:
            return prefixes
        seed = self.memory.select(t,state,mask)
        if seed is None:
            return prefixes
        dt = self.d.dt
        end = round((self.c.episode_s-t)/dt)+1
        horizon = round(self.c.horizon_s/dt)+1
        times = (round(t/dt)+np.arange(max(end,horizon)))*dt
        targets,bus = self.w.predict(times)
        reference = self._padded_states(seed['states'],t,mask)[:end]
        incumbent_seen = self.w.camera(reference,targets[:end,mode],bus[:end,mode])
        incumbent = first_status(incumbent_seen,times[:end],task,self.c)
        if not task_risk(incumbent):
            return prefixes
        paths,preview = build(self.w,state,times,targets,bus,[mode],self.c,self.d,deadline,capacity)
        if not len(paths):
            return prefixes
        charge = len(paths)
        self.work_quota -= charge
        inflated = self.c.margin+(self.d.amax+self.w.bus_amax)*dt*dt/8
        safe = safe_segments(paths,bus[None,:,mode],self.w.static,self.w.bus_half,
                             altitude=self.w.altitude,margin=inflated)
        seen = self.w.camera(paths,targets[None,:,mode],bus[None,:,mode])
        profiles = [first_status(detection[:end],times[:end],task,self.c) for detection in seen]
        eligible = [i for i,p in enumerate(profiles) if safe[i] and p['first'] is not None and not task_risk(p)]
        self._seed_trace.update(charge=charge,mode=mode,before=incumbent,preview=preview,paths=paths,
                                safe=safe,profiles=profiles,eligible=eligible)
        if not eligible:
            return prefixes
        chosen = min(eligible,key=lambda i:(profiles[i]['first'],int((~seen[i,:end]).sum()),i))
        path = paths[chosen]
        option = self._option(path,seen[chosen,:,None],[],[mode],mode,None,t,PREFIX,TAIL)
        option.update(window_seed=True,window_margin=False,credited_modes=[],outcomes=[profiles[chosen]])
        self._seed_trace['chosen'] = chosen
        self._joint['options'].append(option)
        scored = self._joint_value(option,t,mask,state)
        self._margin_trace['priority_prefix'] = PREFIX
        head = round(self.c.prefix_s/dt)
        return prefixes+[(PREFIX,dict(states=scored[:head+1],connector_candidates=[
            dict(tail_id=TAIL,full=scored,anchor=scored[-1,:2].tolist())]))]
