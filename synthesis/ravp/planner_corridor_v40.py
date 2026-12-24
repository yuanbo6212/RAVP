"""Evaluate a shared traffic-corridor bank at the first release."""
from __future__ import annotations

import numpy as np

from ravp.execution_schedule_v13 import buffer_slice
from ravp.moving_corridor_v40 import build_corridor
from ravp.planner_early_window_v39 import EPS, EXPERIMENT_CONTRACT as BASE, Planner as V39
from ravp.planner_natural_window_v35 import task_risk


EXPERIMENT_CONTRACT = dict(BASE,variant='two_sided_traffic_corridor_v40',
    geometry='Join opposite terminal visibility corridors at the same delayed position and velocity.',
    causal='Choose an assigned trajectory only after an actual observation resolves its required group.',
    quota='At most seven complete early trajectories, including all corresponding yaw programs.')


class Planner(V39):
    allow_corridor = True

    def _start_early(self,t,state,mask):
        if self._early_seen or self._static_tail is None or mask.bit_count()<3:
            return super()._start_early(t,state,mask)
        dt = self.d.dt
        start,tail = self._static_tail
        begin,now,wait = round(start/dt),round(t/dt),round(.3/dt)
        if now-wait<begin:
            return super()._start_early(t,state,mask)
        pending = buffer_slice(tail,begin,now-wait,wait,dt)
        if not np.allclose(pending[-1],state,rtol=0.,atol=EPS):
            return super()._start_early(t,state,mask)
        times = np.arange(now,round(self.c.episode_s/dt)+1)*dt
        modes = self._worlds(mask)
        bank = build_corridor(self.w,state,times,pending,modes,self.c,self.d)
        if bank is None:
            return super()._start_early(t,state,mask)
        self._early_seen = True
        paths,block,geometry = bank
        assert len(paths)<=7
        safe,seen,profiles = self._check_early(paths,times,modes)
        valid = safe & ~np.array([[task_risk(p) for p in row] for row in profiles])
        trace = dict(stage='initial',charge=len(paths),issued=False,paths=paths,modes=modes,
                     blocks=[block],safe=safe,profiles=profiles,selection=None,proposed_path=None,
                     corridor=geometry)
        cut = block['release_step']
        if cut is None:
            return trace,None
        assignment = np.full(len(modes),-1,dtype=int)
        for group in block['groups']:
            columns = [modes.index(mode) for mode in group]
            eligible = np.flatnonzero(valid[:,columns].all(axis=1))
            if not len(eligible):
                return trace,None
            assignment[columns] = min(eligible,key=lambda i:(
                self._score(paths,seen,profiles,columns,[i]*len(columns),modes),i))
        assert (assignment>=0).all()
        assert all(np.array_equal(paths[0,:cut+1],paths[row,:cut+1]) for row in assignment)
        trace.update(selection=dict(root=0,assignment=assignment.tolist(),cut=cut,
                                    score=self._score(paths,seen,profiles,list(range(len(modes))),assignment,modes)),
                     proposed_path=paths[0,:cut+1])
        contract = dict(origin=now,cut=cut,bank=paths,root=0,rows=dict(zip(modes,assignment)))
        return trace,contract if self.allow_corridor else None


class ShadowPlanner(Planner):
    """Charge the same corridor bank while withholding only corridor execution."""
    allow_corridor = False
