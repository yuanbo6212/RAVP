"""Compare policies over one physical bank of far-side observation windows."""
from __future__ import annotations

import numpy as np

from ravp.branch_translation_v23 import motion_cost
from ravp.joint_trunk_v24 import first_status
from ravp.planner_far_side_v30_pilot import EXPERIMENT_CONTRACT as BASE, WORK_QUOTA, Planner as FarSidePlanner
from ravp.window_events_v14 import evaluate_events
from ravp.windows_v2 import safe_segments


EXPERIMENT_CONTRACT = dict(BASE,variant='shared_candidate_conditional_windows_v32',
    comparison='Score the same complete bank of physical paths in every supported world.',
    policy='Assign one reachable suffix to each observation-equivalent group after its scheduled release.')


class Planner(FarSidePlanner):
    shared_suffix = False

    def decide(self,method,t,state,mask,status):
        self._building_window_bank = False
        self._window_comparison = dict(policy='single' if self.shared_suffix else 'conditional')
        record,info = super().decide(method,t,state,mask,status)
        info['window_comparison'] = self._window_comparison
        return record,info

    def _keeps_windows(self,outcomes):
        if self._building_window_bank:
            return True
        return super()._keeps_windows(outcomes)

    def _far_side(self,state,t,mask):
        self._building_window_bank = True
        try:
            option = super()._far_side(state,t,mask)
        finally:
            self._building_window_bank = False
        if option is None:
            return None
        dt = self.d.dt
        end = round((self.c.episode_s-t)/dt)+1
        trunk = option['states']
        modes = option['modes']
        times = t+np.arange(len(trunk))*dt
        target,bus = self.w.predict(times)
        paths = [trunk]
        assignments = np.zeros(len(modes),dtype=int)
        for child in option['children']:
            step = child['release_step']
            for mode in child['modes']:
                assignments[modes.index(mode)] = len(paths)
            paths.append(np.vstack((trunk[:step],child['states'])))
        bank = np.asarray(paths)
        margin = self.c.margin+(self.d.amax+self.w.bus_amax)*dt*dt/8
        admitted = safe_segments(bank[:,None],bus[:,modes].transpose(1,0,2,3)[None],self.w.static,
                                 self.w.bus_half,altitude=self.w.altitude,margin=margin)
        detections = self.w.camera(bank[:,:,None],target[None,:,modes],bus[None,:,modes])
        initial = [self.wait_tracking[mode] for mode in modes]
        outcomes = [[first_status(seen[:end,col],times[:end],task,self.c)
                     for col,task in enumerate(initial)] for seen in detections]
        eligible = [row for row in range(len(bank)) if admitted[row].all() and self._keeps_windows(outcomes[row])]
        events = evaluate_events(detections,times,initial,self.c)
        weights = self.w.weights[modes]/self.mass[mask]
        fault = events['failure']@weights
        cost = events['loss_seconds']@weights + [motion_cost(path[:end],dt) for path in bank]
        single = min(eligible,key=lambda row:(fault[row],cost[row],row),default=None)
        columns = np.arange(len(modes))
        conditional_outcomes = [outcomes[row][col] for col,row in enumerate(assignments)]
        conditional = admitted[assignments,columns].all() and self._keeps_windows(conditional_outcomes)
        self._window_comparison.update(bank_size=len(bank),assignments=assignments,
            matrix_safety=admitted,matrix_outcomes=outcomes,failure_probability=fault,task_cost=cost,single_choice=single,
            conditional_admissible=bool(conditional),proposal=option)
        if not self.shared_suffix:
            return option if conditional else None
        if single is None:
            return None
        shared = dict(option,states=bank[single],detections=detections[single],
                      children=[],outcomes=outcomes[single],shared_suffix_index=single)
        return shared
