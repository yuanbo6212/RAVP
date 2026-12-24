"""Same window policies as V2, with tighter arrival feasibility screening."""
import numpy as np
from ravp.planner_v2 import Planner as BasePlanner
from ravp.dynamics_refined_v3 import batch_arrival_times_refined


class Planner(BasePlanner):
    def _goal_records(self,state,t,mask,remaining):
        target,_=self.w.predict(np.array([t+remaining*.5]))
        ww=self.w.weights*np.array([bool(mask&(1<<k)) for k in range(6)])
        mean=np.average(target[0,:,:2],weights=ww,axis=0)
        anchors=np.vstack((self.w.anchors,state[:2],mean+np.array([-3.,-2.*self.w.mirror])))
        yaws=np.arctan2(mean[1]-anchors[:,1],mean[0]-anchors[:,0])
        durations=batch_arrival_times_refined(state,anchors,yaws,self.d,
            max_duration=remaining,min_duration=.5,subdivisions=2)
        rr=[None if not np.isfinite(duration) else dict(duration=float(duration),goal_yaw=float(yaw))
            for duration,yaw in zip(durations,yaws)]
        self.counts['arrival_bound_candidates']+=len(rr)
        return anchors,rr
