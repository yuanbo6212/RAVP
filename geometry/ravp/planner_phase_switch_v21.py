"""Fill spare pre-recovery bank slots with a turn and braking trajectory."""
import numpy as np

from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.planner_recovery_resume_v21 import (
    BANK_SIZE, EXPERIMENT_CONTRACT as BASE_CONTRACT, PREFIX_FIRST, TAIL_FIRST,
    Planner as BasePlanner, tracking_profile,
)


PROFILES = ((.25,.80,.70),(.25,.87,.85),(.25,.80,.85))
EXPERIMENT_CONTRACT = dict(BASE_CONTRACT,variant='phase_switch_spare_bank',
    exploratory=True,profiles=PROFILES,
    phase_switch='On a singleton posterior, use up to three spare bank slots to keep longitudinal progress, turn toward the target side, and brake before the predicted first confirmation. Original admission and scoring remain in force.')


def phase_path(state,mean,forward,lateral,turn_step,brake_step,across,dynamics):
    path = np.empty((len(mean),5))
    path[0] = state
    for step in range(1,len(path)):
        velocity = path[step-1,2:4]
        if step<=turn_step:
            acceleration = dynamics.amax*(.70*forward+.55*lateral)
        elif step<=brake_step:
            acceleration = dynamics.amax*(-.30*forward+across*lateral)
        else:
            reduce_forward = min(max(velocity@forward,0.)/dynamics.dt,.89*dynamics.amax)
            reduce_lateral = min(max(velocity@lateral,0.)/dynamics.dt,.40*dynamics.amax)
            acceleration = -reduce_forward*forward-reduce_lateral*lateral
        new_velocity = velocity+dynamics.dt*acceleration
        speed = np.linalg.norm(new_velocity)
        if speed>dynamics.vmax:
            new_velocity *= dynamics.vmax/speed
        path[step,:2] = path[step-1,:2]+.5*dynamics.dt*(velocity+new_velocity)
        path[step,2:4] = new_velocity
    track_yaw_batch(path,mean,dynamics)
    return path


class Planner(BasePlanner):
    def decide(self,method,t,state,mask,status):
        self._phase_switch = dict(attempted=False,options=[])
        record,info = super().decide(method,t,state,mask,status)
        tail = self._before_recovery['selected_tail']
        tails = {row['tail_id'] for row in self._phase_switch['options']}
        self._phase_switch['selected'] = tail in tails and self._before_recovery['selected']
        info['phase_switch'] = self._phase_switch
        return record,info

    def _prefixes(self,state,t,mask):
        prefixes = super()._prefixes(state,t,mask)
        receipt = self._before_recovery
        if (mask.bit_count()!=1 or not receipt['attempted'] or receipt.get('reference_index')!=0
                or len(receipt['options'])>=2):
            return prefixes
        reference = receipt['reference_signature'][0]
        first = reference['first']
        velocity = np.linalg.norm(state[2:4])
        used = len(receipt['controls'])
        if first is None or first<8 or velocity<.8 or used>=BANK_SIZE:
            return prefixes
        mode = receipt['threat_mode']
        times = t+np.arange(round(self.c.horizon_s/self.c.dt)+1)*self.c.dt
        targets,buses = self.w.predict(times)
        mean = targets[:,mode,:2]
        forward = state[2:4]/velocity
        perpendicular = np.array([-forward[1],forward[0]])
        side = (mean[first]-state[:2])@perpendicular
        if abs(side)<.1:
            return prefixes
        lateral = perpendicular*np.sign(side)
        started = self.clock()
        specs = []
        for turn,brake,across in PROFILES[:BANK_SIZE-used]:
            specs.append(dict(kind='phase_switch',forward=forward.tolist(),lateral=lateral.tolist(),
                              turn_step=round(first*turn),brake_step=round(first*brake),across=across))
        self._phase_switch.update(attempted=True,control_count=len(specs),bank_units=used+len(specs),
                                  controls=specs,reference_first_index=first)
        paths = np.asarray([phase_path(state,mean,forward,lateral,s['turn_step'],s['brake_step'],s['across'],self.d)
                            for s in specs])
        safe = self._admitted(paths,times,[mode])
        end = int(np.searchsorted(times,self.c.episode_s+1e-8,side='right'))
        good = []
        for i in np.flatnonzero(safe):
            detection = self.w.camera(paths[i,:end],targets[:end,mode],buses[:end,mode])
            profile = tracking_profile(detection,times[:end],self.wait_tracking[mode],self.c)
            if (not profile['first_unresolved'] and profile['second'] is None and
                    (profile['first'] is None or profile['first']<=first+2)):
                good.append((int(np.count_nonzero(~detection)),i,profile,detection))
        head = round(self.c.prefix_s/self.c.dt)
        # The original V21 bank contributes at most two options to the shared scorer.
        for _,i,profile,det in sorted(good,key=lambda row:row[:2])[:2-len(receipt['options'])]:
            path = paths[i]
            pid,tail = PREFIX_FIRST+used+int(i),TAIL_FIRST+used+int(i)
            prefixes.append((pid,dict(states=path[:head+1],connector_candidates=[
                dict(tail_id=tail,full=path,anchor=path[specs[i]['brake_step'],:2].tolist())])))
            self._phase_switch['options'].append(dict(bank_id=used+int(i),prefix_id=pid,tail_id=tail,
                                                     states=path,detections=det,tracking_profiles=[profile]))
        self._phase_switch['elapsed_ms'] = (self.clock()-started)*1000
        return prefixes
