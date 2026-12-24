"""Generate pre-confirmation paths for a first recovery and its following window."""
from __future__ import annotations

from dataclasses import asdict
import time

import numpy as np

from ravp.dynamics_v2 import batch_arrival_times, connect
from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.planner_recovery_resume_v19 import _WorkLimitedPlanner
from ravp.planner_recovery_resume_v20 import METHOD as V20_METHOD, Planner as V20Planner, projected_controls, shifted_paths
from ravp.planner_v2 import Config, Tracking


METHOD = 'before_recovery'
WORK_QUOTA = 24
PREFIX_FIRST = 250
TAIL_FIRST = 2500
BANK_SIZE = 9
EXPERIMENT_CONTRACT = dict(
    method=METHOD,work_quota=WORK_QUOTA,nominal_bank_charge=BANK_SIZE,prefix_first=PREFIX_FIRST,tail_first=TAIL_FIRST,
    trigger='Before the first real confirmation, propagate each active mode through the known pending control, then preview a first confirmation followed by loss on the issued remainder or inertial reference.',
    proposal='Project later observation frames into admissible acceleration phases or construct rest-to-viewpoint connections to observation sites across both windows.',
    admission='Select candidates with timely first confirmation or uninterrupted tracking, fewer later lost modes, and positive probability of a strictly improved second-loss outcome. Final comparison uses the frozen V14 task score.',
)


def tracking_profile(detection,times,initial,config,confirmed_in_wait=False):
    """Actual tracking transitions for one hypothesized observation sequence."""
    task = Tracking(**asdict(initial))
    was_lost = task.lost
    counts = int(was_lost)+int(confirmed_in_wait)
    first = 0 if confirmed_in_wait else None
    second = None
    seen_lost = was_lost
    for j,(now,visible) in enumerate(zip(times[1:],detection[1:]),start=1):
        task.update(bool(visible),float(now),config)
        if task.lost and not seen_lost:
            counts += 1
            seen_lost = True
            if first is not None and second is None:
                second = j-config.loss_frames+1
        if task.recovered:
            first = j if first is None else first
            task = Tracking()
            seen_lost = False
        if task.failed:
            break
    return dict(first=first,second=second,lost=counts>0,
                first_unresolved=counts>0 and first is None,failed=task.failed)


def viewpoint_controls(world,state,elapsed,last,first_ref,target,bus,dynamics):
    """Rank possible resting viewpoints by observation across the two windows."""
    angle = np.arange(16)*np.pi/8
    offsets = (np.stack((np.cos(angle),np.sin(angle)),axis=1)[None]
               *np.array([2.5,4.5,6.5])[:,None,None]).reshape(-1,2)
    grid = np.vstack((world.anchors,target[last,:2]+offsets))
    close = np.linalg.norm(grid-state[:2],axis=1)<=dynamics.vmax*elapsed[last]+1e-8
    grid = grid[close]
    if not len(grid):
        return []
    sample = sorted(set([max(1,first_ref),last,min(len(target)-1,last+4),min(len(target)-1,last+10)]))
    target_points = target[sample,:2]
    aims = target_points[None]-grid[:,None]
    test = np.zeros((len(grid),len(sample),5))
    test[:,:,:2] = grid[:,None]
    test[:,:,4] = np.arctan2(aims[:,:,1],aims[:,:,0])
    visible = world.camera(test,target[None,sample],bus[None,sample])
    utility = 2.*visible[:,0]+visible[:,1:].sum(axis=1)
    order = sorted(range(len(grid)),key=lambda i:(-utility[i],np.linalg.norm(grid[i]-state[:2]),i))
    ids = [i for i in order if utility[i]>=2.][:24]
    points = grid[ids]
    if not len(points):
        return []
    duration = batch_arrival_times(state,points,np.full(len(points),state[4]),dynamics,
                                  max_duration=elapsed[last],min_duration=.5)
    rows = []
    for goal,bound in zip(points,duration):
        if np.isfinite(bound):
            rows.append(dict(kind='rest_viewpoint',goal=goal.tolist(),steps=int(round(bound/dynamics.dt))))
    return rows[:5]


def proposal_path(state,option,mean,dynamics):
    if option['kind']=='acceleration':
        return shifted_paths(state,[option['control']],option['steps'],mean,dynamics)[0]
    head = connect(state,option['goal'],state[4],option['steps']*dynamics.dt,dynamics)
    if not head['valid']:
        raise ValueError('Arrival bound did not construct the declared viewpoint path')
    values = np.repeat(head['states'][-1:],len(mean),axis=0)
    values[:len(head['states'])] = head['states']
    track_yaw_batch(values,mean,dynamics)
    return values


class Planner(V20Planner):
    def __init__(self,world,cfg=Config(),*,connector,work_quota=WORK_QUOTA,clock=time.perf_counter):
        if connector!=METHOD:
            raise ValueError('Use the frozen V20 planner as comparator')
        super().__init__(world,cfg,connector=V20_METHOD,work_quota=work_quota,clock=clock)
        self._actual_confirmation = None
        self._wait_confirmed = set()

    def reset_episode(self):
        super().reset_episode()
        self._actual_confirmation = None
        self._wait_confirmed.clear()

    def observe_actual_recovery(self,t):
        if self._actual_confirmation is None:
            self._actual_confirmation = float(t)

    def predict_pending_confirmation(self,snapshot,mask,wait_log):
        """Save hypothesis-specific confirmations on the already issued input."""
        self._wait_confirmed.clear()
        if self._actual_confirmation is not None:
            return
        for mode in self._worlds(mask):
            predicted = Tracking(**snapshot)
            for now,seen in zip(wait_log['wait_prediction_times'],wait_log['wait_prediction_detections']):
                predicted.update(bool(seen[mode]),float(now),self.c)
                if predicted.recovered:
                    self._wait_confirmed.add(mode)
                    break

    def decide(self,method,t,state,mask,status):
        self._before_recovery = dict(preview=False,attempted=False,reason='after_first_confirmation',options=[])
        record,info = super().decide(method,t,state,mask,status)
        branches = (info['evaluated_policy'] or {}).get('branches',[])
        tail = branches[0]['tail_id'] if branches else None
        self._before_recovery.update(selected=info['prefix_id']>=PREFIX_FIRST and tail is not None and tail>=TAIL_FIRST,
                    retained=info['prefix_id']==100 and tail is not None and tail>=TAIL_FIRST,
                    selected_tail=tail,actual_first_confirmation_t=self._actual_confirmation)
        if self._before_recovery['selected'] or self._before_recovery['retained']:
            for parent in ('continuation','anticipation'):
                info[parent].update(selected=False,retained=False)
        info['connector']['method'] = METHOD
        info['before_recovery'] = self._before_recovery
        return record,info

    def _prefixes(self,state,t,mask):
        if self._actual_confirmation is not None:
            return super()._prefixes(state,t,mask)
        started = self.clock()
        modes = self._worlds(mask)
        weights = self.w.weights[modes]/self.mass[mask]
        statuses = [self.wait_tracking[k] if self.wait_tracking is not None else self._snapshot_status for k in modes]
        elapsed = np.arange(round(self.c.horizon_s/self.c.dt)+1)*self.c.dt
        times = t+elapsed
        end = int(np.searchsorted(times,self.c.episode_s+1e-8,side='right'))
        if end<self.c.loss_frames+3:
            return super()._prefixes(state,t,mask)
        targets,buses = self.w.predict(times)
        mean = np.average(targets[:,modes,:2],axis=1,weights=weights)
        seed = self.memory.select(t,state,mask)
        coast = shifted_paths(state,[(0.,0.,0)],0,mean,self.d)[0]
        issued = self._padded_states(seed['states'],t,mask) if seed is not None else coast
        refs = np.array([issued,coast])
        seen = self.w.camera(refs[:,:end,None],targets[None,:end,modes],buses[None,:end,modes])
        profiles = [[tracking_profile(seen[i,:,k],times[:end],status,self.c,mode in self._wait_confirmed)
                     for k,(mode,status) in enumerate(zip(modes,statuses))] for i in range(2)]
        threats = [(row['second'],i,k) for i,rows in enumerate(profiles) for k,row in enumerate(rows) if row['second'] is not None]
        self._before_recovery.update(preview=True,reason='no_projected_second_loss',reference_signature=profiles[0])
        if not threats:
            return super()._prefixes(state,t,mask)
        threat,i,k = min(threats,key=lambda item:(item[1],item[0],-weights[item[2]],modes[item[2]]))
        first = max(1,threat)
        mode = modes[k]
        # A shorter and a longer shift reach different parts of the moving
        # window. Deduplicate identical controls before spending nominal work.
        phases_controls = []
        phases = [(first,min(end-1,first+4)),(max(1,first-2),min(end-1,first+1))]
        for begin,last in phases:
            proposals = projected_controls(state,elapsed,begin,last,targets[:,mode],buses[:,mode],self.w,self.d)
            phases_controls.extend((ax,ay,brake,last) for ax,ay,brake in proposals[:3])
        first_ref = profiles[i][k]['first']
        before = first_ref if first_ref is not None else max(1,first-3)
        positions = viewpoint_controls(self.w,state,elapsed,phases[0][1],before,
                                       targets[:,mode],buses[:,mode],self.d)
        controls = [dict(kind='acceleration',control=[ax,ay,brake],steps=last)
                    for ax,ay,brake,last in dict.fromkeys(phases_controls)]
        options = (controls[:4]+positions+controls[4:])[:BANK_SIZE]
        self._before_recovery.update(threat_mode=mode,reference_index=i,threat_time=t+threat*self.c.dt,
            pending_confirmed_modes=sorted(self._wait_confirmed),
            reference_signature=profiles[i],controls=options,reason='no_projected_later_window' if not options else 'screened_bank')
        if not options:
            return super()._prefixes(state,t,mask)
        prefixes = _WorkLimitedPlanner._prefixes(self,state,t,mask)
        self._before_recovery['attempted'] = True
        self._continuation.update(attempted=True,reason='before_recovery_bank',source=METHOD)
        arrays = np.asarray([proposal_path(state,option,mean,self.d) for option in options])
        safe = self._admitted(arrays,times,modes)
        ids = np.flatnonzero(safe)
        self._before_recovery['safe_bank_ids'] = ids.tolist()
        if not len(ids):
            self._before_recovery['elapsed_ms'] = (self.clock()-started)*1000
            return prefixes
        detections = self.w.camera(arrays[ids,:end,None],targets[None,:end,modes],buses[None,:end,modes])
        eligible = []
        for row,bank in enumerate(ids):
            score = [tracking_profile(detections[row,:,j],times[:end],status,self.c,mode in self._wait_confirmed)
                     for j,(mode,status) in enumerate(zip(modes,statuses))]
            reference = profiles[i]
            protected = profiles[0] if seed is not None else reference
            preserves = all((not cand['first_unresolved'] or old['first_unresolved']) and
                            (old['lost'] or not cand['lost']) for cand,old in zip(score,protected))
            improves = any(old['second'] is not None and cand['second'] is None for cand,old in zip(score,reference))
            worsens = any(old['second'] is None and cand['second'] is not None for cand,old in zip(score,protected))
            # A confirmation which merely slips past the predicted second
            # occlusion must not qualify as continuous tracking improvement.
            on_schedule = all(cand['first'] is None or old['first'] is None or cand['first']<=old['first']+2
                              for cand,old in zip(score,protected))
            if preserves and improves and not worsens and on_schedule:
                key = (sum(w*bool(s['failed']) for w,s in zip(weights,score)),
                       sum(w*(s['second'] is not None) for w,s in zip(weights,score)),
                       float((~detections[row]).sum(axis=0)@weights),int(bank))
                eligible.append((key,int(bank),detections[row],score))
        head = round(self.c.prefix_s/self.c.dt)
        for _,bank,det,score in sorted(eligible,key=lambda row:row[0])[:2]:
            path = arrays[bank]
            pid,tail = PREFIX_FIRST+bank,TAIL_FIRST+bank
            prefixes.append((pid,dict(states=path[:head+1],connector_candidates=[dict(
                tail_id=tail,full=path,anchor=path[options[bank]['steps'],:2].tolist())])))
            self._before_recovery['options'].append(dict(bank_id=bank,prefix_id=pid,tail_id=tail,states=path,
                                                       detections=det,tracking_profiles=score))
        self._before_recovery['elapsed_ms'] = (self.clock()-started)*1000
        return prefixes
