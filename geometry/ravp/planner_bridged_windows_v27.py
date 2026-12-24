"""Stage a common approach before a fork and certify observable continuations."""
from __future__ import annotations

import numpy as np

from ravp.branch_translation_v23 import delayed_splits
from ravp.bridged_windows_v27 import staged_paths
from ravp.joint_trunk_v24 import first_status
from ravp.planner_shared_windows_v26 import EXPERIMENT_CONTRACT as BASELINE, Planner as V26Planner


WORK_QUOTA = 24
PREFIX = 297
TAIL = 2970
APPROACH = .98
EXPERIMENT_CONTRACT = dict(BASELINE,variant='early_observation_bridged_windows_v27',
    mechanism='Use a common velocity approach to preserve the first window ahead of an uncertain fork. Distinct measured observation histories admit different continuation controls.',
    budget='A full trunk and each physical alternative consume a candidate unit; common score and validated previous plans share the fixed budget.')


class Planner(V26Planner):
    def decide(self,method,t,state,mask,status):
        self._bridge = dict(charge=0,attempted=False,selected=False,retained=False)
        record, info = super().decide(method,t,state,mask,status)
        trace = self._bridge
        trace['selected'] = bool(info['joint_trunk']['selected_trunk_id']==PREFIX)
        trace['retained'] = bool(info['joint_trunk']['retained'] and self._joint_current is not None and
                                 self._joint_current['tail_id']==TAIL)
        if trace['selected'] or trace['retained']:
            option = self._joint_current
            offset = round((t-option['start_t'])/self.d.dt)
            full = option['states'][offset:]
            head = round(self.c.prefix_s/self.d.dt)
            policy = info['evaluated_policy']
            branch = policy['branches'][0]
            if len(full)>head+len(branch['states']):
                branch['states'] = full[head:]
                policy['end_t'] = t+(len(full)-1)*self.d.dt
        info['candidate_work']['bridged_windows_charge'] = trace['charge']
        info['candidate_work']['total'] += trace['charge']
        info['bridged_windows'] = trace
        return record,info

    def _coast_prefix_order(self,prefixes,t,mask,status):
        order,intervals = super()._coast_prefix_order(prefixes,t,mask,status)
        if self._bridge.get('certified'):
            order.sort(key=lambda p:p[0]!=PREFIX)
        return order,intervals

    def _credit_retained(self,state,t,mask):
        super()._credit_retained(state,t,mask)
        option = self._joint_current
        if option is None or option['tail_id']!=TAIL or 'retained_from_t' not in self._joint:
            return
        seed = self.memory.select(t,state,mask)
        # Score the controller's replayed states. Float-level changes during
        # command replay must not erase a matching conditional forecast.
        exact = self._padded_states(seed['states'],t,mask)
        slot = self._chain_values[-1]
        if np.allclose(exact,slot['states'],atol=1e-6,rtol=0):
            slot['states'] = exact

    def _prefixes(self,state,t,mask):
        prefixes = super()._prefixes(state,t,mask)
        child = self._translation.get('matching_child')
        if child is not None and child['profile']=='early_bridge_stop':
            path = self._padded_states(child['states'],t,mask)
            clock = t+np.arange(len(path))*self.d.dt
            target,bus = self.w.predict(clock)
            modes = self._worlds(mask)
            seen = self.w.camera(path[:,None],target[:,modes],bus[:,modes])
            self._register_window(path,seen,modes[0],.5*self.c.recovery_s)
            self._bridge['eligible_child'] = int(child['mask'])
            return prefixes
        if not 2.6<=t<=3.6 or mask.bit_count()!=3 or self._joint_current is not None or self._joint['options']:
            return prefixes
        bank_charge = 9*int(self._continuation['attempted'])
        remaining = self.work_quota-bank_charge-2
        if remaining<2:
            return prefixes
        modes = self._worlds(mask)
        forecast = self._before_recovery.get('reference_signature',[])
        if len(forecast)!=len(modes):
            return prefixes
        preferred = max(modes,key=lambda k:self.w.weights[k])
        column = modes.index(preferred)
        ref = forecast[column]
        if ref['first'] is None or ref['second'] is None:
            return prefixes
        dt = self.d.dt
        end = round((self.c.episode_s-t)/dt)+1
        horizon = round(self.c.horizon_s/dt)+1
        times = t+np.arange(max(end,horizon))*dt
        targets,buses = self.w.predict(times)
        vertices = targets[:,:, :2]
        prediction = vertices[:,preferred]
        if len({vertices[:,i].tobytes() for i in modes})!=3:
            return prefixes
        advance = prediction[5]-prediction[0]
        axis = int(np.argmax(abs(advance)))
        across = 1-axis
        sign = np.sign(advance[axis])
        turn = np.sign(prediction[-1,across]-prediction[0,across])
        stay = (prediction[0,across]-state[across])*turn
        distance = (prediction[ref['first'],axis]-state[axis])*sign
        if not sign or not turn or not -2.5<=stay<=4. or not 12.<=distance<=20.:
            return prefixes
        route = np.eye(2)[axis]*sign
        normal = np.eye(2)[across]*turn
        tilt = np.deg2rad(20.)
        approach = APPROACH*self.d.vmax*(np.cos(tilt)*route+np.sin(tilt)*normal)
        turn_velocity = APPROACH*self.d.vmax*(route-normal)/np.sqrt(2.)
        switch = max(1,ref['first']-8)
        trunks = staged_paths(state,prediction,self.d,[switch],[[approach,turn_velocity]],brake_after=end-1)
        self._bridge.update(attempted=True,mask=int(mask),preferred=preferred,
            switch_t=float(times[switch]),first_reference=float(times[ref['first']]),
            secondary_reference=float(times[ref['second']]),trunk_velocities=np.stack((approach,turn_velocity)),
            trunk_states=trunks[0],child_attempts=[])
        self._charge(1)
        path = trunks[0]
        nominal,splits = delayed_splits(self.w,path,times,modes,preferred,8,3)
        original = [self.wait_tracking[k] for k in modes]
        detections = nominal[:,modes].copy()
        primary = first_status(detections[:end,column],times[:end],original[column],self.c)
        if (primary['episodes']>1 or primary['failed'] or primary['terminal_unconfirmed'] or
                (primary['first'] is not None and primary['first']>times[ref['first']]+1e-8)):
            self._bridge['reference_path_outcome'] = primary
            return prefixes
        children = []
        actual_paths = {k:path for k in modes}
        for release,group in splits:
            if release>=end-2 or self._bridge['charge']>=remaining:
                break
            ids = [modes.index(k) for k in group]
            forecast_status = [first_status(detections[:end,i],times[:end],original[i],self.c) for i in ids]
            if not any(p['failed'] or p['terminal_unconfirmed'] or p['episodes']>1 for p in forecast_status):
                continue
            child_time = times[release]+np.arange(max(end-release,horizon))*dt
            child_target,child_buses = self.w.predict(child_time)
            child_aim = np.average(child_target[:,group,:2],axis=1,weights=self.w.weights[list(group)])
            child_velocity = -.65*self.d.vmax*normal
            child = staged_paths(path[release],child_aim,self.d,[6],[[child_velocity,[0.,0.]]])[0]
            self._charge(1)
            group_mask = sum(1<<k for k in group)
            receipt = dict(release_step=release,request_t=float(times[release-3]),release_t=float(times[release]),
                mode_mask=group_mask,modes=list(group),safe=False)
            self._bridge['child_attempts'].append(receipt)
            if not self._admitted(child[None],child_time,list(group))[0]:
                continue
            receipt['safe'] = True
            values = self.w.camera(child[:len(times)-release,None],targets[release:,group],buses[release:,group])
            detections[release+1:,ids] = values[1:]
            for k in group:
                actual_paths[k] = np.vstack((path[:release],child[:len(times)-release]))
            children.append(dict(release_step=release,request_step=release-3,release_t=float(times[release]),
                request_t=float(times[release-3]),mask=group_mask,modes=list(group),
                root_mask=mask,preferred=preferred,side_axis=across,side_sign=float(-turn),
                profile='early_bridge_stop',states=child,first_failure_mass=0.))
        outcomes = [first_status(detections[:end,i],times[:end],s,self.c) for i,s in enumerate(original)]
        self._bridge['outcomes'] = outcomes
        if not children or any(p['failed'] or p['terminal_unconfirmed'] or p['episodes']>1 for p in outcomes):
            return prefixes
        if not all(self._admitted(actual_paths[k][None],times,[k])[0] for k in modes):
            return prefixes
        corner = (axis,across,int(sign),int(-turn),float(prediction[ref['first'],axis]),float(prediction[0,across]))
        option = dict(prefix_id=PREFIX,tail_id=TAIL,bank_id=0,start_t=t,corner=corner,
                      states=path,preferred=preferred,credited_modes=modes,modes=modes,
                      detections=detections,children=children,outcomes=outcomes)
        self._joint['options'].append(option)
        self._joint_value(option,t,mask,state)
        self._chain.update(corner=corner,yaw_forecast_mode=preferred)
        self._bridge['certified'] = True
        head = round(self.c.prefix_s/dt)
        return prefixes+[(PREFIX,dict(states=path[:head+1],connector_candidates=[
            dict(tail_id=TAIL,full=path[:horizon],anchor=path[end-1,:2].tolist())]))]

    def _charge(self,count):
        self._bridge['charge'] += count
        self.work_quota -= count
