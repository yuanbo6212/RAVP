"""Committed earlier turns across a predicted pair of static observation gaps."""

from __future__ import annotations

import numpy as np

from ravp.joint_trunk_v24 import first_status
from ravp.planner_joint_trunk_v24 import EXPERIMENT_CONTRACT as BASELINE, Planner as V24Planner
from ravp.reposition_v25 import VELOCITY_PROFILES, braking_velocity, consecutive_gap, velocity_switch_paths


WORK_QUOTA = 24
PREFIX = 295
TAIL = 2950
EXPERIMENT_CONTRACT = dict(BASELINE, variant='consecutive_static_early_reposition_v25',
    gate_trigger='After the measured observations separate the target route, forecast two facing static occluders and an interrupted or absent recovery on the issued remainder.',
    gate_candidate='Bounded advance toward the near edge, then change velocity toward the far side before the projected primary window. Score through task end.',
    gate_budget='At most nine complete paths per fresh request, charged to the shared Q24 ledger.',
    gate_admission='Preserve the predicted first window and minimize secondary loss, while checking dynamics and swept clearance.')


class Planner(V24Planner):
    def reset_episode(self):
        super().reset_episode()
        self._reposition_current = None

    def decide(self,method,t,state,mask,status):
        self._early = dict(reason='outside_preconfirmation',attempted=False,charge=0)
        record,info = super().decide(method,t,state,mask,status)
        tail = (info['evaluated_policy'] or {}).get('branches',[{}])[0].get('tail_id')
        option = self._early.get('option')
        selected = option is not None and info['prefix_id']==PREFIX and tail==TAIL
        retained = bool(self._early.get('compatible') and info['prefix_id']==100 and tail==TAIL)
        if selected:
            self._reposition_current = option
        elif not retained:
            self._reposition_current = None
        self._early.update(selected=selected,retained=retained)
        ledger = info['candidate_work']
        ledger['early_reposition_charge'] = self._early['charge']
        ledger['total'] += self._early['charge']
        info['early_reposition'] = self._early
        return record,info

    def _register_reposition(self,path,detection,mode):
        # The path keeps both windows in the forecast, so value the completed
        # observation sequence in the same scorer used by V24's protected paths.
        self._chain_values.append(dict(states=path,credit_s=.5*self.c.recovery_s,
                    preferred=mode,detections=detection[:,None],branches=[],children=[]))

    def _padded_states(self,states,t,mask):
        option = self._reposition_current
        count = round(self.c.horizon_s/self.c.dt)+1
        if option is None or len(states)>=count:
            return super()._padded_states(states,t,mask)
        offset = round((t-option['start_t'])/self.c.dt)
        saved = option['states'][max(0,offset):]
        common = min(len(saved),len(states))
        if offset<0 or not common or not np.allclose(states[:common],saved[:common],atol=1e-6,rtol=0.):
            return super()._padded_states(states,t,mask)
        padded = np.empty((count,5))
        padded[:len(states)] = states
        dt = self.c.dt
        limit = .98*self.d.amax*dt
        for j in range(len(states),count):
            previous = padded[j-1]
            velocity = braking_velocity(previous[2:4],option['advance_axis'],limit)
            padded[j,:2] = previous[:2]+.5*dt*(previous[2:4]+velocity)
            padded[j,2:4] = velocity
            padded[j,4] = previous[4]
        return padded

    def _credit_retained(self,state,t,mask):
        option = self._reposition_current
        if option is not None:
            seed = self.memory.select(t,state,mask)
            k = round((t-option['start_t'])/self.c.dt)
            if seed is not None and seed['tail_id']==TAIL and 0<=k<len(option['states']):
                path = self._padded_states(seed['states'],t,mask)
                if np.allclose(path[0],state,atol=1e-6,rtol=0):
                    times = t+np.arange(len(path))*self.c.dt
                    target,bus = self.w.predict(times)
                    mode = self._worlds(mask)[0]
                    detection = self.w.camera(path,target[:,mode],bus[:,mode])
                    end = int(np.searchsorted(times,self.c.episode_s+1e-8,side='right'))
                    profile = first_status(detection[:end],times[:end],self.wait_tracking[mode],self.c)
                    limit = max(t,option['first_window_end'])
                    if (not profile['failed'] and not profile['terminal_unconfirmed'] and
                          profile['episodes']<=int(self._actual_confirmation is None) and
                          (profile['first'] is None or profile['first']<=limit+1e-8)):
                        self._register_reposition(path,detection,mode)
                        self._early['compatible'] = True
                        return
        super()._credit_retained(state,t,mask)

    def _coast_prefix_order(self,prefixes,t,mask,status):
        order,intervals = super()._coast_prefix_order(prefixes,t,mask,status)
        if self._early.get('option') is not None:
            order.sort(key=lambda row:row[0]!=PREFIX)
        return order,intervals

    def _prefixes(self,state,t,mask):
        prefixes = super()._prefixes(state,t,mask)
        if (mask.bit_count()!=1 or self._actual_confirmation is not None or
                self._early.get('compatible') or self._joint_current is not None):
            return prefixes
        mode = self._worlds(mask)[0]
        dt = self.d.dt
        time = t+np.arange(round(self.c.horizon_s/dt)+1)*dt
        end = int(np.searchsorted(time,self.c.episode_s+1e-8,side='right'))
        if end<18 or time[end-1]<self.c.episode_s-1e-8:
            return prefixes
        target,bus = self.w.predict(time)
        aim = target[:,mode,:2]
        geometry = consecutive_gap(state,aim[:end],self.w.static,self.w.altitude,self.c.margin,dt)
        if geometry is None:
            return prefixes
        turn,first,second,clear_width,advance,across = geometry
        pending = self.wait_tracking[mode]
        seed = self.memory.select(t,state,mask)
        if seed is not None:
            usual = self._padded_states(seed['states'],t,mask)
            seen = self.w.camera(usual[:end],target[:end,mode],bus[:end,mode])
            reference = first_status(seen,time[:end],pending,self.c)
        else:
            reference = dict(first=None,episodes=0,failed=False,terminal_unconfirmed=True)
        if not reference['failed'] and not reference['terminal_unconfirmed'] and reference['episodes']<=1:
            return prefixes
        first_window = float(time[turn]+.7)
        if reference['first'] is not None:
            first_window = min(first_window,reference['first']+dt)
        specs = [(turn+offset,*angles) for offset in (-1,-2,0) for angles in VELOCITY_PROFILES]
        # Reserve the legacy nominal-bank charge and at least one exact chance
        # for the candidate in addition to the incumbent.
        remaining = self.work_quota-9*int(self._continuation['attempted'])-2
        specs = specs[:max(0,remaining)]
        if not specs:
            return prefixes
        self.work_quota -= len(specs)
        self._early.update(attempted=True,charge=len(specs),reason='screened_two_static_windows',
                           entry_box=first,exit_box=second,clear_width=clear_width,
                           source_mask=int(mask),aim_mode=mode,cross_t=float(time[turn]),
                           first_window_end=first_window,specs=specs,reference=reference)
        paths = velocity_switch_paths(state,aim,self.d,advance,across,specs,terminal_step=end-1)
        ids = np.flatnonzero(self._admitted(paths,time,[mode]))
        observed = self.w.camera(paths[ids],target[None,:,mode],bus[None,:,mode])
        accepted = []
        for bank,sequence in zip(ids,observed):
            candidate = first_status(sequence[:end],time[:end],pending,self.c)
            if candidate['episodes']>1 or candidate['failed'] or candidate['terminal_unconfirmed']:
                continue
            if candidate['first'] is not None and candidate['first']>first_window+1e-8:
                continue
            motion = np.linalg.norm(np.diff(paths[bank,:end,:2],axis=0),axis=1).sum()
            accepted.append(((int((~sequence[:end]).sum()),candidate['first_delay'],motion,int(bank)),
                             paths[bank],sequence,candidate))
        self._early['admitted'] = [int(x) for x in ids]
        self._early['eligible'] = [x[0][-1] for x in accepted]
        if not accepted:
            return prefixes
        rank,path,sequence,profile = min(accepted,key=lambda x:x[0])
        self._register_reposition(path,sequence,mode)
        self._early['option'] = dict(start_t=t,states=path,mode=mode,bank_id=rank[-1],advance_axis=int(np.argmax(abs(advance))),
                                     first_window_end=first_window,profile=profile)
        head = round(self.c.prefix_s/dt)
        return prefixes+[(PREFIX,dict(states=path[:head+1],connector_candidates=[
            dict(tail_id=TAIL,full=path,anchor=path[end-1,:2].tolist())]))]
