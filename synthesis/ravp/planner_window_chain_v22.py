"""Joint first-confirmation and post-corner observation trajectories."""
from __future__ import annotations

import numpy as np

from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.planner_phase_switch_v21 import EXPERIMENT_CONTRACT as PHASE_CONTRACT, Planner as PhasePlanner
from ravp.planner_recovery_resume_v19 import _WorkLimitedPlanner
from ravp.planner_recovery_resume_v20 import shifted_paths
from ravp.planner_recovery_resume_v21 import BANK_SIZE, tracking_profile
from ravp.window_chain_v22 import connect_view_chain, corner_coordinates, corner_goals, observable_yaw_branches
from ravp.window_events_v14 import evaluate_events


PREFIX = 270
TAIL = 2700
EXPERIMENT_CONTRACT = dict(PHASE_CONTRACT,variant='two_window_corner_chain_v22',
    trigger='Before actual first confirmation, a predicted target path crosses the near flank beyond the far end of a large building.',
    generator='Nine velocity-continuous corner approach and transfer chains with rate-bounded yaw. Check common-prefix conditions across the realized belief support.',
    scoring='Compare the same V14 task and motion objectives. A chain may look toward a different target prediction only at a modeled future release after its predicted observation distinguishes the target motion. Credit the supported mass that preserves both windows.',
    budget='At most one nine-unit exact nominal bank per call, replacing the original bank. Q24 remains shared.')


def corner_crossing(world,state,targets,modes,times):
    """Identify an occlusion-relevant forecast crossing of the near flank."""
    large = [box for box in world.static if
             max(box[1,:2]-box[0,:2])>=5 and box[0,2]<=world.altitude<=box[1,2]]
    if not large:
        return None
    best = None
    for box in large:
        for mode in modes:
            corner = corner_coordinates(box,state,targets[-1,mode,:2])
            axis,side_axis,sign,side_sign,edge,side = corner
            lead = (edge-state[axis])*sign
            if lead<2. or (state[side_axis]-side)*side_sign<.25:
                continue
            moving = targets[:,mode]
            front = (moving[:,side_axis]-side)*side_sign
            advance = (moving[:,axis]-edge)*sign
            hits = np.flatnonzero((front[1:]<=0)&(front[:-1]>0)&
                                  (advance[1:]>-.2)&(advance[1:]<5.))+1
            if not len(hits):
                continue
            tick = int(hits[0])
            delay = times[tick]-times[0]
            if delay<max(2.5,lead/3.) or delay>7.0:
                continue
            key = (times[tick],-world.weights[mode],-lead,mode)
            if best is None or key<best[0]:
                best = key,corner,tick
    return None if best is None else (best[1],best[2],best[0][-1])


def chain_bank(state,mean,dynamics,corner,cross):
    parameters = np.array([
        [.4,.8,1.1,-1.8,-2],[.4,.8,1.1,-1.8,1],[.4,.8,1.1,-1.8,4],
        [1.4,.8,1.1,-1.8,-2],[1.4,.8,1.1,-1.8,1],[1.4,.8,1.1,-1.8,4],
        [.4,1.6,1.9,-2.8,1],[1.4,.3,1.9,-2.8,-2],[3.,.3,1.1,-1.8,1],
    ])
    first = corner_goals(corner,parameters[:,0],parameters[:,1])
    second = corner_goals(corner,parameters[:,2],parameters[:,3])
    switch = np.maximum(1,cross+parameters[:,4].astype(int))
    cruise = np.full(len(first),.993*dynamics.vmax)
    return connect_view_chain(state,mean,dynamics,first,second,switch,cruise),(first,second,switch,cruise)


def extended_issued(state,mean,dynamics,issued):
    if issued is None:
        return shifted_paths(state,[(0.,0.,0)],0,mean,dynamics)[0]
    prefix = np.asarray(issued)
    result = np.empty((len(mean),5))
    used = min(len(prefix),len(mean))
    result[:used] = prefix[:used]
    if used<len(mean):
        tail = shifted_paths(prefix[used-1],[(0.,0.,0)],0,mean[used-1:],dynamics)[0]
        result[used:] = tail[1:]
    return result


class Planner(PhasePlanner):
    def reset_episode(self):
        super().reset_episode()
        self._issued_chain = None

    def decide(self,method,t,state,mask,status):
        self._chain = dict(attempted=False,reason='no_corner_crossing',options=[])
        self._chain_values = []
        record,info = super().decide(method,t,state,mask,status)
        policy = info['evaluated_policy']
        tail = policy['branches'][0]['tail_id'] if policy else -1
        selected = PREFIX<=info['prefix_id']<PREFIX+BANK_SIZE and TAIL<=tail<TAIL+BANK_SIZE
        retained = info['prefix_id']==100 and TAIL<=tail<TAIL+BANK_SIZE
        adjustment = None
        if policy and self._chain_values:
            scored = np.vstack((record['states'],policy['branches'][0]['states'][1:]))
            adjustment = next((row for row in self._chain_values if np.array_equal(row['states'],scored)),None)
        if selected:
            option = next(row for row in self._chain['options'] if row['tail_id']==tail)
            self._issued_chain = dict(tail_id=tail,release_t=t,states=option['states'],modes=option['credited_modes'],
                                      preferred=self._chain['yaw_forecast_mode'])
        if (selected or retained) and self._issued_chain is not None:
            offset = round((t-self._issued_chain['release_t'])/self.c.dt)
            suffix = self._issued_chain['states'][offset:]
            ordinary = policy['branches'][0]['states']
            head = round(self.c.prefix_s/self.c.dt)
            if len(suffix)>head+len(ordinary) and np.allclose(
                    ordinary,suffix[head:head+len(ordinary)],atol=1e-6,rtol=0):
                policy['branches'][0]['states'] = suffix[head:]
                policy['end_t'] = t+(len(suffix)-1)*self.c.dt
                self._chain['extended_issued_to_t'] = policy['end_t']
        if not selected and not retained:
            self._issued_chain = None
        self._chain.update(selected=selected,retained=retained,selected_credit_s=0.,base_cost=info['cost'])
        if adjustment is not None:
            self._chain.update(selected_credit_s=adjustment['credit_s'],base_cost=adjustment['base_cost'],
                conditioned_cost=info['cost']+adjustment['credit_s'],conditioned_branches=adjustment['branches'],
                conditioned_detections=adjustment['detections'],base_fail=adjustment['base_fail'],
                conditioned_preferred_mode=adjustment['preferred'])
        info['window_chain'] = self._chain
        return record,info

    def _evaluate_paths(self,trajectories,t,modes,initial,weights):
        results = super()._evaluate_paths(trajectories,t,modes,initial,weights)
        for path,value in zip(trajectories,results):
            if value is None:
                continue
            for item in self._chain_values:
                if np.array_equal(item['states'],path):
                    item.update(base_cost=value['cost'],base_fail=value['fail'])
                    times = t+np.arange(len(path))*self.c.dt
                    weight_values = evaluate_events(item['detections'][None],times,initial,self.c)
                    end = int(np.searchsorted(times,self.c.episode_s+1e-8,side='right'))
                    movement = np.diff(path[:end,:2],axis=0)
                    delta_velocity = np.diff(path[:end,2:4],axis=0)
                    motion = .01*np.linalg.norm(movement,axis=1).sum()+.002*(delta_velocity**2).sum()/self.c.dt
                    value.update(cost=float(weight_values['loss_seconds'][0]@weights+motion-item['credit_s']),
                        fail=float(weight_values['failure'][0]@weights),
                        recovery=weight_values['first_recovered_at'][0],
                        deadline_failure=float(weight_values['deadline_failure'][0]@weights),
                        terminal_unconfirmed=float(weight_values['terminal_unconfirmed'][0]@weights))
                    break
        return results

    def _value_candidate(self,path,t,mask,credit,preferred):
        times = t+np.arange(len(path))*self.c.dt
        cycle = round((self.c.prefix_s+.3)/self.c.dt)
        wait = round(.3/self.c.dt)
        detections,branches = observable_yaw_branches(self.w,path,times,self._worlds(mask),self.d,cycle,wait,preferred)
        self._chain_values.append(dict(states=path,credit_s=float(credit),detections=detections,
                                       branches=branches,preferred=preferred))

    def _credit_retained(self,state,t,mask):
        old = self._issued_chain
        if old is None:
            return
        seed = self.memory.select(t,state,mask)
        if seed is None or seed['tail_id']!=old['tail_id']:
            return
        modes = [mode for mode in old['modes'] if mask&(1<<mode)]
        if not modes:
            return
        budget = self.c.recovery_s*sum(self.w.weights[modes])/self.mass[mask]
        preferred = old['preferred'] if mask&(1<<old['preferred']) else modes[0]
        self._value_candidate(self._padded_states(seed['states'],t,mask),t,mask,budget,preferred)
        self._chain['incumbent_modes'] = modes
        self._chain['incumbent_credit_s'] = float(budget)

    def _prefixes(self,state,t,mask):
        self._credit_retained(state,t,mask)
        if self._actual_confirmation is not None or t>4.4 or self._snapshot_status.lost:
            return super()._prefixes(state,t,mask)
        modes = self._worlds(mask)
        count = max(round(self.c.horizon_s/self.c.dt),round((self.c.episode_s-t)/self.c.dt))
        times = t+np.arange(count+1)*self.c.dt
        targets,buses = self.w.predict(times)
        forecast = corner_crossing(self.w,state,targets,modes,times)
        if forecast is None:
            return super()._prefixes(state,t,mask)
        started = self.clock()
        corner,cross,mode = forecast
        weights = self.w.weights[modes]/self.mass[mask]
        mean = np.average(targets[:,modes,:2],axis=1,weights=weights)
        end = int(np.searchsorted(times,self.c.episode_s+1e-8,side='right'))
        seed = self.memory.select(t,state,mask)
        issued = self._padded_states(seed['states'],t,mask) if seed is not None else None
        reference = extended_issued(state,mean,self.d,issued)
        ref_det = self.w.camera(reference[:end,None],targets[:end,modes],buses[:end,modes])
        statuses = [self.wait_tracking[k] if self.wait_tracking is not None else self._snapshot_status for k in modes]
        old = [tracking_profile(ref_det[:,i],times[:end],s,self.c,k in self._wait_confirmed)
               for i,(k,s) in enumerate(zip(modes,statuses))]
        probe = modes.index(mode)
        if old[probe]['second'] is None and not old[probe]['first_unresolved']:
            self._chain['reason'] = 'reference_completes_crossing'
            return super()._prefixes(state,t,mask)

        # Aim along the forecast that called for the crossing. This yaw
        # schedule is issued identically for every still-possible mode.
        paths,plan = chain_bank(state,targets[:,mode,:2],self.d,corner,cross)
        first,second,switch,cruise = plan
        # Before spending the exact bank, check two snapshots near the downstream
        # crossing using the targeted hypothesis rather than its ground truth.
        preview = np.minimum(end-1,[cross+3,cross+6,cross+11])
        visible = self.w.camera(paths[:,preview],targets[None,preview,mode],buses[None,preview,mode])
        if not (visible.sum(axis=1)>=2).any():
            self._chain['reason'] = 'no_downstream_window_proxy'
            return super()._prefixes(state,t,mask)
        prefixes = _WorkLimitedPlanner._prefixes(self,state,t,mask)
        self._continuation.update(attempted=True,reason='corner_window_chain_bank',source='two_window_corner_chain_v22')
        self._chain.update(attempted=True,reason='checked_joint_windows',mode=mode,cross_step=cross,
            corner=corner,nominal_bank_size=len(paths),guides_first=first,guides_second=second,
            switch_steps=switch,cruise=cruise,yaw_forecast_mode=mode,reference_profiles=old)
        safe = self._admitted(paths,times,modes)
        ids = np.flatnonzero(safe)
        detection = self.w.camera(paths[ids,:end,None],targets[None,:end,modes],buses[None,:end,modes])
        accepted = []
        for j,index in enumerate(ids):
            sequence = detection[j]
            profiles = [tracking_profile(sequence[:,i],times[:end],s,self.c,k in self._wait_confirmed)
                        for i,(k,s) in enumerate(zip(modes,statuses))]
            target = profiles[probe]
            on_time = target['first'] is None or target['first']<cross
            bridge = min(end,1+round((self.c.prefix_s+.3)/self.c.dt))
            shared = [tracking_profile(sequence[:bridge,i],times[:bridge],s,self.c,k in self._wait_confirmed)
                      for i,(k,s) in enumerate(zip(modes,statuses))]
            protects = all(not a['first_unresolved'] or b['first_unresolved']
                           for a,b in zip(shared,old))
            credited = [k for k,a,b,seen in zip(modes,profiles,old,sequence[-1]) if
                        seen and (a['first'] is None or a['first']<cross) and a['second'] is None and
                        not a['first_unresolved'] and not a['failed'] and
                        (b['second'] is not None or b['first_unresolved'])]
            if (on_time and protects and target['second'] is None and not target['first_unresolved']
                    and not target['failed'] and sequence[-1,probe] and credited):
                credit = self.c.recovery_s*sum(self.w.weights[credited])/self.mass[mask]
                rank = (-credit,sum(w*(a['failed'] or a['first_unresolved']) for w,a in zip(weights,profiles)),
                        sum(w*(a['second'] is not None) for w,a in zip(weights,profiles)),
                        float((~sequence).sum(axis=0)@weights),int(index))
                accepted.append((rank,int(index),profiles,sequence,credited))
        head = round(self.c.prefix_s/self.c.dt)
        full = round(self.c.horizon_s/self.c.dt)+1
        for rank,index,profiles,sequence,credited in sorted(accepted,key=lambda row:row[0])[:2]:
            pid,tail = PREFIX+index,TAIL+index
            path = paths[index]
            prefixes.append((pid,dict(states=path[:head+1],connector_candidates=[
                dict(tail_id=tail,full=path[:full],anchor=second[index].tolist())])))
            self._value_candidate(path[:full],t,mask,-rank[0],mode)
            self._chain['options'].append(dict(bank_id=index,prefix_id=pid,tail_id=tail,states=path,
                                               detections=sequence,profiles=profiles,credited_modes=credited,credit_s=-rank[0]))
        self._chain['elapsed_ms'] = (self.clock()-started)*1000
        return prefixes
