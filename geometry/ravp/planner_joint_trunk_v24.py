"""Jointly select a shared approach and reachable states at observed splits."""
from __future__ import annotations

import numpy as np

from ravp.branch_translation_v23 import delayed_splits, motion_cost, motion_group
from ravp.joint_trunk_v24 import first_informative_request, first_status, shaped_children, shaped_trunks
from ravp.planner_branch_translation_v23 import EXPERIMENT_CONTRACT as BASELINE, Planner as V23Planner
from ravp.planner_recovery_resume_v19 import _WorkLimitedPlanner
from ravp.planner_window_chain_v22 import PREFIX, TAIL, corner_crossing


JOINT_CAP = 10
TARGET_DELAY_S = 2.6
EXPERIMENT_CONTRACT = dict(BASELINE,variant='joint_trunk_split_state_v24',
    generator='Shape a common flight to the first informative request, varying gate offsets and lateral momentum; score shared trunk and safe observable children together.',
    budget='At most ten full joint trunk and child path evaluations, charged to Q24 along with legacy nominal and ordinary scoring.',
    first_window='Keep the preferred motion in track or confirmed near the first observable direction window; preserve all represented branch deadlines.')


class Planner(V23Planner):
    def reset_episode(self):
        super().reset_episode()
        self._joint_current = None

    def decide(self,method,t,state,mask,status):
        self._joint = dict(trunk_charge=0,child_charge=0,attempted=False,options=[],evaluations=[])
        record,info = super().decide(method,t,state,mask,status)
        trace = self._joint
        tail = (info['evaluated_policy'] or {}).get('branches',[{}])[0].get('tail_id')
        choice = next((option for option in trace['options'] if info['prefix_id']==option['prefix_id']),None)
        retained = 'retained_from_t' in trace and info['prefix_id']==100 and tail==self._joint_current['tail_id']
        if choice is not None:
            self._joint_current = choice
        elif not retained:
            self._joint_current = None
        trace.update(selected=choice is not None,retained=retained,
                     selected_trunk_id=None if choice is None else choice['prefix_id'])
        ledger = info['candidate_work']
        ledger.update(joint_trunk_charge=trace['trunk_charge'],joint_child_charge=trace['child_charge'])
        ledger['total'] += trace['trunk_charge']+trace['child_charge']
        info['joint_trunk'] = trace
        return record,info

    def _joint_value(self,option,t,mask,state):
        modes = self._worlds(mask)
        steps = round(self.c.horizon_s/self.c.dt)+1
        offset = round((t-option['start_t'])/self.c.dt)
        suffix = option['states'][offset:]
        path = self._padded_states(suffix,t,mask)
        now = t+np.arange(steps)*self.c.dt
        end = min(steps,int(np.searchsorted(now,self.c.episode_s+1e-8,side='right')))
        mode_columns = [option['modes'].index(k) for k in modes]
        det = np.ones((steps,len(modes)),dtype=bool)
        det[:end] = option['detections'][offset:offset+end,mode_columns]
        base = motion_cost(path[:end],self.c.dt)
        adjustment = 0.
        offset_end = offset+end
        children = [child for child in option['children'] if child['release_t']>t+1e-8 and child['mask']&mask]
        for child in children:
            split = child['release_step']
            if split>=offset_end:
                continue
            alternative = np.vstack((option['states'][offset:split],child['states'][:offset_end-split]))
            adjustment += (motion_cost(alternative,self.c.dt)-base)*self.mass[child['mask']&mask]/self.mass[mask]
        keep = [mode for mode in option['credited_modes'] if mask&(1<<mode)]
        credit = self.c.recovery_s*sum(self.w.weights[keep])/self.mass[mask]
        preferred = option['preferred'] if option['preferred'] in modes else modes[0]
        self._chain_values.append(dict(states=path,credit_s=credit,preferred=preferred,
            detections=det,branches=[],children=children,motion_adjustment=adjustment))
        return path

    def _padded_states(self,states,t,mask):
        option = self._joint_current
        if option is None:
            return super()._padded_states(states,t,mask)
        offset = round((t-option['start_t'])/self.c.dt)
        required = round(self.c.horizon_s/self.c.dt)+1
        if not 0<=offset<len(option['states']):
            return super()._padded_states(states,t,mask)
        suffix = option['states'][offset:]
        shared = min(len(states),len(suffix))
        if len(suffix)>=required or not np.allclose(states[:shared],suffix[:shared],atol=1e-6,rtol=0.):
            return super()._padded_states(states,t,mask)
        # The experiment still scores a six-second buffer after the ten-second
        # task deadline. Finish the verified curve with a bounded virtual stop,
        # so coasting past the task does not erase a valid incumbent.
        result = np.empty((required,5))
        result[:len(suffix)] = suffix
        dt = self.d.dt
        for j in range(len(suffix),required):
            old = result[j-1]
            v = old[2:4]
            speed = np.linalg.norm(v)
            next_v = v*max(0.,1.-.98*self.d.amax*dt/max(speed,1e-12))
            result[j,:2] = old[:2]+.5*dt*(v+next_v)
            result[j,2:4] = next_v
            result[j,4] = old[4]
        return result

    def _credit_retained(self,state,t,mask):
        option = self._joint_current
        if option is not None:
            offset = round((t-option['start_t'])/self.c.dt)
            compatible = (0<=offset<len(option['states']) and
                          np.allclose(option['states'][offset],state,rtol=0.,atol=1e-6))
            split_due = any(child['release_t']<=t+1e-8 and (child['mask']&mask) for child in option['children'])
            seed = self.memory.select(t,state,mask)
            if compatible and not split_due and seed is not None and seed['tail_id']==option['tail_id']:
                self._joint_value(option,t,mask,state)
                self._joint['retained_from_t'] = option['start_t']
                return
        super()._credit_retained(state,t,mask)

    def _prefixes(self,state,t,mask):
        # The first shared decision can reach the informative gate. Once issued,
        # its original tree is retained or dispatched using current observations.
        if abs(t-1.1)<1e-8 and self._joint_current is None:
            option = self._search_joint(state,t,mask)
            if option is not None:
                prefixes = _WorkLimitedPlanner._prefixes(self,state,t,mask)
                path = self._joint_value(option,t,mask,state)
                head = round(self.c.prefix_s/self.c.dt)
                prefixes.append((option['prefix_id'],dict(states=path[:head+1],connector_candidates=[
                    dict(tail_id=option['tail_id'],full=path,anchor=path[-1,:2].tolist())])))
                self._chain.update(corner=option['corner'],yaw_forecast_mode=option['preferred'],options=[option])
                self._joint['options'].append(option)
                self.work_quota -= self._joint['trunk_charge']+self._joint['child_charge']
                return prefixes
            total = self._joint['trunk_charge']+self._joint['child_charge']
            if total>8:
                self.work_quota -= total
                return _WorkLimitedPlanner._prefixes(self,state,t,mask)
            self.work_quota -= total
        return super()._prefixes(state,t,mask)

    def _search_joint(self,state,t,mask):
        modes = self._worlds(mask)
        dt = self.d.dt
        end = round((self.c.episode_s-t)/dt)+1
        times = t+np.arange(end)*dt
        targets,buses = self.w.predict(times)
        setup = corner_crossing(self.w,state,targets,modes,times)
        if setup is None:
            return None
        corner,cross,preferred = setup
        cycle,wait = round((self.c.prefix_s+.3)/dt),round(.3/dt)
        gate = first_informative_request(targets,modes,preferred,cycle,wait)
        if gate is None or gate<18 or gate+8>=cross:
            return None
        axis,side_axis,sign,side_sign,edge,_ = corner
        lead = (edge-state[axis])*sign
        moving_gate = [-8.,.50,gate-16,cross-3,.4,.85,1.1,-1.8,.993]
        wider_gate = [-10.,2.25,gate-16,cross,.4,.55,1.1,-1.8,.94]
        direct_gate = [-.60*lead,.85,gate-16,cross,1.4,.55,1.1,-1.8,.993]
        specs = np.array([wider_gate,moving_gate,direct_gate] if gate*dt>4.
                         else [moving_gate,direct_gate,wider_gate])
        paths = shaped_trunks(state,targets[:,preferred,:2],self.d,corner,specs)
        self._joint.update(attempted=True,trunk_charge=len(specs),corner=corner,informative_request_t=times[gate],
                           specs=specs,root_mask=int(mask),preferred_mode=int(preferred),
                           root_release_t=float(t),corner_cross_t=float(times[cross]))
        safe = self._admitted(paths,times,modes)
        root_targets = motion_group(targets,preferred,modes)
        original = [self.wait_tracking[k] for k in modes]
        snapshots = np.flatnonzero(safe)
        best = None
        for row in snapshots:
            path = paths[row]
            # Before the gate use only the common controls. Children may change
            # translation at the first release informed by a distinct history.
            nominal,splits = delayed_splits(self.w,path,times,modes,preferred,cycle,wait)
            observations = nominal[:,modes].copy()
            baseline = [first_status(observations[:,i],times,s,self.c) for i,s in enumerate(original)]
            primary = [baseline[modes.index(k)] for k in root_targets]
            window_end = times[gate]+.4+1e-8
            if any(p['failed'] or p['terminal_unconfirmed'] or p['episodes']>1 or
                   (p['first'] is not None and p['first']>window_end) for p in primary):
                continue
            if not all(observations[gate,modes.index(k)] for k in root_targets):
                continue
            children = []
            for step,group in splits:
                cols = [modes.index(k) for k in group]
                if not any(baseline[i]['episodes']>0 or baseline[i]['terminal_unconfirmed'] for i in cols):
                    continue
                left = JOINT_CAP-self._joint['trunk_charge']-self._joint['child_charge']
                if left<=0 or len(times[step:])<2:
                    break
                indices = ((4,3) if len(group)==1 else (0,3))[:left]
                self._joint['child_charge'] += len(indices)
                result = self._find_child(path,times,targets,buses,observations,cols,group,step,
                                          original,mask,preferred,side_axis,side_sign,indices)
                receipt = dict(root_candidate_id=int(row),release_step=step,group=group,profiles=indices)
                self._joint['evaluations'].append(receipt)
                if result is None:
                    continue
                child,det = result
                receipt['winner'] = child['profile']
                observations[step+1:,cols] = det[1:]
                children.append(child)
            outcomes = [first_status(observations[:,i],times,s,self.c) for i,s in enumerate(original)]
            if not children or any(o['failed'] or o['terminal_unconfirmed'] for o in outcomes):
                continue
            pid,tail = PREFIX+5+int(row),TAIL+5+int(row)
            candidate = dict(prefix_id=pid,tail_id=tail,bank_id=int(row),start_t=t,corner=corner,
                        states=path,preferred=int(preferred),credited_modes=list(root_targets),
                        modes=modes,detections=observations,children=children,outcomes=outcomes,spec=specs[row])
            priority = (sum(o['episodes']>1 for o in outcomes), max(o['first_delay'] for o in outcomes),
                        motion_cost(path,dt))
            if not priority[0] and priority[1]<=TARGET_DELAY_S+1e-8:
                return candidate
            if best is None or priority<best[0]:
                best = priority,candidate
        return None if best is None else best[1]

    def _find_child(self,path,times,targets,buses,observations,cols,group,step,initial,mask,preferred,axis,sign,indices):
        target,bus = targets[step:,group],buses[step:,group]
        mean = np.average(target[:,:,:2],axis=1,weights=self.w.weights[list(group)])
        branches = shaped_children(path[step],mean,self.d,axis,sign,indices)
        good = np.flatnonzero(self._admitted(branches,times[step:],list(group)))
        if not len(good):
            return None
        detected = self.w.camera(branches[good,:,None],target[None],bus[None])
        best = None
        for j,index in enumerate(good):
            d = detected[j]
            full = np.vstack((observations[:step+1,cols],d[1:]))
            status = [first_status(full[:,i],times,initial[col],self.c) for i,col in enumerate(cols)]
            if any(o['failed'] or o['terminal_unconfirmed'] for o in status):
                continue
            score = (sum(o['episodes']>1 for o in status),max(o['first_delay'] for o in status),
                     int((~d).sum()),motion_cost(branches[index],self.d.dt),int(index))
            if best is None or score<best[0]:
                best = score,branches[index],d
        if best is None:
            return None
        score,path_child,det = best
        wait = round(.3/self.d.dt)
        node = dict(release_step=step,request_step=step-wait,release_t=float(times[step]),
            request_t=float(times[step-wait]),mask=sum(1<<m for m in group),modes=list(group),
            root_mask=mask,preferred=preferred,side_axis=axis,side_sign=sign,
            profile=indices[score[-1]],states=path_child,first_failure_mass=0.)
        return node,det
