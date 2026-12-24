"""Technical continuation of V30 around the far side of a long facade."""

from __future__ import annotations

import numpy as np

from ravp.bridged_windows_v27 import staged_paths
from ravp.execution_schedule_v13 import buffer_slice
from ravp.joint_trunk_v24 import first_status
from ravp.planner_branch_translation_v23 import BRANCH_PREFIX
from ravp.planner_static_approach_v29 import EXPERIMENT_CONTRACT as BASELINE, Planner as V30Planner, WORK_QUOTA
from ravp.planner_window_margin_v28 import CHILD_PROFILE, PREFIX, TAIL


EXPERIMENT_CONTRACT = dict(BASELINE, variant='far_side_approach_technical_v30',
    gate='After vehicle observations define a three-route group, preserve the dominant turn around a long facade when the projected incumbent cannot complete tracking.',
    branch='Use a velocity-continuous common far-side approach. In separately observed alternate groups, brake while pointing towards that group.',
    budget='One complete nominal path and one complete path per alternate observation group are charged at Q24.')


def far_side_geometry(world, state, modes, targets, buses, config, dynamics):
    """Infer a road, the long bordering wall and the forward camera heading."""
    preferred = max(modes,key=lambda mode:world.weights[mode])
    path = targets[:,preferred,:2]
    incoming = path[min(5,len(path)-1)]-path[0]
    axis = int(np.argmax(abs(incoming)))
    across = 1-axis
    forward = int(np.sign(incoming[axis]))
    lateral = int(np.sign(path[-1,across]-path[0,across]))
    if not forward or not lateral or abs(incoming[axis])<.5:
        return None
    route = np.eye(2)[axis]*forward
    normal = np.eye(2)[across]*lateral
    departure = (targets[-1,modes,:2]-targets[0,modes,:2])@normal
    if set(np.sign(np.where(abs(departure)>1.,departure,0.)))!={-1.,0.,1.}:
        return None
    if not all(np.array_equal(buses[:,mode],buses[:,preferred]) for mode in modes):
        return None
    vehicle_progress = (buses[-1,preferred,:,:2]-buses[0,preferred,:,:2])@route
    if not len(vehicle_progress) or np.mean(vehicle_progress)>=0.:
        return None
    bends = np.flatnonzero(abs(np.diff(path@normal))>.03)
    if not len(bends):
        return None
    turn_at = path[bends[0]+1]@route
    approach = state[:2]@route
    lateral_position = state[:2]@normal
    original_lane = path[0]@normal
    plausible = []
    for box in world.static:
        if not box[0,2]<=world.altitude<=box[1,2]:
            continue
        near,far = sorted(box[:,:2]@route)
        facade = float(np.min(box[:,:2]@normal))
        lead = near-approach
        if (far-near<5. or lead<4. or not 0.<=turn_at-far<=3.
                or not lateral_position<original_lane<facade-config.margin
                or path[-1]@normal<=facade+config.margin):
            continue
        plausible.append((turn_at-far,near,far,facade))
    if not plausible:
        return None
    _,near,far,facade = min(plausible)
    angle = np.arctan2(original_lane-lateral_position,near-approach+2*config.margin)
    if not np.deg2rad(6.)<=angle<=np.deg2rad(24.):
        return None
    cruise = .995*dynamics.vmax
    exit_angle = np.deg2rad(-5.)
    velocities = cruise*np.array([np.cos(angle)*route+np.sin(angle)*normal,
                                 np.cos(exit_angle)*route+np.sin(exit_angle)*normal])
    corner = (axis,across,forward,-lateral,float(far*forward),float(facade*lateral))
    return corner,preferred,route,near+config.margin,velocities


def facade_switch(state, route, advance, velocity, dynamics, limit):
    """Find the first blocked-control interval after reaching the wall entry."""
    dt = dynamics.dt
    position = state[:2]@route
    current = state[2:4].copy()
    for step in range(1,limit):
        change = velocity-current
        following = current+change/max(1.,np.linalg.norm(change)/(.98*dynamics.amax*dt))
        position += .5*dt*((current+following)@route)
        if position>=advance:
            return step+1
        current = following
    return None


class Planner(V30Planner):
    def reset_episode(self):
        super().reset_episode()
        self._far_checked = set()

    def decide(self,method,t,state,mask,status):
        trace = self._far_trace = dict(charge=0,attempted=False,selected=False,retained=False)
        record,info = super().decide(method,t,state,mask,status)
        option = self._joint_current
        if option is not None and option.get('far_side'):
            retained = info['joint_trunk']['retained']
            child = option['prefix_id']==BRANCH_PREFIX
            trace.update(selected=not child and not retained,retained=not child and retained,
                         child_selected=child and not retained,child_retained=child and retained)
        work = info['candidate_work']
        work['far_side_charge'] = trace['charge']
        work['total'] += trace['charge']
        info['far_side'] = trace
        return record,info

    def _prefixes(self,state,t,mask):
        prefixes = super()._prefixes(state,t,mask)
        child = self._translation.get('matching_child')
        if child is not None and child.get('far_side'):
            for option in reversed(self._joint['options']):
                if option['prefix_id']==BRANCH_PREFIX:
                    option['far_side'] = True
                    break
            return prefixes
        budget = self.work_quota-9*int(self._continuation['attempted'])-2
        if (mask.bit_count()!=3 or t>.25*self.c.episode_s or mask in self._far_checked or
                self._static_tail is None or self._joint_current is not None or self._joint['options'] or
                self._static_trace['charge'] or budget<3):
            return prefixes
        self._far_checked.add(mask)
        option = self._far_side(state,t,mask)
        if option is None:
            return prefixes
        self._joint['options'].append(option)
        path = self._joint_value(option,t,mask,state)
        self._chain.update(corner=option['corner'],yaw_forecast_mode=option['preferred'])
        self._margin_trace['priority_prefix'] = PREFIX
        self._far_trace['certified'] = True
        head = round(self.c.prefix_s/self.d.dt)
        return prefixes+[(PREFIX,dict(states=path[:head+1],connector_candidates=[
            dict(tail_id=TAIL,full=path,anchor=path[-1,:2].tolist())]))]

    def _far_side(self,state,t,mask):
        dt = self.d.dt
        task_steps = round((self.c.episode_s-t)/dt)
        horizon = round(self.c.horizon_s/dt)
        times = t+np.arange(task_steps+horizon+1)*dt
        end = task_steps+1
        modes = self._worlds(mask)
        targets,buses = self.w.predict(times)
        spec = far_side_geometry(self.w,state,modes,targets[:end],buses[:end],self.c,self.d)
        if spec is None:
            return None
        corner,preferred,route,advance,velocities = spec
        prior_start,prior = self._static_tail
        now = round(t/dt)
        begin = round(prior_start/dt)
        wait = round(.3/dt)
        if now-wait<begin:
            return None
        pending = buffer_slice(prior,begin,now-wait,wait,dt)
        if not np.allclose(pending[-1],state,rtol=0.,atol=1e-8):
            return None
        incumbent = buffer_slice(prior,begin,now,task_steps,dt)
        base_detected = self.w.camera(incumbent,targets[:end,preferred],buses[:end,preferred])
        initial = [self.wait_tracking[mode] for mode in modes]
        base = first_status(base_detected,times[:end],initial[modes.index(preferred)],self.c)
        if not (base['failed'] or base['terminal_unconfirmed'] or base['episodes']>1):
            return None
        turn = facade_switch(state,route,advance,velocities[0],self.d,task_steps)
        if turn is None:
            return None
        trace = self._far_trace
        trace.update(attempted=True,charge=1,preferred=preferred,root_mask=int(mask),
                     root_switch=turn,root_velocities=velocities,incumbent=base,children=[])
        self.work_quota -= 1
        trunk = staged_paths(state,targets[:,preferred,:2],self.d,[turn],[velocities],
                             brake_after=task_steps,brake_axis=corner[0])[0]
        if not self._admitted(trunk[None],times,[preferred])[0]:
            return None
        detections = self.w.camera(trunk[:,None],targets[:,modes],buses[:,modes])
        observed = np.vstack((pending[1:],trunk[1:end]))
        measured_times = t-wait*dt+np.arange(1,len(observed)+1)*dt
        tokens,_,_ = self.w.observation_tokens(observed,measured_times)
        cycle = round(self.c.prefix_s/dt)+wait
        children = []
        dispatched = set()
        for release in range(cycle,task_steps-1,cycle):
            histories = {}
            for mode in modes:
                histories.setdefault(tokens[mode][:release],[]).append(mode)
            for group in histories.values():
                if preferred in group or dispatched.intersection(group):
                    continue
                child = self._far_child(trunk,detections,initial,times,targets,buses,end,mask,preferred,
                                        corner,modes,group,release,wait)
                if child is None:
                    return None
                children.append(child)
                dispatched.update(group)
            if len(dispatched)==len(modes)-1:
                break
        outcomes = [first_status(detections[:end,i],times[:end],s,self.c) for i,s in enumerate(initial)]
        trace['outcomes'] = outcomes
        if len(dispatched)!=len(modes)-1 or not self._keeps_windows(outcomes):
            return None
        option = self._option(trunk,detections,children,modes,preferred,corner,t,PREFIX,TAIL)
        option.update(far_side=True,outcomes=outcomes)
        return option

    def _far_child(self,trunk,detections,initial,times,targets,buses,end,mask,preferred,corner,modes,group,release,wait):
        self._far_trace['charge'] += 1
        self.work_quota -= 1
        target = np.average(targets[release:,group,:2],axis=1,weights=self.w.weights[group])
        piece = staged_paths(trunk[release],target,self.d,[],[[np.zeros(2)]])[0]
        joined = np.vstack((trunk[:release],piece))
        selected = self._admitted(joined[None],times,group)[0]
        self._far_trace['children'].append(dict(modes=list(group),safe=bool(selected),
             request_t=float(times[release-wait]),release_t=float(times[release]),release_state=piece[0]))
        if not selected:
            return None
        seen = self.w.camera(piece[:,None],targets[release:,group],buses[release:,group])
        cols = [modes.index(m) for m in group]
        detections[release+1:,cols] = seen[1:]
        return dict(states=piece,modes=list(group),mask=sum(1<<m for m in group),root_mask=int(mask),
                    request_step=release-wait,release_step=release,request_t=float(times[release-wait]),
                    release_t=float(times[release]),preferred=preferred,side_axis=corner[1],side_sign=corner[3],
                    corner=corner,profile=CHILD_PROFILE,first_failure_mass=0.,far_side=True)
