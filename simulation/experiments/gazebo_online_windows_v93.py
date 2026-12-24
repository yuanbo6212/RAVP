"""Finite online window policies and matched controls for the Gazebo RGB-D panel."""
from collections import deque
from dataclasses import asdict, dataclass
from threading import Lock
from time import perf_counter

import numpy as np

from ravp.dynamics_v2 import DynamicsConfig
from ravp.execution_schedule_v13 import interval_dynamics, nominal_template, replay
from ravp.execution_window_v14 import predict_wait_tracking
from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.planner_recovery_resume_v19 import Planner as V19Planner
from ravp.planner_v2 import Tracking
from ravp.window_events_v14 import evaluate_events
from ravp.windows_v2 import safe_segments


CAP = 24
WAIT_TICKS = 3
NS = 1_000_000_000
ARMS = ('window_online', 'fixed_suffix_q24', 'dense_q24')
ANGLES = np.deg2rad([0., 35., -35.])
WEIGHTS = np.array([.50, .25, .25])
MEASUREMENT_SCALE_M = .10
MIN_VISUAL_SEPARATION_M = .20
SUPPORT_THRESHOLD = .90
COMMON_OFFSETS = (None, 0., 35., -35., 70., -70.)
SUFFIX_OFFSETS = (None, 0., 65., -65.)


def dynamics(dt):
    return DynamicsConfig(dt=dt, vmax=2.85, amax=1.27, yaw_rate=.75)


def rotate(vectors, angles):
    c, s = np.cos(angles), np.sin(angles)
    x, y = vectors[..., 0], vectors[..., 1]
    return np.stack((c*x-s*y, s*x+c*y), axis=-1)


def bounded(vectors, limit):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors/np.maximum(1., lengths/limit)


@dataclass(frozen=True)
class TargetModes:
    origin: np.ndarray
    velocity: np.ndarray
    reference_s: float

    @classmethod
    def from_estimate(cls, estimate):
        receipt = estimate.receipt()
        return cls(np.asarray(receipt['position_m']), np.asarray(receipt['velocity_ms']), receipt['reference_ns']/NS)

    def at(self, times):
        since_observation = np.clip(np.asarray(times)-self.reference_s, 0., 1.25)
        velocity = np.zeros((len(ANGLES), 3))
        velocity[:, :2] = rotate(self.velocity[:2], ANGLES)
        return self.origin+since_observation[..., None, None]*velocity


def ordered_histories(detection, target, now_start, observation_steps):
    """Join histories that can still be confused on all delivered frame pairs."""
    distinguish = np.zeros((len(WEIGHTS), len(WEIGHTS)), dtype=bool)
    indices = slice(now_start, now_start+observation_steps)
    for i in range(len(WEIGHTS)):
        for j in range(i):
            clear = detection[indices, i] & detection[indices, j]
            distance = np.linalg.norm(target[indices, i, :2]-target[indices, j, :2], axis=-1)
            distinct = int(np.count_nonzero(clear & (distance >= MIN_VISUAL_SEPARATION_M))) >= 2
            distinguish[i,j] = distinguish[j,i] = distinct
    remaining = set(range(len(WEIGHTS)))
    groups = []
    while remaining:
        component = {min(remaining)}
        while True:
            extension = {j for i in component for j in remaining if not distinguish[i,j]}
            if extension <= component:
                break
            component |= extension
        groups.append(tuple(sorted(component)))
        remaining -= component
    return groups


def simulate_bank(initial, target, d, common_steps):
    """Share all XYZ planar commands up to the first eligible split grid point."""
    steps = len(target)
    co = np.repeat(np.asarray([0. if x is None else x for x in COMMON_OFFSETS]), len(SUFFIX_OFFSETS))
    tail = np.tile(np.asarray([0. if x is None else x for x in SUFFIX_OFFSETS]), len(COMMON_OFFSETS))
    common_hold = np.repeat([x is None for x in COMMON_OFFSETS], len(SUFFIX_OFFSETS))
    tail_hold = np.tile([x is None for x in SUFFIX_OFFSETS], len(COMMON_OFFSETS))
    output = np.empty((CAP, steps, 5))
    output[:, 0] = initial
    for k in range(1, steps):
        previous = output[:, k-1]
        offset = co if k <= common_steps else tail
        hold = common_hold if k <= common_steps else tail_hold
        delta = previous[:, :2]-target[k,:2]
        radius = np.linalg.norm(delta, axis=1, keepdims=True)
        radial = delta/np.maximum(radius,1.e-6)
        radial[radius[:,0]<1.e-6] = (-1.,0.)
        goal = target[k,:2]+2.15*rotate(radial,np.deg2rad(offset))
        speed = bounded(1.10*(goal-previous[:, :2]), d.vmax)
        speed[hold] = 0.
        velocity = previous[:, 2:4]+bounded(speed-previous[:,2:4],d.amax*d.dt)
        output[:, k, :2] = previous[:,:2]+.5*d.dt*(velocity+previous[:,2:4])
        output[:, k, 2:4] = velocity
    track_yaw_batch(output, target[:, :2], d)
    return output


class OnlineWindow:
    def __init__(self, world, config, arm):
        self.w = world
        self.c = config
        self.d = dynamics(config.dt)
        self.conditional = (arm=='window_online')
        self.label = 'V93 online conditional windows' if self.conditional else 'V93 fixed suffix from same Q24 library'
        self.saved = None
        self.frames = deque(maxlen=48)
        self.frames_lock = Lock()

    def observe_frame(self, frame):
        position = frame.get('position_enu_m')
        if frame.get('camera_detected') and position is not None:
            with self.frames_lock:
                self.frames.append((frame['stamp_ns'],frame['available_ns'],np.asarray(position,float)))

    def decide(self, forecast, tick, status, consecutive_misses):
        began = perf_counter()
        release = tick+WAIT_TICKS
        mode = TargetModes.from_estimate(self.w.target)
        prior, note = self.reuse(tick, release, forecast[-1], status)
        if prior is not None:
            return prior, None, dict(note, planning_ms=(perf_counter()-began)*1000., work_units=1)
        steps = min(round(self.c.horizon_s/self.d.dt),round(self.c.episode_s/self.d.dt)-release)
        if steps < 2:
            return None, None, dict(planning_ms=(perf_counter()-began)*1000., work_units=0,
                                    reason='task_grid_ended', incoming_branch=note)
        shared_steps = round(self.c.prefix_s/self.d.dt)+WAIT_TICKS
        clock = (release+np.arange(steps+1))*self.d.dt
        targets = mode.at(clock)
        blocker = self.w.predict(clock)[1][:, 0]
        paths = simulate_bank(forecast[-1], targets[:,0], self.d, shared_steps)
        clearance = self.swept(paths,blocker)
        speed_valid = np.max(np.linalg.norm(paths[:,:,2:4],axis=-1),axis=1) <= max(2.85,np.linalg.norm(forecast[-1,2:4]))+1.e-9
        safe = clearance & speed_valid
        detection = self.w.camera(paths[:,:,None], targets[None], blocker[None,:,None])
        horizon_start = (tick+np.arange(len(forecast)))*self.d.dt
        early_target = mode.at(horizon_start)
        early_blocker = self.w.predict(horizon_start)[1][:,0]
        waiting = self.w.camera(forecast[:,None],early_target,early_blocker[:,None])
        initial = []
        for observed in waiting.T:
            tracking = Tracking(**asdict(status))
            for now, seen in zip(horizon_start[1:], observed[1:], strict=True):
                tracking.update(bool(seen),float(now),self.c)
                if tracking.recovered:
                    tracking = Tracking()
            initial.append(tracking)
        events = evaluate_events(detection,clock,initial,self.c)
        motion = .02*np.linalg.norm(np.diff(paths[:,:,:2],axis=1),axis=-1).sum(axis=1)
        value = 10.*events['failure']+events['loss_seconds']+motion[:,None]
        proposals = []
        for i in range(len(COMMON_OFFSETS)):
            indexes = np.arange(i*len(SUFFIX_OFFSETS),(i+1)*len(SUFFIX_OFFSETS))
            indexes = indexes[safe[indexes]]
            if not len(indexes):
                continue
            fallback = int(indexes[np.argmin(value[indexes]@WEIGHTS)])
            groups = ordered_histories(detection[fallback],targets,1,shared_steps-WAIT_TICKS) if steps>shared_steps else [(0,1,2)]
            if self.conditional and len(groups)>1:
                options = [int(indexes[np.argmin(value[indexes][:,group]@WEIGHTS[list(group)])]) for group in groups]
            else:
                groups, options = [(0,1,2)], [fallback]
            score = sum(float(value[option,list(group)]@WEIGHTS[list(group)])
                        for group,option in zip(groups,options,strict=True))
            proposals.append((score, i, fallback, groups, options))
        if not proposals:
            return None,None,dict(planning_ms=(perf_counter()-began)*1000., work_units=CAP,
                                  reason='no_swept_admissible_candidate', incoming_branch=note)
        score, _, fallback, groups, options = min(proposals)
        branch = None
        if steps>shared_steps:
            branch = dict(initial_release=release, split_tick=release+shared_steps, offset=shared_steps,
                          modes=mode, groups=groups, paths=[paths[i] for i in options], fallback=paths[fallback])
            assert all(np.array_equal(path[:shared_steps+1],paths[fallback,:shared_steps+1]) for path in branch['paths'])
        return paths[fallback],branch,dict(planning_ms=(perf_counter()-began)*1000., work_units=CAP,
                  groups=[list(g) for g in groups], score=score, incoming_branch=note,
                  has_conditional_choice=any(option!=fallback for option in options),
                  candidate_count=int(np.count_nonzero(safe)), operational_split_tick=release+shared_steps)

    def swept(self, paths, blocker):
        margin = self.c.margin+(self.d.amax+self.w.bus_amax)*self.d.dt**2/8
        return safe_segments(paths,blocker,self.w.static,self.w.bus_half,altitude=self.w.altitude,margin=margin)

    def reuse(self, tick, release, initial, status):
        saved, self.saved = self.saved, None
        if saved is None or release != saved['split_tick']:
            return None, dict(reason='no_current_branch_buffer')
        since, now = round(saved['initial_release']*self.d.dt*NS),round(tick*self.d.dt*NS)
        with self.frames_lock:
            delivered = list(self.frames)
        measured = []
        for stamp, available, xyz in reversed(delivered):
            if since <= stamp <= available <= now and (not measured or measured[-1][0]-stamp>=100_000_000):
                measured.append((stamp,xyz))
        frames = [stamp for stamp,_ in measured]
        support, probabilities = None, None
        if self.conditional and len(saved['groups'])>1 and len(frames)>=2:
            expected = saved['modes'].at(np.asarray(frames)/NS)[:, :, :2]
            points = np.asarray([xyz[:2] for _,xyz in measured])
            distances = np.linalg.norm(expected-points[:,None,:],axis=-1)
            logits = np.log(WEIGHTS)-.5*np.sum((distances/MEASUREMENT_SCALE_M)**2,axis=0)
            probabilities = np.exp(logits-max(logits))
            probabilities /= sum(probabilities)
            weights = [sum(probabilities[list(g)]) for g in saved['groups']]
            selected = int(np.argmax(weights))
            if weights[selected] >= SUPPORT_THRESHOLD and np.min(np.max(distances[:,saved['groups'][selected]],axis=0)) <= .30:
                support = selected
        planned = saved['paths'][support] if support is not None else saved['fallback']
        path = replay(planned[saved['offset']:], initial, self.d.dt)
        clock = (release+np.arange(len(path)))*self.d.dt
        blocker = self.w.predict(clock)[1][:,0]
        acceptable = bool(self.swept(path,blocker) and all(interval_dynamics(pair,self.d.dt,self.d)['valid']
                          for pair in zip(path[:-1],path[1:],strict=True)))
        nominal = self.w.predict(clock)[0][:,0]
        sight = self.w.camera(path,nominal,blocker)
        if acceptable and status.lost:
            # Reconsider an inherited continuation that cannot supply a complete observed window.
            end = np.searchsorted(clock,status.deadline+1.e-8,side='right')
            acceptable = any(np.all(sight[i:i+self.c.reid_frames])
                             for i in range(1,max(1,end-self.c.reid_frames+1)))
        note = dict(reason='retained_observed_suffix' if support is not None else 'retained_fixed_suffix',
                    causal_frames_ns=frames, selected_group=support,
                    changed_suffix=not np.array_equal(planned,saved['fallback']),
                    posterior=None if probabilities is None else probabilities.tolist())
        if not acceptable:
            return None,dict(note,reason='retained_path_no_longer_feasible')
        return path,note

    def retain(self, issued, branch, tick, status):
        # Only preserve a branch clock on the originally predicted release grid.
        self.saved = branch if branch and tick==branch['initial_release'] else None
        return self.saved is not None

    def restore_confirmation(self, time_s):
        return None


class Dense:
    label = 'V19 native dense Q24, causal forecast'

    def __init__(self, world, config):
        self.planner = V19Planner(world,config,connector='dense',work_quota=CAP)
        self.d = self.planner.d = dynamics(config.dt)
        self.planner.reset_episode()

    def decide(self, forecast, tick, status, consecutive_misses):
        began = perf_counter()
        planner = self.planner
        planner.w.clear_prediction_cache()
        planner.wait_tracking,_ = predict_wait_tracking(planner.w,planner.c,forecast,tick*self.d.dt,1,status,consecutive_misses)
        try:
            record,info = planner.decide('visibility_100',(tick+WAIT_TICKS)*self.d.dt,forecast[-1],1,status)
            path,branch = nominal_template(record,info,planner.w.weights)
        except (RuntimeError,ValueError) as error:
            return None,None,dict(planning_ms=(perf_counter()-began)*1000.,work_units=0,reason=str(error))
        work = info['candidate_work']['total']
        assert work <= CAP
        return path,branch,dict(planning_ms=(perf_counter()-began)*1000.,work_units=work,
                                fallback=bool(info['fallback']), predicted_failure=info['predicted_failure_probability'])

    def retain(self, issued, branch, tick, status):
        # Match the ordinary V80 warm-start contract, without importing its simulator.
        p = self.planner
        p.memory.reset()
        head = round(p.c.prefix_s/self.d.dt)
        tail = issued[head:]
        if branch is None or len(tail)<2:
            return False
        times = (tick+np.arange(len(issued)))*self.d.dt
        blocker = p.w.predict(times)[1][:,0]
        if not safe_segments(issued,blocker,p.w.static,p.w.bus_half,altitude=p.w.altitude,margin=p.c.margin):
            return False
        if not all(interval_dynamics(pair,self.d.dt,self.d)['valid'] for pair in zip(issued[:-1],issued[1:],strict=True)):
            return False
        p.prime_policy('window_100',dict(creation_t=tick*self.d.dt,start_t=(tick+head)*self.d.dt,
                       end_t=(tick+len(issued)-1)*self.d.dt,root_mask=1,source_deadline=status.deadline,
                       branches=[dict(branch,mask=1,states=tail)]))
        return True

    def restore_confirmation(self, time_s):
        self.planner.restore_confirmation(time_s)


def factory(world, config, arm):
    if arm not in ARMS:
        raise ValueError(f'Unknown V93 method {arm}')
    return Dense(world,config) if arm=='dense_q24' else OnlineWindow(world,config,arm)
