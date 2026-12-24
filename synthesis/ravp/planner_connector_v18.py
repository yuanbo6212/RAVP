"""Generate deadline and visibility continuations of the same V17 connector."""
from __future__ import annotations

import math

import numpy as np

from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.planner_connector_v16 import CONNECTOR_BUDGET_MS
from ravp.planner_connector_v17 import Planner as V17Planner
from ravp.planner_v2 import Config, Tracking
from ravp.window_events_v14 import evaluate_events
from ravp.windows_v2 import safe_segments


SUSTAINED_S = 3.0
OBSERVED_CONTINUATION_S = 3.0
NEW_TAIL = 2100
NEW_PREFIX = 210
CONTINUATION_COUNT = 2
METHOD_FLAGS = {
    'dense': (False, False), 'interval_view': (False, False),
    'sustained_only': (True, False), 'deadline_only': (False, True),
    'continuation_full': (True, True),
}
METHODS = tuple(METHOD_FLAGS)
RELATIVE_BANK = ((0., 0.), (-1.8, 0.), (1.8, 0.), (-3.6, 0.), (3.6, 0.),
                 (-1.8, -1.6), (1.8, -1.6), (0., -2.6))
POSITION_TIME = .65
OFFSET_TIME = 1.5

EXPERIMENT_CONTRACT = dict(
    methods={m: dict(sustained=s, deadline=d, local_connector='dense' if m=='dense' else 'interval_view')
             for m, (s, d) in METHOD_FLAGS.items()},
    sustained_s=SUSTAINED_S, observed_continuation_s=OBSERVED_CONTINUATION_S,
    connector_budget_ms=CONNECTOR_BUDGET_MS, outer_budget_ms=100,
    continuation_count=CONTINUATION_COUNT, new_tail_first=NEW_TAIL, new_prefix_first=NEW_PREFIX,
    relative_bank=RELATIVE_BANK, position_time_s=POSITION_TIME, offset_transition_s=OFFSET_TIME,
    trigger='V17 returned witness or recent observed snapshot transition from lost to tracking. Compare all new candidates under the original V14 task score.',
    candidate_geometry='Eight shifted target-relative references and one fixed camera position. Rate-limited velocity tracking and weighted-mean yaw.',
    generation_rank='Same proposal bank in all three continuation arms. Sustained rank uses 3s after confirmation. Deadline rank uses absolute tracking deadlines and task end. V14 final scoring is shared.',
)


def _bounded(vectors, limit):
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors/np.maximum(1., norms/limit)


def continuation_bank(witness, mean, dynamics):
    """Nine dynamically feasible continuations with a shared executed witness."""
    anchor = witness[-1]
    k = len(witness)-1
    lead = mean[min(len(mean)-1, k+round(1./dynamics.dt))]-mean[k]
    size = np.linalg.norm(lead)
    forward = lead/size if size > 1e-8 else np.array([math.cos(anchor[4]), math.sin(anchor[4])])
    side = np.array([-forward[1], forward[0]])
    bank = np.array(RELATIVE_BANK)
    shifts = bank[:, :1]*side+bank[:, 1:]*forward
    follow_offset = anchor[:2]-mean[k]
    dt = dynamics.dt
    u = np.minimum(1., np.arange(len(mean)-k)*dt/OFFSET_TIME)
    blend = u*u*(3.-2.*u)
    references = mean[None, k:]+follow_offset+shifts[:, None]*blend[None, :, None]
    references = np.concatenate((references, np.broadcast_to(anchor[:2], (1,len(u),2))), axis=0)
    paths = np.empty((len(references),len(mean),5))
    paths[:, :k+1] = witness
    for step in range(k+1, len(mean)):
        q = paths[:,step-1,:2]
        v = paths[:,step-1,2:4]
        point, next_point = references[:,step-k-1], references[:,step-k]
        desired = _bounded((next_point-point)/dt+(point-q)/POSITION_TIME, dynamics.vmax*.98)
        velocity = v+_bounded(desired-v, dynamics.amax*.9*dt)
        paths[:,step,:2] = q+.5*dt*(v+velocity)
        paths[:,step,2:4] = velocity
    track_yaw_batch(paths,mean,dynamics,first_new=k+1)
    return paths


def _first_index(mask, count):
    """One-based index into a future sensor sequence, or past its end."""
    if mask.shape[1] == 0:
        return np.full(len(mask), count+1, dtype=int)
    return np.where(np.any(mask,axis=1), np.argmax(mask,axis=1)+1, count+1)


def continuation_features(detected, times, config):
    """Score the same candidate bank with two readings of each visibility trace."""
    future = ~detected[:,1:]
    count = future.shape[1]
    dwell = min(count, round(SUSTAINED_S/config.dt))
    run = np.ones((len(detected), max(0,count-config.loss_frames+1)), dtype=bool)
    for j in range(config.loss_frames):
        run &= future[:,j:j+run.shape[1]]
    first_loss_start = _first_index(run, count)
    begins_during_dwell = first_loss_start+config.loss_frames-1 <= dwell
    sustained = np.column_stack((begins_during_dwell, np.minimum(dwell,future[:,:dwell].sum(axis=1)),
                                 -np.minimum(dwell+1,_first_index(future[:,:dwell],dwell))))

    events = evaluate_events(detected[:,:,None],times,Tracking(),config)
    first_recovered = events['first_recovered_at'][:,0]
    start = times[np.minimum(first_loss_start,count)]
    latest = np.minimum(start+config.recovery_s,config.episode_s)
    still_lost = (first_loss_start<=count)&~np.isfinite(first_recovered)
    # For a re-loss already predicted inside the horizon, prefer recovery
    # with at least 0.5s spare before the nearer deadline. An unresolved
    # event at a truncated horizon is represented by its remaining time.
    time_margin = latest-np.where(np.isfinite(first_recovered),first_recovered,times[-1])
    pressure = np.where(first_loss_start<=count,np.maximum(0.,.5-time_margin),0.)
    tail = min(count,round(1./config.dt))
    terminal_window_misses = future[:,count-tail:].sum(axis=1)
    deadline = np.column_stack((events['deadline_failure'][:,0],events['terminal_unconfirmed'][:,0],
                                still_lost, pressure, terminal_window_misses))
    return sustained, deadline


class Planner(V17Planner):
    def __init__(self,world,cfg=Config(),*,connector,clock=None):
        if connector not in METHODS:
            raise ValueError('Unknown V18 continuation arm')
        super().__init__(world,cfg,connector='dense' if connector=='dense' else 'interval_view',clock=clock)
        self.variant = connector
        self._previously_lost = False
        self._continue_until = -math.inf

    def reset_episode(self):
        super().reset_episode()
        self._previously_lost = False
        self._continue_until = -math.inf

    def decide(self,method,t,state,mask,status):
        use_sustained,use_deadline = METHOD_FLAGS[self.variant]
        if self._previously_lost and not status.lost and not status.failed:
            # V14 resets Tracking only after actual two-frame confirmation.
            self._continue_until = t+OBSERVED_CONTINUATION_S
        self._previously_lost = status.lost
        self._continuation = dict(attempted=False, sustained=use_sustained, deadline=use_deadline,
                                  reason='no_active_continuation' if use_sustained or use_deadline else 'baseline',
                                  observed_until_t=self._continue_until if math.isfinite(self._continue_until) else None,
                                  options=[])
        record,info = super().decide(method,t,state,mask,status)
        info['connector']['local_method'] = self.connector
        info['connector']['method'] = self.variant
        info['connector']['selected'] &= info['connector'].get('witness') is not None
        branches = (info['evaluated_policy'] or {}).get('branches',[])
        tail = branches[0]['tail_id'] if branches else None
        self._continuation['selected_tail'] = tail
        self._continuation['selected'] = info['prefix_id']>=200 and tail is not None and tail>=NEW_TAIL
        self._continuation['retained'] = info['prefix_id']==100 and tail is not None and tail>=NEW_TAIL
        info['continuation'] = self._continuation
        return record,info

    def _prefixes(self,state,t,mask):
        prefixes = super()._prefixes(state,t,mask)
        use_sustained,use_deadline = METHOD_FLAGS[self.variant]
        if not (use_sustained or use_deadline):
            return prefixes
        witness = self._connector_trace.get('witness')
        modes = self._worlds(mask)
        if witness is not None:
            seed = witness['states']
            nominal = self._connector_trace['mode']
            source = 'witness'
        elif t <= self._continue_until+1e-8 and not self._snapshot_status.lost:
            pending = self.wait_tracking
            sound = [m for m in modes if pending is None or
                     (not pending[m].lost and not pending[m].failed and pending[m].misses==0)]
            if not sound:
                return prefixes
            seed = np.asarray(state)[None]
            nominal = min(sound,key=lambda k:(-float(self.w.weights[k]),k))
            source = 'observed_recovery'
        else:
            return prefixes
        started = self.clock()
        step = len(seed)-1
        anchor_t = t+step*self.c.dt
        timeline = t+np.arange(round(self.c.horizon_s/self.c.dt)+1)*self.c.dt
        end = np.searchsorted(timeline,self.c.episode_s+1e-8,side='right')
        if end-step<3:
            self._continuation.update(reason='fewer_than_two_samples_after_witness')
            return prefixes
        target,buses = self.w.predict(timeline)
        mean = np.average(target[:,modes,:2],axis=1,weights=self.w.weights[modes])
        paths = continuation_bank(seed,mean,self.d)
        margin = self.c.margin+(self.d.amax+self.w.bus_amax)*self.c.dt**2/8
        nominal_safe = safe_segments(paths[:,step:],buses[None,step:,nominal],self.w.static,self.w.bus_half,
                                    altitude=self.w.altitude,margin=margin)
        ids = np.flatnonzero(nominal_safe)
        self._continuation.update(attempted=True,reason='ranked_continuations',source=source,anchor_step=step,
                                  anchor_t=anchor_t,task_end_t=self.c.episode_s,
                                  end_t=float(timeline[end-1]),nominal_mode=nominal,nominal_safe_bank_ids=ids.tolist())
        if not len(ids):
            self._continuation.update(elapsed_ms=(self.clock()-started)*1000)
            return prefixes
        post = paths[ids,step:end]
        detected = self.w.camera(post,target[None,step:end,nominal],buses[None,step:end,nominal])
        sustained,deadline = continuation_features(detected,timeline[step:end],self.c)
        distance = np.linalg.norm(np.diff(post[:,:,:2],axis=1),axis=2).sum(axis=1)
        order = sorted(range(len(ids)),key=lambda i:
                       (*(deadline[i,:2] if use_deadline else ()), *(sustained[i] if use_sustained else ()),
                        *(deadline[i,2:] if use_deadline else ()),distance[i],ids[i]))
        prefix_steps = round(self.c.prefix_s/self.c.dt)
        original = [(pid,p) for pid,p in prefixes if pid>=200]
        for i in order[:CONTINUATION_COUNT]:
            bank_id = int(ids[i])
            path = paths[bank_id]
            prefix = path[:prefix_steps+1]
            match = next(((pid,row) for pid,row in original if np.array_equal(prefix,row['states'])),None)
            if match is None:
                row = dict(states=prefix,connector_candidates=[])
                pid = NEW_PREFIX+bank_id
                match = pid,row
                prefixes.append(match)
                original.append(match)
            pid,row = match
            tail_id = NEW_TAIL+bank_id
            row['connector_candidates'].append(dict(tail_id=tail_id,full=path,anchor=path[-1,:2].tolist()))
            self._continuation['options'].append(dict(bank_id=bank_id,tail_id=tail_id,prefix_id=pid,
                sustained_features=sustained[i].tolist(),deadline_features=deadline[i].tolist(),
                distance_m=float(distance[i]),nominal_detection=detected[i],states=path))
        self._continuation['elapsed_ms'] = (self.clock()-started)*1000
        return prefixes
