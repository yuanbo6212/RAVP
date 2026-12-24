"""Generate an early displacement toward projected observation windows."""
from __future__ import annotations

import math
import time

import numpy as np

from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.planner_connector_v18 import _bounded
from ravp.planner_recovery_resume_v19 import Planner as V19Planner
from ravp.planner_v2 import Config
from ravp.planner_window_v14 import Planner as TimedPlanner
from ravp.visibility_reachability_v20 import unavoidable_blind_run
from ravp.window_connector_v15 import ConnectorConfig, _ay_bounds
from ravp.window_preimage_v15 import los_intervals_xy
from ravp.windows_v2 import safe_segments


METHOD = 'anticipatory_view'
WORK_QUOTA = 24
BANK_SIZE = 9
PREFIX_FIRST = 230
TAIL_FIRST = 2300
LOOKAHEAD_S = 3.
VIEW_FRAMES = 5
AX_SAMPLES = 13
EXPERIMENT_CONTRACT = dict(
    method=METHOD,work_quota=WORK_QUOTA,nominal_bank_charge=BANK_SIZE,
    lookahead_s=LOOKAHEAD_S,window_samples=VIEW_FRAMES,ax_samples=AX_SAMPLES,
    prefix_first=PREFIX_FIRST,tail_first=TAIL_FIRST,
    trigger='After observed recovery, the current issued remainder predicts three successive misses in an active, clear-at-release mode.',
    generator='Intersect lateral acceleration and speed bounds with five-point unobstructed ray preimages across the threatened sensor frames. Rank accelerated shifts, then exactly check a bounded coast/brake bank.',
    blind_run_screen='A singleton belief may prove an unavoidable three-blind-frame run by enclosing all reachable camera positions. Such requests retain V18 continuation search.',
    budget='At a threat use one nine-unit bank in place of the V18 continuation bank. Issued-remainder observation preview and LOS interval calculations are proxy geometry. V14 exact scoring uses the remaining shared units.',
    score='Original V14 task score on all active modes; exact nominal preselection prioritizes avoiding a new three-miss run.',
)


def loss_start(visible, count):
    """Index of the first sample in a full miss run after the release sample."""
    misses = np.logical_not(visible[1:])
    if len(misses)<count:
        return None
    runs = np.lib.stride_tricks.sliding_window_view(misses,count).all(axis=1)
    starts = np.flatnonzero(runs)
    return int(starts[0])+1 if len(starts) else None


def shifted_paths(state, controls, steps, mean, dynamics):
    """Accelerate to a common window boundary, then coast or brake."""
    controls = np.asarray(controls,float)
    steps = int(steps)
    dt = dynamics.dt
    paths = np.empty((len(controls),len(mean),5))
    paths[:,0] = state
    for j in range(1,len(mean)):
        v = paths[:,j-1,2:4]
        if j<=steps:
            new = v+dt*controls[:,:2]
        else:
            brake = _bounded(-v,.9*dynamics.amax*dt)
            new = v+np.where(controls[:,2,None]>0,brake,0.)
        paths[:,j,:2] = paths[:,j-1,:2]+.5*dt*(v+new)
        paths[:,j,2:4] = new
    track_yaw_batch(paths,mean,dynamics)
    return paths


def projected_controls(state,intervals,first,last,target,buses,world,dynamics):
    """Return diverse accelerations using exact per-frame LOS preimages."""
    config = ConnectorConfig(dt=dynamics.dt,vmax=dynamics.vmax,amax=dynamics.amax*.98,yaw_rate=dynamics.yaw_rate)
    duration = intervals[last]
    cells = []
    boxes = {j:np.concatenate((world.static,np.stack((buses[j]-world.bus_half,buses[j]+world.bus_half),axis=1)))
             for j in range(first,last+1)}
    for ax in np.linspace(-config.amax,config.amax,AX_SAMPLES+2)[1:-1]:
        bound = _ay_bounds(state,ax,duration,config)
        if bound is None:
            continue
        low,high = bound
        cuts = {low,high}
        frames = []
        for j in range(first,last+1):
            tau = intervals[j]
            f = .5*tau*tau
            q = state[:2]+tau*state[2:4]+[f*ax,0.]
            ys = los_intervals_xy(q[0],world.altitude,target[j],boxes[j],(q[1]+f*low,q[1]+f*high))
            views = [(max(low,(a-q[1])/f),min(high,(b-q[1])/f)) for a,b in ys]
            views = [(a,b) for a,b in views if b>a]
            cuts.update(x for values in views for x in values)
            frames.append(views)
        cuts = sorted(cuts)
        for a,b in zip(cuts,cuts[1:]):
            if b-a<1e-8:
                continue
            mid = .5*(a+b)
            seen = [any(lo<mid<hi for lo,hi in frame) for frame in frames]
            if not any(seen):
                continue
            risk = loss_start(np.array([True,*seen]),3)
            key = (risk is not None,-sum(seen),-sum(seen[:3]),ax*ax+mid*mid,-(b-a),float(ax),mid)
            cells.append((key,float(ax),mid))
    ordered = sorted(cells)
    # Best geometric cell per direction first, then remaining strong cells.
    leaders,others = [],[]
    seen_bins = set()
    for row in ordered:
        _,ax,ay = row
        direction = int(round(math.atan2(ay,ax)/(math.pi/4)))%8
        (leaders if direction not in seen_bins else others).append(row)
        seen_bins.add(direction)
    unique = []
    for _,ax,ay in leaders+others:
        if any(abs(ax-x)<1e-9 and abs(ay-y)<1e-9 for x,y in unique):
            continue
        unique.append((ax,ay))
        if len(unique)>=BANK_SIZE:
            break
    # Put at least one coast/brake pair into the bank when a geometric cell exists.
    bank = [(ax,ay,1) for ax,ay in unique[:BANK_SIZE-2]]
    bank.extend((ax,ay,0) for ax,ay in unique[:BANK_SIZE-len(bank)])
    return bank


class Planner(V19Planner):
    def __init__(self,world,cfg=Config(),*,connector,work_quota=WORK_QUOTA,clock=time.perf_counter):
        if connector!=METHOD:
            raise ValueError('Use the frozen V19 planner for reference methods')
        super().__init__(world,cfg,connector='continuation_full',work_quota=work_quota,clock=clock)

    def decide(self,method,t,state,mask,status):
        self._anticipation = dict(preview=False,attempted=False,reason='outside_post_confirmation',options=[])
        record,info = super().decide(method,t,state,mask,status)
        branches = (info['evaluated_policy'] or {}).get('branches',[])
        tail = branches[0]['tail_id'] if branches else None
        self._anticipation.update(selected=info['prefix_id']>=PREFIX_FIRST and tail is not None and tail>=TAIL_FIRST,
                                  retained=info['prefix_id']==100 and tail is not None and tail>=TAIL_FIRST,selected_tail=tail)
        info['connector']['method'] = METHOD
        info['anticipation'] = self._anticipation
        return record,info

    def _prefixes(self,state,t,mask):
        modes = self._worlds(mask)
        tracking = [self.wait_tracking[k] if self.wait_tracking is not None else self._snapshot_status for k in modes]
        if (t>self._continue_until+1e-8 or self._snapshot_status.lost or
                any(s.lost or s.failed or s.misses for s in tracking)):
            return super()._prefixes(state,t,mask)
        t_rel = np.arange(round(self.c.horizon_s/self.c.dt)+1)*self.c.dt
        times = t+t_rel
        horizon = min(len(times)-1,round(LOOKAHEAD_S/self.c.dt),math.floor((self.c.episode_s-t)/self.c.dt+1e-8))
        if horizon<self.c.loss_frames:
            return super()._prefixes(state,t,mask)
        started = self.clock()
        target,buses = self.w.predict(times)
        mean = np.average(target[:,modes,:2],axis=1,weights=self.w.weights[modes])
        seed = self.memory.select(t,state,mask)
        reference = (self._padded_states(seed['states'],t,mask) if seed is not None else
                     shifted_paths(state,[(0.,0.,0)],0,mean,self.d)[0])
        detections = self.w.camera(reference[:horizon+1,None],target[:horizon+1,modes],buses[:horizon+1,modes])
        threats = [(index,k) for col,k in enumerate(modes)
                   if (index:=loss_start(detections[:,col],self.c.loss_frames)) is not None and detections[0,col]]
        self._anticipation.update(preview=True,reference='issued_seed' if seed is not None else 'coast',
                                  preview_frame_count=horizon+1,reason='reference_no_near_loss')
        if not threats:
            return super()._prefixes(state,t,mask)
        first,nominal = min(threats,key=lambda row:(row[0],-self.w.weights[row[1]],row[1]))
        last = min(horizon,first+VIEW_FRAMES-1)
        self._anticipation.update(threat_mode=nominal,first_miss_t=times[first],probe_end_t=times[last],
                                  reference_detection=detections[:,modes.index(nominal)])
        blind = (unavoidable_blind_run(state,times[:horizon+1],target[:horizon+1,nominal],buses[:horizon+1,nominal],
                                      self.w,self.d.amax,self.c.loss_frames) if len(modes)==1 else [])
        if blind:
            self._anticipation.update(reason='certified_blind_run',blind_run=blind,elapsed_ms=(self.clock()-started)*1000)
            return super()._prefixes(state,t,mask)
        controls = projected_controls(state,t_rel,first,last,target[:,nominal],buses[:,nominal],self.w,self.d)
        self._anticipation.update(reason='no_projected_window' if not controls else 'screened_maneuver_bank',
                                  controls=controls)
        if not controls:
            return super()._prefixes(state,t,mask)

        # The new bank substitutes for the nominal V18 bank in the charged work
        # ledger. No already lost-mode connector can be active at this call.
        self._continuation.update(attempted=True,reason='anticipatory_bank_instead_of_v18',source=METHOD,
                                  observed_until_t=self._continue_until)
        self._anticipation['attempted'] = True
        paths = shifted_paths(state,controls,last,mean,self.d)
        margin = self.c.margin+(self.d.amax+self.w.bus_amax)*self.c.dt**2/8
        safe = safe_segments(paths,buses[None,:,nominal],self.w.static,self.w.bus_half,
                             altitude=self.w.altitude,margin=margin)
        ids = np.flatnonzero(safe)
        end = np.searchsorted(times,self.c.episode_s+1e-8,side='right')
        head = round(self.c.prefix_s/self.c.dt)
        prefixes = list(TimedPlanner._prefixes(self,state,t,mask))
        self._anticipation['nominal_safe_ids'] = ids.tolist()
        if len(ids):
            observed = self.w.camera(paths[ids,:end],target[None,:end,nominal],buses[None,:end,nominal])
            loss = [loss_start(row,self.c.loss_frames) for row in observed]
            order = sorted(range(len(ids)),key=lambda i:(loss[i] is not None,not observed[i,-1],
                np.count_nonzero(~observed[i]),-(loss[i] or 0),float(np.linalg.norm(controls[ids[i]][:2])),ids[i]))
            for i in order[:2]:
                j = int(ids[i]); path = paths[j]
                pid,tail = PREFIX_FIRST+j,TAIL_FIRST+j
                prefixes.append((pid,dict(states=path[:head+1],connector_candidates=[dict(
                    tail_id=tail,full=path,anchor=path[last,:2].tolist())])))
                self._anticipation['options'].append(dict(bank_id=j,prefix_id=pid,tail_id=tail,
                    states=path,nominal_detection=observed[i],predicted_loss_first_index=loss[i]))
        self._anticipation['elapsed_ms'] = (self.clock()-started)*1000
        return prefixes
