"""Two-frame physical view connectors with verified bounded-yaw admission.

Proven constant-yaw subintervals admit an analytic five-point view preimage.
Unknown subintervals use a finite, declared acceleration lattice plus original
interior/endpoint proposals. Every returned connection is checked with the
actual shared yaw law, five-point camera, dynamics and continuous clearance.
"""
from __future__ import annotations

from dataclasses import replace
import math
import time

import numpy as np

from ravp.dynamics_v2 import DynamicsConfig
from ravp.window_connector_v15 import (
    ConnectorConfig,_profiles,_witness,_ay_bounds,_proposals,_dense,
)
from ravp.window_preimage_v15 import intersect_intervals,los_intervals_xy
from ravp.window_view_v16 import view_intervals_xy,constant_yaw_at_frames
from ravp.windows_v2 import safe_segments


METHODS=('view_window','dense')
EPS=1e-9
PROOF_SPLIT_DEPTH=2


def _expired(stop_at,clock):
    return stop_at is not None and clock()>=stop_at


def _margin(world,config):
    return config.margin+(config.amax+float(getattr(world,'bus_amax',0.)))*config.dt**2/8


def _sample_interval(lo,hi):
    # Dynamical endpoints may be admissible. Geometry contacts are rejected by
    # the exact final camera, so including endpoints cannot fabricate a hit.
    return sorted({float(lo),float(hi),*_proposals(lo,hi)})


def _view_proposals(state,ax,bounds,times,target,boxes,world,dynamics,config,work,stop_at,clock):
    controls=[]
    sources=[]
    stack=[(bounds[0],bounds[1],0)]
    while stack and not _expired(stop_at,clock):
        lo,hi,depth=stack.pop()
        if lo>=hi:
            continue
        work['yaw_interval_proof_queries']+=1
        yaw=np.asarray(constant_yaw_at_frames(state,ax,(lo,hi),times,target,dynamics),float)
        if yaw.shape!=(len(times),):
            raise ValueError('constant_yaw_at_frames must return one yaw per supplied time')
        if np.isfinite(yaw[-2:]).all():
            work['proven_constant_yaw_intervals']+=1
            current=[(lo,hi)]
            for frame in (-2,-1):
                elapsed=times[frame]
                scale=.5*elapsed**2
                base=state[1]+state[3]*elapsed
                x=state[0]+state[2]*elapsed+scale*ax
                work['view_slice_queries']+=1
                visible=view_intervals_xy(x,world.altitude,target[frame],boxes[frame],
                    (base+scale*lo,base+scale*hi),float(yaw[frame]))
                preimage=[((a-base)/scale,(b-base)/scale) for a,b in visible]
                current=intersect_intervals(current,preimage)
                if not current:
                    break
            for a,b in current:
                for ay in _sample_interval(a,b):
                    controls.append((ax,ay))
                    sources.append(dict(kind='proven_constant_yaw_view_interval',
                        ay_bounds=[a,b],los_subinterval=[lo,hi],yaw_pair=yaw[-2:].tolist()))
        elif depth<PROOF_SPLIT_DEPTH:
            middle=(lo+hi)/2
            stack.append((middle,hi,depth+1))
            stack.append((lo,middle,depth+1))
        else:
            work['unknown_yaw_subintervals']+=1
            radial=math.sqrt(max(0.,config.amax**2-ax**2))
            # The lattice is the same 65-point global ay lattice as dense.
            # It is retained only inside this already LOS-admissible segment.
            lattice=np.linspace(-radial,radial,config.dense_samples)
            choices={*_sample_interval(lo,hi),*(float(v) for v in lattice if lo<=v<=hi)}
            work['finite_unknown_proposals']+=len(choices)
            for ay in sorted(choices):
                controls.append((ax,ay))
                sources.append(dict(kind='finite_unknown_yaw_reference_lattice',
                    ay_bounds=[lo,hi],complete=False))
    return controls,sources


def _admit(state,controls,sources,world,config,dynamics,times,target,buses,work,stop_at,clock):
    """Small atomic batches; only completed exact witnesses may be returned."""
    best=None
    for start in range(0,len(controls),32):
        if _expired(stop_at,clock):
            break
        block=np.asarray(controls[start:start+32],float)
        source=sources[start:start+32]
        states=_profiles(state,block,times,target,dynamics)
        work['proposed_profiles']+=len(block)
        speed=np.linalg.norm(states[:,:,2:4],axis=2).max(axis=1)<=config.vmax+EPS
        acceleration=np.linalg.norm(block,axis=1)<=config.amax+EPS
        pair=world.camera(states[:,-2:],target[None,-2:],buses[None,-2:])
        work['camera_pose_queries']+=pair.size
        ids=np.flatnonzero(pair.all(axis=1)&speed&acceleration)
        if not len(ids):
            continue
        safe=safe_segments(states[ids],buses[None],world.static,world.bus_half,
            altitude=world.altitude,margin=_margin(world,config))
        work['swept_intervals']+=len(ids)*(len(times)-1)
        ids=ids[safe]
        if not len(ids):
            continue
        detected=world.camera(states[ids],target[None],buses[None])
        work['camera_pose_queries']+=detected.size
        possible=detected[:,1:-1]&detected[:,2:]
        witness=_witness(block[ids],states[ids],detected,possible,config,[source[i] for i in ids])
        if witness is not None and (best is None or
            (witness['confirm_step'],witness['effort'],*witness['acceleration'])<
            (best['confirm_step'],best['effort'],*best['acceleration'])):
            best=witness
    return best


def _view_window(state,world,config,dynamics,times,target,buses,work,stop_at,clock):
    boxes=[np.concatenate((world.static,np.stack((b-world.bus_half,b+world.bus_half),axis=1))) for b in buses]
    previous={}
    for step,t in enumerate(times[1:],start=1):
        if _expired(stop_at,clock):
            return None
        controls,sources,current=[],[],{}
        scale=.5*t*t
        base=state[1]+state[3]*t
        for ax in config.ax_grid:
            if _expired(stop_at,clock):
                break
            bounds=_ay_bounds(state,ax,t,config)
            if bounds is None:
                current[ax]=[]
                continue
            lo,hi=bounds
            x=state[0]+state[2]*t+scale*ax
            work['los_slice_queries']+=1
            visible=los_intervals_xy(x,world.altitude,target[step],boxes[step],(base+scale*lo,base+scale*hi))
            current[ax]=[(max(lo,(a-base)/scale),min(hi,(b-base)/scale)) for a,b in visible if a<b]
            if step<2:
                continue
            for interval in intersect_intervals(previous.get(ax,[]),current[ax]):
                proposed,proof=_view_proposals(state,ax,interval,times[:step+1],target[:step+1],
                    boxes[:step+1],world,dynamics,config,work,stop_at,clock)
                controls.extend(proposed)
                sources.extend(proof)
        previous=current
        if not controls:
            continue
        # Same control may occur at a shared partition endpoint; evaluate once.
        unique={}
        for control,source in zip(controls,sources):
            unique.setdefault(tuple(map(float,control)),source)
        controls=list(unique)
        sources=list(unique.values())
        candidate=_admit(state,controls,sources,world,config,dynamics,times[:step+1],
            target[:step+1],buses[:step+1],work,stop_at,clock)
        if candidate is not None:
            return candidate
    return None


def _dense_budgeted(state,world,config,dynamics,times,target,buses,work,stop_at,clock):
    """V15 dense mathematics with budget checks at each temporal batch/frame."""
    controls=np.asarray([(ax,ay) for ax in config.ax_grid for ay in np.linspace(
        -math.sqrt(config.amax**2-ax**2),math.sqrt(config.amax**2-ax**2),config.dense_samples)])
    states=_profiles(state,controls,times,target,dynamics)
    feasible=np.logical_and.accumulate(np.linalg.norm(states[:,:,2:4],axis=2)<=config.vmax+EPS,axis=1)
    work['proposed_profiles']+=len(controls)
    detected=np.zeros((len(controls),len(times)),bool)
    disabled=np.zeros(len(controls),bool)
    for start in range(1,len(times),config.dense_frame_block):
        if _expired(stop_at,clock):
            break
        end=min(start+config.dense_frame_block,len(times))
        active=np.flatnonzero(~disabled&feasible[:,start])
        if not len(active):
            break
        block=world.camera(states[active,start:end],target[None,start:end],buses[None,start:end])
        detected[active,start:end]=block
        work['camera_pose_queries']+=block.size
        for step in range(max(2,start),end):
            if _expired(stop_at,clock):
                return None
            ids=np.flatnonzero(detected[:,step-1]&detected[:,step]&feasible[:,step]&~disabled)
            if not len(ids):
                continue
            safe=safe_segments(states[ids,:step+1],buses[None,:step+1],world.static,world.bus_half,
                altitude=world.altitude,margin=_margin(world,config))
            work['swept_intervals']+=len(ids)*step
            disabled[ids[~safe]]=True
            ids=ids[safe]
            if len(ids):
                initial=world.camera(state[None],target[:1],buses[:1])[0]
                work['camera_pose_queries']+=1
                detected[ids,0]=initial
                return _witness(controls[ids],states[ids,:step+1],detected[ids,:step+1],
                    detected[ids,1:step]&detected[ids,2:step+1],config)
    return None


def solve_connection(world,state,method,config=ConnectorConfig(),*,stop_at=None,clock=time.perf_counter):
    """Synthesize a verified prefix; ``stop_at`` is an absolute caller deadline.

    The caller may shift world forecast time. ``state`` is the current physical
    state and all local forecast timestamps here start at zero.
    """
    if method not in METHODS:
        raise ValueError(f'Unsupported connector {method}')
    started=clock()
    state=np.asarray(state,float)
    if state.shape!=(5,) or not np.isfinite(state).all() or np.linalg.norm(state[2:4])>config.vmax+EPS:
        raise ValueError('Require a finite state inside the speed bound')
    work=dict(camera_pose_queries=0,swept_intervals=0,proposed_profiles=0,los_slice_queries=0,
        yaw_interval_proof_queries=0,proven_constant_yaw_intervals=0,unknown_yaw_subintervals=0,
        finite_unknown_proposals=0,view_slice_queries=0)
    witness=None
    if not _expired(stop_at,clock):
        # A configurable non-grid deadline must never grant a later sensor.
        ticks=max(0,int(math.floor(config.deadline_s/config.dt+1e-9)))
        times=np.arange(ticks+1)*config.dt
        targets,centres=world.predict(times)
        target,buses=np.asarray(targets)[:,0],np.asarray(centres)[:,0]
        dynamics=DynamicsConfig(config.dt,config.vmax,config.amax,config.yaw_rate)
        if method=='view_window':
            witness=_view_window(state,world,config,dynamics,times,target,buses,work,stop_at,clock)
        elif stop_at is None:
            # Frozen unbudgeted dense with identical dynamic-obstacle inflation.
            adjusted=replace(config,margin=config.margin+float(getattr(world,'bus_amax',0.))*config.dt**2/8)
            witness=_dense(state,world,adjusted,dynamics,times,target,buses,config.dense_samples,work)
        else:
            witness=_dense_budgeted(state,world,config,dynamics,times,target,buses,work,stop_at,clock)
    arrival=None if witness is None else witness['confirm_step']*config.dt
    ended=clock()
    exhausted=stop_at is not None and ended>=stop_at
    return dict(method=method,hit_by_deadline=arrival is not None and arrival<=config.deadline_s+EPS,
        first_confirmation_s=arrival,elapsed_ms=(ended-started)*1000,work=work,witness=witness,
        safety_margin_m=_margin(world,config),
        stop_reason='verified_witness' if witness is not None else ('budget_exhausted' if exhausted else 'finite_search_exhausted'),
        budget_overrun_ms=0. if stop_at is None else max(0.,(ended-stop_at)*1000),
        proof_scope='Analytic view preimages only on proven constant-yaw subintervals; remaining yaw dependence uses a finite reference lattice and exact admission.')
