"""Finite accelerate-then-coast continuations with nonzero terminal velocity.

No geometry admission is performed here. Every returned trajectory still needs
the caller's full static/dynamic collision and observation evaluation. The
direction/time library is fixed independently of any actual hidden world.
"""
from __future__ import annotations

import math
import numpy as np

ACCELERATION_SECONDS=(1.5,2.)


def _inputs(state,start_t,mask,world,horizon_s,dynamics):
    state=np.asarray(state,dtype=float)
    if state.shape!=(5,) or not np.isfinite(state).all():
        raise ValueError('state must be finite [x,y,vx,vy,yaw]')
    start_t=float(start_t);horizon_s=float(horizon_s);dt=float(dynamics.dt)
    if not math.isfinite(start_t) or not math.isfinite(horizon_s) or horizon_s<=0 or dt<=0:
        raise ValueError('Finite start time and positive horizon/dt required')
    count=int(round(horizon_s/dt))
    if count<1 or not math.isclose(horizon_s/dt,count,rel_tol=0,abs_tol=1e-8):
        raise ValueError('horizon_s must be a positive integer multiple of sensing dt')
    if not isinstance(mask,(int,np.integer)) or mask<=0:
        raise ValueError('mask must be a nonempty integer belief')
    weights=np.asarray(world.weights,dtype=float)
    if weights.ndim!=1 or not np.isfinite(weights).all() or np.any(weights<0) or mask>>len(weights):
        raise ValueError('Invalid scenario weights or belief mask')
    weights=weights*np.array([bool(mask&(1<<k)) for k in range(len(weights))])
    if weights.sum()<=0:raise ValueError('Belief has zero prior mass')
    weights/=weights.sum()
    return state.copy(),start_t,count,dt,weights


def _mean_target(world,times,weights):
    targets,_=world.predict(np.asarray(times,dtype=float))
    targets=np.asarray(targets,dtype=float)
    if targets.shape[:2]!=(len(times),len(weights)) or targets.shape[-1]<2 or not np.isfinite(targets).all():
        raise ValueError('world.predict target array must have shape (time,scenario,xyz)')
    return np.einsum('tkd,k->td',targets[:,:,:2],weights)


def _track_yaw(states,first_new,times,world,weights,dynamics):
    mean=_mean_target(world,times,weights)
    limit=.95*float(dynamics.yaw_rate)*float(dynamics.dt)
    for j in range(first_new,len(states)):
        delta=mean[j]-states[j,:2]
        if np.linalg.norm(delta)<1e-12:
            states[j,4]=states[j-1,4]
        else:
            desired=math.atan2(delta[1],delta[0])
            change=math.atan2(math.sin(desired-states[j-1,4]),math.cos(desired-states[j-1,4]))
            states[j,4]=states[j-1,4]+max(-limit,min(limit,change))


def flow_candidates(state,start_t,mask,world,horizon_s,dynamics):
    """Return feasible coast or 8-direction, 2-duration accelerate/coast paths.

Acceleration is .9*amax. Velocity is affine in each acceleration/coast phase;
its norm is convex, so checking phase endpoints bounds continuous speed. No
speed clipping, terminal stopping or hidden-mode-conditioned controls occur.
"""
    initial,start_t,count,dt,weights=_inputs(state,start_t,mask,world,horizon_s,dynamics)
    if np.linalg.norm(initial[2:4])>float(dynamics.vmax)+1e-10:return []
    times=np.arange(count+1,dtype=float)*dt
    candidates=[(0,'coast',np.zeros(2),0.)]
    for direction in range(8):
        angle=direction*math.pi/4
        acceleration=.9*float(dynamics.amax)*np.array([math.cos(angle),math.sin(angle)])
        for duration_index,duration in enumerate(ACCELERATION_SECONDS):
            steps=int(round(duration/dt))
            if duration<=horizon_s+1e-10 and math.isclose(duration/dt,steps,rel_tol=0,abs_tol=1e-8):
                candidates.append((1+2*direction+duration_index,f'flow_d{direction}_a{duration:g}',acceleration,duration))
    output=[]
    for identity,flow_label,acceleration,accelerating_s in candidates:
        final_v=initial[2:4]+acceleration*accelerating_s
        peak=max(float(np.linalg.norm(initial[2:4])),float(np.linalg.norm(final_v)))
        if peak>float(dynamics.vmax)+1e-10:continue
        accelerated=np.minimum(times,accelerating_s)
        coasting=np.maximum(times-accelerating_s,0.)
        states=np.empty((count+1,5),dtype=float)
        states[:,:2]=(initial[:2]+initial[2:4]*accelerated[:,None]
            +.5*acceleration*accelerated[:,None]**2+final_v*coasting[:,None])
        states[:,2:4]=initial[2:4]+acceleration*accelerated[:,None]
        states[:,4]=initial[4]
        states[0]=initial
        _track_yaw(states,1,start_t+times,world,weights,dynamics)
        mean_acceleration=np.diff(states[:,2:4],axis=0)/dt
        label='coast_only' if identity==0 else 'accelerate_then_coast'
        output.append(dict(states=states,valid=True,dt=dt,duration=count*dt,
            accel=mean_acceleration,anchor=states[-1,:2].tolist(),lastxy=states[-1,:2].tolist(),
            label=label,flow_id=identity,flow_label=flow_label,acceleration_xy=acceleration.tolist(),acceleration_s=accelerating_s,
            max_speed=peak,max_accel=float(np.linalg.norm(acceleration)),
            max_yaw_rate=float(np.max(np.abs(np.diff(states[:,4])))/dt),
            path_m=float(np.linalg.norm(np.diff(states[:,:2],axis=0),axis=1).sum()),
            energy=float(np.sum(mean_acceleration**2)*dt)))
    return output


def extend_coast(states,start_t,mask,world,horizon_s,dynamics):
    """Extend an existing suffix at its true terminal velocity.

Previously stored position/velocity/yaw samples are copied exactly. New
position samples follow p_last+v_last*elapsed; no stationary padding with a
nonzero velocity is allowed. New yaw uses the same fixed-belief prediction.
"""
    original=np.asarray(states,dtype=float)
    if original.ndim!=2 or original.shape[1]!=5 or len(original)<1 or not np.isfinite(original).all():
        raise ValueError('states must be finite shape (time,5)')
    _,start_t,count,dt,weights=_inputs(original[0],start_t,mask,world,horizon_s,dynamics)
    if np.any(np.linalg.norm(original[:,2:4],axis=1)>float(dynamics.vmax)+1e-10):
        raise ValueError('Cannot extend an already overspeed curve')
    wanted=count+1
    if len(original)>=wanted:return original[:wanted].copy()
    output=np.empty((wanted,5),dtype=float);output[:len(original)]=original
    extra=np.arange(1,wanted-len(original)+1,dtype=float)*dt
    output[len(original):,:2]=original[-1,:2]+extra[:,None]*original[-1,2:4]
    output[len(original):,2:4]=original[-1,2:4]
    output[len(original):,4]=original[-1,4]
    _track_yaw(output,len(original),start_t+np.arange(wanted)*dt,world,weights,dynamics)
    return output
