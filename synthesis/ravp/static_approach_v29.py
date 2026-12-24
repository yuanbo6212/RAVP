"""Geometry-relative, observation-conditioned approach to a static corner."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ravp.bridged_windows_v27 import staged_paths
from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.joint_trunk_v24 import first_status
from ravp.window_margin_v28 import gate_spec
from ravp.windows_v2 import safe_segments


@dataclass(frozen=True)
class StaticApproach:
    preferred: int
    longitudinal: int
    route: np.ndarray
    normal: np.ndarray
    phase_end_steps: tuple[int, ...]
    child_request_step: int
    child_release_step: int


def static_approach(world, state, times, support, target, buses, config, dynamics):
    """Find a corridor beside a long facade with a three-direction target fork."""
    support = list(support)
    if len(support) != 3:
        return None
    shape = gate_spec(world, state, times, support, target, buses,
                      margin=config.margin, vmax=dynamics.vmax)
    if shape is None:
        return None
    _, preferred, route, normal, _, _ = shape
    if not all(np.array_equal(buses[:,m], buses[:,preferred]) for m in support):
        return None
    if not (0.15*dynamics.vmax <= state[2:4]@route <= .65*dynamics.vmax and state[2:4]@normal > 0.):
        return None
    sideways = (target[-1,support,:2]-target[0,support,:2])@normal
    longitudinal = support[int(np.argmin(abs(sideways)))]
    dt = dynamics.dt
    commit = round(config.prefix_s/dt)
    waiting = round(.3/dt)
    cycle = commit+waiting
    turns = np.flatnonzero(abs(np.diff(target[:,preferred,:2]@normal)) > .03)
    if not len(turns):
        return None
    request_steps = np.arange(commit, len(times), cycle)
    possible = request_steps[request_steps >= turns[0]+1]
    if not len(possible):
        return None
    first_request = int(possible[0])
    third_phase = cycle+commit
    child_request = first_request+cycle
    child_release = child_request+waiting
    if first_request-third_phase < 2*cycle or child_release+2 >= len(times):
        return None
    return StaticApproach(preferred, longitudinal, route, normal,
        (commit, cycle, third_phase, first_request, child_release), child_request, child_release)


def static_approach_prefix(state, approach, aim, dynamics):
    """Exact constant-acceleration phases until the child transaction releases."""
    route,normal = approach.route,approach.normal
    scale = .9*dynamics.amax
    towards = (route+normal)/np.sqrt(2.)
    away = (route-normal)/np.sqrt(2.)
    accelerations = scale*np.stack((towards,-towards,route,-towards,away))
    states = np.repeat(np.asarray(state,float)[None], approach.child_release_step+1, axis=0)
    start = 0
    for last, acceleration in zip(approach.phase_end_steps,accelerations):
        elapsed = np.arange(1,last-start+1)*dynamics.dt
        states[start+1:last+1,:2] = (states[start,:2]+elapsed[:,None]*states[start,2:4]
                                   +.5*elapsed[:,None]**2*acceleration)
        states[start+1:last+1,2:4] = states[start,2:4]+elapsed[:,None]*acceleration
        start = last
    if np.max(np.linalg.norm(states[:,2:4],axis=1)) > dynamics.vmax+1e-8:
        return None
    track_yaw_batch(states[None], aim[:len(states)], dynamics)
    return states


def _camera_outcome(world, path, times, modes, target, bus, initial, config):
    seen = world.camera(path[:,None],target[:,modes],bus[:,modes])
    end = int(np.searchsorted(times,config.episode_s+1e-8,side='right'))
    return seen, {m:first_status(seen[:end,j],times[:end],initial[m],config) for j,m in enumerate(modes)}


def _incumbent_delayed(incumbent, incumbent_detections, times, support, straight, world, target, buses, initial, config):
    delay_threshold = min(.65*config.recovery_s, 3*(config.prefix_s+.3)+.3)
    if incumbent_detections is not None:
        seen = np.asarray(incumbent_detections,bool)
        end = int(np.searchsorted(times,config.episode_s+1e-8,side='right'))
        ref = first_status(seen[:end,support.index(straight)],times[:end],initial[straight],config)
    else:
        count = min(len(incumbent),len(times))
        if count < 2:
            return False, None
        _,outcomes = _camera_outcome(world,incumbent[:count],times[:count],[straight],target[:count],buses[:count],initial,config)
        ref = outcomes[straight]
    return bool(ref['episodes'] and (ref['failed'] or ref['terminal_unconfirmed'] or ref['first_delay'] >= delay_threshold)), ref


def static_handoff(world, state, release_t, support, pending, initial, config, dynamics, *,
                   incumbent=None, incumbent_detections=None, budget=4, first_limits=None):
    """Evaluate one shared trajectory and its feasible observed continuations.

    ``pending`` is the already committed request-to-release state sequence.
    ``initial`` maps mode IDs to Tracking objects at release. An incumbent
    trajectory or equivalent horizon-aligned detections supplies the trigger.
    Optional ``first_limits`` maps supported modes to absolute window times
    obtained from the caller's current forecasts. All branches must preserve
    terminal visibility, avoid repeated loss and satisfy continuous margins.
    """
    support = list(support)
    if budget < 1+len(support) or (incumbent is None and incumbent_detections is None):
        return dict(charge=0,reason='budget_or_missing_incumbent')
    dt = dynamics.dt
    times = release_t+np.arange(round(max(config.horizon_s,config.episode_s-release_t)/dt)+1)*dt
    target,buses = world.predict(times)
    shape = static_approach(world,state,times,support,target,buses,config,dynamics)
    if shape is None:
        return dict(charge=0,reason='irrelevant_geometry')
    threatened,ref = _incumbent_delayed(incumbent,incumbent_detections,times,support,shape.longitudinal,
                                         world,target,buses,initial,config)
    if not threatened:
        return dict(charge=0,reason='incumbent_first_confirmation_viable',incumbent=ref)
    waiting = round(.3/dt)
    pending = np.asarray(pending,float)
    if pending.shape != (waiting+1,5) or not np.allclose(pending[-1],state,rtol=0,atol=1e-8):
        return dict(charge=0,reason='inconsistent_pending_control')
    weights = world.weights[support]
    aim = np.average(target[:,support,:2],axis=1,weights=weights)
    trunk = static_approach_prefix(state,shape,aim,dynamics)
    if trunk is None:
        return dict(charge=1,reason='trunk_speed_limit')
    observed = np.vstack((pending[1:],trunk[1:shape.child_request_step+1]))
    measured_times = release_t-(waiting-1)*dt+np.arange(len(observed))*dt
    histories, _, _ = world.observation_tokens(observed,measured_times)
    groups = {}
    for mode in support:
        groups.setdefault(histories[mode],[]).append(mode)
    if len(groups)<2:
        return dict(charge=1,reason='unresolved_snapshot')
    offset = shape.child_release_step
    child_times = times[offset]+np.arange(round(max(config.horizon_s,times[-1]-times[offset])/dt)+1)*dt
    future_target,future_bus = world.predict(child_times)
    charge = 1
    values, paths, children, detections = {}, {}, [], np.empty((len(times),len(support)),dtype=bool)
    margin = config.margin+(dynamics.amax+world.bus_amax)*dt**2/8
    for members in groups.values():
        point = np.average(future_target[:,members,:2],axis=1,weights=world.weights[members])
        if shape.preferred in members:
            desired = shape.route-.45*shape.normal
            desired *= .75*dynamics.vmax/np.linalg.norm(desired)
            suffix = staged_paths(trunk[-1],point,dynamics,[round(2./dt)],[[desired,np.zeros(2)]])[0]
        else:
            suffix = staged_paths(trunk[-1],point,dynamics,[],[[[0.,0.]]])[0]
        charge += 1
        path = np.vstack((trunk[:-1],suffix))
        complete_bus = np.concatenate((buses[:offset],future_bus),axis=0)
        safe = safe_segments(path[None],complete_bus[:,members].transpose(1,0,2,3),world.static,
                             world.bus_half,altitude=world.altitude,margin=margin).all()
        if not safe:
            return dict(charge=charge,reason='swept_collision',modes=members)
        measurement, outcomes = _camera_outcome(world,path[:len(times)],times,members,target,buses,initial,config)
        for col,mode in enumerate(members):
            outcome = outcomes[mode]
            if (outcome['failed'] or outcome['terminal_unconfirmed'] or outcome['episodes']>1
                    or outcome['first'] is not None and outcome['first']>(first_limits or {}).get(mode,np.inf)+1e-8):
                return dict(charge=charge,reason='first_or_continuity_requirement',modes=members,outcomes=outcomes)
            values[mode] = outcome
            paths[mode] = path[:len(times)]
            detections[:,support.index(mode)] = measurement[:,col]
        children.append(dict(modes=members,mask=sum(1<<m for m in members),states=suffix,
            request_t=float(times[shape.child_request_step]),release_t=float(times[offset]),
            request_step=shape.child_request_step,release_step=offset))
    completion = values[shape.longitudinal]
    if completion['first_delay'] >= ref['first_delay']-1e-8 and not ref['terminal_unconfirmed'] and not ref['failed']:
        return dict(charge=charge,reason='no_first_confirmation_gain',incumbent=ref,outcomes=values)
    return dict(charge=charge, selected=True, reason='viable_observation_tree', approach=shape, incumbent=ref,
                prefix=trunk, outcome=values, paths=paths, children=children, detections=detections)
