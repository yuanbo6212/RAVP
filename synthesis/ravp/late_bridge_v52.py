"""Reconnect a late, known release state to a certified shared command."""
from __future__ import annotations

from dataclasses import asdict

import numpy as np

from ravp.execution_schedule_v13 import interval_dynamics
from ravp.execution_window_v14 import predict_wait_tracking
from ravp.fast_convex_v44 import FixedSplitLP
from ravp.fast_witness_v44 import batch_faces
from ravp.planner_natural_window_v35 import task_risk
from ravp.windows_v2 import safe_segments


def smooth_correction(nominal, release, dt):
    """Apply a compact cubic state correction that vanishes at the join."""
    delta = np.asarray(release)-nominal[0]
    steps = len(nominal)-1
    duration = steps*dt
    u = np.linspace(0.,1.,steps+1)[:,None]
    position = (2*u**3-3*u**2+1)*delta[:2]+duration*(u**3-2*u**2+u)*delta[2:4]
    velocity = (6*u*u-6*u)*delta[:2]/duration+(3*u*u-4*u+1)*delta[2:4]
    corrected = nominal.copy()
    corrected[:,:2] += position
    corrected[:,2:4] += velocity
    corrected[:,4:5] += (1-u)*delta[4]
    corrected[0],corrected[-1] = release,nominal[-1]
    return corrected


def _physical_bridge(world,path,times,modes,cfg,d):
    _,buses = world.predict(times)
    collision_margin = cfg.margin+(d.amax+world.bus_amax)*d.dt**2/8
    robust = safe_segments(path[None],buses[:,modes].transpose(1,0,2,3),
                           world.static,world.bus_half,altitude=world.altitude,margin=collision_margin)
    return bool(robust.all()) and all(interval_dynamics(path[i:i+2],d.dt,d)["valid"]
                                     for i in range(len(path)-1))


def _projected_bridge(world,nominal,release,times,modes,cfg,d):
    """Solve a short bridge in the nominal route's prescribed collision corridor."""
    _,vehicles = world.predict(times)
    building = world.static[(world.static[:,0,2]<=world.altitude)&(world.altitude<=world.static[:,1,2])]
    lower,upper = building[:,0,:2],building[:,1,:2]
    centres = np.concatenate((vehicles[:,modes,0,:2],
                             np.broadcast_to(.5*(lower+upper),(len(times),len(lower),2))),axis=1)
    vehicle_half = np.asarray(world.bus_half[0,:2])
    collision_margin = cfg.margin+(d.amax+world.bus_amax)*d.dt**2/8+.002
    half = np.concatenate((np.broadcast_to(vehicle_half,(len(modes),2)),.5*(upper-lower)))+collision_margin
    cut = len(times)-1
    warm = np.stack((nominal[:,:4],nominal[:,:4]))
    faces = batch_faces(warm,cut,(centres,half),.07,2)
    model = FixedSplitLP(times,cut,release[:4],d,directions=24)
    programme = model.assemble([([],[]),([],[])],schedules=faces,obstacles=(centres,half))
    keys = model.rows[0,-1]
    limits = programme.bounds[keys]
    required = nominal[-1,:4]
    if np.any(required<limits[:,0]-1e-9) or np.any(required>limits[:,1]+1e-9):
        return None
    programme.bounds[keys] = required[:,None]
    solution = programme.solve()
    if solution is None:
        return None
    paths,_ = model.unpack(solution)
    heading = smooth_correction(nominal,release,d.dt)[:,4]
    result = np.c_[paths[0],heading]
    result[0],result[-1] = release,nominal[-1]
    return result


def repair(planner, contract, requested_t, late_pending, mask, tracking, raw_misses, reserved, quota):
    """Return a shortened first command and causally revalidated bank."""
    d,cfg,world = planner.d,planner.c,planner.w
    dt = d.dt
    origin = contract["origin"]
    offset = round(requested_t/dt)+len(late_pending)-1-origin
    compensated_ticks = round(cfg.prefix_s/dt)-offset
    root = contract["root"]
    relative_cut = contract["cut"]-offset
    modes = [int(m) for m in planner._worlds(mask)]
    assignments = contract["rows"]
    roots = sorted({int(assignments[m]) for m in modes})
    diagnostics = dict(prefix_charge=0,row_charge=0,trials=[],late_steps=offset)
    if offset<=0 or compensated_ticks<1 or relative_cut<=reserved or quota<=len(roots):
        return None,dict(diagnostics,result="outside_bridge_domain")
    nominal = contract["bank"][root,offset:]
    templates = [int(round(t/dt)) for t in (3.6,4.)]
    bridge,join = None,None
    for steps in templates[:quota-len(roots)]:
        if steps>=relative_cut-reserved:
            continue
        clocks = (origin+offset+np.arange(steps+1))*dt
        release = late_pending[-1]
        old = nominal[:steps+1]
        candidate = _projected_bridge(world,old,release,clocks,modes,cfg,d)
        diagnostics["prefix_charge"] += 1
        feasible = candidate is not None and _physical_bridge(world,candidate,clocks,modes,cfg,d)
        diagnostics["trials"].append(dict(method="projected",join_s=clocks[-1],locally_feasible=feasible))
        if feasible:
            bridge,join = candidate,steps
            break
    if bridge is None:
        return None,dict(diagnostics,result="no_kinematic_bridge")

    repaired = contract["bank"][:,offset:].copy()
    repaired[:,:join+1] = bridge
    clock = (origin+offset+np.arange(repaired.shape[1]))*dt
    # The common command before the request is observable; pending frames after it are excluded.
    plan_frames = relative_cut-reserved
    poses = np.vstack((late_pending,repaired[root,1:plan_frames+1]))
    observations,_,_ = world.observation_tokens(
        poses,(round(requested_t/dt)+np.arange(len(poses)))*dt)
    groups = {}
    for mode in modes:
        groups.setdefault(observations[mode],[]).append(mode)
    groups = list(groups.values())
    if any(len({assignments[m] for m in group})>1 for group in groups):
        return None,dict(diagnostics,result="changed_assignment_support",observed_groups=groups)

    forecast,_ = predict_wait_tracking(world,cfg,late_pending,requested_t,mask,tracking,raw_misses)
    old = planner.wait_tracking
    planner.wait_tracking = forecast
    try:
        safe,_,profiles = planner._check_early(repaired[roots],clock,modes)
    finally:
        planner.wait_tracking = old
    diagnostics["row_charge"] = len(roots)
    passes = all(safe[roots.index(assignments[m]),i] and not task_risk(profiles[roots.index(assignments[m])][i])
                 for i,m in enumerate(modes))
    if not passes:
        return None,dict(diagnostics,result="native_task_rejected",observed_groups=groups)
    common = repaired[root,:reserved+compensated_ticks+1]
    new = dict(contract,origin=origin+offset,cut=relative_cut,bank=repaired)
    return (common,new),dict(diagnostics,result="certified",joined_s=clock[join],
        observed_groups=groups,checked_rows=roots,planned_mode_tracking=[asdict(t) for t in forecast],
        preserved_split_s=clock[relative_cut],template_end_s=clock[reserved+compensated_ticks])
