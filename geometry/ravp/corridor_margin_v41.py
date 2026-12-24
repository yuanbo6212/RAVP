"""Find shared traffic corridors with a terminal visibility reserve."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from ravp.corridor_forward_v40 import build_corridor as fallback_bank
from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.moving_corridor_v40 import LinearRows, _layout, wing_row


EPS = 1e-8


def solve_margin(state, clock, cut, target, buses, half, walls, cfg, d, bus_amax,
                 crossings, wing_start, frames, *, directions=24,observe=True):
    """Maximize a common metric reserve using an inscribed dynamic corridor."""
    size = len(clock)
    first = np.arange(size*4).reshape(size,4)
    alternate = np.arange(size*4,(2*size-cut-1)*4).reshape(-1,4)
    second = np.vstack((first[:cut+1],alternate))
    slack = (2*size-cut-1)*4
    equal,limits = LinearRows(slack+1),LinearRows(slack+1)
    angles = (np.arange(directions)+.5)*2*np.pi/directions
    unit = tuple(zip(np.cos(angles),np.sin(angles)))
    scale = np.cos(np.pi/directions)*.999
    dt = d.dt
    for i,value in enumerate(state[:4]):
        equal.add([first[0,i]],[1.],value)
    crossing_up,crossing_down,opposite_pass = crossings
    clearance = cfg.margin+(d.amax+bus_amax)*dt**2/8+.012
    wall,wing = walls
    bw = half[:2]+clearance
    request = cut-round(.3/dt)
    if observe:
        bus_x,bus_y = buses[request,0]
        top = bus_y+half[1]+.002
        tx,ty = target[request,0,:2]
        for crossing_x in (bus_x-half[0],bus_x+half[0]):
            if crossing_x<tx-EPS:
                limits.add(first[request,:2],[ty-top,crossing_x-tx],crossing_x*ty-top*tx)
    for k,row in enumerate((first,second)):
        cross = crossing_up if k==0 else crossing_down
        side = -1. if k==0 else 1.
        before_cross = int(np.searchsorted(clock,cross-EPS,side='right')-1)
        if 0<=before_cross<size-1:
            j = before_cross
            f = (cross-clock[j])/dt
            if EPS<f<1.-EPS:
                centre = (1.-f)*buses[j,0]+f*buses[j+1,0]
                limits.add([row[j,0],row[j+1,0]],[1.-f,f],centre[0]-bw[0])
                limits.add([row[j,1],row[j+1,1]],[side*(1.-f),side*f],side*centre[1]-bw[1])
        for j,node in enumerate(row):
            x,y,vx,vy = node
            if j and (k==0 or j>cut):
                before = row[j-1]
                for axis in (0,1):
                    equal.add([node[axis],before[axis],node[axis+2],before[axis+2]],
                              [1.,-1.,-dt/2,-dt/2],0.)
                for u,v in unit:
                    limits.add([vx,vy],[u,v],d.vmax*scale)
                    limits.add([vx,vy,*before[2:]],[u,v,-u,-v],d.amax*dt*scale*.999)
            limits.add([y],[1.],wall[0,1]-clearance)
            if clock[j]>=wing_start:
                limits.add([y],[-1.],-wing[1,1]-clearance)
            centre = buses[j,0]
            if clock[j]<=cross+EPS:
                limits.add([x],[1.],centre[0]-bw[0])
            if clock[j]>=cross-EPS:
                if j<size-frames:
                    limits.add([y],[side],side*centre[1]-bw[1])
                else:
                    limits.add([y,slack],[side,1.],side*centre[1]-bw[1])
            if j<=cut and k==0:
                opposite = buses[j,1]
                if clock[j]<=opposite_pass+EPS:
                    limits.add([y],[-1.],-opposite[1]-bw[1])
                if clock[j]>=opposite_pass-EPS:
                    limits.add([x],[-1.],-opposite[0]-bw[0])
            if j>=size-frames:
                a,b,c = wing_row(node,target[j,k],walls[k],1 if k==0 else -1)
                # The ray denominator is a camera–target transverse distance.
                # Its corridor upper bound makes slack a conservative x-gap.
                ty = target[j,k,1]
                span = ty-wing[1,1]-clearance if k==0 else wall[0,1]-clearance-ty
                if span<=0.:
                    return None
                limits.add([*a,slack],[*b,span],c-.025)
    objective = np.zeros(slack+1)
    objective[slack] = -1.
    bounds = [(None,None)]*slack+[(0.,.5)]
    ae,be = equal.arrays()
    au,bu = limits.arrays()
    solution = linprog(objective,A_ub=au,b_ub=bu,A_eq=ae,b_eq=be,bounds=bounds,method='highs')
    if not solution.success:
        return None
    return np.asarray([solution.x[first],solution.x[second]]),float(solution.x[slack])


def corridor_geometry(world,state,times,pending,modes,cfg,d):
    layout = _layout(world,state,times,modes,cfg)
    if layout is None:
        return None
    basis,walls,target,new_targets,buses,near = layout
    encoded = np.rint(target[:,modes,:2]/.25)
    differences = np.flatnonzero(np.any(encoded!=encoded[:,:1],axis=(1,2)))
    if not len(differences):
        return None
    wait = len(pending)-1
    cycle = wait+round(cfg.prefix_s/d.dt)
    cut = ((int(differences[0])+wait+cycle-1)//cycle)*cycle
    if cut>=len(times)-cfg.reid_frames or times[cut]<times[-1]-2.7:
        return None
    half = world.bus_half[0,:2] @ abs(basis.T)
    body = np.r_[state[:2]@basis.T,state[2:4]@basis.T]
    dt = d.dt
    envelope = cfg.margin+(d.amax+world.bus_amax)*dt**2/8+.012
    speed = (buses[-1,0,0]-buses[-2,0,0])/dt
    relative_speed = d.vmax-speed
    if relative_speed<.4 or speed<.1:
        return None
    end = times[-cfg.reid_frames]
    end_index = len(times)-cfg.reid_frames
    tx,ty = new_targets[end_index,1,:2]
    left = buses[end_index,0,0]-half[0]-envelope
    below = buses[end_index,0,1]-half[1]-envelope
    edge,far = walls[1,1,1],walls[1,1,0]
    if edge<=ty:
        return None
    x_min = far-(below-edge)*(tx-far)/(edge-ty)
    lower_cross = round((end-(x_min-left)/relative_speed-.2)/dt)*dt
    if not times[cut]<lower_cross<end:
        return None
    other_cross = round((times[0]+.64*(times[cut]-times[0]))/dt)*dt
    elapsed = times-times[0]
    ramp = np.minimum(elapsed,max(0.,(d.vmax-body[2])/d.amax))
    furthest = body[0]+body[2]*ramp+.5*d.amax*ramp**2+d.vmax*(elapsed-ramp)
    approaches = np.flatnonzero(furthest>=walls[1,0,0]-envelope)
    if not len(approaches):
        return None
    return dict(basis=basis,walls=walls,target=target,branch_targets=new_targets,buses=buses,
        near=near,cut=cut,wait=wait,body=body,half=half,
        crossings=(times[cut]-.5,lower_cross,other_cross),
        wing_start=times[max(0,int(approaches[0])-2)])


def materialize(world,state,times,pending,modes,cfg,d,geom,solved,crossings,frames):
    """Turn the corridor solution into one complete row per predicted group."""
    physical,slack = solved
    basis,target,walls = (geom[k] for k in ('basis','target','walls'))
    cut,wait,near = (geom[k] for k in ('cut','wait','near'))
    planar = np.empty((2,len(times),5))
    planar[:,:,:2] = physical[:,:,:2] @ basis
    planar[:,:,2:4] = physical[:,:,2:4] @ basis
    planar[:,0] = state
    average = np.average(target[:,modes,:2],axis=1,weights=world.weights[modes])
    track_yaw_batch(planar,average,d)
    common = np.vstack((pending,planar[0,1:cut-wait+1]))
    ticks = round(times[0]/d.dt)-wait+np.arange(len(common))
    tokens,_,_ = world.observation_tokens(common,ticks*d.dt)
    groups = {}
    for mode in modes:
        groups.setdefault(tokens[mode],[]).append(mode)
    groups = list(groups.values())
    paths,source = [planar[0]],[]
    if len(groups)==1:
        return None
    delta = (target[-1,modes,:2]-target[0,modes,:2]) @ basis.T
    forward = (delta[:,0]>1.) & (abs(delta[:,1])<.25*delta[:,0])
    for group in groups:
        columns = [modes.index(mode) for mode in group]
        end = target[-1,group,:2] @ basis.T
        outward = (end[:,1]<walls[1,0,1]) & (end[:,0]>walls[1,1,0])
        lower = int(np.any(outward & near[columns]) or np.all(forward[columns] & near[columns]))
        path = planar[lower].copy()
        path[:cut+1] = planar[0,:cut+1]
        rays = target[cut:,group,:2]-path[cut:,None,:2]
        direction = rays/np.maximum(1e-12,np.linalg.norm(rays,axis=-1,keepdims=True))
        aim = path[cut:,:2]+direction.mean(axis=1)
        track_yaw_batch(path[None,cut:],aim,d)
        paths.append(path)
        source.append(lower)
    block = dict(rows=list(range(len(paths))),release_step=cut,groups=groups)
    meta = dict(crossings=crossings,wing_start=geom['wing_start'],basis=basis,
                split_state=planar[0,cut],yaw_source_side=source,terminal_frames=frames,
                linear_margin_m=slack)
    return np.asarray(paths),block,meta


def build_corridor(world,state,times,pending,modes,cfg,d):
    """Construct one bank, using the original corridor when the LP has no reserve."""
    geom = corridor_geometry(world,state,times,pending,modes,cfg,d)
    if geom is None:
        return fallback_bank(world,state,times,pending,modes,cfg,d)
    upper,lower,other = geom['crossings']
    # Permit a crossed segment to meet two half-spaces between camera ticks.
    crossings = (upper,lower+.2*d.dt,other)
    solved = solve_margin(geom['body'],times,geom['cut'],geom['branch_targets'],
                          geom['buses'],geom['half'],geom['walls'],cfg,d,world.bus_amax,
                          crossings,geom['wing_start'],cfg.reid_frames)
    if solved is None or solved[1]<=1e-6:
        return fallback_bank(world,state,times,pending,modes,cfg,d)
    bank = materialize(world,state,times,pending,modes,cfg,d,geom,solved,crossings,cfg.reid_frames)
    return bank if bank is not None else fallback_bank(world,state,times,pending,modes,cfg,d)
