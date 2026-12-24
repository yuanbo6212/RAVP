"""Join a common approach to opposite-side traffic corridors."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.natural_window_bank_v35 import _unit
from ravp.two_window_bank_v38 import _facade


class LinearRows:
    def __init__(self, size):
        self.size = size
        self.row = []
        self.col = []
        self.values = []
        self.limits = []

    def add(self, columns, values, upper):
        self.row.extend([len(self.limits)]*len(columns))
        self.col.extend(columns)
        self.values.extend(values)
        self.limits.append(upper)

    def arrays(self):
        return (coo_matrix((self.values,(self.row,self.col)),
                           shape=(len(self.limits),self.size)).tocsr(),np.asarray(self.limits))


def wing_row(uv, point, wall, face):
    """The center ray crosses the near lateral face beyond the far end."""
    edge = wall[0,1] if face>0 else wall[1,1]
    far = wall[1,0]
    x,y = point[:2]
    return uv[:2],[-abs(edge-y),face*(x-far)],face*(edge*x-far*y)


def solve_sides(state, clock, cut, target, buses, half, walls, cfg, d, bus_amax,
                crossings, wing_start, *, maximize_split=False,relax=False):
    """Solve two sampled corridors with shared position and velocity through cut."""
    steps = len(clock)
    first = np.arange(steps*4).reshape(steps,4)
    alternate = np.arange(steps*4,(2*steps-cut-1)*4).reshape(-1,4)
    second = np.vstack((first[:cut+1],alternate))
    size = (2*steps-cut-1)*4
    equal,limits = LinearRows(size),LinearRows(size)
    angle = np.arange(16)*2*np.pi/16
    unit = tuple(zip(np.cos(angle),np.sin(angle)))
    scale = 1. if relax else np.cos(np.pi/16)*.999
    for i,y in enumerate(state[:4]):
        equal.add([first[0,i]],[1.],y)
    cross_up,cross_down,opposite_pass = crossings
    clearance = cfg.margin+(d.amax+bus_amax)*d.dt**2/8+.012
    wall,wing = walls
    bw = half[:2]+clearance
    for k,row in enumerate((first,second)):
        for j,node in enumerate(row):
            x,y,vx,vy = node
            if j and (k==0 or j>cut):
                before = row[j-1]
                for axis in (0,1):
                    equal.add([node[axis],before[axis],node[axis+2],before[axis+2]],
                              [1.,-1.,-d.dt/2,-d.dt/2],0.)
                for u,v in unit:
                    limits.add([vx,vy],[u,v],d.vmax*scale)
                    limits.add([vx,vy,*before[2:]],[u,v,-u,-v],d.amax*d.dt*scale*.999)
            limits.add([y],[1.],wall[0,1]-clearance)
            if clock[j]>=wing_start:
                limits.add([y],[-1.],-wing[1,1]-clearance)
            centre = buses[j,0]
            cross = cross_up if k==0 else cross_down
            if clock[j]<=cross+1e-8:
                limits.add([x],[1.],centre[0]-bw[0])
            if clock[j]>=cross-1e-8:
                sign = -1. if k==0 else 1.
                limits.add([y],[sign],sign*centre[1]-bw[1])
            if j<=cut and k==0:
                opposite = buses[j,1]
                if clock[j]<=opposite_pass+1e-8:
                    limits.add([y],[-1.],-opposite[1]-bw[1])
                if clock[j]>=opposite_pass-1e-8:
                    limits.add([x],[-1.],-opposite[0]-bw[0])
            if j>=steps-cfg.reid_frames:
                a,b,c = wing_row(node,target[j,k],walls[k],1 if k==0 else -1)
                limits.add(a,b,c-.025)
    objective = np.zeros(size)
    if maximize_split:
        objective[first[cut,0]] = -1.
    else:
        objective[first[-1,0]] = objective[second[-1,0]] = -1.
    ae,be = equal.arrays()
    au,bu = limits.arrays()
    solution = linprog(objective,A_ub=au,b_ub=bu,A_eq=ae,b_eq=be,bounds=(None,None),method='highs')
    return None if not solution.success else np.asarray([solution.x[first],solution.x[second]])


def _layout(world,state,clock,modes,cfg):
    target,bus = world.predict(clock)
    if bus.shape[-2]!=1 or len(world.static)<2:
        return None
    early,_ = world.predict(np.array([0.,.8]))
    road = _unit(np.average(early[1,modes,:2]-early[0,modes,:2],axis=0,weights=world.weights[modes]))
    if np.max(abs(road))<1.-1e-8:
        return None
    forecast = target[:,modes,:2]
    boundary = _facade(world,state,forecast,road,cfg.margin)
    if boundary is None:
        return None
    lateral,edge,exit_,inward = boundary
    basis = np.array([road,-lateral])
    xy = world.static[...,:2] @ basis.T
    lo,hi = xy.min(axis=1),xy.max(axis=1)
    wall = np.flatnonzero(np.isclose(lo[:,1],-edge) & np.isclose(hi[:,0],exit_))
    if not len(wall) or hi[wall[0],1]-lo[wall[0],1]<4.5:
        return None
    aim = forecast @ basis.T
    end = aim[-1]
    outward = np.flatnonzero((end[:,1]<aim[0,0,1]) & ~inward)
    if not len(outward):
        return None
    wing = np.flatnonzero((hi[:,1]<aim[0,0,1]) &
        np.any((lo[:,1,None]>end[outward,1])&(hi[:,0,None]<end[outward,0])&
               (hi[:,0,None]>end[outward,0]-3.),axis=1))
    if not len(wing):
        return None
    w = max(wing,key=lambda i:hi[i,0])
    coords = bus[:,modes,0,:2] @ basis.T
    near = np.isclose(coords[-1,:,0],coords[-1,:,0].max(),atol=1e-8,rtol=0.)
    far = np.isclose(coords[-1,:,0],coords[-1,:,0].min(),atol=1e-8,rtol=0.)
    if not np.any(near & inward) or not np.any(near[outward]) or (near==far).all():
        return None
    wall_indexes = [wall[0],w]
    chosen = [int(np.flatnonzero(near & inward)[0]),int(outward[np.flatnonzero(near[outward])[0]])]
    buses = coords[:,[int(np.flatnonzero(near)[0]),int(np.flatnonzero(far)[0])]]
    return basis,np.stack((lo[wall_indexes],hi[wall_indexes]),axis=1),target,aim[:,chosen],buses,near


def build_corridor(world,state,times,pending,modes,cfg,d):
    """Generate one kinematic bank from predicted layout, independent of actual identity."""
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
    crossings = (times[cut]-.5,lower_cross,other_cross)
    elapsed = times-times[0]
    ramp = np.minimum(elapsed,max(0.,(d.vmax-body[2])/d.amax))
    furthest = body[0]+body[2]*ramp+.5*d.amax*ramp**2+d.vmax*(elapsed-ramp)
    approaches = np.flatnonzero(furthest>=walls[1,0,0]-envelope)
    if not len(approaches):
        return None
    wing_start = times[max(0,int(approaches[0])-2)]
    solved = solve_sides(body,times,cut,new_targets,buses,half,walls,cfg,d,world.bus_amax,crossings,wing_start)
    if solved is None:
        return None

    planar = np.empty((2,len(times),5))
    planar[:,:,:2] = solved[:,:,:2] @ basis
    planar[:,:,2:4] = solved[:,:,2:4] @ basis
    planar[:,0] = state
    average = np.average(target[:,modes,:2],axis=1,weights=world.weights[modes])
    track_yaw_batch(planar,average,d)
    common = np.vstack((pending,planar[0,1:cut-wait+1]))
    ticks = round(times[0]/dt)-wait+np.arange(len(common))
    tokens,_,_ = world.observation_tokens(common,ticks*dt)
    groups = {}
    for mode in modes:
        groups.setdefault(tokens[mode],[]).append(mode)
    groups = list(groups.values())
    paths = [planar[0]]
    paths_from = []
    for group in groups if len(groups)>1 else ():
        terminal = target[-1,group,:2] @ basis.T
        lower = int(np.any((terminal[:,1]<walls[1,0,1]) &
                           (terminal[:,0]>walls[1,1,0]) &
                           near[[modes.index(mode) for mode in group]]))
        path = planar[lower].copy()
        path[:cut+1] = planar[0,:cut+1]
        vectors = target[cut:,group,:2]-path[cut:,None,:2]
        rays = vectors/np.maximum(1e-12,np.linalg.norm(vectors,axis=-1,keepdims=True))
        yaw_aim = path[cut:,:2]+rays.mean(axis=1)
        track_yaw_batch(path[None,cut:],yaw_aim,d)
        paths.append(path)
        paths_from.append(lower)
    indices = list(range(len(paths)))
    block = dict(rows=indices,release_step=cut if len(groups)>1 else None,groups=groups)
    return np.asarray(paths),block,dict(crossings=crossings,wing_start=wing_start,basis=basis,
                                        yaw_source_side=paths_from,split_state=planar[0,cut])
