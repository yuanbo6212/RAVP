"""Geometry-derived shared-approach banks for timed observation windows."""
from __future__ import annotations

from itertools import product

import numpy as np
from scipy.spatial import ConvexHull

from ravp.corridor_margin_v41 import corridor_geometry
from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.reachable_split_v43 import NORMALS, SplitLP, forward_box
from ravp.windows_v2 import _TARGET_POINTS, collision_free


SUPPORT = list(range(6))


def terminal_nodes(world, timestamps, geom, mode, side, d, width, compact=False):
    """Find two-frame camera windows in an axis-reachable terminal grid."""
    basis = geom['basis']
    lo,hi = forward_box(geom['body'],timestamps[-1]-timestamps[0],d.vmax,d.amax)
    views, cars = world.predict(timestamps[-2:])
    centre = cars[-1,mode,0,:2]@basis.T
    box = geom['half']
    wall,wing = geom['walls']
    xmin = min(wall[1,0],wing[1,0])-1.4
    x = np.arange(max(xmin,lo[0]),hi[0]+1e-9,.16)
    choose_y = centre[1]+(1-2*side)*(box[1]+.37)
    low,high = ((choose_y,choose_y+1.3) if side==0 else (wing[1,1]+.38,choose_y))
    if low>high or not len(x):
        return np.empty((0,4))
    y = np.unique(np.r_[np.linspace(low,high,int(np.ceil((high-low)/.13))+1),choose_y])
    desired_y = choose_y if side==0 else .55*(low+high)
    if compact:
        y = y[abs(y-desired_y)<.56]
    velocities = ((2.35,1.24),(2.65,1.18),(2.86,.80),(2.65,1.43)) if side==0 else (
        (2.81,-.60),(2.9,0.),(2.81,.55),(2.62,-.20))
    terminal = np.array([(a,b,*velocity) for a,b,velocity in product(x,y,velocities)])
    accepted = np.full(len(terminal),True)
    for j,t in enumerate(timestamps[-2:]):
        camera = (terminal[:,:2]-(timestamps[-1]-t)*terminal[:,2:])@basis
        delta = views[j,mode,:2]-camera
        yaw = np.arctan2(delta[:,1],delta[:,0])
        pose = np.c_[camera,np.zeros_like(camera),yaw]
        seen = world.camera(pose,views[j,mode],cars[j,mode])
        safe = collision_free(pose,world.static,cars[j,mode],world.bus_half,
                              altitude=world.altitude,margin=.354)
        accepted &= seen & safe
    terminal = terminal[accepted]
    if not len(terminal):
        return terminal
    desired_x = wall[1,0]+.05 if side==0 else wing[1,0]+.06
    merit = .75*abs(terminal[:,0]-desired_x)+.30*abs(terminal[:,1]-desired_y)+.03*(d.vmax-terminal[:,2])
    picked = []
    for i in np.argsort(merit,kind='stable'):
        row = terminal[i]
        if all(np.linalg.norm(row[:2]-t[:2])>.17 for t in picked):
            picked.append(row)
        if len(picked)>=width:
            break
    return np.asarray(picked)


def hermite(start,end,times):
    """Position and velocity guide with the requested endpoint values."""
    duration = times[-1]-times[0]
    u = ((times-times[0])/duration)[:,None]
    a = 2.*(start[:2]-end[:2])+duration*(start[2:]+end[2:])
    b = 3.*(end[:2]-start[:2])-duration*(2.*start[2:]+end[2:])
    c = duration*start[2:]
    xy = start[:2]+u*(c+u*(b+u*a))
    speed = (c+u*(2.*b+3.*u*a))/duration
    return np.c_[xy,speed]


def geometry_guide(root,terminals,times,cut,d,lateral_offset,longitudinal_offset):
    """A shared accelerate/cruise guide followed by two terminal waypoint guides."""
    duration = times[cut]-times[0]
    tail = times[-1]-times[cut]
    cap = min(d.vmax-.09,np.mean(terminals[:,2]))
    target_x = terminals[:,0].mean()-cap*tail+longitudinal_offset
    target_y = terminals[:,1].mean()+lateral_offset
    end = np.array((target_x,target_y,cap,0.0))
    common = hermite(root,end,times[:cut+1])
    # Signed side transitions are sensitive to progress while acceleration builds.
    tau = times[:cut+1]-times[0]
    reach = lambda v: root[0]+root[2]*np.minimum(tau,(v-root[2])/d.amax)+.5*d.amax*np.minimum(tau,(v-root[2])/d.amax)**2+v*np.maximum(0.,tau-(v-root[2])/d.amax)
    lo,hi = max(0.,root[2]),d.vmax
    for _ in range(16):
        middle = .5*(lo+hi)
        if reach(middle)[-1]<target_x:
            lo=middle
        else:
            hi=middle
    # The guide is projected by the LP; its velocity is only an initialization hint.
    common[:,0] = reach(.5*(lo+hi))
    common[-1,:2]=end[:2]
    return np.asarray([np.vstack((common,hermite(end,p,times[cut:])[1:])) for p in terminals])


def proposal_order(nodes,limit,prioritize,hint):
    entries = []
    offsets = ((0.,0.),(-.6,0.),(.55,0.),(0.,-.40),(0.,.45),(.55,.35),(-.6,.35))
    earlier = {(0,0,0):0.,(1,0,0):.01,(0,1,1):.02} if prioritize else {}
    if hint is not None:
        earlier[hint] = -.01
    for i,j,k in product(range(len(nodes[0])),range(len(nodes[1])),range(len(offsets))):
        entries.append((earlier.get((i,j,k),i+1.1*j+.8*k),i,j,k))
    for _,i,j,k in sorted(entries)[:limit]:
        yield np.asarray((nodes[0][i],nodes[1][j])),offsets[k],(i,j,k)


def shadow_facets(point, box, altitude, lo, hi):
    """Project the ray-blocking set into a bounded fixed-altitude camera plane."""
    lower, upper = np.asarray(box)
    if np.all(point >= lower) and np.all(point <= upper):
        return np.empty((0,3))
    bottom, top = max(lower[2],point[2]), min(upper[2],altitude)
    if top <= point[2] or bottom > top:
        return None
    if bottom == point[2]:
        gap = np.max(np.maximum(lower[:2]-point[:2],point[:2]-upper[:2]))
        distance = np.max(np.maximum(hi-point[:2],point[:2]-lo))
        if distance <= 0. or gap > distance:
            return None
        bottom = point[2]+(altitude-point[2])*gap/distance
        if bottom > top:
            return None
    vertices = np.array(list(product(*zip(lower[:2],upper[:2]))))
    depth = (altitude-point[2])/(np.array([bottom,top])-point[2])
    projected = point[:2]+depth[:,None,None]*(vertices[None]-point[:2])
    return ConvexHull(projected.reshape(-1,2)).equations


class OpticalCache:
    """Reuse the same pose-independent shadow hulls for all endpoint proposals."""

    def __init__(self,times,world,basis,state,d,modes):
        self.window = np.arange(len(times)-2,len(times))
        self.basis = basis
        reach = d.vmax*(times[-1]-times[0])
        lo,hi = state[:2]-reach,state[:2]+reach
        half = world.bus_half[0]
        targets,traffic = world.predict(times[self.window])
        self.program = []
        for mode in modes:
            frames = []
            for frame in range(len(self.window)):
                bus = traffic[frame,mode,0]
                boxes = (*world.static,np.asarray((bus-half,bus+half)))
                rays = []
                for point in targets[frame,mode]+_TARGET_POINTS:
                    shadows = [shadow_facets(point,box,world.altitude,lo,hi) for box in boxes]
                    if any(s is not None and len(s)==0 for s in shadows):
                        rays.append(None)
                    else:
                        rays.append([s for s in shadows if s is not None])
                frames.append(rays)
            self.program.append(frames)

    def select(self,witness):
        selected = []
        for row,frames in zip(witness,self.program,strict=True):
            by_frame = []
            for j,rays in zip(self.window,frames,strict=True):
                admissible = []
                for idx,ray in enumerate(rays):
                    if ray is None:
                        continue
                    facets = []
                    margin = np.inf
                    for shadow in ray:
                        distances = shadow[:,:2]@row[j,:2]+shadow[:,2]
                        k = int(distances.argmax())
                        facets.append((shadow[k,:2]@self.basis.T,-shadow[k,2]))
                        margin = min(margin,float(distances[k]))
                    admissible.append((margin if facets else 1.,idx,facets))
                best = sorted(admissible,key=lambda ray:(-ray[0],ray[1]))[:3]
                if len(best)<3 or best[-1][0]<-1e-6:
                    return None
                by_frame.append([face for _,_,faces in best for face in faces])
            selected.append((self.window,by_frame))
        return selected


def batch_faces(witness,cut,obstacles,penalty,divisions):
    centres,half = obstacles
    delta = witness[:,:,:2][:,None]-centres.transpose(1,0,2)[None]
    count = delta.shape[-2]
    nodes = np.empty((*delta.shape[:-2],divisions*(count-1)+1,2))
    nodes[:,:,::divisions] = delta
    for i in range(1,divisions):
        ratio = i/divisions
        nodes[:,:,i::divisions] = (1.-ratio)*delta[:,:,:-1]+ratio*delta[:,:,1:]
    position = nodes@NORMALS.T-half[:,[0,1,0,1]][None,:,None]
    edge = np.minimum(position[:,:,:-1],position[:,:,1:])
    cost = (np.maximum(-edge,0.)+.01*np.maximum(.05-edge,0.)).reshape(-1,edge.shape[-2],4)
    transitions = np.full((4,4),penalty)
    np.fill_diagonal(transitions,0.)
    transitions[np.arange(4),(np.arange(4)+2)%4] = np.inf
    parent = np.empty(cost.shape,dtype=np.int8)
    score = cost[:,0]
    for j in range(1,cost.shape[1]):
        choices = score[:,:,None]+transitions
        parent[:,j] = choices.argmin(axis=1)
        score = choices.min(axis=1)+cost[:,j]
    selections = np.empty(cost.shape[:-1],dtype=np.int8)
    tracks = np.arange(len(selections))
    selections[:,-1] = score.argmin(axis=1)
    for j in range(selections.shape[1]-1,0,-1):
        selections[:,j-1] = parent[tracks,j,selections[:,j]]
    out = selections.reshape(edge.shape[:-1])
    out[1,:,:divisions*cut] = out[0,:,:divisions*cut]
    return out


def geometry_priority(geom,cfg):
    bus_y = geom['buses'][-1,0,1]
    available = geom['walls'][0,0,1]-bus_y-geom['half'][1]-2*cfg.margin
    if available < 0.:
        return (1,0,0)
    if geom['crossings'][1]<=cfg.episode_s-1.15:
        return (0,1,1)
    return (0,0,0)


def moving_support(world,geom,times,cfg,d):
    static = world.static[(world.static[:,0,2]<=world.altitude)&(world.altitude<=world.static[:,1,2])]
    corners = static[...,:2]@geom['basis'].T
    lo,hi = corners.min(axis=1),corners.max(axis=1)
    static_centres = np.broadcast_to(.5*(lo+hi),(len(times),len(lo),2))
    halves = np.vstack((np.tile(geom['half'],(2,1)),.5*(hi-lo)))
    guard = cfg.margin+(d.amax+world.bus_amax)*d.dt**2/8+.002
    return np.concatenate((geom['buses'],static_centres),axis=1),halves+guard


def optical_modes(world,times,geom):
    target,buses = world.predict(np.asarray([times[-1]]))
    near = buses[0,:,0,:2]@geom['basis'][0]
    supported = np.flatnonzero(np.isclose(near,near.max(),rtol=0.,atol=1.e-8))
    lateral = target[0,supported,:2]@geom['basis'][1]
    return int(supported[lateral.argmax()]),int(supported[lateral.argmin()])


def geometric_witness(world,state,times,pending,cfg,d,*,compact=False,divisions=2):
    """Return the first geometry-ranked face schedule and exact optical constraints."""
    geom = corridor_geometry(world,state,times,pending,SUPPORT,cfg,d)
    if geom is None:
        return None
    cut,basis,root = geom['cut'],geom['basis'],geom['body']
    modes = optical_modes(world,times,geom)
    terminals = [terminal_nodes(world,times,geom,m,k,d,5,compact) for k,m in enumerate(modes)]
    if any(len(rows)==0 for rows in terminals):
        return None
    terminal,offset,rank = next(proposal_order(terminals,1,False,geometry_priority(geom,cfg)))
    guide = geometry_guide(root,terminal,times,cut,d,*offset)
    original = np.concatenate((guide[:,:,:2]@basis,guide[:,:,2:4]@basis),axis=-1)
    optics = OpticalCache(times,world,basis,state,d,modes).select(original)
    if optics is None:
        return None
    obstacles = moving_support(world,geom,times,cfg,d)
    faces = batch_faces(guide,cut,obstacles,.07,divisions)
    return dict(cut=cut,basis=basis,body=root,faces=faces,obstacles=obstacles,
                optics=optics,guide=guide,rank=rank)


def compact_bank(physical,basis,world,state,times,pending,cut,d):
    target,bus = world.predict(times)
    paths = np.empty((2,len(times),5))
    paths[:,:,:2] = physical[:,:,:2]@basis
    paths[:,:,2:4] = physical[:,:,2:4]@basis
    paths[:,0] = state
    track_yaw_batch(paths,np.average(target[:,:,:2],axis=1,weights=world.weights),d)
    wait = len(pending)-1
    past = np.vstack((pending,paths[0,1:cut-wait+1]))
    ticks = (round(times[0]/d.dt)-wait+np.arange(len(past)))*d.dt
    observations,_,_ = world.observation_tokens(past,ticks)
    partition = {}
    for mode in SUPPORT:
        partition.setdefault(observations[mode],[]).append(mode)
    groups = list(partition.values())
    road_target = target[:,:,:2]@basis.T
    ahead = bus[-1,:,0,:2]@basis[0]
    near = np.isclose(ahead,ahead.max())
    lower = near & (road_target[-1,:,1]<=road_target[0,:,1]+1e-8)
    rows = [paths[0]]
    for group in groups:
        path = paths[int(lower[group].any())].copy()
        path[:cut+1] = paths[0,:cut+1]
        rays = target[cut:,group,:2]-path[cut:,None,:2]
        aim = rays/np.maximum(1e-12,np.linalg.norm(rays,axis=-1,keepdims=True))
        track_yaw_batch(path[None,cut:],path[cut:,:2]+aim.mean(axis=1),d)
        rows.append(path)
    return np.asarray(rows),dict(groups=groups,release_step=cut,rows=list(range(len(rows))))


def build_corridor(world,state,times,pending,modes,cfg,d,*,solver=None):
    """Generate up to seven physical rows from current forecasts for native admission."""
    if list(modes)!=SUPPORT:
        return None
    proposal = geometric_witness(world,state,times,pending,cfg,d,compact=True)
    if proposal is None:
        return None
    cut = proposal['cut']
    if solver is None:
        method = SplitLP(times,cut,proposal['body'],d,directions=24)
        result = method.solve(proposal['optics'],schedules=proposal['faces'],obstacles=proposal['obstacles'])
    else:
        result = solver(proposal,times,cfg,d)
    if result is None:
        return None
    physical,reserve = result
    basis = proposal['basis']
    paths,block = compact_bank(physical,basis,world,state,times,pending,cut,d)
    if len(paths)<3:
        return None
    assert len(paths)<=7
    meta = dict(geometry_derived=True,basis=basis,split_state=paths[0,cut],optical_slack_m=reserve,
                proposal_rank=proposal['rank'],raw_step_s=.5*d.dt)
    return paths,block,meta


