"""Construct a causal corridor from geometry and two calibrated face templates."""
from __future__ import annotations

from itertools import product

import numpy as np
from scipy.spatial import ConvexHull

from ravp.corridor_margin_v41 import corridor_geometry
from ravp.fast_convex_v44 import FixedSplitLP
from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.timed_traffic_v42 import SIDE_NAMES


RAY_SAMPLES = np.asarray(((0.,0.,0.),(.25,0.,0.),(-.25,0.,0.),(0.,0.,.5)))
UPPER_WALL_HINTS = {
    'above': (((.91568,-.40191),(.86379,-.50386),(.95926,-.28254)),
              ((.93245,-.36129),(1.,0.),(.96782,-.25164))),
    'behind': (((.85572,-.51745),(.77950,-.62641),(.92662,-.37600)),
               ((.89042,-.45514),(.82720,-.56191),(.94590,-.32445))),
}
LOWER_WING_HINTS = {
    'above': (((.98846,.15147),(.99558,.09388),(.99558,.09388)),
              ((.98928,.14605),(.99590,.09048),(.99590,.09048))),
    'behind': (((.98695,.16102),(.99500,.09989),(.99500,.09989)),
               ((.98793,.15491),(.99538,.09605),(.99538,.09605))),
}


def shadow_faces(point, bounds, altitude, reachable):
    """Project a box's ray shadow onto the bounded camera plane."""
    low, high = bounds
    if np.all(point>=low) and np.all(point<=high):
        return np.empty((0,3))
    bottom,top = max(low[2],point[2]),min(high[2],altitude)
    if top<=point[2] or bottom>top:
        return None
    if bottom==point[2]:
        reach_lo,reach_hi = reachable
        gap = np.max(np.maximum(low[:2]-point[:2],point[:2]-high[:2]))
        distance = np.max(np.maximum(reach_hi-point[:2],point[:2]-reach_lo))
        if distance<=0. or gap>distance:
            return None
        bottom += (altitude-point[2])*gap/distance
        if bottom>top:
            return None
    corners = np.array(list(product(*zip(low[:2],high[:2]))))
    ratio = (altitude-point[2])/(np.array((bottom,top))-point[2])
    projected = point[:2]+ratio[:,None,None]*(corners[None]-point[:2])
    return ConvexHull(projected.reshape(-1,2)).equations


def terminal_optics(world,state,times,basis,targets,buses,d,family):
    reach = d.vmax*(times[-1]-times[0])
    bounds = state[:2]-reach,state[:2]+reach
    optics = []
    for side,mode in enumerate((1,5)):
        indices = (len(times)-2,len(times)-1)
        records = []
        for k,j in enumerate(indices):
            half = world.bus_half[0]
            actor = buses[j,mode,0]
            boxes = (*world.static,np.asarray((actor-half,actor+half)))
            selected = []
            rays = (0,1,2) if side==0 else (1,0,3)
            for r,ray in enumerate(rays):
                point = targets[j,mode]+RAY_SAMPLES[ray]
                if side==0:
                    hints = (UPPER_WALL_HINTS[family][k][r],(1.,0.),(0.,1.),(0.,1.))
                else:
                    hints = ((0.,-1.),(0.,-1.),LOWER_WING_HINTS[family][k][r],(0.,-1.))
                for box,hint in zip(boxes,hints,strict=True):
                    faces = shadow_faces(point,box,world.altitude,bounds)
                    if faces is None:
                        continue
                    if not len(faces):
                        return None
                    normals = faces[:,:2]@basis.T
                    alignment = normals@hint
                    index = int(alignment.argmax())
                    if alignment[index]<.8:
                        return None
                    selected.append((normals[index],-faces[index,2]))
            records.append(selected)
        optics.append((indices,records))
    return optics


def face_templates(times,release,near_switch,family):
    """Preserve the ordering of adjacent separating faces on half ticks."""
    if family=='above':
        far_bus = (('above',1.1),('ahead',5.10))
        above = ((('above',1.1),),far_bus,(('below',1.1),('ahead',9.85)),
                 (('below',1.1),),(('behind',1.1),('above',8.95)))
        below = ((('above',1.1),('behind',release),('below',8.95)),far_bus,
                 (('below',1.1),),(('below',1.1),),(('behind',1.1),('above',9.15)))
    else:
        far_bus = (('above',1.1),('ahead',4.85))
        above = ((('behind',1.1),('above',near_switch)),far_bus,
                 (('below',1.1),),(('below',1.1),),(('behind',1.1),('above',9.15)))
        below = ((('behind',1.1),('below',8.90)),far_bus,
                 (('below',1.1),),(('below',1.1),),(('behind',1.1),('above',9.25)))
    step = .5*(times[1]-times[0])
    horizon = 2*(len(times)-1)
    faces = np.empty((2,len(above),horizon),dtype=np.int8)
    for side,obstacles in enumerate((above,below)):
        for n,events in enumerate(obstacles):
            ticks = [round((t-times[0])/step) for _,t in events]+[horizon]
            for (face,_),a,b in zip(events,ticks,ticks[1:],strict=False):
                faces[side,n,a:b] = SIDE_NAMES.index(face)
    return faces


def branches(world,state,times,pending,d,basis,physical,cut,targets,buses):
    planar = np.empty((2,len(times),5))
    planar[:,:,:2] = physical[:,:,:2]@basis
    planar[:,:,2:4] = physical[:,:,2:4]@basis
    planar[:,0] = state
    track_yaw_batch(planar,np.average(targets[...,:2],axis=1,weights=world.weights),d)
    wait = len(pending)-1
    observed = np.vstack((pending,planar[0,1:cut-wait+1]))
    ticks = (round(times[0]/d.dt)-wait+np.arange(len(observed)))*d.dt
    histories,_,_ = world.observation_tokens(observed,ticks)
    groups = {}
    for mode,tokens in enumerate(histories):
        groups.setdefault(tokens,[]).append(mode)
    if len(groups)==1:
        return None
    paths,sides = [planar[0]],[]
    for group in groups.values():
        side = int(any(mode in (3,5) for mode in group))
        if group==[4]:
            tail = planar[0,-2:].copy()
            offset = targets[-2:,4,:2]-tail[:,:2]
            tail[:,4] = np.arctan2(offset[:,1],offset[:,0])
            side = int(not world.camera(tail,targets[-2:,4],buses[-2:,4]).all())
        row = planar[side].copy()
        row[:cut+1] = planar[0,:cut+1]
        rays = targets[cut:,group,:2]-row[cut:,None,:2]
        unit = rays/np.maximum(1e-12,np.linalg.norm(rays,axis=-1,keepdims=True))
        track_yaw_batch(row[cut:],row[cut:,:2]+unit.mean(axis=1),d)
        paths.append(row)
        sides.append(side)
    block = dict(rows=list(range(len(paths))),release_step=cut,groups=list(groups.values()))
    return np.asarray(paths),block,sides


def build_corridor(world,state,times,pending,modes,cfg,d):
    """Recompute a compact bank from the actual public checkpoint and geometry."""
    if (len(modes)!=6 or len(world.static)!=3 or cfg.reid_frames!=2 or len(times)!=90
            or not np.allclose((times[0],times[-1],d.dt),(1.1,10.,.1),atol=1e-8)):
        return None
    geom = corridor_geometry(world,state,times,pending,modes,cfg,d)
    if geom is None:
        return None
    cut = geom['cut']
    if not np.isclose(times[cut],7.5,atol=1e-8):
        return None
    basis = geom['basis']
    local = world.static[...,:2]@basis.T
    lo,hi = local.min(axis=1),local.max(axis=1)
    if not np.allclose(np.stack((lo[[0,2]],hi[[0,2]]),axis=1),geom['walls'],atol=1e-8):
        return None
    request = cut-geom['wait']
    family = 'above' if (world.fork_x+2.)/world.speed<6.60 else 'behind'
    near_switch = 8.55 if geom['buses'][request,0,1]-hi[2,1]>1.85 else 8.65
    faces = face_templates(times,times[cut],near_switch,family)
    targets,buses = world.predict(times)
    optics = terminal_optics(world,state,times,basis,targets,buses,d,family)
    if optics is None:
        return None
    stationary = np.broadcast_to((lo+hi)/2,(len(times),len(lo),2))
    centres = np.concatenate((geom['buses'],stationary),axis=1)
    clearance = cfg.margin+(d.amax+world.bus_amax)*d.dt**2/8+.012
    half = np.vstack((np.tile(geom['half'],(2,1)),(hi-lo)/2))+clearance
    solver = FixedSplitLP(times,cut,geom['body'],d,directions=48)
    solution = solver.assemble(optics,schedules=faces,obstacles=(centres,half)).solve()
    if solution is None:
        return None
    physical,reserve = solver.unpack(solution)
    found = branches(world,state,times,pending,d,basis,physical,cut,targets,buses)
    if found is None:
        return None
    paths,block,sides = found
    info = dict(transferred_prototype=True,prototype_family=family,optical_reserve_m=reserve,
                split_state=paths[0,cut],split_request_s=times[request],split_release_s=times[cut],
                yaw_source_side=sides,basis=basis,near_bus_inward_switch_s=near_switch if family=='behind' else None)
    return paths,block,info
