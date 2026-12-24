"""Necessary terminal reach bounds for a fixed near-vehicle face handover."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import vstack

from ravp.fast_convex_v44 import FixedSplitLP, _matrix
from ravp.moving_corridor_v40 import LinearRows
from ravp.timed_traffic_v42 import NORMALS


_VERTEX_ANGLES = np.arange(24)*2*np.pi/24
_UNIT_VERTICES = np.column_stack((np.cos(_VERTEX_ANGLES),np.sin(_VERTEX_ANGLES)))
_EPS = 1e-6
AXIS_FACETS = (0,5,6,11,12,17,18,23)


def corner_deficit(times, cut, optics, schedules, obstacles, dynamics):
    """Positive values exclude the chosen face schedule and optical sector."""
    centers, halves = obstacles
    vertices = dynamics.vmax*.999*_UNIT_VERTICES
    largest = -np.inf
    for branch, next_face in ((0,3),(1,1)):
        near = schedules[branch,0]
        changes = np.flatnonzero(near[1:] != near[:-1])+1
        if len(changes)!=1 or near[0]!=0 or near[-1]!=next_face:
            continue
        offset = int(changes[0])
        if branch and offset<=2*cut:
            continue
        node,fraction = divmod(offset,2)
        fraction *= .5
        center = (1.-fraction)*centers[node,0]+fraction*centers[node+1,0]
        handover = (1.-fraction)*times[node]+fraction*times[node+1]
        y_sign = 1 if branch else -1
        corner = center-np.array((halves[0,0],y_sign*halves[0,1]))
        ticks, groups = optics[branch]
        for tick, facets in zip(ticks,groups,strict=True):
            if times[tick]<handover or not facets:
                continue
            normals = np.asarray([normal for normal,_ in facets])
            required = np.asarray([bound for _,bound in facets])
            bounded = (normals[:,0]>=0.) & (y_sign*normals[:,1]>=0.)
            if not np.any(bounded):
                continue
            normal,required = normals[bounded],required[bounded]
            projected_speed = np.amax(vertices@normal.T,axis=0)
            available = normal@corner+(times[tick]-handover)*projected_speed
            largest = max(largest,float(np.amax(required-available)))
    return largest


def near_handover_excluded(times, cut, optics, schedules, obstacles, dynamics):
    """Return whether a necessary reach bound proves this candidate infeasible."""
    return (corner_deficit(times,cut,optics,schedules,obstacles,dynamics)>_EPS
            or tail_status(times,cut,optics,schedules,obstacles,dynamics)==2)


class _SparseTail(FixedSplitLP):
    """Reuse the source optical and face compiler with fewer dynamics rows."""

    def __init__(self, n, cut, dynamics, directions):
        main = np.arange(4*n).reshape(-1,4)
        extra = np.arange(4*n,4*(2*n-cut-1)).reshape(-1,4)
        other = np.vstack((main[:cut+1],extra))
        self.rows, self.cut = np.stack((main, other)), cut
        self.size = 4*(2*n-cut-1)+1
        older = np.vstack((main[:-1],other[cut:-1]))
        newer = np.vstack((main[1:],other[cut+1:]))
        position = np.stack((newer[:,:2],older[:,:2],newer[:,2:],older[:,2:]),axis=-1)
        self.equal = _matrix(position.reshape(-1,4),[1.,-1.,-.5*dynamics.dt,-.5*dynamics.dt],self.size)
        self.equal_rhs = np.zeros(self.equal.shape[0])
        angles = (np.asarray(directions)+.5)*2*np.pi/24
        normal = np.column_stack((np.cos(angles),np.sin(angles)))
        velocities = np.vstack((main[:,2:],extra[:,2:]))
        speed = _matrix(np.broadcast_to(velocities[:,None],(len(velocities),len(normal),2)).reshape(-1,2),
                        np.tile(normal,(len(velocities),1)),self.size)
        columns = np.c_[newer[:,2:],older[:,2:]]
        accel = _matrix(np.broadcast_to(columns[:,None],(len(columns),len(normal),4)).reshape(-1,4),
                        np.tile(np.c_[normal,-normal],(len(columns),1)),self.size)
        scale = np.cos(np.pi/24)*.999
        self.kinematic = vstack((speed,accel),format='csr')
        self.kinematic_rhs = np.r_[np.full(speed.shape[0],dynamics.vmax*scale),
                                    np.full(accel.shape[0],dynamics.amax*dynamics.dt*scale*.999)]


def tail_status(times, cut, optics, schedules, obstacles, dynamics, *, directions=AXIS_FACETS,
                near_only=True):
    """Release the pre-preview state and test the remaining shared/branch intervals."""
    first = min(int(min(steps)) for steps,_ in optics if len(steps))
    if first>cut:
        return None
    model = _SparseTail(len(times)-first,cut-first,dynamics,directions)
    local_optics = [(np.asarray(steps)-first,faces) for steps,faces in optics]
    centres,half = obstacles
    retained = slice(0,1) if near_only else slice(None)
    program = model.assemble(local_optics,schedules=schedules[:,retained,2*first:],
                             obstacles=(centres[first:,retained],half[retained]))
    bounds = program.bounds.copy()
    bounds[:-1] += (-_EPS,_EPS)
    bounds[-1] = 0.
    if np.any(bounds[:,0]>bounds[:,1]):
        return 2
    result = linprog(np.zeros(model.size),A_ub=program.limit,b_ub=program.limit_rhs+_EPS,
                     A_eq=program.equal,b_eq=program.equal_rhs,bounds=bounds,method='highs-ds')
    return int(result.status)


def event_status(times, cut, optics, schedules, obstacles, dynamics, *, directions_stride=2):
    """Relax to event-time positions and velocities of the selected fixed corridor.

    Consecutive selected events retain displacement, endpoint acceleration, and
    bounded-integral relations. The event set removes intervening dynamics and
    independent collision rows. Half-step collision positions are chord points,
    so their acceleration error is allowed in the integral constraints.
    """
    centres,half = obstacles
    end = schedules.shape[-1]
    origin = min(int(2*min(steps)) for steps,_ in optics if len(steps))
    times2 = times[0]+.5*dynamics.dt*np.arange(end+1)
    if end != 2*(len(times)-1) or origin>2*cut:
        return None
    changes = np.any(schedules[:,:,1:]!=schedules[:,:,:-1],axis=(0,1))
    collision = np.flatnonzero(changes)+1
    optical_ticks = [2*np.asarray(steps) for steps,_ in optics]
    events = np.unique(np.r_[collision[(collision>=origin)],*optical_ticks,2*cut,end]).astype(int)
    split = int(np.searchsorted(events,2*cut))
    n = len(events)
    main = np.arange(4*n).reshape(n,4)
    other = np.arange(4*n,4*(2*n-split-1)).reshape(-1,4)
    branches = np.stack((main,np.vstack((main[:split+1],other))))
    size = int(branches.max())+1
    lower,upper = np.full(size,-np.inf),np.full(size,np.inf)
    rays = LinearRows(size)
    knot = events//2
    frac = .5*(events%2)
    center = (1-frac[:,None,None])*centres[knot]+frac[:,None,None]*centres[np.minimum(knot+1,len(centres)-1)]
    static = np.arange(len(half))
    for branch,row in enumerate(branches):
        begin = split if branch else 0
        current = events[begin:]
        for endpoint,start,stop in ((-1,2*cut+1 if branch else 1,end+1),(0,0,end)):
            keep = (current>=start)&(current<stop)
            faces = schedules[branch][:,current[keep]+endpoint].T
            axes = faces%2
            signs = NORMALS[faces,axes]
            columns = row[begin:][keep][:,:2][np.arange(keep.sum())[:,None],axes]
            center_at_face = center[begin:][keep][np.arange(keep.sum())[:,None],static,axes]
            offsets = center_at_face+signs*half[static,axes]
            positive = signs>0
            np.maximum.at(lower,columns[positive],offsets[positive]-_EPS)
            np.minimum.at(upper,columns[~positive],offsets[~positive]+_EPS)
        for tick,faces in zip(optical_ticks[branch],optics[branch][1],strict=True):
            at = int(np.searchsorted(events,tick))
            for normal,offset in faces:
                rays.add(row[at,:2],-normal,-offset+_EPS)
    if np.any(lower>upper):
        return 2

    angles = (np.arange(24)+.5)*2*np.pi/24
    normals = np.column_stack((np.cos(angles),np.sin(angles)))[::directions_stride]
    width = len(normals)
    scale = np.cos(np.pi/24)*.999
    speed = dynamics.vmax*scale
    accel = dynamics.amax*scale*.999
    old = np.vstack((main[:-1],branches[1,split:-1]))
    new = np.vstack((main[1:],branches[1,split+1:]))
    periods = np.diff(times2[events])
    duration = np.r_[periods,periods[split:]]
    chord = (events[1:]%2+events[:-1]%2)*dynamics.dt**2/8
    chord = np.r_[chord,chord[split:]]
    velocity = np.vstack((main[:,2:],other[:,2:]))

    def projected_rows(columns, coefficients):
        rows = len(columns)
        expanded = np.broadcast_to(columns[:,None,:],(rows,width,columns.shape[1]))
        coeff = coefficients[:,None,:,None]*normals[None,:,None,:]
        return _matrix(expanded.reshape(rows*width,-1),coeff.reshape(rows*width,-1),size)

    count = len(old)
    one = np.ones(count)
    matrices = [projected_rows(velocity,np.ones((len(velocity),1))),
                projected_rows(np.c_[new[:,:2],old[:,:2]],np.c_[one,-one]),
                projected_rows(np.c_[new[:,2:],old[:,2:]],np.c_[one,-one]),
                projected_rows(np.c_[new[:,:2],old[:,:2],new[:,2:],old[:,2:]],
                               np.c_[one,-one,-duration/2,-duration/2])]
    limits = [np.full(len(velocity),speed),speed*duration,accel*duration,
              accel*(duration**2/4+chord)]
    optics_rows,optics_rhs = rays.arrays()
    answer = linprog(np.zeros(size),A_ub=vstack((*matrices,optics_rows),format='csr'),
                     b_ub=np.r_[np.repeat(np.concatenate(limits),width)+_EPS,optics_rhs],
                     bounds=np.c_[lower,upper],method='highs-ds')
    return int(answer.status)
