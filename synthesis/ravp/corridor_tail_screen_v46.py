"""Certify corridor infeasibility using only necessary post-split constraints."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, vstack

from ravp.moving_corridor_v40 import LinearRows, wing_row


EPS = 1e-8
RELAX = 1e-7


def row_matrix(columns, data, count):
    rows = np.broadcast_to(np.arange(len(columns))[:,None],columns.shape)
    return coo_matrix((np.broadcast_to(data,columns.shape).ravel(),
                       (rows.ravel(),columns.ravel())),shape=(len(columns),count)).tocsr()


def tail_rows(ticks, directions, orientation, d):
    # Both continuations share the position and velocity of the fork node.
    row = np.arange((2*ticks-1)*4).reshape(-1,4)
    branches = np.stack((row[:ticks],np.vstack((row[:1],row[ticks:]))))
    older = branches[:,:-1,:].reshape(-1,4)
    newer = branches[:,1:,:].reshape(-1,4)
    columns = np.stack((newer[:,:2],older[:,:2],newer[:,2:],older[:,2:]),axis=-1)
    equal = row_matrix(columns.reshape(-1,4),[1.,-1.,-d.dt/2,-d.dt/2],row.size)
    angles = (np.arange(directions)+orientation)*2*np.pi/directions
    units = np.column_stack((np.cos(angles),np.sin(angles)))
    speed_columns = np.broadcast_to(row[:,None,2:],(len(row),directions,2))
    speed = row_matrix(speed_columns.reshape(-1,2),np.tile(units,(len(row),1)),row.size)
    acc_columns = np.concatenate((np.broadcast_to(newer[:,None,2:],(len(newer),directions,2)),
                                  np.broadcast_to(older[:,None,2:],(len(older),directions,2))),axis=-1)
    acceleration = row_matrix(acc_columns.reshape(-1,4),
                              np.tile(np.column_stack((units,-units)),(len(newer),1)),row.size)
    scale = np.cos(np.pi/directions)*.999
    limit = np.r_[np.full(speed.shape[0],d.vmax*scale),np.full(acceleration.shape[0],d.amax*d.dt*scale*.999)]
    return branches,equal,speed,acceleration,limit


def status(geom,times,cfg,d,bus_amax,*,joint):
    """If this relaxation is infeasible the corresponding source LP is infeasible."""
    cut = geom['cut']
    if cut<=0 or cut>=len(times)-cfg.reid_frames:
        return None
    times = times[cut:]
    branches,equal,speed,acceleration,limits = tail_rows(len(times),24 if joint else 16,.5 if joint else 0.,d)
    size = equal.shape[1]
    extra = LinearRows(size)
    bounds = np.repeat([[-np.inf,np.inf]],size,axis=0)
    buses,half,walls,target = (geom[name] for name in ('buses','half','walls','branch_targets'))
    buses,target = buses[cut:,0],target[cut:]
    clearance = cfg.margin+(d.amax+bus_amax)*d.dt**2/8+.012
    envelope = half+clearance
    crossings = list(geom['crossings'][:2])
    if joint:
        crossings[1] += .2*d.dt
    wing_enabled = times>=geom['wing_start']
    stop = len(times)-cfg.reid_frames
    terminal = np.arange(stop,len(times))
    for k,path in enumerate(branches):
        x,y = path[:,:2].T
        crossing = crossings[k]
        bounds[y,1] = np.minimum(bounds[y,1],walls[0,0,1]-clearance)
        bounds[y[wing_enabled],0] = np.maximum(bounds[y[wing_enabled],0],walls[1,1,1]+clearance)
        behind = times<=crossing+EPS
        bounds[x[behind],1] = np.minimum(bounds[x[behind],1],buses[behind,0]-envelope[0])
        aside = times>=crossing-EPS
        if k:
            bounds[y[aside],1] = np.minimum(bounds[y[aside],1],buses[aside,1]-envelope[1])
        else:
            bounds[y[aside],0] = np.maximum(bounds[y[aside],0],buses[aside,1]+envelope[1])
        if joint and k:
            i = int(np.searchsorted(times,crossing-EPS,side='right')-1)
            if 0<=i<len(times)-1:
                fraction = (crossing-times[i])/d.dt
                if EPS<fraction<1.-EPS:
                    weights = np.array((1.-fraction,fraction))
                    c = weights@buses[i:i+2]
                    extra.add(x[i:i+2],weights,c[0]-envelope[0])
                    extra.add(y[i:i+2],weights,c[1]-envelope[1])
        camera_rows = terminal.tolist()
        if joint and not k:
            camera_rows.extend(j for j in (stop-cfg.loss_frames,stop-1)
                               if 0<=j<stop and target[j,0,1]>walls[0,0,1]+EPS)
        for j in camera_rows:
            columns,coeff,bound = wing_row(path[j],target[j,k],walls[k],1 if not k else -1)
            extra.add(columns,coeff,bound-.025)
    bounds += (-RELAX,RELAX)
    if np.any(bounds[:,0]>bounds[:,1]):
        return 2
    extra,extra_rhs = extra.arrays()
    answer = linprog(np.zeros(size),A_ub=vstack((speed,acceleration,extra),format='csr'),
                     b_ub=np.r_[limits,extra_rhs]+RELAX,A_eq=equal,b_eq=np.zeros(equal.shape[0]),
                     bounds=bounds,method='highs-ds')
    return int(answer.status)


def excluded(geometry,times,cfg,d,bus_amax):
    """Check the V40b and V42 tails; V43 only tightens retained rows."""
    return (status(geometry,times,cfg,d,bus_amax,joint=False)==2
            and status(geometry,times,cfg,d,bus_amax,joint=True)==2)
