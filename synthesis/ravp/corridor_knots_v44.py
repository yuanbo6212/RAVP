"""Generate two observation suffixes with piecewise-constant acceleration."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from ravp.corridor_margin_v41 import corridor_geometry, materialize
from ravp.moving_corridor_v40 import LinearRows, wing_row


SIDES = {'behind':(0,-1.),'ahead':(0,1.),'below':(1,-1.),'above':(1,1.)}
EPS = 1e-8


def candidate_geometry(geometry, times, *, family=None, offset=0., upper_shift=0.):
    end = times[-1]
    wall, wing = geometry['walls']
    bus = geometry['buses']
    upper_gap = wall[0,1]-bus[-1,0,1]
    family = family or ('above' if upper_gap < 1.7 else 'behind')
    cut = times[geometry['cut']]
    other = times[0]+.61*(cut-times[0])
    # A shallow last approach allows the outer path to pass behind before moving down.
    lower = end-(1.08 if family=='above' else 1.12)+offset
    upper = end-1.35+offset*.5+upper_shift
    wing_pass = end-(.68 if family=='above' else .83)+offset*.5
    first = ((0.,'above'),) if family=='above' else ((0.,'behind'),(upper,'above'))
    second = (((0.,'above'),(cut,'behind'),(lower,'below')) if family=='above'
              else ((0.,'behind'),(lower,'below')))
    far = ((0.,'above'),(other,'ahead'))
    keep_wall = ((0.,'below'),)
    keep_wing = ((0.,'behind'),(wing_pass,'above'))
    if family=='above':
        wall_first = (*keep_wall,(end-.12,'ahead'))
        wing_first = ((0.,'behind'),(wing_pass-.12,'above'))
    else:
        wall_first,wing_first = keep_wall,keep_wing
    return family, (first,far,wall_first,wing_first), (second,far,keep_wall,keep_wing)


def locate(knots, t):
    k = int(np.clip(np.searchsorted(knots,t,side='right')-1,0,len(knots)-2))
    duration = knots[k+1]-knots[k]
    elapsed = float(np.clip(t-knots[k],0.,duration))
    transition = .5*elapsed**2/duration
    return k,np.array([1.,elapsed-transition,transition])


def positions(row, axis, k):
    return [row[k,axis],row[k,axis+2],row[k+1,axis+2]]


def add_separation(limits, row, knots, schedules, source_clock, centres, half, clearance, cut):
    """Bound each relative quadratic using its three Bernstein control points."""
    for obstacle, schedule in enumerate(schedules):
        boundaries = [max(cut,knots[0]),*knots[knots>cut+EPS],
                      *[t for t,_ in schedule if cut+EPS<t<knots[-1]-EPS]]
        boundaries = np.unique(boundaries)
        for left,right in zip(boundaries,boundaries[1:]):
            middle = .5*(left+right)
            axis,sign = SIDES[next(side for t,side in reversed(schedule) if t<=middle)]
            k,_ = locate(knots,left+EPS)
            duration = knots[k+1]-knots[k]
            def coeff(t):
                tau = t-knots[k]
                return np.array([1.,tau-.5*tau*tau/duration,.5*tau*tau/duration])
            before,mid,after = map(coeff,(left,middle,right))
            centre = np.interp([left,middle,right],source_clock,centres[:,obstacle,axis])
            c0,c1,c2 = centre
            control = (before,2*mid-.5*(before+after),after)
            for q,c in zip(control,(c0,2*c1-.5*(c0+c2),c2)):
                limits.add(positions(row,axis,k),-sign*q,-half[obstacle,axis]-clearance-sign*c)


def add_optics(limits, row, knots, geom, times, padding, *, survey_straight):
    request = geom['cut']-geom['wait']
    straight = geom['target'][:,3,:2]@geom['basis'].T
    checks = [(j,geom['branch_targets'][j,0,:2]) for j in (request-1,request)]
    if survey_straight:
        # Keep the earliest informative frame before both branches enter the shadow.
        pixels = np.rint(geom['target'][:,[3,5],:2]/.25)
        different = np.flatnonzero(np.any(pixels[:request+1,0]!=pixels[:request+1,1],axis=1))
        if len(different):
            j = int(different[0])
            checks.append((j,straight[j]))
    for j,(tx,ty) in checks:
        centre = geom['buses'][j,0]
        top = centre[1]+geom['half'][1]+padding
        k,weights = locate(knots,times[j])
        for bx in (centre[0]-geom['half'][0],centre[0]+geom['half'][0]):
            if bx>=tx-EPS:
                continue
            cols = [*positions(row,0,k),*positions(row,1,k)]
            limits.add(cols,[*(ty-top)*weights,*(bx-tx)*weights],bx*ty-top*tx)


def solve_knots(world, geometry, times, cfg, d, *, stride=3, family=None, offset=0.,
                upper_shift=0., survey_straight=False, max_s=None):
    name,upper,lower = candidate_geometry(geometry,times,family=family,offset=offset,
                                          upper_shift=upper_shift)
    cut = geometry['cut']
    clock = times[cut]
    # Keep the request and release on the same native sensor lattice.
    essential = np.array([1.5,2.5,clock-.4,clock-.3,clock,*times[-cfg.reid_frames:]])
    near = [t for schedules in (upper,lower) for spec in schedules for t,_ in spec if t>times[0]]
    near_ticks = np.r_[np.floor(np.asarray(near)/d.dt+EPS),np.ceil(np.asarray(near)/d.dt-EPS)]
    selected_ticks = np.unique(np.r_[np.rint(times[::stride]/d.dt),np.rint(essential/d.dt),near_ticks]).astype(int)
    knots = selected_ticks[(selected_ticks>=round(times[0]/d.dt))&(selected_ticks<=round(times[-1]/d.dt))]*d.dt
    split = int(np.searchsorted(knots,clock-EPS))
    first = np.arange(4*len(knots)).reshape(-1,4)
    other = np.arange(first.size,first.size+4*(len(knots)-split-1)).reshape(-1,4)
    second = np.vstack((first[:split+1],other))
    slack = first.size+other.size
    equal,limits = LinearRows(slack+1),LinearRows(slack+1)
    for k,value in zip(first[0],geometry['body'],strict=True):
        equal.add([k],[1.],value)
    steps = np.diff(knots)
    angles = (np.arange(24)+.5)*2*np.pi/24
    normals = list(zip(np.cos(angles),np.sin(angles)))
    ball = np.cos(np.pi/24)*.999
    for branch,row in enumerate((first,second)):
        for j in range(split if branch else 0,len(steps)):
            last,node = row[j:j+2]
            step = steps[j]
            for axis in (0,1):
                equal.add([node[axis],last[axis],last[axis+2],node[axis+2]],[1.,-1.,-.5*step,-.5*step],0.)
            for u,v in normals:
                limits.add(node[2:],[u,v],d.vmax*ball)
                limits.add([*node[2:],*last[2:]],[u,v,-u,-v],d.amax*ball*step)

    walls = geometry['walls']
    bus = geometry['buses']
    static_centres = np.broadcast_to(walls.mean(axis=1),(len(times),2,2))
    centres = np.concatenate((bus,static_centres),axis=1)
    half = np.vstack((geometry['half'],geometry['half'],.5*(walls[:,1]-walls[:,0])))
    # Compensate the interpolation of the accelerating traffic position.
    clearance = cfg.margin+.002+world.bus_amax*d.dt**2/8
    add_separation(limits,first,knots,upper,times,centres,half,clearance,knots[0])
    add_separation(limits,second,knots,lower,times,centres,half,clearance,clock)
    add_optics(limits,first,knots,geometry,times,.004,survey_straight=survey_straight)
    for side,row in enumerate((first,second)):
        for j in range(len(times)-cfg.reid_frames,len(times)):
            k,weights = locate(knots,times[j])
            point = geometry['branch_targets'][j,side]
            _,coef,limit = wing_row(row[k],point,walls[side],1-2*side)
            limit_cols = [*positions(row,0,k),*positions(row,1,k),slack]
            limits.add(limit_cols,[*coef[0]*weights,*coef[1]*weights,np.hypot(*coef)],limit-.005)
    au,bu = limits.arrays()
    ae,be = equal.arrays()
    cost = np.zeros(slack+1)
    cost[-1] = -1.
    options = {} if max_s is None else {'time_limit':max(.001,float(max_s))}
    lp = linprog(cost,A_ub=au,b_ub=bu,A_eq=ae,b_eq=be,
                 bounds=[(None,None)]*slack+[(0.,.5)],method='highs',options=options)
    telemetry = dict(solver_status=int(lp.status),family=name,knots=len(knots),rows=len(bu))
    if not lp.success:
        return None,telemetry
    physical = []
    for row in (first,second):
        sampled = []
        for t in times:
            k,weights = locate(knots,t)
            f = (t-knots[k])/steps[k]
            pos = [lp.x[positions(row,axis,k)]@weights for axis in (0,1)]
            vel = (1.-f)*lp.x[row[k,2:]]+f*lp.x[row[k+1,2:]]
            sampled.append(np.r_[pos,vel])
        physical.append(sampled)
    crossings = tuple([t for t,_ in upper[0] if t>0]+[t for t,_ in lower[0] if t>clock]+[upper[1][-1][0]])
    return (np.asarray(physical),float(lp.x[slack]),crossings),telemetry


def propose(world,state,times,pending,modes,cfg,d,*,stride=3,family=None,offset=0.,
            upper_shift=0.,survey_straight=False,max_s=None):
    geom = corridor_geometry(world,state,times,pending,modes,cfg,d)
    if geom is None:
        return None,{'solver_status':None}
    paths,result = solve_knots(world,geom,times,cfg,d,stride=stride,
                               family=family,offset=offset,upper_shift=upper_shift,
                               survey_straight=survey_straight,max_s=max_s)
    if paths is None:
        return None,result
    bank = materialize(world,state,times,pending,modes,cfg,d,geom,paths[:2],paths[2],cfg.reid_frames)
    if bank is not None:
        bank[2].update(result)
    return bank,result


def build_corridor(world,state,times,pending,modes,cfg,d):
    """Use the reduced-knot bank for the narrow upper lane."""
    if modes!=list(range(6)):
        return None
    geom = corridor_geometry(world,state,times,pending,modes,cfg,d)
    if geom is None or geom['walls'][0,0,1]-geom['buses'][-1,0,1]>=1.7:
        return None
    paths,result = solve_knots(world,geom,times,cfg,d,stride=4,family='above',
                               offset=-.05,survey_straight=True,max_s=.05)
    if paths is None:
        return None
    bank = materialize(world,state,times,pending,modes,cfg,d,geom,paths[:2],paths[2],cfg.reid_frames)
    if bank is not None:
        bank[2].update(result)
    return bank
