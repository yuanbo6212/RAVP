"""Two shared-prefix trajectories with time-dependent traffic separation."""
from __future__ import annotations

from itertools import groupby

import numpy as np
from scipy.optimize import linprog

from ravp.corridor_margin_v41 import EPS, corridor_geometry, materialize
from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.moving_corridor_v40 import LinearRows, wing_row


NORMALS = np.asarray(((-1.,0.), (0.,-1.), (1.,0.), (0.,1.)))
SIDE_NAMES = ('behind','below','ahead','above')


def sight_normal(target, centre, half, turn):
    """Find the outward supporting ray from a target to a traffic-box corner."""
    corners = centre + half * np.asarray(((-1.,-1.),(-1.,1.),(1.,-1.),(1.,1.)))
    for corner in corners:
        ray = corner-target
        length = np.linalg.norm(ray)
        if length<=EPS:
            continue
        normal = turn*np.array((-ray[1],ray[0]))/length
        if np.max((corners-corner)@normal)<=EPS:
            return normal,float(corner@normal)
    return None


class Program:
    """Shared kinematics, static envelopes and visibility rows for one input."""

    def __init__(self, times, geom, cfg, d, bus_amax, *, observe=True, terminal_turns=(0,0),
                 static_boxes=None, single_side=None, terminal_mode=None):
        self.times, self.geom, self.cfg = times, geom, cfg
        count, cut = len(times), geom['cut']
        root = np.arange(count*4).reshape(count,4)
        tail = np.arange(count*4,(2*count-cut-1)*4).reshape(-1,4)
        if single_side is None:
            self.keys = np.asarray((root,np.vstack((root[:cut+1],tail))))
            sides = (0,1)
        else:
            self.keys = root[None]
            sides = (single_side,)
        self.slack = int(self.keys.max())+1
        self.bounds = [(None,None)]*self.slack+[(0.,.5)]
        self.objective = np.zeros(self.slack+1)
        self.objective[-1] = -1.
        self.clearance = cfg.margin+(d.amax+bus_amax)*d.dt**2/8+.012
        self.half = geom['half']+self.clearance
        self.optics_valid = True
        self.centres = geom['buses']
        self.box_half = np.tile(self.half,(2,1))
        if static_boxes is not None:
            xy = static_boxes[...,:2]@geom['basis'].T
            lo,hi = xy.min(axis=1),xy.max(axis=1)
            centre = np.broadcast_to(.5*(lo+hi),(count,len(lo),2))
            self.centres = np.concatenate((self.centres,centre),axis=1)
            self.box_half = np.vstack((self.box_half,.5*(hi-lo)+self.clearance))
        equal, limit = LinearRows(self.slack+1), LinearRows(self.slack+1)
        for node,value in zip(root[0],geom['body'],strict=True):
            equal.add([node],[1.],value)
        if observe:
            request = cut-geom['wait']
            bus_x,bus_y = geom['buses'][request,0]
            top = bus_y+geom['half'][1]+.002
            tx,ty = geom['branch_targets'][request,0,:2]
            for crossing in (bus_x-geom['half'][0],bus_x+geom['half'][0]):
                if crossing<tx-EPS:
                    limit.add(root[request,:2],[ty-top,crossing-tx],crossing*ty-top*tx)
        angles = (np.arange(24)+.5)*2*np.pi/24
        normals = np.column_stack((np.cos(angles),np.sin(angles)))
        scale = np.cos(np.pi/24)*.999
        wall, wing = geom['walls']
        for side,row in zip(sides,self.keys,strict=True):
            for j,node in enumerate(row):
                if j and (single_side is not None or side==0 or j>cut):
                    before = row[j-1]
                    for axis in (0,1):
                        equal.add([node[axis],before[axis],node[axis+2],before[axis+2]],
                                  [1.,-1.,-d.dt/2,-d.dt/2],0.)
                    for u,v in normals:
                        limit.add(node[2:],[u,v],d.vmax*scale)
                        limit.add([*node[2:],*before[2:]],[u,v,-u,-v],d.amax*d.dt*scale*.999)
                if static_boxes is None:
                    limit.add([node[1]],[1.],wall[0,1]-self.clearance)
                    if times[j]>=geom['wing_start']:
                        limit.add([node[1]],[-1.],-wing[1,1]-self.clearance)
                if j>=count-cfg.reid_frames:
                    target = geom['branch_targets'][j,side]
                    columns,coefs,constant = wing_row(node,target,geom['walls'][side],1-2*side)
                    span = target[1]-wing[1,1]-self.clearance if side==0 else wall[0,1]-self.clearance-target[1]
                    if span>0.:
                        limit.add([*columns,self.slack],[*coefs,span],constant-.025)
                    turn = terminal_turns[side]
                    if turn:
                        obstacle = geom['buses'][j,0] if terminal_mode is None else geom['optical_bus'][j]
                        ray = sight_normal(target[:2],obstacle,geom['half']+.003,turn)
                        if ray is None:
                            self.optics_valid = False
                        else:
                            normal, value = ray
                            limit.add([*node[:2],self.slack],[*-normal,.20],-value)
        self.equal = equal.arrays()
        self.fixed = limit

    def solve(self, schedule=None, guide='rear'):
        """Generate a proposal or certify prescribed moving rectangle faces."""
        if not self.optics_valid:
            return None
        base = self.fixed
        limit = LinearRows(self.slack+1)
        limit.row,limit.col,limit.values,limit.limits = (
            base.row.copy(),base.col.copy(),base.values.copy(),base.limits.copy())
        if schedule is None:
            self.guide(limit,guide)
        else:
            self.separate(limit,schedule)
        ae,be = self.equal
        au,bu = limit.arrays()
        result = linprog(self.objective,A_ub=au,b_ub=bu,A_eq=ae,b_eq=be,
                         bounds=self.bounds,method='highs')
        if result.success:
            return np.asarray(result.x[self.keys]),float(result.x[self.slack])
        return None

    def guide(self, limit, guide):
        """Shape a relaxed witness while leaving it outside the dispatch bank."""
        cut = self.geom['cut']
        up, down, other = self.geom['crossings']
        offset = {'rear':0., 'early':-.45, 'late':.45, 'open':-100.}[guide]
        for side, keys in enumerate(self.keys):
            enter = (up,down)[side]+offset
            for j,node in enumerate(keys):
                t = self.times[j]
                near,opposite = self.geom['buses'][j]
                if t<=enter+EPS:
                    limit.add([node[0]],[1.],near[0]-self.half[0])
                if guide!='open' and j<=cut and side==0:
                    if t<=other+EPS:
                        limit.add([node[1]],[-1.],-opposite[1]-self.half[1])
                    if t>=other-EPS:
                        limit.add([node[0]],[-1.],-opposite[0]-self.half[0])

    def separate(self, limit, schedules):
        """Keep each half-interval on one side of each moving box."""
        for branch,keys in enumerate(self.keys):
            for obstacle in range(self.centres.shape[1]):
                bounds = self.box_half[obstacle,[0,1,0,1]]
                for half_step,face in enumerate(schedules[branch,obstacle]):
                    step,parity = divmod(half_step,2)
                    if branch==1 and step<self.geom['cut']:
                        continue
                    axis = int(face%2)
                    sign = NORMALS[face,axis]
                    before,after = keys[step:step+2,axis]
                    centres = self.centres[step:step+2,obstacle,axis]
                    for ratio in (.5*parity,.5*(parity+1)):
                        rhs = -bounds[face]-sign*((1.-ratio)*centres[0]+ratio*centres[1])
                        if half_step>=2*(len(keys)-self.cfg.reid_frames):
                            limit.add([before,after,self.slack],[-sign*(1.-ratio),-sign*ratio,1.],rhs)
                        else:
                            limit.add([before,after],[-sign*(1.-ratio),-sign*ratio],rhs)


def segment_slack(trajectory, moving_boxes, half):
    relative = trajectory[:,:,:2][:,None] - moving_boxes.transpose(1,0,2)[None]
    nodes = np.empty((*relative.shape[:-2],2*relative.shape[-2]-1,2))
    nodes[:,:,::2] = relative
    nodes[:,:,1::2] = .5*(relative[:,:,1:]+relative[:,:,:-1])
    scores = nodes @ NORMALS.T - half[None,:,None,[0,1,0,1]]
    return np.minimum(scores[:,:,:-1],scores[:,:,1:])


def choose_faces(slack, penalty):
    """Choose a continuous face schedule around a relaxed straight-edge witness."""
    cost = np.maximum(-slack,0.)+.01*np.maximum(.05-slack,0.)
    count = len(cost)
    parents = np.empty((count,4),dtype=np.int8)
    transitions = np.full((4,4),penalty)
    np.fill_diagonal(transitions,0.)
    transitions[np.arange(4),(np.arange(4)+2)%4] = np.inf
    score = cost[0]
    for k in range(1,count):
        options = score[:,None]+transitions
        parents[k] = options.argmin(axis=0)
        score = options.min(axis=0)+cost[k]
    faces = np.empty(count,dtype=np.int8)
    faces[-1] = score.argmin()
    for k in range(count-1,0,-1):
        faces[k-1] = parents[k,faces[k]]
    return faces


def schedules_for(witness, program, penalty, side_bias):
    slack = segment_slack(witness,program.centres,program.box_half)
    slack[:,:2,:,0] += side_bias
    result = np.asarray([[choose_faces(track,penalty) for track in obstacles] for obstacles in slack])
    # The equal prefix has one separating schedule by construction.
    shared = 2*program.geom['cut']
    if len(result)==2:
        result[1,:,:shared] = result[0,:,:shared]
    return result


def schedule_options(faces, program, anchored):
    yield 'witness',faces
    if anchored:
        shared = 2*program.geom['cut']
        fixed = faces.copy()
        fixed[0,0] = 0
        fixed[1,0,:shared] = 0
        yield 'upper_stays_behind',fixed
        for offset in (-8,-4,0,4,8):
            switches = np.flatnonzero(faces[1,0,shared:] == 1)
            preferred = shared+int(switches[0]) if len(switches) else shared+16
            step = int(np.clip(preferred+offset,shared,len(fixed[0,0])))
            current = fixed.copy()
            current[1,0,:step] = 0
            current[1,0,step:] = 1
            yield 'upper_behind_lower_below',current


def pack_schedules(schedules):
    runs = []
    for row in schedules:
        records = []
        for face_seq in row:
            begin, spans = 0, []
            for side, group in groupby(face_seq):
                end = begin+sum(1 for _ in group)
                spans.append((begin,end,SIDE_NAMES[side]))
                begin = end
            records.append(spans)
        runs.append(records)
    return runs


def candidate_banks(world,state,times,pending,modes,cfg,d, *, attempts=None, diagnostics=None,
                    terminal_turns=((0,0),), anchored=False, timed_static=False):
    """Yield successful physically constrained banks for native task admission."""
    geom = corridor_geometry(world,state,times,pending,modes,cfg,d)
    if geom is None:
        return
    visited = set()
    grid = attempts if attempts is not None else (
        ('rear',.10,0.),('early',.10,0.),('late',.10,0.),('open',.10,0.))
    static = None
    if timed_static:
        boxes = world.static
        static = boxes[(boxes[:,0,2]<=world.altitude+cfg.margin)&(world.altitude-cfg.margin<=boxes[:,1,2])]
    for turns in terminal_turns:
        program = Program(times,geom,cfg,d,world.bus_amax,terminal_turns=turns,static_boxes=static)
        guides = {}
        for guide,penalty,bias in grid:
            if guide not in guides:
                guides[guide] = program.solve(guide=guide)
            hint = guides[guide]
            audit = dict(guide=guide,penalty=penalty,behind_bias_m=bias,terminal_turns=turns,
                         witness=hint is not None,feasible=False,bank=False)
            if diagnostics is not None:
                diagnostics.append(audit)
            if hint is None:
                continue
            faces = schedules_for(hint[0],program,penalty,bias)
            details = []
            audit['schedules'] = details
            for rule,schedule in schedule_options(faces,program,anchored):
                key = turns,schedule.tobytes()
                if key in visited:
                    continue
                visited.add(key)
                solved = program.solve(schedule)
                detail = dict(rule=rule, feasible=solved is not None)
                details.append(detail)
                if solved is None:
                    continue
                audit['feasible'] = True
                audit['linear_margin_m'] = solved[1]
                bank = materialize(world,state,times,pending,modes,cfg,d,geom,solved,
                                   geom['crossings'],cfg.reid_frames)
                if bank is not None:
                    paths,block,meta = bank
                    meta.update(timed_traffic=True,timed_static=timed_static,
                                halfstep_s=.5*d.dt,face_schedules=pack_schedules(schedule),
                                schedule_seed=guide,terminal_turns=turns,schedule_rule=rule,walls=geom['walls'])
                    audit['bank'] = True
                    yield paths,block,meta


def repair_singleton(world,times,paths,block,initial_geometry,mode,side,cfg,d,diagnostics=None):
    """Replan only an observed singleton from the exact original shared split."""
    cut = block['release_step']
    if [mode] not in block['groups'] or not cut:
        return
    forecast,buses = world.predict(times[cut:])
    basis = np.asarray(initial_geometry['basis'])
    signed_buses = buses[...,0,:2]@basis.T
    road = signed_buses[-1,:,0]
    near,far = int(road.argmax()),int(road.argmin())
    static = world.static
    static = static[(static[:,0,2]<=world.altitude+cfg.margin)&(world.altitude-cfg.margin<=static[:,1,2])]
    corners = static[...,:2]@basis.T
    factor = np.stack((corners.min(axis=1),corners.max(axis=1)),axis=1)
    walls = np.asarray(initial_geometry['walls'])
    # Both models refer to two registered rectangular occluders. Validate the mapping.
    assert all(any(np.array_equal(wall,candidate) for candidate in factor) for wall in walls)
    state = paths[0,cut]
    target = forecast[...,:2]@basis.T
    branch_targets = np.tile(target[:,mode,None],(1,2,1))
    geom = dict(cut=0,body=np.r_[state[:2]@basis.T,state[2:4]@basis.T],basis=basis,
                walls=walls,branch_targets=branch_targets,half=world.bus_half[0,:2]@abs(basis.T),
                buses=signed_buses[:,[near,far]],optical_bus=signed_buses[:,mode],
                crossings=initial_geometry['crossings'],wing_start=times[cut])
    existing = np.concatenate((paths[:,cut:,:2]@basis.T,paths[:,cut:,2:4]@basis.T),axis=-1)
    for turn in (1,-1):
        turns = tuple(turn if k==side else 0 for k in range(2))
        program = Program(times[cut:],geom,cfg,d,world.bus_amax,observe=False,
                          terminal_turns=turns,static_boxes=static,single_side=side,terminal_mode=mode)
        hint = program.solve(guide='open')
        audit = dict(mode=mode,turn=turn,relaxed_feasible=hint is not None,certified=0)
        if diagnostics is not None:
            diagnostics.append(audit)
        if hint is None:
            continue
        seen = set()
        for witness in (hint[0],*(row[None] for row in existing)):
            for bias in (-.12,0.,.12):
                faces = schedules_for(witness,program,.1,bias)
                key = faces.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                solved = program.solve(faces)
                if solved is not None:
                    audit['certified'] += 1
                    straight,slack = solved
                    path = paths[0].copy()
                    path[cut:,:2] = straight[0,:,:2]@basis
                    path[cut:,2:4] = straight[0,:,2:4]@basis
                    path[cut] = state
                    track_yaw_batch(path[None,cut:],forecast[:,mode,:2],d)
                    assert np.allclose(path[:cut+1],paths[0,:cut+1],rtol=0.,atol=1e-9)
                    yield path,dict(repaired_mode=mode,turn=turn,linear_margin_m=slack,
                                    face_schedules=pack_schedules(faces))
