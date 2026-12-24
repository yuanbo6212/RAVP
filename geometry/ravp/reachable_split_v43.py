"""Joint reachability of two observation windows from a shared physical state."""
from __future__ import annotations

from itertools import product

import numpy as np
from scipy.optimize import linprog

from ravp.moving_corridor_v40 import LinearRows
from ravp.timed_traffic_v42 import NORMALS, choose_faces, pack_schedules


MODES = (1,5)
EPS = 1e-8


def sight_normal(target, centre, half, turn):
    axes = np.asarray(((-1.,-1.),(-1.,1.),(1.,-1.),(1.,1.)))
    corners = centre+axes*half
    for corner in corners:
        ray = corner-target
        length = np.linalg.norm(ray)
        if length>EPS:
            normal = turn*np.array((-ray[1],ray[0]))/length
            if np.max((corners-corner)@normal)<=EPS:
                return normal,float(corner@normal)
    return None


def forward_box(state, seconds, vmax, amax):
    """Axis projections of the continuous speed and acceleration reachable set."""
    def distance(velocity):
        ramp = np.clip((vmax-velocity)/amax,0.,seconds)
        return velocity*ramp+.5*amax*ramp**2+vmax*(seconds-ramp)
    return state[:2]-distance(-state[2:4]),state[:2]+distance(state[2:4])


def clip(vertices, normal, offset):
    result = []
    for i,a in enumerate(vertices):
        b = vertices[(i+1)%len(vertices)]
        da,db = float(a@normal-offset),float(b@normal-offset)
        if da>=-EPS:
            result.append(a)
        if (da>EPS and db<-EPS) or (da<-EPS and db>EPS):
            result.append(a+(b-a)*da/(da-db))
    return result


def terminal_options(mode_index, target, buses, static, traffic_half, window, box, target_dx=0.):
    """Enumerate ray sectors at the two terminal frames and reject empty slices."""
    lo,hi = box
    rectangle = [np.array((x,y)) for x,y in ((lo[0],lo[1]),(hi[0],lo[1]),(hi[0],hi[1]),(lo[0],hi[1]))]
    # Keep the same side of each optical shadow throughout a two-frame window.
    periods = []
    for j in window:
        centre = buses[j,mode_index]
        obstacles = (*static,(centre,traffic_half))
        p = target[j,mode_index]+np.array([target_dx,0.])
        choices = [[sight_normal(p,c,h,turn) for turn in (-1,1)] for c,h in obstacles]
        periods.append(choices)
    options = []
    for sides in product((0,1),repeat=len(periods[0])):
        by_frame = [[r[k][side] for k,side in enumerate(sides)] for r in periods]
        if any(x is None for faces in by_frame for x in faces):
            continue
        for faces in by_frame:
            remaining = rectangle
            for normal,offset in faces:
                remaining = clip(remaining,normal,offset)
            if not remaining:
                break
        else:
            options.append((sides,by_frame))
    return options


class SplitLP:
    """A single pre-observation path and two independently controlled suffixes."""

    def __init__(self, times, cut, state, d, *, outer_box=None, directions=24):
        count = len(times)
        first = np.arange(count*4).reshape(count,4)
        other = np.arange(count*4,(2*count-cut-1)*4).reshape(-1,4)
        self.rows = np.asarray((first,np.vstack((first[:cut+1],other))))
        self.cut = cut
        self.slack = int(self.rows.max())+1
        equal, limit = LinearRows(self.slack+1), LinearRows(self.slack+1)
        self.bounds = [(None,None)]*self.slack+[(0.,1.)]
        if outer_box is None:
            for index,value in zip(first[0],state,strict=True):
                equal.add([index],[1.],value)
        else:
            low,high = outer_box
            for axis in (0,1):
                self.bounds[first[0,axis]]=(low[axis],high[axis])
        angles = (np.arange(directions)+.5)*2*np.pi/directions
        unit = np.column_stack((np.cos(angles),np.sin(angles)))
        scale = np.cos(np.pi/directions)*.999
        for branch,row in enumerate(self.rows):
            for j,node in enumerate(row):
                if branch==1 and j<=cut:
                    continue
                for u,v in unit:
                    limit.add(node[2:],[u,v],d.vmax*scale)
                    if j:
                        limit.add([*node[2:],*row[j-1,2:]],[u,v,-u,-v],d.amax*d.dt*scale*.999)
                if j:
                    for axis in (0,1):
                        before = row[j-1]
                        equal.add([node[axis],before[axis],node[axis+2],before[axis+2]],
                                  [1.,-1.,-d.dt/2,-d.dt/2],0.)
        self.kinematics = limit
        self.equal = equal.arrays()

    def solve(self, optics, *, schedules=None, obstacles=None, support=None, survey=None, trust=None):
        base = self.kinematics
        limit = LinearRows(base.size)
        limit.row,limit.col,limit.values,limit.limits = (
            base.row.copy(),base.col.copy(),base.values.copy(),base.limits.copy())
        for row, terminal in zip(self.rows,optics,strict=True):
            indices,faces_by_time = terminal
            for j,faces in zip(indices,faces_by_time,strict=True):
                for normal,offset in faces:
                    limit.add([*row[j,:2],self.slack],[*-normal,1.],-offset)
        if survey is not None:
            j,normal,offset = survey
            limit.add(self.rows[0,j,:2],-normal,-offset)
        if trust is not None:
            witness,radius = trust
            for j,node in enumerate(self.rows[0,:self.cut+1]):
                for axis in (0,1):
                    for side in (-1.,1.):
                        limit.add([node[axis]],[side],side*witness[0,j,axis]+radius)
        if schedules is not None:
            self.separate(limit,schedules,*obstacles)
        objective = np.zeros(base.size)
        objective[-1] = -1.
        if support is not None:
            objective[self.rows[0,self.cut]] = -np.asarray(support)
            objective[-1] = -.1
        ae,be = self.equal
        au,bu = limit.arrays()
        result = linprog(objective,A_ub=au,b_ub=bu,A_eq=ae,b_eq=be,bounds=self.bounds,method='highs')
        if result.success:
            return np.asarray(result.x[self.rows]),float(result.x[-1])
        return None

    def separate(self, limit, schedules, centres, half):
        for branch,row in enumerate(self.rows):
            for i,sequence in enumerate(schedules[branch]):
                divisions = len(sequence)//(len(row)-1)
                for k,face in enumerate(sequence):
                    j,side = divmod(k,divisions)
                    if branch==1 and j<self.cut:
                        continue
                    axis = int(face%2)
                    sign = NORMALS[face,axis]
                    left,right = row[j:j+2,axis]
                    before,after = centres[j:j+2,i,axis]
                    for fraction in (side/divisions,(side+1)/divisions):
                        centre = (1.-fraction)*before+fraction*after
                        limit.add([left,right],[-sign*(1.-fraction),-sign*fraction],
                                  -half[i,axis]-sign*centre)


def face_schedule(witness, cut, obstacles, penalty, bias, divisions=2):
    centres,half = obstacles
    relative = witness[:,:,:2][:,None]-centres.transpose(1,0,2)[None]
    count = relative.shape[-2]
    nodes = np.empty((*relative.shape[:-2],divisions*(count-1)+1,2))
    nodes[:,:,::divisions] = relative
    for k in range(1,divisions):
        ratio = k/divisions
        nodes[:,:,k::divisions] = (1.-ratio)*relative[:,:,:-1]+ratio*relative[:,:,1:]
    clearance = nodes@NORMALS.T-half[:,[0,1,0,1]][None,:,None]
    slack = np.minimum(clearance[:,:,:-1],clearance[:,:,1:])
    slack[:,:2,:,0] += bias
    faces = np.asarray([[choose_faces(box,penalty) for box in row] for row in slack])
    faces[1,:,:divisions*cut]=faces[0,:,:divisions*cut]
    return faces


def certificate(faces):
    return pack_schedules(faces)
