"""Assemble and solve the prescribed shared-split convex program."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, vstack

from ravp.moving_corridor_v40 import LinearRows
from ravp.reachable_split_v43 import SplitLP
from ravp.timed_traffic_v42 import NORMALS


@dataclass
class Program:
    objective: np.ndarray
    equal: object
    equal_rhs: np.ndarray
    limit: object
    limit_rhs: np.ndarray
    bounds: np.ndarray

    def solve(self, method='highs', **options):
        if np.any(self.bounds[:,0]>self.bounds[:,1]):
            return None
        result = linprog(self.objective, A_ub=self.limit, b_ub=self.limit_rhs,
                         A_eq=self.equal, b_eq=self.equal_rhs, bounds=self.bounds,
                         method=method, options=options)
        return result.x if result.success else None


def _matrix(cols, data, size):
    row = np.broadcast_to(np.arange(len(cols))[:,None],cols.shape)
    return coo_matrix((np.broadcast_to(data,cols.shape).ravel(),(row.ravel(),cols.ravel())),
                      shape=(len(cols),size)).tocsr()


class FixedSplitLP:
    """Cache common matrices and compress equivalent affine face constraints."""

    def __init__(self, times, cut, state, d, *, directions=48):
        n = len(times)
        first = np.arange(n*4).reshape(n,4)
        tail = np.arange(n*4,(2*n-cut-1)*4).reshape(-1,4)
        self.rows = np.stack((first,np.vstack((first[:cut+1],tail))))
        self.cut = cut
        nodes = self.rows.reshape(-1,4)[np.r_[np.arange(n),n+np.arange(cut+1,n)]]
        following = nodes[1:]
        preceding = np.concatenate((first[:-1],self.rows[1,cut:-1]))
        self.size = int(self.rows.max())+2
        col = np.stack((following[:,:2],preceding[:,:2],following[:,2:],preceding[:,2:]),
                       axis=-1).reshape(-1,4)
        dynamics = _matrix(col,[1.,-1.,-d.dt/2,-d.dt/2],self.size)
        initial = _matrix(first[0,:,None], [1.], self.size)
        self.equal = vstack((initial,dynamics),format='csr')
        self.equal_rhs = np.r_[state,np.zeros(len(col))]

        angles = (np.arange(directions)+.5)*2*np.pi/directions
        unit = np.column_stack((np.cos(angles),np.sin(angles)))
        initial_speed = _matrix(np.broadcast_to(first[0,2:],unit.shape),unit,self.size)
        edges = len(following)
        speed_row = np.arange(edges*directions,dtype=int).reshape(edges,directions)*2
        speed_cols = np.broadcast_to(following[:,None,2:],(edges,directions,2))
        acc_cols = np.broadcast_to(preceding[:,None,2:],speed_cols.shape)
        speed_indices = np.broadcast_to(speed_row[:,:,None],speed_cols.shape)
        acc_indices = np.broadcast_to((speed_row+1)[:,:,None],speed_cols.shape)
        values = np.broadcast_to(unit,speed_cols.shape).ravel()
        rows = np.concatenate((speed_indices.ravel(),acc_indices.ravel(),acc_indices.ravel()))
        cols = np.concatenate((speed_cols.ravel(),speed_cols.ravel(),acc_cols.ravel()))
        both = coo_matrix((np.r_[values,values,-values],(rows,cols)),
                          shape=(edges*directions*2,self.size)).tocsr()
        self.kinematic = vstack((initial_speed,both),format='csr')
        scale = np.cos(np.pi/directions)*.999
        speed_rhs = d.vmax*scale
        accel_rhs = d.amax*d.dt*scale*.999
        self.kinematic_rhs = np.r_[np.full(directions,speed_rhs),
                                  np.tile([speed_rhs,accel_rhs],edges*directions)]

    def _compressed_faces(self, limit, bounds, schedules, centres, half):
        """Keep each fixed plane's endpoints within a single model segment."""
        for branch,row in enumerate(self.rows):
            divisions = schedules.shape[-1]//(len(row)-1)
            faces = schedules[branch].reshape(len(half),len(row)-1,divisions)
            start = self.cut if branch else 0
            for obstacle,sequence in enumerate(faces):
                seq = sequence[start:]
                entering = np.ones_like(seq,dtype=bool)
                leaving = entering.copy()
                entering[:,1:] = seq[:,1:] != seq[:,:-1]
                leaving[:,:-1] = seq[:,1:] != seq[:,:-1]
                for endpoint,active in enumerate((entering,leaving)):
                    segments,sub = np.nonzero(active)
                    selected = seq[segments,sub]
                    segments += start
                    fraction = (sub+endpoint)/divisions
                    axis = selected%2
                    sign = NORMALS[selected,axis]
                    here = row[segments,axis]
                    there = row[segments+1,axis]
                    center = ((1.-fraction)*centres[segments,obstacle,axis]
                              + fraction*centres[segments+1,obstacle,axis])
                    rhs = -half[obstacle,axis]-sign*center
                    node = np.where(fraction==0.,here,there)
                    at_node = (fraction==0.) | (fraction==1.)
                    lower = at_node & (sign>0.)
                    upper = at_node & (sign<0.)
                    np.maximum.at(bounds[:,0],node[lower],-rhs[lower])
                    np.minimum.at(bounds[:,1],node[upper],rhs[upper])
                    for j in np.flatnonzero(~at_node):
                        limit.add([here[j],there[j]],
                                  [-sign[j]*(1.-fraction[j]),-sign[j]*fraction[j]],rhs[j])

    def assemble(self, optics, *, schedules, obstacles, trust=None, compress=True):
        limit = LinearRows(self.size)
        slack = self.size-1
        bounds = np.repeat(np.array([[-np.inf,np.inf]]),self.size,axis=0)
        bounds[slack] = (0.,1.)
        for row,(indices,groups) in zip(self.rows,optics,strict=True):
            for j,faces in zip(indices,groups,strict=True):
                for normal,offset in faces:
                    limit.add([*row[j,:2],slack],[*np.negative(normal),1.],-offset)
        if trust is not None:
            states,radius = trust
            prefix = self.rows[0,:self.cut+1,:2]
            if compress:
                bounds[prefix,0] = states[0,:self.cut+1,:2]-radius
                bounds[prefix,1] = states[0,:self.cut+1,:2]+radius
            else:
                for j,node in enumerate(prefix):
                    for axis in (0,1):
                        for side in (-1.,1.):
                            limit.add([node[axis]],[side],side*states[0,j,axis]+radius)
        if compress:
            self._compressed_faces(limit,bounds,schedules,*obstacles)
        else:
            SplitLP.separate(self,limit,schedules,*obstacles)
        extra,rhs = limit.arrays()
        objective = np.zeros(self.size)
        objective[slack] = -1.
        return Program(objective,self.equal,self.equal_rhs,vstack((self.kinematic,extra),format='csr'),
                       np.r_[self.kinematic_rhs,rhs],bounds)

    def unpack(self, solution):
        return np.asarray(solution[self.rows]),float(solution[-1])
