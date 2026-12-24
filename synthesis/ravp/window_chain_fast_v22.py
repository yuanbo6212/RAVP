"""Share the ray geometry across all prospective yaw branches."""
from __future__ import annotations

import numpy as np

from ravp.planner_window_chain_v22 import EXPERIMENT_CONTRACT as PARENT_CONTRACT, Planner as Parent
from ravp.windows_v2 import _TARGET_POINTS, segment_aabb_intersects


EXPERIMENT_CONTRACT = dict(PARENT_CONTRACT,variant='shared_ray_window_chain_v22',
    timing_trial='Same search, work cap, and score as V22. Factor line of sight from the orientation of each predicted branch.')


def ray_geometry(world,path,objects,obstacles=None):
    xyz = np.column_stack((path[:,:2],np.full(len(path),world.altitude)))
    origins = xyz[:,None,None,:]
    endpoints = objects[:,:,None,:]+_TARGET_POINTS
    rays = endpoints-origins
    length = np.linalg.norm(rays,axis=-1)
    good = (length<=25.+1e-12)&(length>1e-10)
    if len(world.static):
        good &= ~segment_aabb_intersects(origins[...,None,:],endpoints[...,None,:],
                                         world.static[:,0],world.static[:,1]).any(axis=-1)
    if obstacles is not None:
        low = obstacles-world.bus_half
        high = obstacles+world.bus_half
        good &= ~segment_aabb_intersects(origins[...,None,:],endpoints[...,None,:],
                                         low[:,:,None],high[:,:,None]).any(axis=-1)
    return rays,good


def frustum(yaw,rays,good):
    pitch = -np.pi/6
    c,s = np.cos(yaw[...,None,None]),np.sin(yaw[...,None,None])
    horizontal = c*rays[...,0]+s*rays[...,1]
    forward = np.cos(pitch)*horizontal+np.sin(pitch)*rays[...,2]
    right = -s*rays[...,0]+c*rays[...,1]
    up = -np.sin(pitch)*horizontal+np.cos(pitch)*rays[...,2]
    hit = good&(forward>1e-10)&(np.abs(right)<=forward*np.tan(np.deg2rad(50))+1e-12)
    hit &= np.abs(up)<=forward*np.tan(np.deg2rad(40))+1e-12
    return hit.sum(axis=-1)>=3


def observable_yaw_branches_fast(world,path,times,modes,dynamics,cycle_steps,wait_steps,preferred):
    targets,buses = world.predict(times)
    targets,buses = targets[:,modes],buses[:,modes]
    target_rays,target_los = ray_geometry(world,path,targets,buses)
    detected = frustum(path[:,4],target_rays,target_los)
    if preferred not in modes or np.all(targets==targets[:,:1]):
        return detected,[]

    bus_rays,bus_los = ray_geometry(world,path,buses[:,:,0,:])
    forecast = modes.index(preferred)
    truth = np.arange(len(modes))
    target_tokens = np.round(targets[:,:,:2]/.25).astype(int)
    bus_velocity = world.bus_velocity(times)[:,modes,0,:2]
    bus_tokens = np.round(np.concatenate((buses[:,:,0,:2],bus_velocity),axis=-1)/.25).astype(int)
    target_match = (target_tokens[:,:,None]==target_tokens[:,None]).all(axis=-1)
    bus_match = (bus_tokens[:,:,None]==bus_tokens[:,None]).all(axis=-1)
    support = np.ones((len(modes),len(modes)),dtype=bool)
    request_support = support.copy()
    yaw = np.full(len(modes),path[0,4])
    branches = []
    mode_bits = np.asarray([1<<mode for mode in modes])
    prior = world.weights[modes]
    limit = .95*dynamics.yaw_rate*dynamics.dt
    for start in range(0,len(path)-1,cycle_steps):
        finish = min(start+cycle_steps,len(path)-1)
        sl = slice(start+1,finish+1)
        take_preferred = request_support[:,forecast]
        yaws = np.empty((len(modes),finish-start))
        if start==0:
            yaws[:,:] = path[None,sl,4]
            yaw = yaws[:,-1].copy()
        else:
            weights = request_support*prior
            weights /= weights.sum(axis=1,keepdims=True)
            aim = np.einsum('ij,tjd->itd',weights,targets[sl,:,:2])
            aim[take_preferred] = targets[None,sl,forecast,:2]
            if not take_preferred.all():
                branches.append(dict(release_step=start,observation_step=start-wait_steps,
                                     masks=(request_support@mode_bits).tolist()))
            delta = aim-path[None,sl,:2]
            bearings = np.arctan2(delta[:,:,1],delta[:,:,0])
            nonzero = np.linalg.norm(delta,axis=-1)>1e-12
            for j in range(finish-start):
                error = np.arctan2(np.sin(bearings[:,j]-yaw),np.cos(bearings[:,j]-yaw))
                yaw = yaw+np.where(nonzero[:,j],np.clip(error,-limit,limit),0.)
                yaws[:,j] = yaw
        sees_target = frustum(yaws,target_rays[sl],target_los[sl])
        sees_bus = frustum(yaws,bus_rays[sl],bus_los[sl])
        detected[sl] = sees_target[truth,:,truth].T
        for j in range(finish-start):
            tick = start+j+1
            td,bd = sees_target[:,j],sees_bus[:,j]
            same_target = (td==td[truth,truth,None]) & (~td | target_match[tick])
            same_bus = (bd==bd[truth,truth,None]) & (~bd | bus_match[tick])
            support &= same_target & same_bus
            if tick==start+cycle_steps-wait_steps:
                request_support = support.copy()
    return detected,branches


class Planner(Parent):
    def _value_candidate(self,path,t,mask,credit,preferred):
        times = t+np.arange(len(path))*self.c.dt
        cycle = round((self.c.prefix_s+.3)/self.c.dt)
        wait = round(.3/self.c.dt)
        detections,branches = observable_yaw_branches_fast(
            self.w,path,times,self._worlds(mask),self.d,cycle,wait,preferred)
        self._chain_values.append(dict(states=path,credit_s=float(credit),detections=detections,
                                       branches=branches,preferred=preferred))
