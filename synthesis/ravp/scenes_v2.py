"""Fixed development worlds for window-aware reacquisition planning."""
from dataclasses import dataclass
import numpy as np
from ravp.windows_v2 import visible

FAMILIES=('easy','static_corner','dynamic_crossing','mixed_gate','hard','covered_passage')

@dataclass
class World:
    family: str
    seed: int
    initial: np.ndarray
    anchors: np.ndarray
    static: np.ndarray
    weights: np.ndarray
    bus_half: np.ndarray
    speed: float
    fork_x: float
    bus_offset: float
    mirror: float
    altitude: float=3.
    bus_amax: float=1.5

    def predict(self,times):
        times=np.asarray(times,float)
        lead=times.shape
        target=np.zeros(lead+(6,3));bus=np.zeros(lead+(6,1,3))
        fork=(self.fork_x+2.)/self.speed
        for k in range(6):
            mode=k//2;sign=(-1.,1.)[k%2]
            x=-2.+self.speed*times
            y=np.full_like(times,-4.)
            if self.family not in ('easy','dynamic_crossing','covered_passage'):
                x=np.minimum(x,self.fork_x)
                if mode==0:y=np.where(times<=fork,-4.,-4.+self.speed*(times-fork))
                elif mode==1:x=np.where(times<=fork,x,self.fork_x+self.speed*(times-fork))
                else:y=np.where(times<=fork,-4.,-4.-.7*self.speed*(times-fork))
            target[...,k,:]=np.stack((x,self.mirror*y,np.full_like(times,.9)),axis=-1)
            if self.family=='easy':
                centre=np.stack((np.full_like(times,22.),np.full_like(times,18.),np.full_like(times,1.7)),axis=-1)
            else:
                # Both hidden futures have exactly the same physical past to 1.5s.
                tau=np.maximum(times-1.5,0.)
                lateral=np.where(tau<=1.,.5*self.bus_amax*tau*tau,self.bus_amax*(tau-.5))
                centre=np.stack((1.5+sign*lateral,-7.2+self.bus_offset+1.25*times,np.full_like(times,1.7)),axis=-1)
                centre[...,1]*=self.mirror
            bus[...,k,0,:]=centre
        return target,bus

    def bus_velocity(self,times):
        times=np.asarray(times,float)
        ans=np.zeros(times.shape+(6,1,3))
        for k in range(6):
            if self.family!='easy':
                ans[...,k,0,0]=(-1.,1.)[k%2]*self.bus_amax*np.clip(times-1.5,0.,1.)
                ans[...,k,0,1]=1.25*self.mirror
        return ans

    def camera(self,states,targets,buses=None):
        return visible(states,targets,self.static,buses,self.bus_half if buses is not None else None,
                       altitude=self.altitude)

    def observation_tokens(self,states,times):
        """Per-mode measurable histories, including nonterminal occluder evidence.

        states shape (T,5); output [mode][sample]. Sensor has exact geometric
        detections, and positions/velocities quantized to 0.25m / 0.25m/s.
        """
        states=np.asarray(states,float);times=np.asarray(times,float)
        target,bus=self.predict(times)
        td=self.camera(states[:,None,:],target,bus)
        # An object's own box must not occlude its own observation.
        bd=self.camera(states[:,None,:],bus[:,:,0,:],None)
        velocity=self.bus_velocity(times)
        tokens=[]
        for k in range(6):
            hist=[]
            for j in range(len(times)):
                tp=tuple(np.round(target[j,k,:2]/.25).astype(int)) if td[j,k] else None
                bp=tuple(np.round(np.r_[bus[j,k,0,:2],velocity[j,k,0,:2]]/.25).astype(int)) if bd[j,k] else None
                hist.append((bool(td[j,k]),tp,bp))
            tokens.append(tuple(hist))
        return tokens,td,bd

    def metadata(self):
        return dict(family=self.family,seed=self.seed,initial=self.initial.tolist(),anchors=self.anchors.tolist(),
            static=self.static.tolist(),weights=self.weights.tolist(),bus_half=self.bus_half.tolist(),
            speed=self.speed,fork_x=self.fork_x,bus_offset=self.bus_offset,mirror=self.mirror,altitude=self.altitude,
            bus_amax=self.bus_amax)


def make_world(family,seed):
    if family not in FAMILIES:raise ValueError(family)
    rng=np.random.default_rng(seed)
    mirror=1. if seed%2==0 else -1.
    speed=(2.05 if family=='hard' else 1.55)+rng.uniform(-.12,.12)
    fork_x=7. if family=='hard' else 4.5
    initial=np.array([-5.,-5.5,(-1.2 if family=='hard' else 0.),0.,0.])
    static=[]
    if family in ('static_corner','mixed_gate','hard'):
        static.append([[0.,-3.,0.],[fork_x-.5,3.5,7.]])
    if family=='mixed_gate':static.append([[6.5,1.,0.],[9.,6.,7.]])
    if family=='covered_passage':
        # Ground target enters below an actual roof; its path does not pass
        # through solid walls. Flight remains at z=3m above the roof.
        static.extend([[[3.,-5.1,1.8],[22.,-2.9,2.5]],
                       [[3.,-5.3,0.],[22.,-5.1,2.5]],
                       [[3.,-2.9,0.],[22.,-2.7,2.5]]])
    arr=np.asarray(static,float).reshape((-1,2,3))
    if mirror<0 and len(arr):
        lo,hi=arr[:,0,1].copy(),arr[:,1,1].copy()
        arr[:,0,1]=-hi;arr[:,1,1]=-lo
    initial[1]*=mirror
    target0=np.array([-2.,-4.*mirror])
    initial[4]=np.arctan2(target0[1]-initial[1],target0[0]-initial[0])
    anchors=np.array([(x,mirror*y) for y in (-6.,0.,6.) for x in (-4.,0.,4.,8.)])
    weights=np.array([.4,.35,.25]).repeat(2)/2
    world=World(family,seed,initial,anchors,arr,weights,np.array([[1.7,.9,1.7]]),
                speed,fork_x,float(rng.uniform(-.35,.35)),mirror)
    # Remove physically occupied anchors without selecting by planner score.
    keep=[]
    for p in anchors:
        xyz=np.r_[p,world.altitude]
        if not any(np.all(xyz>=lo-.36)&np.all(xyz<=hi+.36) for lo,hi in arr):keep.append(p)
    world.anchors=np.asarray(keep,float)
    tokens,det,_=world.observation_tokens(initial[None,:],np.array([0.]))
    if not np.all(det):raise ValueError('Initial target must be visible in every mode')
    if len(set(tokens))!=1:raise ValueError('Initial physical evidence must not reveal future mode')
    return world
