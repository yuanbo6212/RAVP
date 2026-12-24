"""Forecast-only survey observations for a common delayed approach."""
from __future__ import annotations

import numpy as np

from ravp.fast_witness_v44 import shadow_facets
from ravp.reachable_split_v43 import forward_box
from ravp.windows_v2 import _TARGET_POINTS, collision_free


EPS = 1.e-8


def supported_near(world,time,basis):
    _,traffic=world.predict(np.asarray([time]))
    projected=traffic[0,:,0,:2]@basis[0]
    return np.flatnonzero(np.isclose(projected,projected.max(),atol=EPS,rtol=0.))


def detection_tokens(visible,encoded):
    """Exact target part of the measurable token for indistinguishable traffic."""
    marks=(None,*[tuple(row) for row in encoded])
    return [marks[mode+1] if detected else marks[0] for mode,detected in enumerate(visible)]


def survey_grid(world,geom,times,cfg,d):
    """Find clear-and-informative candidate poses in a relaxed reachable region."""
    basis=geom['basis']
    latest=geom['cut']-geom['wait']
    near=supported_near(world,times[-1],basis)
    frames=range(max(1,latest-7),latest+1)
    target,traffic=world.predict(times)
    admit=[]
    for step in frames:
        seen_time=times[step]
        token=np.rint(target[step,near,:2]/.25).astype(int)
        possible=len({tuple(p) for p in token})
        if possible<len(near)-1:
            continue
        box=forward_box(geom['body'],seen_time-times[0],d.vmax,d.amax)
        trial_target=target[step,near,:2]@basis.T
        lo=max(box[0][0],float(trial_target[:,0].mean())-9.8)
        hi=min(box[1][0],float(trial_target[:,0].mean())-1.1)
        if lo>=hi:
            continue
        ya=max(box[0][1],geom['walls'][1,1,1]+cfg.margin)
        yb=min(box[1][1],geom['walls'][0,0,1]-cfg.margin)
        coord=np.stack(np.meshgrid(np.arange(lo,hi+EPS,.16),np.arange(ya,yb+EPS,.13)),axis=-1).reshape(-1,2)
        if not len(coord):
            continue
        coords=coord@basis
        direction=np.average(target[step,:,:2],axis=0,weights=world.weights)-coords
        yaw=np.arctan2(direction[:,1],direction[:,0])
        state=np.c_[coords,np.zeros_like(coords),yaw]
        yes=np.ones(len(state),dtype=bool)
        for k in (int(near[0]),int(next(m for m in range(6) if m not in near))):
            yes &= collision_free(state,world.static,traffic[step,k],world.bus_half,
                                  altitude=world.altitude,margin=cfg.margin+.004)
        states,coord=state[yes],coord[yes]
        visibility=world.camera(states[:,None],target[step,near],traffic[step,near])
        interesting=[]
        separations=[]
        for i,row in enumerate(visibility):
            distinct=len(set(detection_tokens(row,token)))
            separations.append(distinct)
            if distinct==len(near):
                interesting.append(i)
        selected=np.asarray(interesting,dtype=int)
        admit.append(dict(step=step,clock_s=seen_time,mode_count=len(near),hypotheses=near,
                          quantized_targets=token,possible_positions=possible,
                          collision_free=len(states),max_distinct=max(separations,default=0),
                          local=coord[selected],points=states[selected],visible=visibility[selected]))
    return admit


class SurveyRays:
    """Create linear optical rows for pre-release target detections."""

    def __init__(self,world,times,basis,state,d):
        self.world=world
        self.times=times
        span=d.vmax*(times[-1]-times[0])
        self.bounds=(state[:2]-span,state[:2]+span)
        self.basis=basis
        self.target,self.traffic=world.predict(times)
        self.cache={}

    def faces(self,j,mode):
        key=(j,int(mode))
        if key not in self.cache:
            occ=self.traffic[j,mode,0]
            half=self.world.bus_half[0]
            boxes=(*self.world.static,np.asarray((occ-half,occ+half)))
            self.cache[key]=[
                [shadow_facets(point,box,self.world.altitude,*self.bounds) for box in boxes]
                for point in self.target[j,mode]+_TARGET_POINTS
            ]
        return self.cache[key]

    def rows(self,j,modes,view):
        selected=[]
        for mode in modes:
            rays=[]
            for k,boxes in enumerate(self.faces(j,mode)):
                limits=[]
                for shadow in boxes:
                    if shadow is None:
                        continue
                    if not len(shadow):
                        break
                    distances=shadow[:,:2]@view[:2]+shadow[:,2]
                    index=int(distances.argmax())
                    limits.append((float(distances[index]),shadow[index,:2]@self.basis.T,-shadow[index,2]))
                else:
                    rays.append((min((a for a,_,_ in limits),default=1.),k,limits))
            chosen=sorted(rays,key=lambda point:(-point[0],point[1]))[:3]
            if len(chosen)<3 or chosen[-1][0]<-EPS:
                return None
            selected.extend((normal,offset) for _,_,faces in chosen for _,normal,offset in faces)
        return selected


def add_survey(terminal_optics,step,survey):
    """Put survey constraints on a trajectory shared before any suffix can start."""
    (indices,first),right=terminal_optics
    return [(np.r_[step,indices],[survey,*first]),right]


def near_face_options(faces,cut,step,dt):
    """Change only near-bus shared topology around the planned survey."""
    yield 'original',faces
    split=2*cut
    for offset in (.7,.4,.2):
        around=2*max(1,step-round(offset/dt))
        alternate=faces.copy()
        alternate[:,0,:around]=0
        alternate[:,0,around:split]=3
        yield 'behind_then_above',alternate
    alternate=faces.copy()
    alternate[:,0,:split]=3
    yield 'above_before_split',alternate
