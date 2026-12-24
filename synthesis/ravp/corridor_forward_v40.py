"""Use the traffic-side corridor for both outward and forward motion."""
from __future__ import annotations

import numpy as np

from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.moving_corridor_v40 import build_corridor as base


def build_corridor(world,state,times,pending,modes,cfg,d):
    result = base(world,state,times,pending,modes,cfg,d)
    if result is None:
        return None
    paths,block,geometry = result
    source = geometry['yaw_source_side']
    if 1 not in source:
        return result
    lower_translation = paths[source.index(1)+1].copy()
    cut = block['release_step']
    target,buses = world.predict(times)
    basis = geometry['basis']
    delta = (target[-1,:,:2]-target[0,:,:2]) @ basis.T
    front = buses[-1,:,0,:2] @ basis[0]
    near = np.isclose(front,front[modes].max(),atol=1e-8,rtol=0.)
    straight = (delta[:,0]>1.) & (abs(delta[:,1])<.25*delta[:,0])
    updates = []
    for row,group in enumerate(block['groups'],start=1):
        if source[row-1] or not (near[group] & straight[group]).all():
            continue
        path = lower_translation.copy()
        aim = target[cut:,group,:2]-path[cut:,None,:2]
        bearings = aim/np.maximum(1e-12,np.linalg.norm(aim,axis=-1,keepdims=True))
        track_yaw_batch(path[None,cut:],path[cut:,:2]+bearings.mean(axis=1),d)
        paths[row] = path
        source[row-1] = 1
        updates.append(group)
    if updates:
        geometry['forward_traffic_groups'] = updates
    return paths,block,geometry
