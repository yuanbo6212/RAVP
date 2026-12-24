"""Route the first delayed request to one corridor solver or native fallback."""
from __future__ import annotations

from ravp.corridor_margin_v41 import corridor_geometry
from ravp.corridor_traffic_margin_v43 import build_corridor as legacy
from ravp.prototype_corridor_v44 import build_corridor as template


def lane_class(world,state,times,pending,modes,cfg,d):
    if modes!=list(range(6)):
        return 'legacy'
    geometry = corridor_geometry(world,state,times,pending,modes,cfg,d)
    if geometry is None:
        return 'legacy'
    facade,wing = geometry['walls']
    if wing[1,0]-facade[1,0]<=.33:
        return 'legacy'
    terminal_gap = facade[0,1]-geometry['buses'][-1,0,1]
    return 'ordinary' if terminal_gap>=1.90 else 'template'


def build_corridor(world,state,times,pending,modes,cfg,d):
    route = lane_class(world,state,times,pending,modes,cfg,d)
    if route=='ordinary':
        # The caller will use the original generic V39 gate and remaining work.
        return None
    if route=='template':
        candidate = template(world,state,times,pending,modes,cfg,d)
        if candidate is not None:
            paths,block,meta = candidate
            return paths,block,dict(meta,v45_dispatch='compact_face_template')
    return legacy(world,state,times,pending,modes,cfg,d)
