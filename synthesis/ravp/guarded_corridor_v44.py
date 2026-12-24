"""Select one online corridor solver from the current longitudinal overlap."""
from __future__ import annotations

from ravp.corridor_knots_v44 import build_corridor as narrow_bank
from ravp.corridor_margin_v41 import corridor_geometry
from ravp.prototype_corridor_v44 import build_corridor as wide_bank


def build_corridor(world,state,times,pending,modes,cfg,d):
    if modes!=list(range(6)):
        return None
    geom = corridor_geometry(world,state,times,pending,modes,cfg,d)
    if geom is None:
        return None
    main, wing = geom['walls']
    if wing[1,0]-main[1,0]<=.33:
        return None
    narrow = main[0,1]-geom['buses'][-1,0,1]<1.7
    generator = narrow_bank if narrow else wide_bank
    result = generator(world,state,times,pending,modes,cfg,d)
    if result is not None:
        result[2]['solver_family'] = 'reduced_knots' if narrow else 'compact_face_template'
    return result
