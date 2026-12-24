"""Retain V48 candidate ranking with a lower-overhead projection screen."""
from __future__ import annotations

from ravp.corridor_margin_v41 import corridor_geometry
from ravp.first_dispatch_v45 import build_corridor as dispatch
from ravp.handover_search_v48 import online_bank
from ravp.legacy_tail_route_v47 import reject_legacy_tail
from ravp.near_handover_screen_v48 import corner_deficit


def projection_excluded(times, cut, optics, schedules, obstacles, dynamics):
    return corner_deficit(times,cut,optics,schedules,obstacles,dynamics)>1.e-6


def build_corridor(world, state, times, pending, modes, cfg, dynamics):
    args = world,state,times,pending,modes,cfg,dynamics
    if list(modes)!=list(range(6)):
        return dispatch(*args)
    geometry = corridor_geometry(*args)
    if geometry is None:
        return dispatch(*args)
    facade,wing = geometry['walls']
    if wing[1,0]-facade[1,0]<=.33:
        return None if reject_legacy_tail(*args) else dispatch(*args)
    if facade[0,1]-geometry['buses'][-1,0,1]<1.90:
        return dispatch(*args)
    return online_bank(*args,geometry,excluded=projection_excluded)
