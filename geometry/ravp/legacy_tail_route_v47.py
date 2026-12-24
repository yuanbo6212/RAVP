"""Use the post-split reachability screen on the short-wing legacy route."""
from __future__ import annotations

from ravp.corridor_margin_v41 import corridor_geometry
from ravp.corridor_tail_screen_v46 import excluded


def reject_legacy_tail(world, state, times, pending, modes, cfg, dynamics):
    """Send a certified-infeasible legacy corridor to the native fallback."""
    modes = list(modes)
    if modes != list(range(6)):
        return False
    geometry = corridor_geometry(world, state, times, pending, modes, cfg, dynamics)
    if geometry is None:
        return False
    facade, wing = geometry['walls']
    if wing[1, 0]-facade[1, 0] > .33:
        return False
    return excluded(geometry, times, cfg, dynamics, world.bus_amax)
