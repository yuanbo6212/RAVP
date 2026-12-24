"""Bound the first structured search to the directly releasable window plan."""
from __future__ import annotations

from ravp.single_release_span_v58 import _build_span


def build_corridor(world, state, times, pending, modes, cfg, dynamics):
    """Return a verified-span candidate or enter the planner's native rolling fallback.

    The native window planner allocates and audits the fallback after this
    builder declines. Limit this first request to one structured attempt so
    unsuccessful corridor retries leave time for that fallback.
    """
    return _build_span((world, state, times, pending, modes, cfg, dynamics))
