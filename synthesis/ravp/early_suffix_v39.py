"""Bounded road-relative continuations for observed early-trunk groups."""
from __future__ import annotations

import numpy as np

from ravp.bridged_windows_v27 import staged_paths


# First intent fraction of the remaining task, then the two velocity intents
# expressed in road/lateral coordinates as fractions of the platform speed.
# Inward turns carry longitudinal motion before rounding the far corner.
# The other movements create separation from the traffic lane before advancing.
INWARD = (
    (.42, ((.95, -1/12), (4/15, -2/3))),
    (.36, ((1., -1/30), (11/30, -11/15))),
)
STRAIGHT = (
    (.52, ((23/60, 1/3), (37/60, 19/30))),
    (.46, ((.45, 7/20), (7/10, 1/2))),
)
OUTWARD = (
    (.52, ((11/30, 3/10), (13/15, 8/15))),
    (.60, ((5/12, 3/10), (13/15, 2/5))),
)
PROGRAMS = (INWARD, STRAIGHT, OUTWARD)


def _intent_classes(displacement, road, lateral):
    forward = displacement @ road
    cross = displacement @ lateral
    turn = np.maximum(.2, .25 * abs(forward))
    return np.select((cross < -turn, cross > turn), (0, 2), default=1)


def suffix_paths(world, state, times, group, cfg, dyn, road, lateral, limit=2):
    """Generate at most two physical rows with one observed group's yaw aim."""
    times = np.asarray(times, dtype=float)
    group = list(group)
    if not group or len(times) < 2 or limit <= 0:
        return np.empty((0, len(times), 5))

    targets, _ = world.predict(times)
    supported = targets[:, group, :2]
    aim = np.average(supported, axis=1, weights=world.weights[group])
    end = np.searchsorted(times, cfg.episode_s + 1e-8, side='right') - 1
    if end < 1:
        return np.empty((0, len(times), 5))
    classes = _intent_classes(supported[end] - supported[0], road, lateral)
    mass = np.bincount(classes, weights=world.weights[group], minlength=len(PROGRAMS))
    ordered = np.argsort(-mass, kind='stable')
    present = ordered[mass[ordered] > 0]

    # A group may still support distinct turns. Offer the main ones to the
    # shared-group audit with the same yaw aim, without treating them as known.
    programs = (PROGRAMS[present[0]] if len(present) == 1 else
                tuple(PROGRAMS[category][0] for category in present[:2]))
    selected = programs[:min(2, limit)]
    switches = np.array([[max(1, round(ratio * end))] for ratio, _ in selected])
    basis = np.stack((road, lateral))
    desired = np.asarray([intents for _, intents in selected]) @ basis
    return staged_paths(state, aim, dyn, switches, dyn.vmax * desired)


def build_suffixes(world, common_state, times_after_cut, group, cfg, dyn, *, road, lateral):
    return suffix_paths(world, common_state, times_after_cut, group, cfg, dyn, road, lateral)
