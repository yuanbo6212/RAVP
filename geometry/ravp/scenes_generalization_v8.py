"""Prespecified new map suite; admission uses continuous physical checks only.

World prediction, sensor and metadata are exactly the frozen V2 interfaces.
The suite never constructs a planner or evaluates a tracking outcome.
"""
from __future__ import annotations

from collections import Counter
import copy
from functools import lru_cache
import hashlib
import json
from numbers import Integral

import numpy as np

from .scenes_v2 import FAMILIES, World

VERSION = 'independent_geometry_v8_20261117_corridor2'
CHECK_END_S = 16.
MAX_ATTEMPTS = 2000
TARGET_HALF = np.array([.25, .25, .5])
CONTACT_CLEARANCE = .05
LATE_PROBABILITY = dict(easy=.5, static_corner=.5, dynamic_crossing=.7,
                        mixed_gate=.5, hard=.75, covered_passage=.25)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _poly_hits(coefficients, lower, upper):
    """Quadratic/linear path vs closed AABB via its exact face partitions."""
    c = np.asarray(coefficients, dtype=float)
    lo, hi = np.asarray(lower), np.asarray(upper)
    times = [0., 1.]
    for axis in range(3):
        for bound in (lo[axis], hi[axis]):
            equation = c[:, axis].copy()
            equation[0] -= bound
            while len(equation) > 1 and equation[-1] == 0.:
                equation = equation[:-1]
            if len(equation) > 1:
                for root in np.polynomial.polynomial.polyroots(equation):
                    if abs(root.imag) < 1e-9 and -1e-10 <= root.real <= 1.+1e-10:
                        times.append(float(np.clip(root.real, 0., 1.)))
    times = sorted(set(times))
    probes = times+[(a+b)/2 for a, b in zip(times, times[1:])]
    for u in probes:
        point = c[0]+u*c[1]+u*u*c[2]
        if np.all(point >= lo-1e-10) and np.all(point <= hi+1e-10):
            return True
    return False


def _target_pieces(world, mode):
    fork = (world.fork_x+2.)/world.speed
    knots = sorted(set([0., CHECK_END_S]+([fork] if 0. < fork < CHECK_END_S else [])))
    for a, b in zip(knots, knots[1:]):
        target, _ = world.predict(np.array([a, b]))
        yield a, b, np.array([target[0, mode], target[1, mode]-target[0, mode], np.zeros(3)])


def _bus_piece(world, mode, a, b):
    _, bus = world.predict(np.array([a, b]))
    velocity = world.bus_velocity(np.array([a]))[0, mode, 0]
    first = bus[0, mode, 0]
    linear = (b-a)*velocity
    return np.array([first, linear, bus[1, mode, 0]-first-linear])


def validate_physical_world(world):
    """Return all rejection reasons over 0..16s, including actor contacts."""
    reasons = set()
    point = np.r_[world.initial[:2], world.altitude]
    for lo, hi in world.static:
        if np.all(point >= lo-.35) and np.all(point <= hi+.35):
            reasons.add('initial_uav_static_clearance')
    _, initial_bus = world.predict(np.array([0.]))
    if any(np.all(np.abs(point-centre) <= world.bus_half[0]+.35)
           for centre in initial_bus[0, :, 0]):
        reasons.add('initial_uav_bus_clearance')
    tokens, detection, _ = world.observation_tokens(world.initial[None], np.array([0.]))
    if not np.all(detection):
        reasons.add('initial_target_not_visible')
    if len(set(tokens)) != 1:
        reasons.add('initial_future_mode_leak')
    for mode in (0, 2, 4):
        for _, _, c in _target_pieces(world, mode):
            for lo, hi in world.static:
                if _poly_hits(c, lo-TARGET_HALF-CONTACT_CLEARANCE,
                              hi+TARGET_HALF+CONTACT_CLEARANCE):
                    reasons.add('target_static_contact')
    bus_knots = [0., 1.5, 2.5, CHECK_END_S]
    for mode in (0, 1):
        for a, b in zip(bus_knots, bus_knots[1:]):
            c = _bus_piece(world, mode, a, b)
            for lo, hi in world.static:
                if _poly_hits(c, lo-world.bus_half[0]-CONTACT_CLEARANCE,
                              hi+world.bus_half[0]+CONTACT_CLEARANCE):
                    reasons.add('bus_static_contact')
    fork = (world.fork_x+2.)/world.speed
    knots = sorted(set(bus_knots+([fork] if 0. < fork < CHECK_END_S else [])))
    half = TARGET_HALF+world.bus_half[0]+CONTACT_CLEARANCE
    for mode in range(6):
        for a, b in zip(knots, knots[1:]):
            target, _ = world.predict(np.array([a, b]))
            tc = np.array([target[0, mode], target[1, mode]-target[0, mode], np.zeros(3)])
            if _poly_hits(tc-_bus_piece(world, mode, a, b), -half, half):
                reasons.add('target_bus_contact')
    return sorted(reasons)


def _world_from_metadata(meta):
    values = copy.deepcopy(meta)
    for key in ('initial', 'anchors', 'static', 'weights', 'bus_half'):
        values[key] = np.asarray(values[key], dtype=float)
    values['static'] = values['static'].reshape((-1, 2, 3))
    return World(**values)


def _sample(family, index, rng):
    mirror = 1. if index % 2 == 0 else -1.
    late = bool(rng.random() < LATE_PROBABILITY[family])
    offset = float(rng.uniform(-5., -2.) if late else rng.uniform(2.5, 3.5))
    speed = float(rng.uniform(2.15, 2.6) if late else
                  rng.uniform(1.9, 2.3) if family == 'hard' else rng.uniform(1.2, 2.15))
    fork = float(rng.uniform(8.0, 11.5) if late else
                 rng.uniform(6., 9.) if family == 'hard' else rng.uniform(3.5, 7.0))
    initial = np.array([rng.uniform(-6.6, -3.8), rng.uniform(-6.8, -5.0),
        rng.uniform(-1.7, -.7) if family == 'hard' else rng.uniform(-.5, .8),
        rng.uniform(-.45, .45), 0.])
    boxes = []
    if family in ('static_corner', 'mixed_gate', 'hard'):
        x0 = rng.uniform(-1.3, 1.4)
        x1 = fork-rng.uniform(.65, 1.5)
        # The bus follows two diagonal roads after 2.5s. Put the main
        # building between their inflated corridors, rather than sampling
        # a building across a road and repeatedly rejecting it.
        right_clear_y = (x1-4.31+1.2*offset)/1.2
        left_clear_y = (-1.31+1.2*offset-x0)/1.2
        after_acceleration_y = -3.175+offset
        y0 = max(rng.uniform(-3.1, 1.5), right_clear_y,
                 left_clear_y, after_acceleration_y)+rng.uniform(.1, .45)
        boxes.append([[x0, y0, 0.], [x1, y0+rng.uniform(3., 5.8), rng.uniform(5., 8.)]])
    if family in ('mixed_gate', 'hard'):
        # A separated northern block forms a gap above the main building.
        # Its range is inside the widening central road-free region.
        x0 = rng.uniform(-.7, .8)
        y0 = boxes[0][1][1]+rng.uniform(.9, 2.2)
        boxes.append([[x0, y0, 0.], [min(fork-.8, x0+rng.uniform(1.1, 3.3)),
                      y0+rng.uniform(2.5, 5.0), rng.uniform(4.5, 7.5)]])
    if family == 'covered_passage':
        start = rng.uniform(11., 14.) if late else rng.uniform(4.0, 8.5)
        end = start+rng.uniform(3., 6.)
        south, north = -4.-rng.uniform(.8, 1.4), -4.+rng.uniform(.8, 1.4)
        bottom, top = rng.uniform(1.75, 1.95), rng.uniform(2.3, 2.55)
        thickness = rng.uniform(.18, .35)
        boxes.extend([[[start, south, bottom], [end, north, top]],
            [[start, south-thickness, 0.], [end, south, top]],
            [[start, north, 0.], [end, north+thickness, top]]])
    # Public peripheral blocks change the map beyond perturbing the old corner.
    for _ in range(1+index % 2):
        left = bool(rng.integers(0, 2))
        x = rng.uniform(-12., -8.) if left else rng.uniform(12., 17.)
        y = rng.uniform(-11., -7.) if rng.integers(0, 2) else rng.uniform(7., 12.)
        boxes.append([[x, y, 0.], [x+rng.uniform(1.1, 3.8), y+rng.uniform(1.1, 3.8),
                                  rng.uniform(3.8, 8.)]])
    static = np.asarray(boxes, dtype=float).reshape((-1, 2, 3))
    if mirror < 0:
        lo, hi = static[:, 0, 1].copy(), static[:, 1, 1].copy()
        static[:, 0, 1], static[:, 1, 1] = -hi, -lo
    initial[1] *= mirror
    initial[3] *= mirror
    target0 = np.array([-2., -4.*mirror])
    initial[4] = float(np.arctan2(*(target0-initial[:2])[::-1]))
    xs = np.array([-4., 0., 4., 8.])*rng.uniform(.85, 1.25)+rng.uniform(-.8, .8)
    ys = np.array([-6., 0., 6.])*rng.uniform(.85, 1.2)+rng.uniform(-.8, .8)
    anchors = np.array([(x, mirror*y) for y in ys for x in xs])
    keep = [p for p in anchors if not any(np.all(np.r_[p, 3.] >= lo-.36) and
        np.all(np.r_[p, 3.] <= hi+.36) for lo, hi in static)]
    world = World(family, 1000+index, initial, np.asarray(keep).reshape((-1, 2)), static,
        np.array([.4, .35, .25]).repeat(2)/2, np.array([[1.7, .9, 1.7]]),
        speed, fork, offset, mirror)
    return world, ('late' if late else 'early')


@lru_cache(maxsize=None)
def _generate(family, index):
    rng = np.random.default_rng(np.random.SeedSequence([20261117, 8, FAMILIES.index(family), index]))
    attempts = []
    for attempt in range(1, MAX_ATTEMPTS+1):
        world, traffic = _sample(family, index, rng)
        metadata = world.metadata()
        reasons = validate_physical_world(world)
        attempts.append(dict(attempt=attempt, traffic=traffic, reasons=reasons,
            candidate_sha256=_digest(metadata), candidate_metadata=metadata))
        if not reasons:
            return metadata, dict(family=family, index=index, seed=1000+index,
                accepted_attempt=attempt, rejection_count=attempt-1,
                rejection_reasons=dict(Counter(reason for row in attempts for reason in row['reasons'])),
                accepted_world_sha256=_digest(metadata), accepted_traffic=traffic, attempts=attempts)
    raise RuntimeError(f'Physical scene admission exhausted {MAX_ATTEMPTS} attempts for {family}/{index}; '
                       f'reasons={dict(Counter(r for row in attempts for r in row["reasons"]))}')


def make_generalization_world(family, index):
    if family not in FAMILIES:
        raise ValueError(family)
    if not isinstance(index, Integral) or isinstance(index, bool) or index < 0:
        raise ValueError('index must be a nonnegative integer')
    metadata, generation = _generate(family, int(index))
    world = _world_from_metadata(metadata)
    world.generation_manifest = copy.deepcopy(generation)
    return world


def suite_manifest():
    entries = []
    for family in FAMILIES:
        for index in range(10):
            metadata, generation = _generate(family, index)
            entries.append(dict(world=copy.deepcopy(metadata), generation=copy.deepcopy(generation)))
    return dict(version=VERSION, families=list(FAMILIES), indexes=list(range(10)),
        seeds=list(range(1000, 1010)), maps=60, modes=list(range(6)), task_conditions=360,
        technical_indexes='nonnegative indexes outside 0..9, e.g.2000; excluded from this suite',
        max_attempts=MAX_ATTEMPTS, physical_check_interval_s=[0., CHECK_END_S],
        admission='initial visibility/nonleakage/UAV clearance; continuous target-static, bus-static and target-bus noncontact',
        target_half_xyz=TARGET_HALF.tolist(), actor_contact_clearance_m=CONTACT_CLEARANCE,
        late_traffic_prior_probability=LATE_PROBABILITY.copy(),
        early_bus_offset_range=[2.5, 3.5], late_bus_offset_range=[-5., -2.],
        sampling='family/index SeedSequence; speed and fork ranges conditioned on early/late traffic; geometry has no planner-dependent acceptance',
        design_notes=[
            'Before suite freeze, the first geometry-only trial exhausted 2000 draws at mixed_gate/index7: 1991 bus-static contacts; no map or planner run was omitted.',
            'corridor2 places the main building between analytic bus corridors and the second block beyond its north face; full continuous contact validation remains unchanged.',
            'No tracking, recovery, visibility duration or planner success is used for map acceptance.'],
        suite_world_sha256=_digest([entry['world'] for entry in entries]), entries=entries)
