"""Shared-prediction, vectorized accelerate/coast motion library.

The fixed half-second phase grid contains residual phases after execution of
a half-second prefix.  Geometry and observations remain the caller's job.
"""
from __future__ import annotations

import math
import numpy as np

from .flow_candidates_v5 import _inputs, _mean_target, extend_coast as _extend_coast

ACCELERATION_SECONDS = (.5, 1., 1.5, 2.)


def mean_target_prediction(world, times, weights):
    """Predict once at absolute times, using a fixed, normalized belief."""
    return _mean_target(world, np.asarray(times, dtype=np.float64), weights)


def track_yaw_batch(states, mean_targets, dynamics, first_new=1):
    """Fill yaw in-place; candidates share the same forecast and information.

    ``states`` is (candidate,time,5), or (time,5) for one trajectory.  The
    starting yaw is preserved.  The forecast is (time,2), indexed by the
    trajectory's absolute sample times, rather than by an actual hidden mode.
    """
    batch = np.asarray(states)
    if batch.ndim == 2:
        batch = batch[None]
    mean = np.asarray(mean_targets, dtype=np.float64)
    if batch.ndim != 3 or batch.shape[2] != 5 or mean.shape != (batch.shape[1], 2):
        raise ValueError('states and mean_targets must have compatible time dimensions')
    if not np.issubdtype(batch.dtype, np.floating):
        raise ValueError('states must have floating dtype')
    if first_new < 1 or first_new > batch.shape[1]:
        raise ValueError('first_new must preserve an existing starting yaw')
    limit = .95 * float(dynamics.yaw_rate) * float(dynamics.dt)
    for j in range(first_new, batch.shape[1]):
        delta = mean[j] - batch[:, j, :2]
        desired = np.arctan2(delta[:, 1], delta[:, 0])
        error = desired - batch[:, j-1, 4]
        change = np.arctan2(np.sin(error), np.cos(error))
        yaw = batch[:, j-1, 4] + np.clip(change, -limit, limit)
        batch[:, j, 4] = np.where(np.linalg.norm(delta, axis=1) < 1e-12,
                                  batch[:, j-1, 4], yaw)
    return states


def _duration_indices(durations, dt):
    requested = []
    for value in durations:
        value = float(value)
        if not math.isfinite(value) or value not in ACCELERATION_SECONDS:
            raise ValueError('durations must be a subset of (.5,1.,1.5,2.)')
        index = ACCELERATION_SECONDS.index(value)
        steps = int(round(value / dt))
        if not math.isclose(value / dt, steps, rel_tol=0, abs_tol=1e-8):
            continue
        if index not in requested:
            requested.append(index)
    return sorted(requested)


def flow_candidates(state, start_t, mask, world, horizon_s, dynamics, *,
                    durations=ACCELERATION_SECONDS):
    """Return dynamics-admitted float64 paths without velocity clipping.

    Identity zero is coast.  Other identities are
    ``1 + 4*direction + canonical_duration_index`` in the fixed duration grid,
    independently of the requested subset.  Continuous speed is bounded by
    the two endpoints of the affine acceleration phase and the coast speed.
    """
    initial, start_t, count, dt, weights = _inputs(
        state, start_t, mask, world, horizon_s, dynamics)
    duration_indices = _duration_indices(durations, dt)
    initial_speed = float(np.linalg.norm(initial[2:4]))
    if initial_speed > float(dynamics.vmax) + 1e-10:
        return []
    identities = [0]
    directions = [-1]
    accelerations = [np.zeros(2)]
    accelerating_times = [0.]
    for direction in range(8):
        angle = direction * math.pi / 4
        acceleration = .9 * float(dynamics.amax) * np.array(
            [math.cos(angle), math.sin(angle)], dtype=np.float64)
        for index in duration_indices:
            duration = ACCELERATION_SECONDS[index]
            if duration > horizon_s + 1e-10:
                continue
            identities.append(1 + 4*direction + index)
            directions.append(direction)
            accelerations.append(acceleration)
            accelerating_times.append(duration)
    acc = np.asarray(accelerations, dtype=np.float64)
    phase = np.asarray(accelerating_times, dtype=np.float64)
    final_v = initial[None, 2:4] + acc*phase[:, None]
    peaks = np.maximum(initial_speed, np.linalg.norm(final_v, axis=1))
    admissible = peaks <= float(dynamics.vmax) + 1e-10
    acc, phase, final_v, peaks = (array[admissible] for array in (acc, phase, final_v, peaks))
    ids = np.asarray(identities)[admissible]
    dirs = np.asarray(directions)[admissible]
    times = np.arange(count+1, dtype=np.float64)*dt
    accelerated = np.minimum(times[None], phase[:, None])
    coasting = np.maximum(times[None]-phase[:, None], 0.)
    states = np.empty((len(ids), count+1, 5), dtype=np.float64)
    states[:, :, :2] = (initial[None, None, :2]
        + initial[None, None, 2:4]*accelerated[:, :, None]
        + .5*acc[:, None, :]*accelerated[:, :, None]**2
        + final_v[:, None, :]*coasting[:, :, None])
    states[:, :, 2:4] = initial[None, None, 2:4] + acc[:, None, :]*accelerated[:, :, None]
    states[:, :, 4] = initial[4]
    states[:, 0] = initial
    mean = mean_target_prediction(world, start_t+times, weights)
    track_yaw_batch(states, mean, dynamics)
    mean_acc = np.diff(states[:, :, 2:4], axis=1)/dt
    yaw_rates = np.max(np.abs(np.diff(states[:, :, 4], axis=1)), axis=1)/dt
    paths = np.linalg.norm(np.diff(states[:, :, :2], axis=1), axis=2).sum(axis=1)
    energies = np.sum(mean_acc**2, axis=(1, 2))*dt
    result = []
    for i, identity in enumerate(ids):
        identity = int(identity)
        duration = float(phase[i])
        label = 'coast' if identity == 0 else f'flow_d{int(dirs[i])}_a{duration:g}'
        result.append(dict(states=states[i], valid=True, dt=dt, duration=count*dt,
            accel=mean_acc[i], anchor=states[i, -1, :2].tolist(),
            lastxy=states[i, -1, :2].tolist(),
            label='coast_only' if identity == 0 else 'accelerate_then_coast',
            flow_id=identity, flow_label=label, acceleration_xy=acc[i].tolist(),
            acceleration_s=duration, max_speed=float(peaks[i]),
            max_accel=float(np.linalg.norm(acc[i])), max_yaw_rate=float(yaw_rates[i]),
            path_m=float(paths[i]), energy=float(energies[i])))
    return result


def extend_coast(states, start_t, mask, world, horizon_s, dynamics):
    """Extend positions at the true terminal velocity, preserving stored samples."""
    return _extend_coast(states, start_t, mask, world, horizon_s, dynamics)
