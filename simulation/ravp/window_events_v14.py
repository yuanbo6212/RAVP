"""Exact sampled tracking events on absolute task time.

``evaluate_events`` advances the frozen Tracking.update automaton for every
candidate and predicted mode.  Sensor index zero is the already-processed
snapshot.  A timely confirmed recovery immediately resets the automaton, so
the same rollout can contain several loss/recovery cycles.  Failure remains
absorbing, while raw missed-observation duration continues to accumulate.

Only samples at or before ``config.episode_s`` participate.  A planning
horizon ending before the task endpoint carries no terminal-visibility
penalty.  At the real endpoint, both unresolved loss and one/two-frame misses
are unconfirmed.  Deadline failure uses exactly ``t > deadline + 1e-8``;
ending a truncated horizon on its deadline does not itself declare failure.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import numpy as np


_EPS = 1e-8


def _get(value, key, default=None):
    return value.get(key, default) if isinstance(value, Mapping) else getattr(value, key, default)


def _counter(value, name):
    raw = _get(value, name, 0)
    if isinstance(raw, (bool, np.bool_)):
        raise ValueError(f'{name} must be a nonnegative integer')
    try:
        integer = int(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be a nonnegative integer') from exc
    if integer < 0 or integer != raw:
        raise ValueError(f'{name} must be a nonnegative integer')
    return integer


def _initial_fields(value, start):
    if not isinstance(value, Mapping) and not hasattr(value, 'misses'):
        raise TypeError('initial entries must be Tracking objects or tracking mappings')
    misses, seen = _counter(value, 'misses'), _counter(value, 'reid_run')
    lost, failed = bool(_get(value, 'lost', False)), bool(_get(value, 'failed', False))
    first, deadline = _get(value, 'first_miss'), _get(value, 'deadline')
    for name, number in (('first_miss', first), ('deadline', deadline)):
        if number is not None and not math.isfinite(float(number)):
            raise ValueError(f'initial {name} must be finite or None')
    if first is not None and float(first) > start + _EPS:
        raise ValueError('initial first_miss cannot be later than the snapshot')
    if (misses > 0 or lost) and first is None:
        raise ValueError('initial misses/loss require their original first_miss')
    if lost and deadline is None:
        raise ValueError('initial loss requires its absolute deadline')
    # The runtime records a confirmed event, then creates a fresh Tracking.
    # Accept the recorded pre-reset status as the same planning initial state.
    if bool(_get(value, 'recovered', False)) and not failed:
        return 0, 0, False, False, np.nan, np.nan
    return (misses, seen, lost, failed,
            np.nan if first is None else float(first),
            np.nan if deadline is None else float(deadline))


def evaluate_events(detections, times, initial, config):
    """Return exact event arrays of shape ``(B, K)`` for detections ``(B,T,K)``.

    ``initial`` is one Tracking (broadcast across modes), or a sequence of K
    Tracking objects.  Tracking mappings and mapping configs are also accepted.
    Inputs are never mutated.  All candidates share the same absolute sensor
    times; mode-specific initial counters/deadlines are retained independently.

    Returns ``failure``, ``deadline_failure``, ``terminal_unconfirmed`` (bool),
    ``loss_seconds`` and ``first_recovered_at`` (float, NaN if no new recovery).
    Loss duration is the right-endpoint sum of actual inter-sample intervals
    with a missed observation, excluding the snapshot and all post-task frames.
    The time axis must include each relevant sensor sample, including the task
    endpoint when the horizon crosses it; no extra observation is interpolated.
    """
    detections = np.asarray(detections)
    if detections.ndim != 3 or any(size < 1 for size in detections.shape):
        raise ValueError('detections must have nonempty shape (B, T, K)')
    if detections.dtype.kind != 'b':
        if not np.all((detections == 0) | (detections == 1)):
            raise ValueError('detections must be boolean or binary')
        detections = detections.astype(bool)
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or len(times) != detections.shape[1] or
            not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0)):
        raise ValueError('times must be finite, strictly increasing and match T')
    episode_s = float(_get(config, 'episode_s', 10.))
    recovery_s = float(_get(config, 'recovery_s', 4.))
    if not math.isfinite(episode_s) or episode_s <= 0:
        raise ValueError('episode_s must be positive and finite')
    if not math.isfinite(recovery_s) or recovery_s <= 0:
        raise ValueError('recovery_s must be positive and finite')
    loss_frames, reid_frames = _counter(config, 'loss_frames'), _counter(config, 'reid_frames')
    if loss_frames < 1 or reid_frames < 1:
        raise ValueError('loss_frames and reid_frames must be positive integers')
    if times[0] > episode_s + _EPS:
        raise ValueError('the snapshot cannot be after the task endpoint')
    covers_endpoint = times[-1] >= episode_s - _EPS
    if covers_endpoint and not np.any(np.abs(times - episode_s) <= _EPS):
        raise ValueError('a horizon covering episode_s must contain its sensor sample')

    B, _, K = detections.shape
    if isinstance(initial, Mapping) or hasattr(initial, 'misses'):
        mode_initial = [initial] * K
    elif isinstance(initial, Sequence) or isinstance(initial, np.ndarray):
        if len(initial) != K:
            raise ValueError('initial sequence length must equal K')
        mode_initial = initial
    else:
        raise TypeError('initial must be Tracking or a sequence of K Tracking objects')
    fields = [_initial_fields(value, times[0]) for value in mode_initial]
    # Only the time loop is sequential.  Every event transition operates on
    # the complete candidate x mode grid, without Python candidate/mode loops.
    misses = np.broadcast_to(np.array([v[0] for v in fields], dtype=np.int64), (B, K)).copy()
    seen = np.broadcast_to(np.array([v[1] for v in fields], dtype=np.int64), (B, K)).copy()
    lost = np.broadcast_to(np.array([v[2] for v in fields], dtype=bool), (B, K)).copy()
    failed = np.broadcast_to(np.array([v[3] for v in fields], dtype=bool), (B, K)).copy()
    first = np.broadcast_to(np.array([v[4] for v in fields]), (B, K)).copy()
    deadline = np.broadcast_to(np.array([v[5] for v in fields]), (B, K)).copy()
    loss_seconds = np.zeros((B, K), dtype=float)
    first_recovered_at = np.full((B, K), np.nan)

    for j in range(1, len(times)):
        if times[j] > episode_s + _EPS:
            break
        now = min(float(times[j]), episode_s)
        detected = detections[:, j, :]
        loss_seconds += (~detected) * (now - float(times[j-1]))
        active = ~failed
        was_lost = lost.copy()
        tracking = active & ~was_lost
        first = np.where(tracking & ~detected & np.isnan(first), now, first)
        misses = np.where(tracking, np.where(detected, 0, misses + 1), misses)
        first = np.where(tracking & detected, np.nan, first)
        triggered = tracking & (misses >= loss_frames)
        lost |= triggered
        deadline = np.where(triggered, first + recovery_s, deadline)
        seen = np.where(triggered, 0, seen)

        # Tracking.update's lost branch is entered only when already lost at
        # this sample's start; a newly triggered miss is not a re-ID sample.
        recovering = active & was_lost
        seen = np.where(recovering, np.where(detected, seen + 1, 0), seen)
        recovered = recovering & (seen >= reid_frames) & (now <= deadline + _EPS)
        first_recovered_at = np.where(recovered & np.isnan(first_recovered_at),
                                      now, first_recovered_at)
        failed |= active & np.isfinite(deadline) & (now > deadline + _EPS) & ~recovered
        lost &= ~recovered
        misses = np.where(recovered, 0, misses)
        seen = np.where(recovered, 0, seen)
        first = np.where(recovered, np.nan, first)
        deadline = np.where(recovered, np.nan, deadline)

    terminal_unconfirmed = (lost | (misses > 0)) & covers_endpoint
    return dict(failure=failed | terminal_unconfirmed,
                deadline_failure=failed,
                terminal_unconfirmed=terminal_unconfirmed,
                loss_seconds=loss_seconds,
                first_recovered_at=first_recovered_at)
