"""Observation-time trajectory features with fixed recovery deadlines.

The input has shape (batch, sensor_times, worlds). Time zero in the array is
the already-observed planning state, so only sensor indices 1..T-1 generate
new loss/recovery events. A successful recovery resets the event tracker and
subsequent losses start a new episode. A missed deadline is absorbing.

``loss_age_integral`` is explicitly a *raw consecutive negative-observation*
feature, separate from the two-observation task confirmation state. At each
negative sample, raw miss age increases by that sensing interval; any positive
sample resets it to zero. The integral is the right-endpoint sum
``sum(interval * raw_miss_age_at_negative_sample)`` in seconds squared.
It is not a continuous exact integral or a calibrated identity-risk measure.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np


def _get(config, name, default):
    return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)


def trajectory_features(det, times, initial_tracking, cfg):
    """Return dict of (batch, worlds) feature arrays, without planner imports.

    Keys:
      loss_time: sampled negative-observation duration in seconds.
      loss_age_integral: right-endpoint raw miss-age sum in seconds squared.
      max_loss_age: longest raw negative-observation run duration in seconds.
      recovery_events: new timely confirmed recoveries after the planning start.
      deadline_failure: absorbing initial/new fixed-deadline failure flag.
      pending_lost: a triggered loss remains unresolved (including a failed one).
      terminal_miss: the final geometric observation is negative.
      terminal_miss_count: consecutive negative samples at the final instant.
      minimum_recovery_margin: minimum deadline minus confirmation time across
        timely recoveries. The compatibility field recovery_margin_s also
        includes deadline minus final time when a triggered loss is pending.
      minimum_window_margin: minimum min(deadline, visible-window close) minus
        confirmation time across timely recoveries, clipped below at zero.
      window_margin_penalty: per-recovery sum exp(-window_margin/prefix_s).
      terminal_loss_age: operational time since the current first_miss sample,
        including short pre-trigger misses and one-frame positive interruptions
        within an unresolved lost episode. It resets at confirmed recovery.
      pending_age: the same operational age for triggered unresolved losses only.
      pending_deadline_slack_s: fixed deadline minus final time, or recovery_s.
        Both minimum margins use recovery_s when no new recovery occurred.
      raw_age_initialization_exact: whether the initial raw run is known. Pass
        optional initial raw_miss_age/raw_miss_count to recover it exactly after
        a loss; ordinary Tracking.misses freezes after the loss trigger.

    initial_tracking is one observed-history mapping shared by all candidates
    and conditional worlds. It supports the existing fields misses, first_miss,
    lost, deadline, reid_run, recovered and failed. A pre-start recovered flag
    resets the tracker without counting that past event as a new recovery.
    """
    observations = np.asarray(det)
    if observations.ndim != 3 or any(n < 1 for n in observations.shape):
        raise ValueError('det must have nonempty shape (batch, sensor_times, worlds)')
    if observations.dtype.kind != 'b':
        if not np.all((observations == 0) | (observations == 1)):
            raise ValueError('det must contain boolean or binary observations')
        observations = observations.astype(bool)
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or len(times) != observations.shape[1] or
            not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0)):
        raise ValueError('times must be finite, strictly increasing and match det time axis')
    if not isinstance(initial_tracking, Mapping):
        raise TypeError('initial_tracking must be a mapping')
    dt = float(_get(cfg, 'dt', .1))
    recovery_s = float(_get(cfg, 'recovery_s', 4.))
    prefix_s = float(_get(cfg, 'prefix_s', .5))
    loss_frames_raw = _get(cfg, 'loss_frames', 3)
    reid_frames_raw = _get(cfg, 'reid_frames', 2)
    loss_frames, reid_frames = int(loss_frames_raw), int(reid_frames_raw)
    if (not math.isfinite(dt) or dt <= 0 or not math.isfinite(recovery_s) or recovery_s <= 0 or
            not math.isfinite(prefix_s) or prefix_s <= 0 or
            loss_frames != loss_frames_raw or reid_frames != reid_frames_raw or
            loss_frames < 1 or reid_frames < 1):
        raise ValueError('Require positive finite dt/recovery_s and positive integer frame thresholds')
    B, _, K = observations.shape
    shape = (B, K)
    initial_misses = int(initial_tracking.get('misses', 0))
    initial_seen = int(initial_tracking.get('reid_run', 0))
    if initial_misses < 0 or initial_seen < 0:
        raise ValueError('Initial counters must be nonnegative')
    initial_first = initial_tracking.get('first_miss')
    initial_deadline = initial_tracking.get('deadline')
    initial_lost = bool(initial_tracking.get('lost', False))
    initial_failed = bool(initial_tracking.get('failed', False))
    initial_recovered = bool(initial_tracking.get('recovered', False))
    if initial_first is not None:
        initial_first = float(initial_first)
        if not math.isfinite(initial_first) or initial_first > times[0] + 1e-8:
            raise ValueError('Initial first_miss must be finite and no later than planning start')
    if initial_deadline is not None:
        initial_deadline = float(initial_deadline)
        if not math.isfinite(initial_deadline):
            raise ValueError('Initial deadline must be finite')
    if initial_misses > 0 and initial_first is None and not initial_recovered:
        raise ValueError('Nonzero initial misses require the original first_miss timestamp')
    if initial_lost and (initial_first is None or initial_deadline is None):
        raise ValueError('A current lost episode needs its original first_miss and fixed deadline')
    if initial_lost and not math.isclose(initial_deadline, initial_first + recovery_s,
                                        rel_tol=0., abs_tol=1e-7):
        raise ValueError('Initial deadline differs from the configured loss-origin recovery budget')

    failed = np.full(shape, initial_failed, dtype=bool)
    lost = np.full(shape, initial_lost, dtype=bool)
    misses = np.full(shape, initial_misses, dtype=np.int64)
    seen = np.full(shape, initial_seen, dtype=np.int64)
    first = np.full(shape, np.nan if initial_first is None else initial_first, dtype=float)
    deadline = np.full(shape, np.nan if initial_deadline is None else initial_deadline, dtype=float)
    if initial_recovered and not initial_failed:
        lost.fill(False); misses.fill(0); seen.fill(0); first.fill(np.nan); deadline.fill(np.nan)

    # Existing raw negative duration is zero if the current geometric sample
    # is positive, even if the task still awaits a second confirming sample.
    supplied_raw_age = initial_tracking.get('raw_miss_age')
    supplied_raw_count = initial_tracking.get('raw_miss_count')
    if supplied_raw_age is not None:
        old_age = float(supplied_raw_age)
        if not math.isfinite(old_age) or old_age < 0:
            raise ValueError('raw_miss_age must be finite and nonnegative')
        exact_raw = True
    elif initial_lost and not initial_recovered:
        # For a lost episode, misses is frozen at the trigger count. A
        # one-frame glimpse may have interrupted the raw run, so use the
        # guaranteed lower bound of zero rather than an inferred long segment.
        old_age = 0.
        exact_raw = False
    else:
        old_age = (times[0]-initial_first+dt) if initial_first is not None else initial_misses*dt
        exact_raw = True
    if supplied_raw_count is not None:
        old_raw_count = int(supplied_raw_count)
        if old_raw_count != supplied_raw_count or old_raw_count < 0:
            raise ValueError('raw_miss_count must be a nonnegative integer')
    else:
        old_raw_count = int(round(old_age/dt))
    raw_age = np.where(~observations[:, 0, :], max(0., old_age), 0.).astype(float)
    raw_run = np.where(~observations[:, 0, :], old_raw_count, 0).astype(np.int64)
    raw_exact = np.full(shape, exact_raw, dtype=bool) | observations[:, 0, :]
    max_age = raw_age.copy()
    age_integral = np.zeros(shape, dtype=float)
    loss_time = np.zeros(shape, dtype=float)
    recovery_events = np.zeros(shape, dtype=np.int64)
    margin = np.full(shape, recovery_s, dtype=float)
    minimum_window_margin = np.full(shape, recovery_s, dtype=float)
    window_penalty = np.zeros(shape, dtype=float)
    # The predicted visible interval closes at the first later false sensor
    # time. An interval still visible at the horizon closes at last_time+dt;
    # this is an explicitly truncated predicted window, not evidence beyond it.
    close_times = np.empty(observations.shape, dtype=float)
    next_false = np.full(shape, times[-1]+dt, dtype=float)
    for j in range(len(times)-1, -1, -1):
        next_false = np.where(observations[:, j, :], next_false, times[j])
        close_times[:, j, :] = next_false

    for j in range(1, len(times)):
        now, interval = times[j], times[j]-times[j-1]
        detected = observations[:, j, :]
        raw_age = np.where(detected, 0., raw_age+interval)
        raw_run = np.where(detected, 0, raw_run+1)
        loss_time += (~detected)*interval
        age_integral += (~detected)*raw_age*interval
        max_age = np.maximum(max_age, raw_age)

        active = ~failed
        not_lost = active & ~lost
        starting = not_lost & ~detected & (misses == 0)
        first = np.where(starting, now, first)
        misses = np.where(not_lost, np.where(detected, 0, misses+1), misses)
        first = np.where(not_lost & detected, np.nan, first)
        triggering = not_lost & (misses >= loss_frames)
        deadline = np.where(triggering, first+recovery_s, deadline)
        seen = np.where(triggering, 0, seen)
        lost |= triggering
        seen = np.where(active & lost, np.where(detected, seen+1, 0), seen)

        recovered_now = active & lost & (seen >= reid_frames) & (now <= deadline+1e-8)
        recovery_events += recovered_now
        margin = np.where(recovered_now, np.minimum(margin, deadline-now), margin)
        window_margin = np.maximum(0., np.minimum(deadline, close_times[:, j, :])-now)
        minimum_window_margin = np.where(recovered_now,
                                          np.minimum(minimum_window_margin, window_margin),
                                          minimum_window_margin)
        # Mask before exponentiation so inactive NaN deadlines cannot leak into
        # the numerical cost or JSON results.
        event_margin = np.where(recovered_now, window_margin, 0.)
        window_penalty += np.where(recovered_now, np.exp(-event_margin/prefix_s), 0.)
        # A confirmed event is retained in the features, then a fresh tracking
        # episode begins; terminal invisibility cannot erase a prior recovery.
        lost &= ~recovered_now
        misses = np.where(recovered_now, 0, misses)
        seen = np.where(recovered_now, 0, seen)
        first = np.where(recovered_now, np.nan, first)
        deadline = np.where(recovered_now, np.nan, deadline)
        failed |= active & lost & (now > deadline+1e-8)

    terminal_loss_age = np.where(np.isfinite(first), np.maximum(0., times[-1]-first), 0.)
    pending_age = np.where(lost, terminal_loss_age, 0.)
    pending_slack = np.where(lost, deadline-times[-1], recovery_s)
    return dict(loss_time=loss_time, loss_age_integral=age_integral, max_loss_age=max_age,
                recovery_events=recovery_events, deadline_failure=failed, pending_lost=lost,
                terminal_miss=~observations[:, -1, :], terminal_miss_count=raw_run,
                recovery_margin_s=np.where(lost, np.minimum(margin, pending_slack), margin),
                minimum_recovery_margin=margin.copy(),
                minimum_window_margin=minimum_window_margin, window_margin_penalty=window_penalty,
                terminal_loss_age=terminal_loss_age, pending_age=pending_age,
                pending_deadline_slack_s=pending_slack, raw_age_initialization_exact=raw_exact)
