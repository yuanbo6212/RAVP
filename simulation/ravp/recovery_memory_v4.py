"""Episode-local retention of previously verified conditional recovery tails.

Install receives complete, already admitted tails after a shared prefix. A
subsequent selection uses only current time, observable state and belief mask.
It copies an exact remaining sample suffix: no fitting, end-time extension or
deadline refresh occurs here. Geometry and changed forecasts are rechecked by
the planner before execution. The memory does not implement a switching rule;
the planner retains an incumbent on equal cost and installs a new policy only
after a strict improvement.
"""
from __future__ import annotations

import hashlib
import math
from numbers import Integral
import struct

import numpy as np


class RecoveryMemory:
    def __init__(self, dt=.1, prefix_s=.5):
        self.dt, self.prefix_s = float(dt), float(prefix_s)
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError('dt must be finite and positive')
        if not math.isfinite(self.prefix_s) or self.prefix_s <= 0:
            raise ValueError('prefix_s must be finite and positive')
        self.prefix_steps = int(round(self.prefix_s/self.dt))
        if self.prefix_steps < 1 or not math.isclose(self.prefix_s/self.dt, self.prefix_steps,
                                                    rel_tol=0., abs_tol=1e-8):
            raise ValueError('prefix_s must be an integer multiple of dt')
        self.reset()

    def reset(self):
        """Clear every policy field at an episode boundary."""
        self.policy_id = None
        self._creation_t = None
        self._start_t = None
        self._source_deadline = None
        self._branches = ()
        self.discard_reason = None

    @staticmethod
    def _positive_mask(value):
        if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
            raise ValueError('mask must be a positive integer')
        return int(value)

    def install(self, creation_t, start_t, branches, source_deadline=None):
        """Replace the episode's policy with immutable copied branch records.

        Branch masks normally form the predicted observation partition. If
        overlapping masks are supplied, select still requires a unique match
        and rejects ambiguous current beliefs. Invalid input leaves the
        previously installed policy intact.
        """
        creation_t, start_t = float(creation_t), float(start_t)
        if not math.isfinite(creation_t) or not math.isfinite(start_t):
            raise ValueError('creation_t and start_t must be finite')
        if not math.isclose(start_t-creation_t, self.prefix_s, rel_tol=0., abs_tol=1e-8):
            raise ValueError('start_t must equal creation_t + prefix_s')
        if source_deadline is not None:
            source_deadline = float(source_deadline)
            if not math.isfinite(source_deadline):
                raise ValueError('source_deadline must be finite or None')
        copied = []
        for branch in branches:
            mask = self._positive_mask(branch['mask'])
            states = np.array(branch['states'], dtype='<f8', copy=True, order='C')
            if states.ndim != 2 or states.shape[1] != 5 or len(states) < 2 or not np.all(np.isfinite(states)):
                raise ValueError('branch states must be finite shape (T,5), T >= 2')
            if not isinstance(branch['tail_id'], Integral) or isinstance(branch['tail_id'], bool):
                raise ValueError('tail_id must be an integer')
            anchor = np.array(branch['anchor'], dtype=float, copy=True)
            if anchor.shape != (2,) or not np.all(np.isfinite(anchor)):
                raise ValueError('anchor must be finite shape (2,)')
            states.flags.writeable = False
            state_digest = hashlib.sha256(states.tobytes(order='C')).digest()
            copied.append(dict(mask=mask, states=states, tail_id=int(branch['tail_id']),
                               anchor=tuple(float(x) for x in anchor),
                               end_t=start_t+(len(states)-1)*self.dt,
                               state_digest=state_digest))
        if not copied:
            raise ValueError('branches must be nonempty')
        # Sorting removes dependence on iteration order for the same policy.
        ordered = sorted(copied, key=lambda b: (b['mask'], b['state_digest']))
        digest = hashlib.sha256(b'RecoveryMemoryV4\0')
        digest.update(struct.pack('<d', creation_t))
        for branch in ordered:
            encoded_mask = str(branch['mask']).encode('ascii')
            digest.update(struct.pack('<I', len(encoded_mask)))
            digest.update(encoded_mask)
            digest.update(struct.pack('<Q', len(branch['states'])))
            digest.update(branch['states'].tobytes(order='C'))
        policy_id = digest.hexdigest()
        self.policy_id = policy_id
        self._creation_t, self._start_t = creation_t, start_t
        self._source_deadline = source_deadline
        self._branches = tuple(ordered)
        self.discard_reason = None
        return policy_id

    def _reject(self, reason):
        self.discard_reason = reason
        return None

    def select(self, t, state, mask):
        """Return a continuous, uniquely observation-compatible tail suffix.

        Returning None does not erase the stored policy. In particular a
        policy queried before its start remains available at its actual start.
        """
        if self.policy_id is None:
            return self._reject('empty')
        if not isinstance(mask, Integral) or isinstance(mask, bool) or mask <= 0:
            return self._reject('invalid_mask')
        mask = int(mask)
        t = float(t)
        state = np.asarray(state, dtype=float)
        if not math.isfinite(t) or state.shape != (5,) or not np.all(np.isfinite(state)):
            return self._reject('invalid_time_or_state')
        matching = [branch for branch in self._branches if mask & branch['mask'] == mask]
        if not matching:
            return self._reject('incompatible_mask')
        if len(matching) != 1:
            return self._reject('ambiguous_mask')
        branch = matching[0]
        if t < self._start_t-1e-8:
            return self._reject('not_started')
        if t > branch['end_t']+1e-8:
            return self._reject('expired')
        offset = (t-self._start_t)/self.dt
        index = int(round(offset))
        if index < 0 or index >= len(branch['states']) or not math.isclose(offset, index,
                                                                          rel_tol=0., abs_tol=1e-6):
            return self._reject('off_sample_grid')
        if len(branch['states'])-1-index < self.prefix_steps:
            return self._reject('insufficient_remaining_duration')
        if not np.allclose(state, branch['states'][index], rtol=0., atol=1e-6):
            return self._reject('state_discontinuity')
        suffix = branch['states'][index:].copy()
        suffix.flags.writeable = False
        self.discard_reason = None
        return dict(states=suffix, dt=self.dt, selected_t=t,
                    origin_policy_id=self.policy_id,
                    origin_creation_t=self._creation_t,
                    origin_start_t=self._start_t,
                    origin_end_t=branch['end_t'],
                    branch_mask=branch['mask'],
                    slice_start_index=index,
                    tail_id=branch['tail_id'], anchor=list(branch['anchor']),
                    source_deadline=self._source_deadline)

    def prefix(self, record):
        """Copy the next committed prefix of a selected retained tail.

        Installed curves may cross a cubic-to-hold boundary. The interval
        mean accelerations are reconstructed from recorded velocity changes;
        position samples remain the original curve, not a new fit.
        """
        states = np.asarray(record['states'], dtype=float)
        if states.ndim != 2 or states.shape[1] != 5 or len(states)-1 < self.prefix_steps:
            raise ValueError('record does not contain a complete retained prefix')
        if not np.all(np.isfinite(states)):
            raise ValueError('record states must be finite')
        if not math.isclose(float(record.get('dt', self.dt)), self.dt, rel_tol=0., abs_tol=1e-12):
            raise ValueError('record dt does not match memory dt')
        prefix_states = states[:self.prefix_steps+1].copy()
        acceleration = np.diff(prefix_states[:, 2:4], axis=0)/self.dt
        metadata = {key: value for key, value in record.items() if key not in ('states', 'dt')}
        if 'anchor' in metadata:
            metadata['anchor'] = list(metadata['anchor'])
        prefix_states.flags.writeable = False
        acceleration.flags.writeable = False
        return dict(metadata, states=prefix_states, accel=acceleration,
                    dt=self.dt, duration=self.prefix_steps*self.dt, valid=True,
                    path_m=float(np.linalg.norm(np.diff(prefix_states[:, :2],axis=0),axis=1).sum()),
                    energy=float((acceleration**2).sum()*self.dt),
                    prefix_kind='retained_polynomial')
