"""Allow one revised contact program when a shared continuation is infeasible."""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import numpy as np

from experiments.profile_direct_staggered_v58 import at_pose, terminal, StaggeredLP
from experiments.probe_staggered_transfer_v59 import classify
from ravp.joint_survey_v47 import collision_faces


def revise(search, candidate, optics, swept, clock, state):
    offset = round((clock[0] - search.times[0]) / search.d.dt)
    peer = candidate.cut - offset
    early = peer - 1
    observation = early - search.wait
    pose, _ = search.view(candidate.step, candidate.inner_view)
    local = pose[:2] @ search.basis.T
    scout = at_pose(search, clock, state, observation, local + [-.085, -.15], (1, 3, 5), (5,))
    peers = at_pose(search, clock, state, observation+1, local + [-.015, -.05], (1, 3), detected_only=True)
    original_faces, (centres, halves) = swept
    last_rays = terminal(search.world, clock, search.geometry, state, search.d, centres[offset:], halves)
    if scout is None or peers is None or last_rays is None:
        raise ValueError((scout is not None, peers is not None, last_rays is not None))

    # Shift the downstream contacts by one tick, with a half-tick adjustment
    # on the second peer face. The public observation/release clocks stay fixed.
    handover = candidate.handover
    dt = search.d.dt
    peer_contact = replace(handover, upper=handover.upper+.05-dt, lower=handover.lower-.10-.5*dt)
    wing_contact = replace(handover, lower=handover.lower-.15-dt, lower_wall=handover.lower_wall-.15-dt)
    wing, = np.flatnonzero(np.any(original_faces[0] == 0, axis=1) & (np.arange(len(halves)) >= 2))
    faces = np.concatenate((collision_faces(clock, peer_contact, len(halves), int(wing)),
        collision_faces(clock, wing_contact, len(halves), int(wing))[1:2]))
    keep = np.r_[0, np.arange(2, len(halves))]
    ticks, facets = optics[0][0]
    stored = [(j-offset, row) for j, row in zip(ticks, facets, strict=True) if j-offset > peer]
    combined = ([observation, observation+1, *[k for k, _ in stored]], [scout, peers, *[row for _, row in stored]])
    body = np.r_[state[:2] @ search.basis.T, state[2:4] @ search.basis.T]
    optimizer = StaggeredLP(clock, peer, early, body, search.d)
    program = optimizer.assemble((combined, ([], []), last_rays), schedules=faces[:, keep],
                                 obstacles=(centres[offset:, keep], halves[keep]))
    before = perf_counter()
    solution = program.solve(method='highs-ds')
    wall_ms = (perf_counter()-before)*1000.
    if solution is None:
        raise ValueError(('infeasible', local, handover, observation, peer))
    physical, reserve = optimizer.unpack(solution)
    return dict(physical=physical, times=clock, split1=early, split2=peer, slack=reserve, solver_ms=wall_ms)


def with_contact_fallback(standard, attempts):
    """Use the nominal plan if feasible, with one alternate LP on the same public state."""
    def build(*args):
        try:
            return standard(*args)
        except ValueError as error:
            if classify(error) != 'joint_lp':
                raise
        attempts['alternate_attempt'] += 1
        plan = revise(*args)
        attempts['alternate_lp_feasible'] += 1
        return plan
    return build
