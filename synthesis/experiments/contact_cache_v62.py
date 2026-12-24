"""Shares ray constraints and the fixed dynamics between two contact programs."""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import numpy as np

from experiments.contact_fallback_v62 import collision_faces
from experiments.profile_direct_staggered_v58 import StaggeredLP, at_pose, terminal


def cached_compiler(standard, attempts):
    def compile_plan(search, candidate, optics, swept, clock, state):
        d, basis = search.d, search.basis
        offset = round((clock[0]-search.times[0])/d.dt)
        peer = candidate.cut-offset
        early = peer-1
        observation = early-search.wait
        pose, _ = search.view(candidate.step, candidate.inner_view)
        local = pose[:2] @ basis.T
        scout = at_pose(search, clock, state, observation, local+[-.085,-.15], (1,3,5), (5,))
        if scout is None:
            # The V59 search owns the already published scout-only repair.
            return standard(search, candidate, optics, swept, clock, state)
        peers = at_pose(search, clock, state, observation+1, local+[-.015,-.05], (1,3), detected_only=True)
        old_faces, (centres, halves) = swept
        last = terminal(search.world, clock, search.geometry, state, d, centres[offset:], halves)
        if peers is None or last is None:
            raise ValueError((True, peers is not None, last is not None))
        wing, = np.flatnonzero(np.any(old_faces[0] == 0, axis=1) & (np.arange(len(halves)) >= 2))
        ticks, facets = optics[0][0]
        stored = [(j-offset, row) for j, row in zip(ticks, facets, strict=True) if j-offset>peer]
        combined = ([observation, observation+1, *[j for j, _ in stored]],
                    [scout, peers, *[row for _,row in stored]])
        state_body = np.r_[state[:2] @ basis.T, state[2:4] @ basis.T]
        model = StaggeredLP(clock, peer, early, state_body, d)
        keep = np.r_[0, np.arange(2, len(halves))]
        obstacles = centres[offset:,keep], halves[keep]
        handover = candidate.handover
        peer_default = replace(handover, upper=handover.upper+.05, lower=handover.lower-.10)
        mode5_default = replace(handover, lower=handover.lower-.15, lower_wall=handover.lower_wall-.15)
        choices = ((peer_default, mode5_default),
                   (replace(peer_default, upper=peer_default.upper-d.dt, lower=peer_default.lower-.5*d.dt),
                    replace(mode5_default, lower=mode5_default.lower-d.dt,
                            lower_wall=mode5_default.lower_wall-d.dt)))
        for index, (pair_faces, early_faces) in enumerate(choices):
            attempts['alternate_attempt'] += index
            faces = np.concatenate((collision_faces(clock, pair_faces, len(halves), int(wing)),
                                    collision_faces(clock, early_faces, len(halves), int(wing))[1:2]))
            program = model.assemble((combined, ([], []), last), schedules=faces[:,keep], obstacles=obstacles)
            start = perf_counter()
            result = program.solve(method='highs-ds')
            elapsed = (perf_counter()-start)*1000.
            if result is not None:
                attempts['alternate_lp_feasible'] += index
                rows, slack = model.unpack(result)
                return dict(physical=rows, times=clock, split1=early, split2=peer, slack=slack, solver_ms=elapsed)
        raise ValueError(('infeasible', local, handover, observation, peer))
    return compile_plan
