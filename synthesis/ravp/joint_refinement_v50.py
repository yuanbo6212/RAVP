"""Use a short preview certificate to choose the appropriate late repair."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ravp import integrated_survey_v50 as previous
from ravp.near_handover_screen_v48 import AXIS_FACETS, tail_status
from ravp.prefix_projection_v50 import lower_path_status


TAIL_FACETS = tuple(sorted((*AXIS_FACETS,4,19)))


def preview_infeasible(search, candidate, optical, swept):
    """Check only the common path from the delayed state to the preview frame."""
    frames, groups = optical[0][0]
    step = candidate.step
    if step<2 or len(frames)==0 or frames[0]!=step or step>candidate.cut:
        return False
    faces,(centres,half) = swept
    prefix_schedule = np.broadcast_to(faces[0,:,:2*step],(2,faces.shape[1],2*step))
    preview_only = [([],[]),([step],[groups[0]])]
    return lower_path_status(search.times[:step+1],step-1,preview_only,prefix_schedule,
                             (centres[:step+1],half),search.d,search.geometry['body'])==2


def survey(args, geometry):
    search = previous.LateSurvey(*args,geometry)
    primary = search.primary()
    if primary is None:
        return None
    checks = []
    for label,candidate in previous.budgeted_candidates(search,primary):
        optical = search.optics(candidate)
        swept = search.obstacle_program(candidate)
        if optical is None or swept is None:
            checks.append(dict(candidate=label,status='missing_geometry'))
            continue
        if previous.projection_excluded(search.times,candidate.cut,optical[0],*swept,search.d):
            checks.append(dict(candidate=label,status='excluded'))
            continue
        remaining = search.times[-1]-search.times[candidate.step]
        if remaining<=3.2+1.e-7:
            earlier = remaining>3.15
            if earlier and preview_infeasible(search,candidate,optical,swept):
                return None
            if tail_status(search.times,candidate.cut,optical[0],*swept,search.d,
                           directions=TAIL_FACETS)==2:
                checks.append(dict(candidate=label,status='late_reach_excluded'))
                if earlier:
                    shift = .5*search.d.dt
                    handover = replace(candidate.handover,upper=candidate.handover.upper-shift,
                                       lower=candidate.handover.lower+shift)
                    candidate = replace(candidate,handover=handover)
                    label = 'handover_repair'
                else:
                    candidate = search.repair(primary)
                    if candidate is None:
                        return None
                    optical = search.optics(candidate)
                    label = 'view_repair'
                swept = search.obstacle_program(candidate)
                if optical is None or swept is None:
                    return None
                if previous.projection_excluded(search.times,candidate.cut,optical[0],*swept,search.d):
                    return None
        bank = search.solve(candidate,optical,swept)
        if bank is None:
            return None
        rows,block,proof = bank
        checks.append(dict(candidate=label,status='materialized'))
        return rows,block,dict(proof,v48_dispatch=label,v48_considered=tuple(checks))
    return None


def build_corridor(world, state, times, pending, modes, cfg, dynamics):
    args = world,state,times,pending,modes,cfg,dynamics
    if list(modes)!=list(range(6)):
        return previous.dispatch(*args)
    geometry = previous.corridor_geometry(*args)
    if geometry is None:
        return previous.dispatch(*args)
    facade,wing = geometry['walls']
    if wing[1,0]-facade[1,0]<=.33:
        return None if previous.reject_legacy_tail(*args) else previous.dispatch(*args)
    if facade[0,1]-geometry['buses'][-1,0,1]<1.90:
        return previous.dispatch(*args)
    return survey(args,geometry)
