"""Screen late common paths and recover a branch split through another view."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ravp.corridor_margin_v41 import corridor_geometry
from ravp.first_dispatch_v45 import build_corridor as dispatch
from ravp.handover_search_v48 import CorridorSearch, budgeted_candidates
from ravp.integrated_survey_v49 import projection_excluded
from ravp.late_observation_v45 import detection_tokens
from ravp.legacy_tail_route_v47 import reject_legacy_tail
from ravp.near_handover_screen_v48 import tail_status
from ravp.prefix_projection_v50 import lower_path_status


TAIL_FACETS = (0,1,4,5,6,7,11,12,16,17,18,19,22,23)


class LateSurvey(CorridorSearch):
    shifted_view = None

    def view(self, step, inner):
        if self.shifted_view is not None and (step,inner)==self.shifted_view[0]:
            return self.shifted_view[1]
        return super().view(step,inner)

    def repair(self, primary):
        """Use a nearer bus-side view that distinguishes a mode by a miss."""
        source = self.view(primary.step,False)
        immediate = primary.step+self.wait
        if source is None or immediate>=self.nominal or len(source[1])!=len(self.near):
            return None
        pose = source[0].copy()
        pose[:2] -= self.cfg.margin*self.basis[1]
        targets,traffic = self.world.predict(self.times[primary.step:primary.step+1])
        points = targets[0,self.near]
        aim = np.average(targets[0,:,:2],axis=0,weights=self.world.weights)-pose[:2]
        pose[-1] = np.arctan2(aim[1],aim[0])
        visible = self.world.camera(pose,points,traffic[0,self.near])
        bins = np.rint(points[:,:2]/.25).astype(int)
        if visible.all() or len(set(detection_tokens(visible,bins)))!=len(self.near):
            return None
        self.shifted_view = (primary.step,False),(pose,self.near[visible])
        handover = replace(primary.handover,upper=primary.handover.upper-self.d.dt)
        return replace(primary,cut=immediate,inner_view=False,handover=handover)


def infeasible(search, candidate, optical, swept):
    remaining = search.times[-1]-search.times[candidate.step]
    if remaining>3.2+1.e-7:
        return False
    args = search.times,candidate.cut,optical[0],*swept,search.d
    if tail_status(*args,directions=TAIL_FACETS)==2:
        return True
    return remaining>3.15 and lower_path_status(*args,search.geometry['body'])==2


def survey(args, geometry):
    search = LateSurvey(*args,geometry)
    primary = search.primary()
    if primary is None:
        return None
    checks = []
    for label,candidate in budgeted_candidates(search,primary):
        optical = search.optics(candidate)
        swept = search.obstacle_program(candidate)
        if optical is None or swept is None:
            checks.append(dict(candidate=label,status='missing_geometry'))
            continue
        if projection_excluded(search.times,candidate.cut,optical[0],*swept,search.d):
            checks.append(dict(candidate=label,status='excluded'))
            continue
        if infeasible(search,candidate,optical,swept):
            checks.append(dict(candidate=label,status='late_reach_excluded'))
            if search.times[-1]-search.times[primary.step]>3.15:
                return None
            candidate = search.repair(primary)
            if candidate is None:
                return None
            optical,swept = search.optics(candidate),search.obstacle_program(candidate)
            if optical is None or swept is None:
                return None
            if projection_excluded(search.times,candidate.cut,optical[0],*swept,search.d):
                return None
            label = 'view_repair'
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
        return dispatch(*args)
    geometry = corridor_geometry(*args)
    if geometry is None:
        return dispatch(*args)
    facade,wing = geometry['walls']
    if wing[1,0]-facade[1,0]<=.33:
        return None if reject_legacy_tail(*args) else dispatch(*args)
    if facade[0,1]-geometry['buses'][-1,0,1]<1.90:
        return dispatch(*args)
    return survey(args,geometry)
