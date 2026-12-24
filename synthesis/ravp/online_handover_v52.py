"""Select nearby crossover schedules using the public observation forecast."""
from __future__ import annotations

from dataclasses import replace

from ravp import integrated_survey_v50 as frozen
from ravp import joint_refinement_v50 as previous


def ready(search, candidate):
    optical = search.optics(candidate)
    sweeps = search.obstacle_program(candidate)
    if optical is None or sweeps is None:
        return None
    return optical,sweeps


def projection_excludes(search, candidate, optical, sweeps):
    return frozen.projection_excluded(search.times,candidate.cut,optical[0],*sweeps,search.d)


def tail_excludes(search, candidate, optical, sweeps):
    return previous.tail_status(search.times,candidate.cut,optical[0],*sweeps,search.d,
                                directions=previous.TAIL_FACETS)==2


def timing_shift(candidate, **offsets):
    handover = candidate.handover
    return replace(candidate,handover=replace(handover,**{key:getattr(handover,key)+value
                                                         for key,value in offsets.items()}))


def survey(args, geometry, *, trace=None):
    search = frozen.LateSurvey(*args,geometry)
    primary = search.primary()
    if primary is None:
        return None
    checks = [] if trace is None else trace
    for label,candidate in frozen.budgeted_candidates(search,primary):
        program = ready(search,candidate)
        if program is None:
            checks.append(dict(candidate=label,status='missing_geometry'))
            continue
        optical,sweeps = program
        if projection_excludes(search,candidate,optical,sweeps):
            checks.append(dict(candidate=label,status='excluded'))
            continue
        remaining = search.times[-1]-search.times[candidate.step]
        if 3.2+1.e-7 < remaining <= 3.2+search.d.dt+1.e-7:
            if previous.preview_infeasible(search,candidate,optical,sweeps):
                checks.append(dict(candidate=label,status='prefix_excluded'))
                candidate = timing_shift(candidate,far=.5*search.d.dt)
                sweeps = search.obstacle_program(candidate)
                if sweeps is None or previous.preview_infeasible(search,candidate,optical,sweeps):
                    checks.append(dict(candidate='far_handover',status='prefix_excluded'))
                    return None
                label = 'far_handover'
        elif remaining <= 3.2+1.e-7:
            earlier = remaining>3.15
            if earlier and previous.preview_infeasible(search,candidate,optical,sweeps):
                return None
            if tail_excludes(search,candidate,optical,sweeps):
                checks.append(dict(candidate=label,status='late_reach_excluded'))
                if earlier:
                    shift = .5*search.d.dt
                    repair = timing_shift(candidate,upper=-shift,lower=shift)
                    sweeps = search.obstacle_program(repair)
                    if sweeps is None:
                        return None
                    label = 'handover_repair'
                    if projection_excludes(search,repair,optical,sweeps):
                        checks.append(dict(candidate=label,status='excluded'))
                        repair = timing_shift(replace(candidate,handover=primary.handover),
                                              upper=-search.d.dt,lower=-search.d.dt)
                        sweeps = search.obstacle_program(repair)
                        label = 'near_handover'
                        if sweeps is None or projection_excludes(search,repair,optical,sweeps):
                            checks.append(dict(candidate=label,status='excluded'))
                            return None
                        if tail_excludes(search,repair,optical,sweeps):
                            checks.append(dict(candidate=label,status='late_reach_excluded'))
                            return None
                    candidate = repair
                else:
                    candidate = search.repair(primary)
                    if candidate is None:
                        return None
                    program = ready(search,candidate)
                    if program is None:
                        return None
                    optical,sweeps = program
                    label = 'view_repair'
                if projection_excludes(search,candidate,optical,sweeps):
                    checks.append(dict(candidate=label,status='excluded'))
                    return None
        bank = search.solve(candidate,optical,sweeps)
        checks.append(dict(candidate=label,status='materialized' if bank is not None else 'failed'))
        if bank is None:
            return None
        rows,block,proof = bank
        return rows,block,dict(proof,v48_dispatch=label,v48_considered=tuple(checks))
    return None


def build_corridor(world, state, times, pending, modes, cfg, dynamics):
    args = world,state,times,pending,modes,cfg,dynamics
    if list(modes)!=list(range(6)):
        return frozen.dispatch(*args)
    geometry = frozen.corridor_geometry(*args)
    if geometry is None:
        return frozen.dispatch(*args)
    facade,wing = geometry['walls']
    if wing[1,0]-facade[1,0]<=.33:
        return None if frozen.reject_legacy_tail(*args) else frozen.dispatch(*args)
    if facade[0,1]-geometry['buses'][-1,0,1]<1.90:
        return frozen.dispatch(*args)
    return survey(args,geometry)
