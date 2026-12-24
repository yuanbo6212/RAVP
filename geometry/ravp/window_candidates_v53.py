"""Rank forecast-conditioned crossover and observation-window alternatives."""
from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np

from ravp import online_handover_v52 as previous
from ravp.near_handover_screen_v48 import AXIS_FACETS, _SparseTail, corner_deficit


VIEW_LIMIT = 4
PROPOSAL_LIMIT = 24
SCREEN_LIMIT = 2
FULL_LIMIT = 2


def poses(search, primary):
    period = round(search.cfg.prefix_s/search.d.dt)+search.wait
    final = search.nominal-search.wait
    ranks = tuple(dict.fromkeys((primary.ranks,(0,0),(1,0),(0,1))))
    steps = range(max(1,primary.step-1),min(final,primary.step+2)+1)
    positions = product(sorted(steps,key=lambda k:abs(k-primary.step)),(primary.inner_view,not primary.inner_view))
    views=[]
    for step,inner in positions:
        view=search.view(step,inner)
        if view is not None:
            views.append((step,inner,view))
            if len(views)==VIEW_LIMIT:
                break
    for step,inner,view in views:
        for cut in range(max(step+search.wait,primary.cut-1),min(primary.cut+1,search.nominal)+1):
            if 0<cut%period<=search.wait:
                continue
            for rank in ranks:
                yield replace(primary,step=step,cut=cut,inner_view=inner,ranks=rank),view


def shifts(search):
    # Coordinates are upper, lower, and far contact offsets in half frames.
    near = ((-2,-2),(-1,-1),(-1,1),(0,-1),(0,-2),(-2,0),(1,-1),(0,0))
    for (upper,lower),far in product(near,(-2,-1,0,1,2)):
        yield (.5*search.d.dt*upper,.5*search.d.dt*lower,.5*search.d.dt*far)


def crossover_measures(search, candidate, obstacles):
    centres,half = obstacles
    scope = search.times
    h = candidate.handover
    cut = scope[candidate.cut]
    up,lo = h.upper-cut,h.lower-cut
    if min(up,lo)<=0. or h.far>=min(h.upper,h.lower):
        return None
    near = centres[:,0]
    separation = (np.interp(h.upper,scope,near[:,1])-np.interp(h.lower,scope,near[:,1])
                  +2.*half[0,1])
    move = (.5*search.d.amax*(up*up+lo*lo)+search.d.vmax*abs(up-lo)
            +.25*search.d.amax*search.d.dt**2)
    far_x = np.interp(h.far,scope,centres[:,1,0])+half[1,0]
    near_x = np.interp(h.far,scope,near[:,0])-half[0,0]
    wall_y = search.geometry['walls'][0,0,1]-search.cfg.margin
    far_y = np.interp(h.far,scope,centres[:,1,1])+half[1,1]
    return move-separation,min(near_x-far_x,wall_y-far_y)


def proposals(search, primary):
    base=search.obstacle_program(primary)
    if base is None:
        return
    obstacles=base[1]
    prepared, measures, proposed = {},{},[]
    variants=[(u,l,f,previous.timing_shift(primary,upper=u,lower=l,far=f).handover)
              for u,l,f in shifts(search)]
    seen=set()
    for candidate,view in poses(search,primary):
        pose_key=candidate.step,candidate.inner_view,candidate.ranks
        if pose_key not in prepared:
            prepared[pose_key]=search.optics(candidate)
        optical=prepared[pose_key]
        if optical is None:
            continue
        target_pose=view[0][:2]@search.basis.T
        preview_rows=optical[0][0][1][0]
        optical_reserve=min((float(normal@target_pose-offset) for normal,offset in preview_rows),default=0.)
        for u,l,f,handover in variants:
            key=candidate.step,candidate.cut,candidate.inner_view,optical[1],handover
            if key in seen:
                continue
            seen.add(key)
            clock=candidate.cut,handover
            if clock not in measures:
                measures[clock]=crossover_measures(search,replace(candidate,handover=handover),obstacles)
            separation=measures[clock]
            if separation is None or min(separation)<-1.e-6:
                continue
            motion,far=separation
            shift=.25*(abs(u)+abs(l)+abs(f))+.04*(candidate.cut-candidate.step-search.wait)
            proposed.append((min(motion,far)+.25*optical_reserve-shift,
                             motion,far,shift,optical_reserve,candidate,handover,optical))
    ordered=sorted(proposed,key=lambda row:-row[0])[:PROPOSAL_LIMIT]
    screened={}
    for _,motion,far,shift,optical_reserve,candidate,handover,optical in ordered:
        selected=replace(candidate,handover=handover)
        swept=search.obstacle_program(selected)
        key=optical[1],handover
        if key not in screened:
            screened[key]=corner_deficit(search.times,candidate.cut,optical[0],*swept,search.d)
        deficit=screened[key]
        if deficit<=1.e-6:
            score=min(-deficit,motion,far)+.25*optical_reserve-shift
            yield score,selected,optical,swept


def coarse_reserve(search, candidate, optical, swept, models):
    if candidate.cut not in models:
        models[candidate.cut]=_SparseTail(len(search.times),candidate.cut,search.d,AXIS_FACETS)
    model=models[candidate.cut]
    program=model.assemble(optical[0],schedules=swept[0],obstacles=swept[1])
    start=search.geometry['body']
    program.bounds[:4,0]=np.maximum(program.bounds[:4,0],start)
    program.bounds[:4,1]=np.minimum(program.bounds[:4,1],start)
    solution=program.solve()
    return None if solution is None else float(solution[-1])


def search_windows(args, geometry, observed):
    search=previous.frozen.LateSurvey(*args,geometry)
    primary=search.primary()
    if primary is None:
        return None
    screened, models, checks = [],{},[]
    full_room=FULL_LIMIT-int(any(note['status']=='failed' for note in observed))
    horizon=round(search.cfg.prefix_s/search.d.dt)+search.wait
    direct=primary.step+search.wait
    immediate=None
    if direct<primary.cut and (direct%horizon==0 or direct%horizon>search.wait):
        immediate=replace(primary,cut=direct)
        prepared=previous.ready(search,immediate)
        if prepared is not None:
            optical,swept=prepared
            if not previous.projection_excludes(search,immediate,optical,swept):
                reserve=coarse_reserve(search,immediate,optical,swept,models)
                checks.append(dict(candidate='immediate_release',status='coarse_admission' if reserve is not None
                                   else 'coarse_excluded',optical_bound_m=reserve))
                if reserve is not None:
                    bank=search.solve(immediate,optical,swept)
                    full_room-=1
                    checks.append(dict(candidate='immediate_release',status='materialized' if bank is not None else 'failed'))
                    if bank is not None:
                        rows,block,proof=bank
                        return rows,block,dict(proof,v48_dispatch='window_search',v48_considered=tuple((*observed,*checks)))
                    if full_room==0:
                        return None
    ordered=sorted((proposal for proposal in proposals(search,primary) if proposal[1]!=immediate),
                   key=lambda row:-row[0])
    screen_room=SCREEN_LIMIT-int(any(note['candidate']=='immediate_release' for note in checks))
    for prior, candidate,optical,swept in ordered[:screen_room]:
        reserve=coarse_reserve(search,candidate,optical,swept,models)
        checks.append(dict(candidate='window_search',status='coarse_admission' if reserve is not None else
                           'coarse_excluded',optical_bound_m=reserve,preference=prior))
        if reserve is not None:
            screened.append((reserve,prior,candidate,optical,swept))
    for _,_,candidate,optical,swept in sorted(screened,key=lambda row:(-row[0],-row[1]))[:full_room]:
        bank=search.solve(candidate,optical,swept)
        checks.append(dict(candidate='window_search',status='materialized' if bank is not None else 'failed'))
        if bank is not None:
            rows,block,proof=bank
            return rows,block,dict(proof,v48_dispatch='window_search',v48_considered=tuple((*observed,*checks)))
    return None


def build_corridor(world, state, times, pending, modes, cfg, dynamics):
    request=world,state,times,pending,modes,cfg,dynamics
    baseline=previous.frozen
    if list(modes)!=list(range(6)):
        return baseline.dispatch(*request)
    geometry=baseline.corridor_geometry(*request)
    if geometry is None:
        return baseline.dispatch(*request)
    facade,wing=geometry['walls']
    if wing[1,0]-facade[1,0]<=.33:
        return None if baseline.reject_legacy_tail(*request) else baseline.dispatch(*request)
    if facade[0,1]-geometry['buses'][-1,0,1]<1.90:
        return baseline.dispatch(*request)
    observed=[]
    bank=previous.survey(request,geometry,trace=observed)
    return bank if bank is not None else search_windows(request,geometry,observed)
