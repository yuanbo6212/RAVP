"""Generate causal first-window handovers from the predicted corridor support."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from itertools import product
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ravp import handover_search_v48, late_rebuild_v58 as cached, terminal_grid_v61
from ravp.execution_schedule_v13 import buffer_slice
from ravp.fast_convex_v44 import FixedSplitLP
from ravp.fast_witness_v44 import compact_bank
from ravp.flow_candidates_v6 import track_yaw_batch
from ravp.reachable_split_v43 import clip, forward_box
from ravp.timed_traffic_v42 import NORMALS


@dataclass(frozen=True)
class Limits:
    max_lp: int = 2
    max_recipes: int = 72
    wall_ms: float = 65.
    expanded: bool = False
    banks: int = 1


def ranked_candidates(search, primary, expanded):
    """Explore adjacent causal release clocks, contact faces and terminal supports."""
    d, times, wait = search.d, search.times, search.wait
    cadence = wait+round(search.cfg.prefix_s/d.dt)
    half = d.dt/2
    baseline = primary.handover
    minimum_wall = min(baseline.lower_wall, baseline.lower+3*d.dt)
    preferred_later = (times[-1]-times[primary.step]) <= 3.2+1.e-7
    selected = baseline if preferred_later or primary.ranks[0]==0 else replace(
        baseline, upper=baseline.upper-half, lower=baseline.lower+half)
    schedules = [selected, replace(selected, lower_wall=minimum_wall), baseline,
                 replace(selected, upper=selected.upper-half, lower=selected.lower+half),
                 replace(selected, upper=selected.upper+half, lower=selected.lower+half),
                 replace(selected, upper=selected.upper+half, lower=selected.lower-half,
                         lower_wall=minimum_wall),
                 replace(selected, upper_wall=selected.upper_wall-2*half, lower_wall=minimum_wall),
                 replace(selected, far=selected.far+2*half, lower_wall=minimum_wall),
                 replace(selected, lower=selected.lower-2*half, lower_wall=minimum_wall)]
    ranks = tuple(dict.fromkeys((primary.ranks,(0,0),(1,0),(0,1),(0,2),(2,0),(1,1),(0,3),(2,1),(0,4),(3,0),(4,0))))
    if expanded:
        offsets = sorted(product((0,-1,1,-2,2,-4,4),(0,1,-1,2,-2,3,-3,5,-5),
                                 (0,1,-1,2,-2,3,-3),(0,-2,2,-4,4,-8,8)),
                         key=lambda x:abs(x[0])+abs(x[1])+abs(x[2])+.5*abs(x[3]))
        for far,upper,lower,wing in offsets:
            change = selected.lower+lower*half
            for lower_wall in (minimum_wall+wing*half, selected.lower_wall+wing*half, change+3*d.dt+wing*half):
                if change-.1<=lower_wall<times[-1]:
                    schedules.append(replace(selected, far=selected.far+far*half, upper=selected.upper+upper*half,
                                             lower=change, lower_wall=lower_wall))
        ranks = tuple(dict.fromkeys((*ranks,*product(range(5),repeat=2))))
    views = []
    for step, inner in dict.fromkeys(((primary.step,primary.inner_view),(primary.step,not primary.inner_view),
            (primary.step+1,False),(primary.step-1,False),(primary.step+1,True),(primary.step-1,True),
            (primary.step+2,False),(primary.step-2,False))):
        if not 0<step<len(times)-2 or search.view(step,inner) is None:
            continue
        estimate = search.predict_schedule(step,inner)
        cuts = (step+wait, estimate.cut, step+wait+1, search.nominal, step+wait+2)
        for cut in dict.fromkeys(cuts):
            if step+wait<=cut<len(times)-2 and (cut%cadence==0 or cut%cadence>wait):
                views.append((step,inner,cut))
    if not views:
        return
    schedules = tuple(dict.fromkeys(schedules))
    # Candidate order traverses cost shells without allocating a Cartesian grid.
    horizon = len(schedules)+2*len(ranks)+3*len(views)
    for cost in range(horizon):
        for k, (step,inner,cut) in enumerate(views[:1+cost//3]):
            for i, rank in enumerate(ranks[:1+(cost-3*k)//2]):
                j = cost-3*k-2*i
                if j<len(schedules):
                    yield replace(primary,step=step,inner_view=inner,cut=cut,handover=schedules[j],ranks=rank)


def _face_bounds(clock, body, steps, planes, centres, halves, cut, dynamics):
    delay = (clock-clock[0])[:,None]
    low,high = forward_box(body,delay,dynamics.vmax,dynamics.amax)
    bounds = np.stack([np.broadcast_to(low,(2,*low.shape)),np.broadcast_to(high,(2,*high.shape))]).copy()
    for arm in range(2):
        for shift, active in ((-1,steps>(cut if arm else 0)),(0,steps<len(clock)-1)):
            if arm:
                active &= steps>=cut
            tick = steps[active]
            faces = planes[arm][:,2*tick+shift].T
            axis = faces%2
            sign = NORMALS[faces,axis]
            center = np.take_along_axis(centres[tick],axis[...,None],axis=2)[...,0]
            half = halves[np.arange(len(halves))[None],axis]
            edge = center+sign*half
            for side,update in ((0,np.maximum.at),(1,np.minimum.at)):
                mask = sign>0 if side==0 else sign<0
                ids = np.broadcast_to(tick[:,None],axis.shape)[mask]
                update(bounds[side,arm], (ids,axis[mask]), edge[mask]+(-1 if side==0 else 1)*1.e-7)
    return bounds


def projected_status(clock, body, cut, optics, planes, centres, halves, dynamics):
    """Exclude a fixed program only by relaxed position and speed projections."""
    steps = np.arange(len(clock))
    low,high = _face_bounds(clock,body,steps,planes,centres,halves,cut,dynamics)
    if np.any(low>high+1.e-7):
        return 'axis_face'
    for arm, (ticks, groups) in enumerate(optics):
        for tick,rays in zip(ticks,groups,strict=True):
            idx = 0 if tick<=cut else arm
            lo,hi = low[idx,tick],high[idx,tick]
            points = [np.array((x,y)) for x,y in ((lo[0],lo[1]),(hi[0],lo[1]),(hi[0],hi[1]),(lo[0],hi[1]))]
            for normal,offset in rays:
                points = clip(points,normal,offset-1.e-6)
                if not points:
                    return 'optical_face'
            low[idx,tick],high[idx,tick] = np.min(points,axis=0),np.max(points,axis=0)
    travel = dynamics.vmax*(clock-clock[0])[:,None]
    for _ in range(2):
        low[:,:cut+1] = np.max(low[:,:cut+1],axis=0)
        high[:,:cut+1] = np.min(high[:,:cut+1],axis=0)
        low[:] = np.maximum(np.maximum.accumulate(low+travel,axis=1)-travel,
                            np.maximum.accumulate((low-travel)[:,::-1],axis=1)[:,::-1]+travel)
        high[:] = np.minimum(np.minimum.accumulate(high-travel,axis=1)+travel,
                             np.minimum.accumulate((high+travel)[:,::-1],axis=1)[:,::-1]-travel)
        if np.any(low>high+1.e-6):
            return 'endpoint_speed'
    return 'relaxation_passed'


def exact_partition(physical, basis, world, release, clock, inherited, request_tick, cut, wait, d):
    """Audit the shared observation history before generating the seven full rows."""
    stop = cut-wait+1
    values = physical[0,:stop]
    join = np.c_[values[:,:2]@basis,values[:,2:4]@basis,np.zeros(len(values))]
    join[0] = release
    target,_ = world.predict(clock[:stop])
    aim = np.average(target[:,:,:2],axis=1,weights=world.weights)
    track_yaw_batch(join,aim,d)
    shared = np.vstack((inherited,join[1:]))
    stamps = (request_tick+np.arange(len(shared)))*d.dt
    observed,_,_ = world.observation_tokens(shared,stamps)
    return len(set(observed))==6


def solve_request(request, inherited, *, limits=Limits(), release_extra=2, validator=None):
    """Return one admitted six-mode bank and an accounting trace for this request."""
    world,state,times,pending,modes,cfg,d = request
    start = perf_counter()
    note = dict(status='no_geometry', recipes=0, lp=0, lp_feasible=0, banks=0,
                screens={}, kernel_ms=0., release_extra=release_extra)
    if modes!=list(range(6)) or not np.array_equal(inherited[:len(pending)],pending):
        return None,dict(note,status='incompatible_prefix')
    geometry = cached.nominal.online.frozen.corridor_geometry(*request)
    if geometry is None:
        return None,note
    search = cached.nominal.PreparedSurvey(request,geometry)
    primary = search.primary()
    if primary is None:
        return None,dict(note,status='no_observation_partition')
    note['primary'] = asdict(primary)
    note['survey_s'] = float(times[primary.step])
    basis = search.basis
    release = inherited[-1]
    body = np.r_[release[:2]@basis.T,release[2:4]@basis.T]
    wait = len(pending)-1
    request_tick = round(times[0]/d.dt)-wait
    models,seen = {},set()
    clock = times[release_extra:]
    note['status'] = 'search_exhausted'
    with patch.object(handover_search_v48,'terminal_nodes',terminal_grid_v61.terminal_nodes):
        for candidate in ranked_candidates(search,primary,limits.expanded):
            note['wall_ms'] = 1000.*(perf_counter()-start)
            if note['recipes']>=limits.max_recipes or note['lp']>=limits.max_lp or note['banks']>=limits.banks:
                note['status'] = 'cap_reached'
                break
            if note['recipes']>=1 and note['wall_ms']>=limits.wall_ms:
                note['status'] = 'wall_limit'
                break
            cut = candidate.cut-release_extra
            if cut<=wait or candidate.step<release_extra:
                continue
            recipe = cached.nominal.online.ready(search,candidate)
            note['recipes'] += 1
            if recipe is None:
                note['screens']['missing_optics'] = note['screens'].get('missing_optics',0)+1
                continue
            optical,(faces,(centres,halves)) = recipe
            faces = faces[:,:,2*release_extra:]
            centres = centres[release_extra:]
            rays = [(np.asarray(ticks)-release_extra, facets) for ticks,facets in optical[0]]
            signature = (candidate.step,candidate.inner_view,cut,optical[1],faces.tobytes())
            if signature in seen:
                continue
            seen.add(signature)
            status = projected_status(clock,body,cut,rays,faces,centres,halves,d)
            note['screens'][status] = note['screens'].get(status,0)+1
            if status!='relaxation_passed':
                continue
            if cut not in models:
                models[cut] = FixedSplitLP(clock,cut,body,d,directions=16)
            model = models[cut]
            began = perf_counter()
            solution = model.assemble(rays,schedules=faces,obstacles=(centres,halves)).solve(method='highs-ds')
            kernel = (perf_counter()-began)*1000.
            note['kernel_ms'] += kernel
            note['lp'] += 1
            if solution is None:
                continue
            note['lp_feasible'] += 1
            physical,margin = model.unpack(solution)
            if not exact_partition(physical,basis,world,release,clock,inherited,request_tick,cut,wait,d):
                note['status'] = 'observations_unresolved'
                continue
            paths,block = compact_bank(physical,basis,world,release,clock,inherited[-wait-1:],cut,d)
            hold = inherited[-release_extra-1:-1] if release_extra else inherited[:0]
            bank = np.concatenate((np.broadcast_to(hold,(len(paths),*hold.shape)),paths),axis=1)
            note['banks'] += 1
            assert len(bank)==7 and sorted(block['groups'])==[[m] for m in modes]
            block = dict(block,release_step=candidate.cut)
            note['generation_ms'] = 1000.*(perf_counter()-start)
            if validator is not None and not validator(bank,block):
                note['status'] = 'scalar_gate_rejected'
                continue
            note.update(status='bank',candidate=asdict(candidate),wall_ms=1000.*(perf_counter()-start))
            proof = dict(single_span=True,online_survey=True,solver_ms=kernel, latest_release_s=clock[0],
                         survey_clock_s=times[candidate.step],split_request_s=times[candidate.cut-wait],
                         split_release_s=times[candidate.cut],optical_slack_m=margin,
                         terminal_support_index=optical[1],v63_joint_completion=True,v66_recipe_search=note)
            retained = cached.previous.LateSurveyReplan(search,candidate,recipe,request_tick*d.dt)
            return (bank,block,proof,retained),note
    return None,dict(note,wall_ms=1000.*(perf_counter()-start))


def build_corridor(world,state,times,pending,modes,cfg,d):
    planner = cached._caller.get()
    if planner is None or planner._static_tail is None:
        return None
    start, history = planner._static_tail
    wait = len(pending)-1
    tick = round(times[0]/d.dt)-wait
    inherited = buffer_slice(history,round(start/d.dt),tick,wait+2,d.dt)
    result,note = solve_request((world,state,times,pending,modes,cfg,d),inherited)
    planner._v66_first_search = note
    if result is None:
        return None
    bank,block,proof,planner._admitted_public_recipe = result
    return bank,block,proof
