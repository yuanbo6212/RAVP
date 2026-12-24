"""Jointly choose a preview, obstacle handovers and two terminal windows."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import product

import numpy as np

from ravp.fast_convex_v44 import FixedSplitLP
from ravp.fast_witness_v44 import OpticalCache, compact_bank, moving_support, optical_modes, terminal_nodes
from ravp.late_observation_v45 import SurveyRays, add_survey, detection_tokens, supported_near, survey_grid
from ravp.late_single_lp_v45 import prepare_survey
from ravp.sparse_survey_motion_v47 import SurveyMotion


@dataclass(frozen=True)
class Handover:
    upper: float
    lower: float
    far: float
    upper_wall: float
    lower_wall: float


def collision_faces(times, opening, obstacles, wing):
    count = 2*(len(times)-1)
    period = (times[1]-times[0])/2

    def index(seconds):
        return int(np.clip(round((seconds-times[0])/period), 0, count))

    faces = np.ones((2, obstacles, count), dtype=np.int8)
    far = index(opening.far)
    for branch, lateral, crossing, wall in (
        (0, 3, opening.upper, opening.upper_wall), (1, 1, opening.lower, opening.lower_wall)
    ):
        near, tip = index(crossing), index(wall)
        faces[branch, 0, :near], faces[branch, 0, near:] = 0, lateral
        faces[branch, 1, :far], faces[branch, 1, far:] = 3, 2
        faces[branch, wing, :tip], faces[branch, wing, tip:] = 0, 3
    return faces


def handovers(world, times, geometry, modes, *, expanded=False):
    cut = geometry['cut']
    start, release, end = times[0], times[cut], times[-1]
    forecast, _ = world.predict(times[[0, 1, -1]])
    progress = forecast[:, modes[0], :2]@geometry['basis'][0]
    fork = start + (progress[-1]-progress[0])*(times[1]-start)/max(progress[1]-progress[0], 1e-9)
    stock_upper = release+1.5+.05*(release-fork>.77)
    stock_lower = release+1.3
    stock_far = release-2.7
    upper_wall, lower_wall = end-.6, end-.75
    earlier = min(stock_lower, geometry['crossings'][1]+.1)
    yield Handover(stock_upper, stock_lower, stock_far, upper_wall, lower_wall)
    yield Handover(stock_upper, earlier, stock_far, upper_wall, lower_wall)
    yield Handover(stock_upper-.10, earlier, stock_far+.15, upper_wall-.10, lower_wall-.10)
    if expanded:
        lower = sorted({round(t, 6) for t in (stock_lower, stock_lower+.10, earlier, earlier-.10,
                                             earlier+.10, earlier-.25, earlier+.20)
                        if release+.2<t<end-.2})
        for cross_low, up_delta, far_delta, wing_delta in product(lower, (0., -.15, .10),
                                                                  (0., -.25, .25), (0., -.2, .15)):
            yield Handover(stock_upper+up_delta, cross_low, stock_far+far_delta,
                           upper_wall+wing_delta, lower_wall+wing_delta)


def previews(world, geometry, times, cfg, d, *, expanded=False):
    last = geometry['cut']-geometry['wait']
    basis = geometry['basis']
    steps = range(max(1,last-6), last+1)
    proposals = []
    for step in steps:
        point = prepare_survey(world, basis, times, step)
        if point is not None:
            proposals.append((step, *point))
    if proposals and not expanded:
        return proposals[:2]
    seen = {(step, *np.round(point[:2], 4)) for step, point, _ in proposals}
    extra = []
    for frame in survey_grid(world, geometry, times, cfg, d):
        points = frame['points']
        if not len(points):
            continue
        # Use laterally distinct views so duplicate shadow cells cost no solve.
        order = np.argsort(frame['local'][:,1], kind='stable')
        select = order[np.linspace(0, len(order)-1, min(len(order), 3), dtype=int)]
        for i in select:
            step = frame['step']
            point = points[i]
            key = step, *np.round(point[:2], 4)
            if key in seen:
                continue
            seen.add(key)
            extra.append((step, point, frame['hypotheses'][frame['visible'][i]]))
    return sorted(proposals+extra, key=lambda p:p[0]) if expanded else extra[:2]


def terminal_program(world, times, geometry, state, d, *, expanded=False):
    modes = optical_modes(world, times, geometry)
    basis = geometry['basis']
    goals = [terminal_nodes(world, times, geometry, m, i, d, 5, not expanded) for i,m in enumerate(modes)]
    if any(len(p)==0 for p in goals):
        return modes, []
    lower_rank = 2 if geometry['crossings'][1]<times[-1]-1.25 else 1
    indices = [(0,min(lower_rank,len(goals[1])-1)),(0,0),(0,1),(1,0),(1,2),(2,1),(0,3)]
    optics = OpticalCache(times, world, basis, state, d, modes)
    choices = []
    for i,j in dict.fromkeys(indices if expanded else indices[:2]):
        if i>=len(goals[0]) or j>=len(goals[1]):
            continue
        terminals = np.stack((goals[0][i],goals[1][j]))
        hint = np.zeros((2,len(times),4))
        hint[:,-2:,:2] = (terminals[:,None,:2]-(times[-1]-times[-2:])[None,:,None]*terminals[:,None,2:])@basis
        rows = optics.select(hint)
        if rows is not None:
            choices.append(((i,j), rows))
    return modes, choices


def closer_view(world, basis, times, step, near):
    """Sample an additional strip closer to the shared moving occluder."""
    target,traffic = world.predict(times[step:step+1])
    target,traffic = target[0],traffic[0]
    bins = np.rint(target[near,:2]/.25).astype(int)
    if len(set(map(tuple,bins)))<len(near)-1:
        return None
    preferred = np.array([(target[near,:2]@basis[0]).mean()-8.6, traffic[near[0],0,:2]@basis[1]+2.6])
    offsets = tuple(product((0.,-.15,.15,-.35,.35,-.6,.6),(-.6,-.8,-1.)))
    xy = (preferred+np.asarray(offsets))@basis
    aim = np.average(target[:,:2],axis=0,weights=world.weights)-xy
    poses = np.c_[xy,np.zeros_like(xy),np.arctan2(aim[:,1],aim[:,0])]
    visible = world.camera(poses[:,None],target[near],traffic[near])
    for i,flags in enumerate(visible):
        if len(set(detection_tokens(flags,bins)))==len(near):
            return poses[i],near[flags]
    return None


def online_bank(world, state, times, pending, modes, cfg, d, geometry):
    """Choose a forecast-aligned release and one continuous program."""
    basis, nominal = geometry['basis'], geometry['cut']
    wait = geometry['wait']
    request = nominal-wait
    near = supported_near(world,times[-1],basis)
    for step in range(max(1,request-6),request+1):
        view = prepare_survey(world, basis, times, step)
        inner_view = view is None
        if inner_view:
            view = closer_view(world,basis,times,step,near)
        if view is not None:
            break
    else:
        return None

    goal_modes = optical_modes(world, times, geometry)
    contact = geometry['crossings'][1]
    stock = next(handovers(world,times,geometry,goal_modes))
    earliest = max(nominal-round(.4/d.dt),step+wait+1)
    advance = nominal-earliest
    early = advance>=2 and contact<=stock.lower-.049
    cut = earliest if early else nominal
    if early:
        # Anchor the near-side transition at the late-window reach estimate.
        # The upper branch retains a distinct contact time.
        upper = stock.upper+(-.05 if inner_view else -.10 if advance>=4 else .05)
        lower = min(stock.lower,contact+.10) if inner_view else contact
        schedule = Handover(upper,lower,stock.far,stock.upper_wall,stock.lower_wall)
        ranks = (int(stock.lower-contact>.24 and not inner_view),0)
    else:
        schedule = stock
        ranks = (0,2 if contact<times[-1]-1.25 else 1)
    goals = [terminal_nodes(world,times,geometry,mode,i,d,5,True)
             for i,mode in enumerate(goal_modes)]
    if any(len(choices)==0 for choices in goals):
        return None
    ranks = tuple(min(index,len(choices)-1) for index,choices in zip(ranks,goals,strict=True))
    terminal = np.stack([choices[i] for choices,i in zip(goals,ranks,strict=True)])
    hint = np.zeros((2,len(times),4))
    hint[:,-2:,:2] = (terminal[:,None,:2]-(times[-1]-times[-2:])[None,:,None]*terminal[:,None,2:])@basis
    optics = OpticalCache(times,world,basis,state,d,goal_modes).select(hint)
    pose,observable = view
    sight = SurveyRays(world,times,basis,state,d).rows(step,observable,pose)
    if optics is None or sight is None:
        return None
    layout = world.static[(world.static[:,0,2]<=world.altitude)&(world.altitude<=world.static[:,1,2])]
    road = layout[...,:2]@basis.T
    boxes = np.stack((road.min(axis=1),road.max(axis=1)),axis=1)
    wings = np.flatnonzero(np.isclose(boxes,geometry['walls'][1],atol=1.e-8,rtol=0.).all(axis=(1,2)))
    if len(wings)!=1:
        return None
    obstacles = moving_support(world,geometry,times,cfg,d)
    faces = collision_faces(times,schedule,len(boxes)+2,int(wings[0])+2)
    model = FixedSplitLP(times,cut,geometry['body'],d,directions=24)
    program = model.assemble(add_survey(optics,step,sight),schedules=faces,obstacles=obstacles)
    solution = program.solve()
    if solution is None:
        return None
    physical,margin = model.unpack(solution)
    rows,block = compact_bank(physical,basis,world,state,times,pending,cut,d)
    if sorted(block['groups'])!=[[mode] for mode in modes]:
        return None
    prefix = 'joint_cadence' if early else 'adaptive_nominal'
    return rows,block,dict(online_survey=True,v46_dispatch='online_survey',v47_dispatch=prefix,
                          survey_clock_s=times[step],planned_observable_modes=observable,
                          nominal_release_s=times[nominal],split_request_s=times[cut-wait],
                          split_release_s=times[cut],split_state=rows[0,cut],optical_slack_m=margin,
                          terminal_support_index=ranks,v47_schedule=tuple(vars(schedule).values()))


def candidate_banks(world, state, times, pending, modes, cfg, d, geometry, *,
                    limit=2, expanded=False, stats=None, stride=4):
    """Solve a bounded set of forecast configurations before native admission."""
    if stats is None:
        stats = Counter()
    views = previews(world, geometry, times, cfg, d, expanded=expanded)
    stats['viewpoints'] = len(views)
    if not views:
        return
    basis, cut = geometry['basis'], geometry['cut']
    layout = world.static[(world.static[:,0,2]<=world.altitude)&(world.altitude<=world.static[:,1,2])]
    road = layout[...,:2]@basis.T
    boxes = np.stack((road.min(axis=1),road.max(axis=1)), axis=1)
    wings = np.flatnonzero(np.isclose(boxes,geometry['walls'][1],atol=1.e-8,rtol=0.).all(axis=(1,2)))
    if len(wings)!=1:
        return
    wing = int(wings[0])+2
    modes_for_goals, terminals = terminal_program(world, times, geometry, state, d, expanded=expanded)
    if not terminals:
        return
    geometry_motion = SurveyMotion(times, cut, geometry['body'], d, stride=stride)
    obstacles = moving_support(world, geometry, times, cfg, d)
    handover = list(dict.fromkeys(handovers(world, times, geometry, modes_for_goals, expanded=expanded)))
    projector = SurveyRays(world, times, basis, state, d)
    combining = []
    for step, point, observable in views:
        rays = projector.rows(step, observable, point)
        if rays is None:
            continue
        for terminal_rank, terminal in terminals:
            combining.append((step, observable, terminal_rank, geometry_motion.optical_rows(add_survey(terminal, step, rays))))
    if not combining:
        return
    by_faces = {}
    indices = sorted(product(range(len(combining)),range(len(handover))), key=lambda p:(p[0]+p[1],p[0],p[1]))
    for view, variant in indices[:limit]:
        step, observable, rank, optical = combining[view]
        schedule = handover[variant]
        if variant not in by_faces:
            faces = collision_faces(times, schedule, len(boxes)+2, wing)
            by_faces[variant] = geometry_motion.swept_rows(faces, obstacles)
        stats['lp_attempts'] += 1
        answer = geometry_motion.solve(optical, by_faces[variant])
        if answer is None:
            continue
        stats['lp_feasible'] += 1
        physical, margin = answer
        rows, block = compact_bank(physical,basis,world,state,times,pending,cut,d)
        if sorted(block['groups']) != [[mode] for mode in modes]:
            continue
        stats['six_groups'] += 1
        yield rows,block,dict(online_survey=True,survey_clock_s=times[step],planned_observable_modes=observable,
                              split_request_s=times[cut-geometry['wait']],split_release_s=times[cut],
                              split_state=rows[0,cut],optical_slack_m=margin,terminal_support_index=rank,
                              v47_handover=tuple(vars(schedule).values()), v47_solver_attempts=stats['lp_attempts'])
