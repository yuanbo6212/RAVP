"""Build a late-turn survey corridor with one forecast-only convex solve."""
from __future__ import annotations

from itertools import product

import numpy as np

from ravp.corridor_margin_v41 import corridor_geometry
from ravp.fast_convex_v44 import FixedSplitLP
from ravp.fast_witness_v44 import OpticalCache, compact_bank, moving_support, optical_modes, terminal_nodes
from ravp.late_observation_v45 import SurveyRays, add_survey, detection_tokens, supported_near


SUPPORT = list(range(6))
GRID_OFFSETS = np.asarray(tuple(product((0.,-.15,.15,-.35,.35,-.6,.6),(0.,-.2,.2,-.4,.4))))


def prepare_survey(world,basis,clock,j):
    target,traffic = world.predict(clock[j:j+1])
    target,traffic = target[0],traffic[0]
    near = supported_near(world,clock[-1],basis)
    road = target[near,:2]@basis.T
    centre = traffic[near[0],0,:2]@basis.T
    preferred = np.array((road[:,0].mean()-8.6,centre[1]+2.6))
    xy = (preferred+GRID_OFFSETS)@basis
    angle = np.average(target[:,:2],axis=0,weights=world.weights)-xy
    poses = np.c_[xy,np.zeros_like(xy),np.arctan2(angle[:,1],angle[:,0])]
    flags = world.camera(poses[:,None],target[near],traffic[near])
    bins = np.rint(target[near,:2]/.25).astype(int)
    merit = np.sum(np.square(GRID_OFFSETS),axis=1)
    for i in np.argsort(merit,kind='stable'):
        if len(set(detection_tokens(flags[i],bins)))==len(near):
            return poses[i],near[flags[i]]
    return None


def template_faces(clock,cut,late,obstacles,wing):
    count = 2*(len(clock)-1)
    interval = (clock[1]-clock[0])/2

    def switch(seconds):
        return int(np.clip(round((seconds-clock[0])/interval),0,count))

    plane = np.ones((2,obstacles,count),dtype=np.int8)
    for branch,side in ((0,3),(1,1)):
        handover = clock[cut]+(1.3 if branch else 1.5+.05*late)
        near = switch(handover)
        far = switch(clock[cut]-2.7)
        opening = switch(clock[-1]-(.75 if branch else .6))
        plane[branch,0,:near] = 0
        plane[branch,0,near:] = side
        plane[branch,1,:far] = 3
        plane[branch,1,far:] = 2
        plane[branch,wing,:opening] = 0
        plane[branch,wing,opening:] = 3
    return plane


def build_corridor(world,state,times,pending,modes,cfg,d):
    if list(modes)!=SUPPORT:
        return None
    geom = corridor_geometry(world,state,times,pending,modes,cfg,d)
    if geom is None:
        return None
    cut,basis = geom['cut'],geom['basis']
    survey = cut-geom['wait']-round(.4/d.dt)
    if survey<=0:
        return None
    view = prepare_survey(world,basis,times,survey)
    if view is None:
        return None
    pose,observable = view
    optics = SurveyRays(world,times,basis,state,d).rows(survey,observable,pose)
    goal_modes = optical_modes(world,times,geom)
    terminal = [terminal_nodes(world,times,geom,m,j,d,5,True) for j,m in enumerate(goal_modes)]
    if optics is None or any(len(x)==0 for x in terminal):
        return None
    rank = 2 if geom['crossings'][1]<times[-1]-1.25 else 1
    rank = min(rank,len(terminal[1])-1)
    terminal_poses = np.stack((terminal[0][0],terminal[1][rank]))
    hint = np.zeros((2,len(times),4))
    tail_times = times[-1]-times[-2:]
    hint[:,-2:,:2] = (terminal_poses[:,None,:2]-tail_times[None,:,None]*terminal_poses[:,None,2:])@basis
    sight = OpticalCache(times,world,basis,state,d,goal_modes).select(hint)
    if sight is None:
        return None
    relevant = world.static[(world.static[:,0,2]<=world.altitude)&(world.altitude<=world.static[:,1,2])]
    corners = relevant[...,:2]@basis.T
    ordered = np.stack((corners.min(axis=1),corners.max(axis=1)),axis=1)
    wings = np.flatnonzero(np.isclose(ordered,geom['walls'][1],atol=1.e-8,rtol=0.).all(axis=(1,2)))
    if len(wings)!=1:
        return None
    obstacles = moving_support(world,geom,times,cfg,d)
    preview,_ = world.predict(np.asarray([times[0],times[1],times[-1]]))
    advance = preview[:,goal_modes[0],:2]@basis[0]
    if advance[1]<=advance[0]:
        return None
    fork = times[0]+(advance[-1]-advance[0])*d.dt/(advance[1]-advance[0])
    faces = template_faces(times,cut,times[cut]-fork>.77,obstacles[0].shape[1],int(wings[0])+2)
    model = FixedSplitLP(times,cut,geom['body'],d,directions=24)
    columns = model.assemble(add_survey(sight,survey,optics),schedules=faces,obstacles=obstacles)
    answer = columns.solve()
    if answer is None:
        return None
    paths,reserve = model.unpack(answer)
    rows,block = compact_bank(paths,basis,world,state,times,pending,cut,d)
    assert len(rows)<=7
    return rows,block,dict(online_survey=True,survey_clock_s=times[survey],planned_observable_modes=observable,
                           split_request_s=times[cut-geom['wait']],split_release_s=times[cut],
                           split_state=rows[0,cut],optical_slack_m=reserve,terminal_support_index=rank)
