"""Rank observation-aligned handovers before the continuous corridor solve."""
from __future__ import annotations

from dataclasses import astuple, dataclass, replace

import numpy as np

from ravp.fast_convex_v44 import FixedSplitLP
from ravp.fast_witness_v44 import OpticalCache, compact_bank, moving_support, optical_modes, terminal_nodes
from ravp.joint_survey_v47 import Handover, closer_view, collision_faces, handovers, prepare_survey
from ravp.late_observation_v45 import SurveyRays, add_survey, supported_near


@dataclass(frozen=True)
class Schedule:
    step: int
    cut: int
    inner_view: bool
    handover: Handover
    ranks: tuple[int, int]


class CorridorSearch:
    """The prepared geometry and optical cache shared by neighboring candidates."""

    def __init__(self, world, state, times, pending, modes, config, dynamics, geometry):
        self.world, self.state, self.times = world, state, times
        self.pending, self.modes = pending, modes
        self.cfg, self.d, self.geometry = config, dynamics, geometry
        self.basis, self.nominal, self.wait = (geometry[k] for k in ('basis', 'cut', 'wait'))
        self.near = supported_near(world, times[-1], self.basis)
        self.goal_modes = optical_modes(world, times, geometry)
        self.contact = geometry['crossings'][1]
        self.stock = next(handovers(world, times, geometry, self.goal_modes))
        self._views = {}
        self._goals = None
        self._terminal_cache = None
        self._survey_rays = None
        self._swept = None
        self._models = {}

    def view(self, step, inner):
        key = step, inner
        if key not in self._views:
            args = self.world, self.basis, self.times, step
            self._views[key] = closer_view(*args, self.near) if inner else prepare_survey(*args)
        return self._views[key]

    def primary(self):
        request = self.nominal-self.wait
        for step in range(max(1, request-6), request+1):
            for inner in (False, True):
                if self.view(step, inner) is not None:
                    return self.predict_schedule(step, inner)
        return None

    def predict_schedule(self, step, inner):
        earliest = max(self.nominal-round(.4/self.d.dt), step+self.wait+1)
        advance = self.nominal-earliest
        early = advance>=2 and self.contact<=self.stock.lower-.049
        stock = self.stock
        if early:
            upper = stock.upper+(-.05 if inner else -.10 if advance>=4 else .05)
            lower = min(stock.lower,self.contact+.10) if inner else self.contact
            near = Handover(upper,lower,stock.far,stock.upper_wall,stock.lower_wall)
            ranks = int(stock.lower-self.contact>.24 and not inner),0
            return Schedule(step,earliest,inner,near,ranks)
        return Schedule(step,self.nominal,inner,stock,(0,2 if self.contact<self.times[-1]-1.25 else 1))

    def optics(self, candidate):
        view = self.view(candidate.step, candidate.inner_view)
        if view is None:
            return None
        if self._goals is None:
            self._goals = [terminal_nodes(self.world,self.times,self.geometry,mode,i,self.d,5,True)
                           for i,mode in enumerate(self.goal_modes)]
        if any(len(nodes)==0 for nodes in self._goals):
            return None
        ranks = tuple(min(index,len(nodes)-1) for index,nodes in zip(candidate.ranks,self._goals,strict=True))
        rows = np.stack([nodes[i] for nodes,i in zip(self._goals,ranks,strict=True)])
        times,basis = self.times,self.basis
        hint = np.zeros((2,len(times),4))
        hint[:,-2:,:2] = (rows[:,None,:2]-(times[-1]-times[-2:])[None,:,None]*rows[:,None,2:])@basis
        if self._terminal_cache is None:
            self._terminal_cache = OpticalCache(times,self.world,basis,self.state,self.d,self.goal_modes)
        terminal = self._terminal_cache.select(hint)
        pose,modes = view
        if self._survey_rays is None:
            self._survey_rays = SurveyRays(self.world,times,basis,self.state,self.d)
        preview = self._survey_rays.rows(candidate.step,modes,pose)
        if terminal is None or preview is None:
            return None
        return add_survey(terminal,candidate.step,preview), ranks, modes

    def obstacle_program(self, candidate):
        if self._swept is None:
            world,basis = self.world,self.basis
            layout = world.static[(world.static[:,0,2]<=world.altitude)&(world.altitude<=world.static[:,1,2])]
            road = layout[...,:2]@basis.T
            boxes = np.stack((road.min(axis=1),road.max(axis=1)),axis=1)
            wings = np.flatnonzero(np.isclose(boxes,self.geometry['walls'][1],atol=1.e-8,rtol=0.).all(axis=(1,2)))
            if len(wings)!=1:
                return None
            self._swept = (moving_support(world,self.geometry,self.times,self.cfg,self.d), int(wings[0])+2)
        obstacles,wing = self._swept
        return collision_faces(self.times,candidate.handover,len(obstacles[1]),wing),obstacles

    def solve(self, candidate, optical, swept):
        if candidate.cut not in self._models:
            self._models[candidate.cut] = FixedSplitLP(self.times,candidate.cut,self.geometry['body'],self.d,directions=24)
        model = self._models[candidate.cut]
        faces, obstacles = swept
        program = model.assemble(optical[0],schedules=faces,obstacles=obstacles)
        solution = program.solve()
        if solution is None:
            return None
        physical,margin = model.unpack(solution)
        rows,block = compact_bank(physical,self.basis,self.world,self.state,self.times,self.pending,candidate.cut,self.d)
        if sorted(block['groups'])!=[[mode] for mode in self.modes]:
            return None
        marker = 'adaptive_nominal' if candidate.cut==self.nominal else 'joint_cadence'
        times = self.times
        return rows,block,dict(online_survey=True,v46_dispatch='online_survey',v47_dispatch=marker,
                              survey_clock_s=times[candidate.step],planned_observable_modes=optical[2],
                              nominal_release_s=times[self.nominal],split_request_s=times[candidate.cut-self.wait],
                              split_release_s=times[candidate.cut],split_state=rows[0,candidate.cut],optical_slack_m=margin,
                              terminal_support_index=optical[1],v47_schedule=astuple(candidate.handover))


def budgeted_candidates(search, primary):
    handover = replace(primary.handover, lower=primary.handover.lower-.5*search.d.dt)
    earlier_side = replace(primary, handover=handover)
    immediate = primary.step+search.wait
    can_advance = primary.cut-immediate==1 and primary.cut<search.nominal
    tight = primary.handover.lower-search.times[primary.step]<1.65
    if can_advance and tight:
        aligned = replace(primary, cut=immediate)
        delta = .5*search.d.dt
        shifted = replace(aligned.handover, upper=aligned.handover.upper+delta,
                          lower=aligned.handover.lower+delta)
        after = replace(aligned, handover=shifted)
        wall,wing = search.geometry['walls']
        midline = .5*(wall[0,1]+wing[1,1])
        view,_ = search.view(primary.step,primary.inner_view)
        handover_first = view[:2]@search.basis[1] > midline+search.cfg.margin
        options = (('aligned_handover',after),('aligned_release',aligned))
        yield from options if handover_first else reversed(options)
    yield 'retained', primary
    yield 'handover', earlier_side


def online_bank(world, state, times, pending, modes, cfg, d, geometry, *, excluded, trace=None):
    """Reject certified impossible configurations and solve at most one joint LP."""
    search = CorridorSearch(world,state,times,pending,modes,cfg,d,geometry)
    primary = search.primary()
    if primary is None:
        return None
    checks = [] if trace is None else trace
    for label,candidate in budgeted_candidates(search, primary):
        optical = search.optics(candidate)
        swept = search.obstacle_program(candidate)
        if optical is None or swept is None:
            checks.append(dict(candidate=label,status='missing_geometry'))
            continue
        faces,obstacles = swept
        if excluded(times,candidate.cut,optical[0],faces,obstacles,d):
            checks.append(dict(candidate=label,status='excluded'))
            continue
        bank = search.solve(candidate,optical,swept)
        checks.append(dict(candidate=label,status='materialized' if bank is not None else 'failed'))
        if bank is None:
            return None
        rows,block,proof = bank
        return rows,block,dict(proof,v48_dispatch=label,v48_considered=tuple(checks))
    return None
