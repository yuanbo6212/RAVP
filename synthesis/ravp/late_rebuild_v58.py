"""Reuse the admitted public corridor recipe within one planner transaction."""
from __future__ import annotations

from contextvars import ContextVar
from inspect import getsource
from textwrap import dedent
from time import perf_counter

from ravp import late_replan_v55 as previous, shared_prescreen_v55 as nominal
from ravp.fast_convex_v44 import FixedSplitLP
from ravp.observation_aligned_cadence_v47 import Planner


_caller = ContextVar('v58_public_recipe_caller',default=None)


def solve_with_directions(directions):
    """Retain the native row construction, support partition and task gate."""
    source = dedent(getsource(previous.LateSurveyReplan.solve))
    old = 'd,directions=24)'
    assert source.count(old)==1
    bindings = dict(vars(previous),FixedSplitLP=FixedSplitLP)
    exec(compile(source.replace(old,f'd,directions={directions})'),__file__,'exec'),bindings)
    return bindings['solve']


class PublicRecipeSurvey(nominal.PreparedSurvey):
    """Expose the selected immutable optics and swept rows to the same caller."""
    def solve(self,candidate,optical,swept):
        result = super().solve(candidate,optical,swept)
        planner = _caller.get()
        if result is not None and planner is not None:
            request_s = (round(self.times[0]/self.d.dt)-self.wait)*self.d.dt
            recipe = previous.LateSurveyReplan(self,candidate,(optical,swept),request_s)
            planner._admitted_public_recipe = recipe
        return result


class RecipePlanner(Planner):
    """Scope public recipe capture to one instance of the nominal caller."""
    def decide(self,*args,**kwargs):
        token = _caller.set(self)
        try:
            record,info = super().decide(*args,**kwargs)
            trace = info['early_window']
            if trace.get('issued') and trace.get('stage')=='initial':
                recipe = getattr(self,'_admitted_public_recipe',None)
                if matches(recipe,trace):
                    self._vehicle_turn_recipe = recipe
            return record,info
        finally:
            _caller.reset(token)


def matches(recipe,trace):
    proof = trace.get('corridor',{})
    if recipe is None or [n['status'] for n in proof.get('v48_considered',())]!=[
            'all_boxes_tail_excluded','materialized']:
        return False
    search,candidate = recipe.search,recipe.candidate
    return (search.times[candidate.step]==proof['survey_clock_s'] and
            search.times[candidate.cut]==proof['split_release_s'] and
            tuple(recipe.optical[1])==tuple(proof['terminal_support_index']))


def rebuilt_recipe(planner,trace,nominal_pending,t,modes):
    start = perf_counter()
    stored = getattr(planner,'_admitted_public_recipe',None)
    hit = matches(stored,trace) and stored.request_s==t
    recipe = stored if hit else previous.LateSurveyReplan.prepare(planner,trace,nominal_pending,t,modes)
    return recipe,dict(recipe_hit=hit,recipe_wall_ms=(perf_counter()-start)*1000.)


def _cached_builder():
    source = getsource(nominal.build_corridor)
    assert source.count('PreparedSurvey(')==1
    bindings = dict(vars(nominal),PreparedSurvey=PublicRecipeSurvey)
    exec(compile(source,__file__,'exec'),bindings)
    return bindings['build_corridor']


build_corridor = _cached_builder()
