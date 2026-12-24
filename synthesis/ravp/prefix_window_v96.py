"""Matched first-request ordering and wall admission for the frozen V69 planner."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from functools import partial
from hashlib import sha256
from inspect import getsource
from itertools import product
import json
from textwrap import dedent
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ravp import fallback_process_v67 as process, feasible_handover_v66 as handover
from ravp import staged_fallback_v68 as staged
from ravp.bridged_windows_v27 import staged_paths


REFERENCE_RECIPES = handover.ranked_candidates
REFERENCE_SEARCH = handover.solve_request
REFERENCE_PREPARE = process.prepare_bank
SCORE_RECIPE_CAP = 72
RELEASE_EXTRA = 2
CAPS = (50, 100)
ORDERS = ('window', 'prefix_visibility')
_limit = ContextVar('v96_first_call_limit', default=None)


def thresholds(cap_ms):
    """Keep the 100 ms arm's original V69 internal gate settings."""
    if cap_ms not in CAPS:
        raise ValueError('The registered first-request budgets are 50 and 100 ms')
    return dict(cap_ms=cap_ms, commit_ms=cap_ms-2., receipt_ms=cap_ms-12.,
                credit_ms=cap_ms-28., worker_ms=.65*cap_ms)


def recipe_axes():
    """Reuse the frozen V66 geometry variants but return their independent axes."""
    source = getsource(REFERENCE_RECIPES)
    needle = '''    if not views:
        return
    schedules = tuple(dict.fromkeys(schedules))
'''
    before, found, _ = source.partition(needle)
    if not found:
        raise ValueError('Frozen V66 recipe geometry differs')
    scope = dict(vars(handover))
    exec(compile(before+'    return views, ranks, tuple(dict.fromkeys(schedules))\n',
                 __file__,'exec'),scope)
    return scope['ranked_candidates']


RECIPE_AXES = recipe_axes()


def common_recipe_pool(search,primary,expanded):
    """Sample round-robin across legal view/release strata, then recover stock ranks."""
    views,ranks,schedules = RECIPE_AXES(search,primary,expanded)
    views = [(k,step,inner,cut) for k,(step,inner,cut) in enumerate(views)
             if cut-RELEASE_EXTRA>search.wait and step>=RELEASE_EXTRA]
    variants = sorted(product(range(len(ranks)),range(len(schedules))),
                      key=lambda item:(2*item[0]+item[1],item[0]))
    pool = []
    for i,j in variants:
        for k,step,inner,cut in views:
            ordinal = 3*k+2*i+j,k,i
            recipe = replace(primary,step=step,inner_view=inner,cut=cut,handover=schedules[j],ranks=ranks[i])
            pool.append((ordinal,recipe))
            if len(pool)>=SCORE_RECIPE_CAP:
                return sorted(pool,key=lambda row:row[0])
    return sorted(pool,key=lambda row:row[0])


def prefix_scores(search, strata, inherited):
    """Expected geometric detection of a bounded common approach up to its cut."""
    last = max(cut for _,_,cut in strata)
    clock = search.times[RELEASE_EXTRA:last+1]
    start = np.asarray(inherited[-1])
    world, weights = search.world, search.world.weights[search.modes]
    weights = weights / weights.sum()
    targets, buses = world.predict(clock)
    nominal = np.average(targets[:,search.modes,:2],axis=1,weights=weights)
    intents = []
    for step, inner, _ in strata:
        pose, _ = search.view(step, inner)
        duration = search.times[step]-clock[0]
        intents.append([(pose[:2]-start[:2])/max(search.d.dt,duration)])
    paths = staged_paths(start,nominal,search.d,[],intents)
    seen = world.camera(paths[:,:,None,:],targets[None,:,search.modes],buses[None,:,search.modes])
    mean = seen @ weights
    return {key:float(-mean[i,1:key[2]-RELEASE_EXTRA+1].mean()) for i,key in enumerate(strata)}


def ordered_recipes(search, primary, expanded, *, order, ranking, inherited):
    """Both variants search the same sampled V66 primitives."""
    recipes = common_recipe_pool(search,primary,expanded)
    if not recipes:
        return
    strata = list(dict.fromkeys(recipe_key(r) for _,r in recipes))
    # Evaluate the identical short proxy in both arms so only its use differs.
    scores = prefix_scores(search,strata,inherited)
    ordered = sorted(recipes,key=lambda item:scores[recipe_key(item[1])]) if order=='prefix_visibility' else recipes
    ids = [recipe_id(item,scores) for item in recipes]
    encoded = json.dumps(ids,sort_keys=True,separators=(',',':')).encode()
    ranking.update(eligible_recipes=len(recipes),distinct_views=len({key[:2] for key in strata}),
                   distinct_view_cuts=len(strata),distinct_scores=len(set(scores.values())),
                   proxy_freedom_s=float(search.times[RELEASE_EXTRA]),
                   pool_sha256=sha256(encoded).hexdigest(),original_first=ids[:6],
                   issued_first=[recipe_id(item,scores) for item in ordered[:6]],
                   complete_order_changed=[ordinal for ordinal,_ in ordered]!=[ordinal for ordinal,_ in recipes])
    yield from (recipe for _,recipe in ordered)


def recipe_key(recipe):
    return recipe.step,recipe.inner_view,recipe.cut


def recipe_id(row,scores):
    ordinal,recipe = row
    return dict(step=recipe.step,inner_view=recipe.inner_view,cut=recipe.cut,ranks=list(recipe.ranks),
                handover=tuple(vars(recipe.handover).values()),stock_ordinal=ordinal,
                prefix_score=scores[recipe_key(recipe)])


def prepare_ordered(order, cap_ms, request, inherited, started, core):
    """Runs in the frozen resident worker via a picklable partial."""
    began = perf_counter()
    gates = thresholds(cap_ms)
    remaining = gates['receipt_ms'] - 1000.*(began-started)
    limits = replace(handover.Limits(),wall_ms=min(gates['worker_ms'],max(0.,remaining)))
    if remaining<=0.:
        elapsed = (perf_counter()-started)*1000
        return None,dict(charge=0,search=dict(status='worker_started_after_gate',recipes=0,lp=0,banks=0),
                         worker_wall_ms=0.,cpu_ms=0.,core=core,ready_ms=elapsed,generated=False,
                         wall_limit_ms=limits.wall_ms,prefix_order=order)
    ranking = {}
    with (patch.object(handover,'solve_request',partial(REFERENCE_SEARCH,limits=limits)),
          patch.object(handover,'ranked_candidates',
                       partial(ordered_recipes,order=order,ranking=ranking,inherited=inherited))):
        recipe, receipt = REFERENCE_PREPARE(request,inherited,started,core)
    receipt.update(wall_limit_ms=limits.wall_ms,prefix_order=order,ranking=ranking)
    return recipe, receipt


class FirstCall:
    def __init__(self, cap_ms):
        self.start = perf_counter()
        self.gates = thresholds(cap_ms)
        self.first_usable = self.selected_ready = None
        self.late_batches = 0
        self.scorer_calls = 0

    def elapsed(self):
        return (perf_counter()-self.start)*1000.

    def expired(self):
        return self.elapsed()>self.gates['commit_ms']


@contextmanager
def first_call(guard):
    state = _limit.set(guard)
    try:
        yield
    finally:
        _limit.reset(state)


def capped_scorer():
    """Keep the native candidates and score, adding first-request interruption points."""
    scoring = staged.scoring
    source = dedent(getsource(scoring._WorkLimitedPlanner.decide))
    source = staged.replace(source,'''    def remaining():
        return self.work_quota-bank_charge-len(evaluated)
''','''    guard = _limit.get()
    first_score = guard is not None and guard.scorer_calls==0
    if guard is not None:
        guard.scorer_calls += 1

    def remaining(demand=1, *, allow_extension=True):
        room = self.work_quota-bank_charge-len(evaluated)
        if allow_extension and guard is not None and guard.expired():
            return 0
        credit = _credit.get()
        if allow_extension and credit is not None and room<demand:
            self.work_quota += credit.claim(len(evaluated)+bank_charge,demand,room)
        if allow_extension and guard is not None and guard.expired():
            return 0
        return self.work_quota-bank_charge-len(evaluated)
''')
    source = staged.replace(source,'batch = candidates[:remaining()]','batch = candidates[:remaining(len(candidates))]')
    source = staged.replace(source,'''        for row,value in zip(batch,values):
''','''        still_in_time = guard is None or not guard.expired()
        if not still_in_time:
            guard.late_batches += 1
        for row,value in zip(batch,values):
''')
    source = staged.replace(source,'''            if value is None:
                continue
''','''            if value is None or not still_in_time:
                continue
''')
    source = staged.replace(source,'''                best,best_key = (pid,row,value,incumbent),key
''','''                ready = guard.elapsed() if guard is not None else None
                if ready is not None and ready > guard.gates['commit_ms']:
                    continue
                if first_score:
                    if guard.first_usable is None:
                        guard.first_usable = ready
                    guard.selected_ready = ready
                best,best_key = (pid,row,value,incumbent),key
''')
    source = staged.replace(source,'''    ranked,intervals = self._coast_prefix_order(list(admitted.items()),t,mask,status)
''','''    ranked,intervals = (self._coast_prefix_order(list(admitted.items()),t,mask,status)
                        if guard is None or not guard.expired() else ([],0))
''')
    source = staged.replace(source,"stop_reason='quota' if not remaining() else 'candidate_pool'",
                            "stop_reason=('wall_gate' if guard is not None and guard.expired() else "
                            "'quota' if not remaining(allow_extension=False) else 'candidate_pool')")
    scope = dict(vars(scoring),_credit=staged._credit,_limit=_limit)
    exec(compile(source,__file__,'exec'),scope)
    return scope['decide']


def queued_record(planner,t,state,mask,status,info):
    """Keep the exact, valid inherited command when no new command is ready."""
    origin, tail = planner._static_tail
    dt = planner.d.dt
    start = round((t-origin)/dt)
    prefix = round(planner.c.prefix_s/dt)
    future = np.asarray(tail)[start:]
    assert start>=0 and len(future)>prefix+3
    np.testing.assert_allclose(future[0],state,rtol=0.,atol=1.e-8)
    # Do not invent any longer trajectory: only continue the originally issued states.
    total = (len(future)-1)*dt
    policy = dict(creation_t=t,start_t=t+planner.c.prefix_s,end_t=t+total,
                  root_mask=mask,source_deadline=status.deadline,prefix_id=100,
                  branches=[dict(mask=mask,states=future[prefix:],tail_id=9100,
                                 anchor=future[-1,:2].tolist())])
    info.update(prefix_id=100,evaluated_policy=policy,fallback=True,retention_kept=True,
                predicted_recovery_times={},predicted_failure_probability=None,
                predicted_deadline_failure_probability=None,predicted_terminal_unconfirmed_probability=None,
                cost=None)
    info['connector']['selected'] = False
    return dict(states=future[:prefix+1]),info


def cap_coordinator(order, cap_ms):
    """Set matched first-request gates while leaving subsequent V69 decisions intact."""
    gates = thresholds(cap_ms)
    factory = staged.coordinator()
    factory.__globals__.update(prepare_bank=partial(prepare_ordered,order,cap_ms),
                               VALIDATION_RESERVE_MS=gates['commit_ms']-gates['receipt_ms'])

    def wrapped(Base,executor,worker_core,pending_results):
        Portfolio = factory(Base,executor,worker_core,pending_results)

        class CappedPortfolio(Portfolio):
            def decide(self,method,t,state,mask,status):
                if self._early_seen:
                    return super().decide(method,t,state,mask,status)
                guard = FirstCall(cap_ms)
                with first_call(guard):
                    record,info = super().decide(method,t,state,mask,status)
                portfolio = info['v67_portfolio']
                structured = portfolio['selection']=='structured'
                new_ready = portfolio['certified_ready_ms'] if structured else guard.selected_ready
                first_usable = guard.first_usable
                if structured:
                    first_usable = new_ready if first_usable is None else min(first_usable,new_ready)
                queued = not structured and first_usable is None
                if queued:
                    record,info = queued_record(self,t,state,mask,status,info)
                info['kbs_first_wall'] = dict(**gates, order=order,
                    first_usable_ms=first_usable, selected_ready_ms=new_ready,
                    fallback_first_score_ms=guard.first_usable,
                    branch_client_ready_ms=portfolio['received_ms'] if structured else None,
                    commit_source='structured' if structured else 'issued_queue' if queued else 'scored_fallback',
                    decision_return_ms=guard.elapsed(),
                    attempted_late_score_batches=guard.late_batches)
                return record,info

        return CappedPortfolio

    return wrapped
