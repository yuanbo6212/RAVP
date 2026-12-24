"""Prepare a budgeted fallback and a reachable first bank on independent workers."""
from __future__ import annotations

from concurrent.futures import TimeoutError
from contextvars import ContextVar
from copy import deepcopy
import os
from time import perf_counter, thread_time

from ravp import feasible_handover_v66


_role = ContextVar('v67_motion_role',default=None)
STRUCTURED_BUDGET = 7
DECIDE_DEADLINE_MS = 90.


class StructureRejected(Exception):
    """The V66 lane declined before starting any rolling fallback work."""


def portfolio_builder(*args):
    role = _role.get()
    if role=='fallback':
        return None
    result = feasible_handover_v66.build_corridor(*args)
    if role=='structured' and result is None:
        raise StructureRejected
    return result


def retained_fallback(*args):
    return None


def fork_planner(planner):
    """Share only immutable motion forecasts across the two planner copies."""
    world = planner.w
    duplicate = object.__new__(type(world))
    duplicate.__dict__.update(world.__dict__)
    duplicate._predictions = world._predictions.copy()
    return deepcopy(planner,{id(world):duplicate})


def partitioned_fallback(Base):
    class FallbackProbe(Base):
        def decide(self,*args,**kwargs):
            if self._early_seen:
                return super().decide(*args,**kwargs)
            quota = self.work_quota
            self.work_quota = quota-STRUCTURED_BUDGET
            try:
                return super().decide(*args,**kwargs)
            finally:
                self.work_quota = quota
    return FallbackProbe


def parallel_portfolio(Base, executor, worker_core, pending):
    class Portfolio(Base):
        def _start_early(self,*args,**kwargs):
            trace,contract = super()._start_early(*args,**kwargs)
            if _role.get()=='structured' and contract is None:
                raise StructureRejected
            return trace,contract

        def decide(self,*args,**kwargs):
            if self._early_seen:
                return super().decide(*args,**kwargs)
            start = perf_counter()
            shadow = fork_planner(self)
            structured_args = deepcopy((args,kwargs))
            cloned = perf_counter()

            def reachable():
                os.sched_setaffinity(0,{worker_core})
                began,cpu = perf_counter(),thread_time()
                token = _role.set('structured')
                try:
                    result = super(Portfolio,shadow).decide(*structured_args[0],**structured_args[1])
                except StructureRejected:
                    result = None
                finally:
                    _role.reset(token)
                outcome = shadow._v66_first_search or {}
                used = (result[1]['candidate_work']['total'] if result is not None else
                        STRUCTURED_BUDGET*outcome.get('banks',0))
                assert used<=STRUCTURED_BUDGET
                ended = perf_counter()
                return result,dict(charge=used, search=outcome, ready_ms=(ended-start)*1000.,
                    worker_wall_ms=(ended-began)*1000., cpu_ms=(thread_time()-cpu)*1000.,
                    core=worker_core, certified=result is not None)

            future = executor.submit(reachable)
            pending.append(future)
            quota = self.work_quota
            self.work_quota = quota-STRUCTURED_BUDGET
            began,cpu = perf_counter(),thread_time()
            token = _role.set('fallback')
            try:
                fallback = super().decide(*args,**kwargs)
            finally:
                self.work_quota = quota
                _role.reset(token)
            fallback_end = perf_counter()
            fallback_time = dict(ready_ms=(fallback_end-start)*1000.,wall_ms=(fallback_end-began)*1000.,
                cpu_ms=(thread_time()-cpu)*1000.,charge=fallback[1]['candidate_work']['total'])
            assert fallback_time['charge']<=quota-STRUCTURED_BUDGET
            try:
                result,structured = future.result(timeout=max(0.,DECIDE_DEADLINE_MS/1000.-(perf_counter()-start)))
            except TimeoutError:
                result,structured = None,None
            use_bank = result is not None and structured['ready_ms']<=DECIDE_DEADLINE_MS
            record,info = result if use_bank else fallback
            if use_bank:
                self.__dict__.update(shadow.__dict__)
            ledger = info['candidate_work']
            discarded = (fallback_time['charge'] if use_bank else
                         STRUCTURED_BUDGET if structured is None else structured['charge'])
            ledger.update(cap=quota,portfolio_discarded_charge=discarded,total=ledger['total']+discarded)
            assert ledger['total']<=quota
            info['v67_portfolio'] = dict(selection='structured' if use_bank else 'fallback',
                structured=structured,fallback=fallback_time,copy_ms=(cloned-start)*1000.,
                decide_ms=(perf_counter()-start)*1000.,absolute_selection_deadline_ms=DECIDE_DEADLINE_MS,
                reserved_if_running=STRUCTURED_BUDGET if structured is None else 0)
            return record,info

    return Portfolio
