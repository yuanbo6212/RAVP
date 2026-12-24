"""Place first-bank generation and early fallback on independent Python processes."""
from __future__ import annotations

from concurrent.futures import TimeoutError
from contextvars import ContextVar
from time import perf_counter, thread_time

import numpy as np

from ravp import fallback_portfolio_v67 as shared, feasible_handover_v66, late_rebuild_v58
from ravp.execution_schedule_v13 import buffer_slice
from ravp.planner_shift_v6 import PredictionCacheWorld


_prepared = ContextVar('v67_prepared_bank',default=None)
VALIDATION_RESERVE_MS = 8.


class TransferableForecast(PredictionCacheWorld):
    """Preserve the existing forecast cache through process serialization."""

    def __getattr__(self,name):
        base = self.__dict__.get('base')
        if base is None:
            raise AttributeError(name)
        return getattr(base,name)


def make_request(planner,t,state,mask):
    dt = planner.d.dt
    start,tail = planner._static_tail
    origin,planned,wait = round(start/dt),round(t/dt),round(.3/dt)
    request = planned-wait
    tail = buffer_slice(tail,origin,request,wait+2,dt)
    pending = tail[:wait+1]
    assert np.allclose(pending[-1],state,rtol=0.,atol=1.e-8)
    times = np.arange(planned,round(planner.c.episode_s/dt)+1)*dt
    return (planner.w.base,state,times,pending,planner._worlds(mask),planner.c,planner.d),tail


def prepare_bank(request,inherited,start,core):
    began,cpu = perf_counter(),thread_time()
    world,*args = request
    result,note = feasible_handover_v66.solve_request((TransferableForecast(world),*args),inherited)
    if result is not None:
        bank,block,proof,retained = result
        retained.search.world = world
    end = perf_counter()
    accounting = dict(charge=shared.STRUCTURED_BUDGET*note.get('banks',0),search=note,
        worker_wall_ms=(end-began)*1000.,cpu_ms=(thread_time()-cpu)*1000.,core=core,
        ready_ms=(end-start)*1000.,generated=result is not None)
    return result,accounting


def prepared_builder(world,state,times,pending,modes,cfg,d):
    received = _prepared.get()
    if received is None:
        return None
    bank,block,proof,retained = received
    caller = late_rebuild_v58._caller.get()
    search = retained.search
    assert caller is not None and np.array_equal(search.times,times) and np.array_equal(search.pending,pending)
    assert np.array_equal(search.state,state) and list(search.modes)==modes
    search.world = world
    caller._admitted_public_recipe = retained
    caller._v66_first_search = proof['v66_recipe_search']
    return bank,block,proof


def process_portfolio(Base,executor,worker_core,pending_results):
    class ProcessPortfolio(Base):
        def _start_early(self,*args,**kwargs):
            trace,contract = super()._start_early(*args,**kwargs)
            if _prepared.get() is not None and contract is None:
                raise shared.StructureRejected
            return trace,contract

        def decide(self,method,t,state,mask,status):
            if self._early_seen:
                return super().decide(method,t,state,mask,status)
            start = perf_counter()
            shadow = shared.fork_planner(self)
            request,inherited = make_request(self,t,state,mask)
            copied = perf_counter()
            future = executor.submit(prepare_bank,request,inherited,start,worker_core)
            pending_results.append(future)
            quota = self.work_quota
            self.work_quota = quota-shared.STRUCTURED_BUDGET
            began,cpu = perf_counter(),thread_time()
            try:
                fallback = super().decide(method,t,state,mask,status)
            finally:
                self.work_quota = quota
            fallback_end = perf_counter()
            fallback_time = dict(ready_ms=(fallback_end-start)*1000.,wall_ms=(fallback_end-began)*1000.,
                cpu_ms=(thread_time()-cpu)*1000.,charge=fallback[1]['candidate_work']['total'])
            assert fallback_time['charge']<=quota-shared.STRUCTURED_BUDGET
            deadline = shared.DECIDE_DEADLINE_MS-VALIDATION_RESERVE_MS
            try:
                bank,accounting = future.result(timeout=max(0.,deadline/1000.-(perf_counter()-start)))
            except TimeoutError:
                bank,accounting = None,None
            received = (perf_counter()-start)*1000.
            result = None
            if bank is not None and received<=deadline:
                token = _prepared.set(bank)
                try:
                    result = super(ProcessPortfolio,shadow).decide(method,t,state,mask,status)
                except shared.StructureRejected:
                    pass
                finally:
                    _prepared.reset(token)
            finish = (perf_counter()-start)*1000.
            accepted = result is not None and finish<=shared.DECIDE_DEADLINE_MS
            record,info = result if accepted else fallback
            if accepted:
                self.__dict__.update(shadow.__dict__)
            discarded = (fallback_time['charge'] if accepted else
                         shared.STRUCTURED_BUDGET if accounting is None else accounting['charge'])
            ledger = info['candidate_work']
            ledger.update(cap=quota,portfolio_discarded_charge=discarded,total=ledger['total']+discarded)
            assert ledger['total']<=quota
            info['v67_portfolio'] = dict(selection='structured' if accepted else 'fallback',
                structured=accounting,fallback=fallback_time,copy_ms=(copied-start)*1000.,
                received_ms=received,certified_ready_ms=finish if result is not None else None,
                decide_ms=finish,absolute_selection_deadline_ms=shared.DECIDE_DEADLINE_MS,
                reserved_if_running=shared.STRUCTURED_BUDGET if accounting is None else 0)
            return record,info

    return ProcessPortfolio
