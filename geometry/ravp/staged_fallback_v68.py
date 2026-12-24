"""Return reserved first-request work only after the structured lane declines."""
from __future__ import annotations

from concurrent.futures import TimeoutError
from contextlib import contextmanager
from contextvars import ContextVar
from inspect import getsource
from textwrap import dedent
from time import perf_counter

from ravp import fallback_process_v67 as process, planner_recovery_resume_v19 as scoring


WAIT_LIMIT_MS = 72.
_credit = ContextVar('v68_fallback_credit',default=None)
_original = process.process_portfolio


class StagedCredit:
    def __init__(self,future,start):
        self.future = future
        self.start = start
        self.granted = 0
        self.note = dict(granted=0,reason='no_quota_boundary')

    def claim(self,used,demand,room):
        if self.note['reason']!='no_quota_boundary':
            return 0
        began = perf_counter()
        remaining_s = WAIT_LIMIT_MS/1000.-(began-self.start)
        self.note.update(boundary_ms=(began-self.start)*1000.,scored_before=used,
                         requested_batch=demand,remaining_before=room)
        if remaining_s<=0.:
            self.note['reason'] = 'no_time_for_extension'
            return 0
        try:
            result,receipt = self.future.result(timeout=remaining_s)
        except TimeoutError:
            self.note.update(reason='no_worker_receipt',wait_ms=(perf_counter()-began)*1000.)
            return 0
        completed = perf_counter()
        self.note.update(wait_ms=(completed-began)*1000.,receipt_ms=(completed-self.start)*1000.,
                         structured_charge=receipt['charge'],structured_ready_ms=receipt['ready_ms'])
        if result is not None or receipt['charge']!=0:
            self.note['reason'] = 'structured_slots_used'
            return 0
        if (completed-self.start)*1000.>WAIT_LIMIT_MS:
            self.note['reason'] = 'receipt_after_extension_deadline'
            return 0
        self.granted = process.shared.STRUCTURED_BUDGET
        self.note.update(granted=self.granted,reason='unused_slots_returned')
        return self.granted


@contextmanager
def use_credit(credit):
    token = _credit.set(credit)
    try:
        yield
    finally:
        _credit.reset(token)


def replace(source,before,after):
    assert source.count(before)==1, before
    return source.replace(before,after)


def native_scorer():
    """Add the quota check ahead of any native truncation; retain scorer state."""
    source = dedent(getsource(scoring._WorkLimitedPlanner.decide))
    source = replace(source,'''    def remaining():
        return self.work_quota-bank_charge-len(evaluated)
''','''    def remaining(demand=1,*,allow_extension=True):
        room = self.work_quota-bank_charge-len(evaluated)
        credit = _credit.get()
        if allow_extension and credit is not None and room<demand:
            self.work_quota += credit.claim(len(evaluated)+bank_charge,demand,room)
        return self.work_quota-bank_charge-len(evaluated)
''')
    source = replace(source,'batch = candidates[:remaining()]','batch = candidates[:remaining(len(candidates))]')
    source = replace(source,"stop_reason='quota' if not remaining() else 'candidate_pool'",
                     "stop_reason='quota' if not remaining(allow_extension=False) else 'candidate_pool'")
    scope = dict(vars(scoring),_credit=_credit)
    exec(compile(source,__file__,'exec'),scope)
    return scope['decide']


def coordinator():
    """Extend the frozen process coordinator only around its first fallback call."""
    source = getsource(_original)
    source = replace(source,'''            try:
                fallback = super().decide(method,t,state,mask,status)
            finally:
                self.work_quota = quota
''','''            credit = StagedCredit(future,start)
            try:
                with use_credit(credit):
                    fallback = super().decide(method,t,state,mask,status)
            finally:
                self.work_quota = quota
''')
    source = replace(source,"assert fallback_time['charge']<=quota-shared.STRUCTURED_BUDGET",
                     "assert fallback_time['charge']<=quota-shared.STRUCTURED_BUDGET+credit.granted")
    source = replace(source,'structured=accounting,fallback=fallback_time,copy_ms=(copied-start)*1000.,',
                     'structured=accounting,fallback=fallback_time,copy_ms=(copied-start)*1000.,credit=credit.note,')
    scope = dict(vars(process),StagedCredit=StagedCredit,use_credit=use_credit)
    exec(compile(source,__file__,'exec'),scope)
    return scope['process_portfolio']
