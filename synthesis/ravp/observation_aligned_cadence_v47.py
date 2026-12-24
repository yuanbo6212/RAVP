"""Align the final common command with a verified observation-branch release."""
from __future__ import annotations

from ravp.execution_schedule_v13 import release_steps
from ravp.planner_corridor_v40 import EXPERIMENT_CONTRACT as BASE_CONTRACT, Planner as CorridorPlanner
from ravp.planner_recovery_resume_v19 import COMPUTE_SLOT_MS, TRANSPORT_MS


EXPERIMENT_CONTRACT = dict(BASE_CONTRACT, variant='observation_aligned_corridor_v47',
                           alignment='Shorten only the final common commit to align a supported split.')


class Planner(CorridorPlanner):
    """Shorten only the final common command of an admitted corridor."""

    def decide(self, method, t, state, mask, status):
        record, info = super().decide(method,t,state,mask,status)
        trace = info["early_window"]
        if not trace["issued"] or trace["stage"]!="common":
            return record,info
        dt = self.d.dt
        wait = release_steps(COMPUTE_SLOT_MS+TRANSPORT_MS,dt)
        original_head = round(self.c.prefix_s/dt)
        path = trace["proposed_path"]
        steps = len(path)-1
        commit = steps-wait
        if not 1<=commit<original_head:
            return record,info
        cut_tick = trace["origin"]+trace["cut"]
        assert round(t/dt)+steps == cut_tick

        policy = info["evaluated_policy"]
        branch, = policy["branches"]
        record["states"] = path[:commit+1]
        branch["states"] = path[commit:]
        branch["anchor"] = path[-1,:2]
        policy["start_t"] = (cut_tick-wait)*dt
        policy["end_t"] = cut_tick*dt
        trace["issued_path"] = path
        trace["cadence_alignment"] = dict(committed_steps=commit,pending_steps=wait,
                                          next_request_s=policy["start_t"],
                                          split_release_s=policy["end_t"])
        return record,info
