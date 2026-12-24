"""V7 work-scoped budget audit, reusing the frozen V6 physical verifier.

Only the in-memory metrics method label is mapped to ``closed_nominal``.
Sensor histories, branch masks, raw policy states, deadlines and immutable seed
sources are passed through unchanged. Shared-history determinism is conditioned
on completed solver work and prior computational history, rather than elapsed
wall time. All input files and their source receipts retain their actual V7 IDs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import MutableMapping
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import verify_windows_v6 as v6

METHODS = tuple(f"{search}_{budget}" for search in ("uniform", "window")
                for budget in (25, 50, 100, 200)) + ("full_nominal",)
PHASE_FIELDS = ("ranking_ms", "seed_validation_ms", "candidate_generation_ms",
                "exact_evaluation_ms", "finalization_ms")
_CANDIDATE = re.compile(r"p(\d+):g(\d+):t(seed)?(\d+)\Z")
REQUIRED_SOURCE = v6.REQUIRED_SOURCE | {
    "ravp/planner_budget_v7.py", "experiments/run_budget_v7.py",
    "experiments/verify_budget_v7.py",
}


def method_config(method):
    assert method in METHODS, "Unknown V7 method"
    if method == "full_nominal":
        return "full", None
    search, budget = method.split("_")
    return search, int(budget)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _finite_nonnegative(value, label):
    assert isinstance(value, (int, float)) and not isinstance(value, bool), label + " is not numeric"
    assert math.isfinite(value) and value >= 0., label + " is not finite/nonnegative"
    return float(value)


def audit_solver_record(info, method):
    """Check the completed-work receipt without interpreting timing as input."""
    search, budget = method_config(method)
    assert info["search_mode"] == search, "Search mode differs from method"
    assert info["budget_ms"] == budget, "Requested budget differs from method"
    wall = _finite_nonnegative(info["wall_ms"], "wall_ms")
    elapsed = _finite_nonnegative(info["search_elapsed_ms"], "search_elapsed_ms")
    assert elapsed <= wall + 1e-6, "Search receipt extends beyond internal total"
    if "external_total_ms" in info:
        external = _finite_nonnegative(info["external_total_ms"], "external_total_ms")
        assert external + 1e-5 >= wall, "External decide timing is shorter than internal timing"
    assert isinstance(info["stop_reason"], str) and info["stop_reason"], "Missing solver stop reason"
    completed = info["completed_candidate_ids"]
    count = info["search_completed_candidates"]
    assert isinstance(count, int) and not isinstance(count, bool) and count >= 0, "Invalid completed count"
    if search != "full":
        assert isinstance(completed, list) and all(isinstance(k, str) for k in completed), "Invalid candidate ledger"
        assert len(completed) == len(set(completed)), "Completed candidate was counted twice"
        assert count == len(completed), "Completed candidate count differs from ledger"
        assert info["evaluated_trajectories"] == count, "Exact-evaluation count differs from completed work"
        for field in PHASE_FIELDS:
            value = _finite_nonnegative(info[field], field)
            assert value <= wall + 1e-6, "A measured phase exceeds total decide time"
        overrun = _finite_nonnegative(info["budget_overrun_ms"], "budget_overrun_ms")
        assert abs(overrun-max(0., elapsed-budget)) <= 1e-6, "Reported internal budget overrun differs"
        if "prefix_validation_count" in info:
            assert info["prefix_validation_count"] == info["candidate_prefixes"], "Short-prefix batch size differs"
            prefix_ms = _finite_nonnegative(info["prefix_validation_ms"], "prefix_validation_ms")
            assert prefix_ms <= info["seed_validation_ms"] + 1e-6
    else:
        assert info["budget_overrun_ms"] is None, "Unbudgeted reference reports a budget overrun"
        assert completed is None, "Full reference unexpectedly uses a partial-search ledger"
        assert count == info["evaluated_trajectories"], "Full reference candidate count differs"
    for identifier in completed or []:
        assert _CANDIDATE.fullmatch(identifier), "Malformed candidate identifier"
    initial = info.get("initial_cost")
    assert bool(info["initial_strategy_available"]) == (initial is not None), "Initial-policy declaration differs"
    for label, value in (("initial", initial), ("incumbent", info.get("incumbent_cost"))):
        if value is not None:
            assert math.isfinite(float(value)), "Nonfinite " + label + " policy cost"
            assert info["cost"] <= float(value)+1e-8, "Returned policy is worse than admitted " + label
    first = info.get("first_complete_policy_ms")
    if first is not None:
        assert _finite_nonnegative(first, "first_complete_policy_ms") <= elapsed + 1e-6
    return dict(search_mode=search, budget_ms=budget, stop_reason=info["stop_reason"],
                completed_candidate_ids=None if completed is None else list(completed),
                search_completed_candidates=count)


def _recorded_prefix(decision, prefix_id, seed, meta, cfg):
    """Reconstruct a queried prefix from physical state and observable belief."""
    state = np.asarray(decision["state"], float)
    dt, duration = float(cfg["dt"]), float(cfg["prefix_s"])
    steps = int(round(duration/dt))
    if prefix_id == 100:
        assert seed is not None, "Seed-prefix query has no previously stored source"
        branches = seed["branches"]
        assert len(branches) == 1
        assert int(decision["mask"]) & int(branches[0]["mask"]) == int(decision["mask"])
        offset = (decision["t"]-seed["start_t"])/dt
        index = int(round(offset))
        assert index >= 0 and abs(index-offset) <= 1e-6
        states = np.asarray(branches[0]["states"], float)
        assert index+steps < len(states), "Seed query exceeds original absolute duration"
        v6._same(state, states[index], "Seed query physical state", 1e-6)
        return states[index:index+steps+1]
    assert 0 <= prefix_id <= 8, "Unknown searched prefix id"
    acceleration = np.zeros(2)
    if prefix_id:
        angle = (prefix_id-1)*math.pi/4
        acceleration = 1.35*np.array([math.cos(angle), math.sin(angle)])
    target, _, _ = v6.frozen.predict_world_scalar(meta, decision["t"]+duration)
    weights = np.asarray(meta["weights"], float)*np.array(
        [bool(int(decision["mask"]) & (1 << s)) for s in range(len(meta["weights"]))])
    mean = np.average(np.asarray(target)[:, :2], axis=0, weights=weights)
    aim = math.atan2(mean[1]-state[1], mean[0]-state[0])
    difference = math.atan2(math.sin(aim-state[4]), math.cos(aim-state[4]))
    rate = float(np.clip(difference/duration, -.95*math.pi/3, .95*math.pi/3))
    times = np.arange(steps+1)*dt
    states = np.repeat(state[None], steps+1, axis=0)
    states[:, :2] = state[:2]+times[:, None]*state[2:4]+.5*times[:, None]**2*acceleration
    states[:, 2:4] = state[2:4]+times[:, None]*acceleration
    states[:, 4] = state[4]+times*rate
    for start, end in zip(states, states[1:]):
        v6.frozen.audit_cubic_segment(start, end, dt)
    return states


def audit_candidate_groups(decision, meta, cfg, seed):
    """Every exact query uses an observable group or a whole-belief seed test."""
    root = int(decision["mask"])
    groups = {}
    for identifier in decision["info"]["completed_candidate_ids"] or []:
        match = _CANDIDATE.fullmatch(identifier)
        assert match is not None
        prefix_id, group, seed_marker, tail_id = match.groups()
        prefix_id, group, tail_id = int(prefix_id), int(group), int(tail_id)
        assert group > 0 and group & root == group, "Candidate query includes impossible worlds"
        if prefix_id not in groups:
            prefix = _recorded_prefix(decision, prefix_id, seed, meta, cfg)
            times = decision["t"]+np.arange(1, len(prefix))*cfg["dt"]
            tokens, _, _ = v6.frozen.observation_tokens_scalar(meta, prefix[1:].tolist(), times.tolist())
            groups[prefix_id] = v6.frozen._partition_masks(tokens, root)
        if seed_marker:
            assert prefix_id == 100 and seed is not None, "Seed candidate lacks ancestral source"
            assert tail_id == int(seed["branches"][0]["tail_id"]), "Seed query changed source tail id"
            assert group == root or group in groups[prefix_id], "Seed query uses a non-observable subgroup"
        else:
            assert group in groups[prefix_id], "Fresh candidate group reveals unobserved future information"
    return len(decision["info"]["completed_candidate_ids"] or [])


def computational_history_scopes(decisions, method, meta, cfg):
    """Bind policy determinism to causal observation and completed solver work."""
    history = _digest(dict(method=method, internal_state="episode_start"))
    scopes, seed = {}, None
    counts = Counter()
    for decision in decisions:
        receipt = audit_solver_record(decision["info"], method)
        counts["audited_completed_candidates"] += audit_candidate_groups(decision, meta, cfg, seed)
        history = _digest(dict(previous_computational_history=history, current_work=receipt))
        scopes[decision["history_key"]] = history
        counts["decisions"] += 1
        counts["fallback_decisions"] += bool(decision["info"].get("fallback"))
        counts["stop:"+receipt["stop_reason"]] += 1
        if decision["info"].get("stored_seed") is not None:
            seed = decision["info"]["stored_seed"]
    return scopes, dict(counts)


class WorkScopedActions(MutableMapping):
    """Let frozen history checks use a V7 computational-state-augmented key."""
    def __init__(self, storage, method, scopes):
        self.storage, self.method, self.scopes = storage, method, scopes

    def _key(self, key):
        family, seed, mapped_method, history = key
        assert mapped_method == "closed_nominal", "Unexpected frozen audit method"
        return family, seed, self.method, history, self.scopes[history]

    def __getitem__(self, key):
        return self.storage[self._key(key)]

    def __setitem__(self, key, value):
        self.storage[self._key(key)] = value

    def __delitem__(self, key):
        del self.storage[self._key(key)]

    def __iter__(self):
        raise TypeError("Work-scoped history view is accessed by explicit keys")

    def __len__(self):
        return len(self.storage)


def verify_episode_v7(data, meta, cfg, shared_actions):
    method = data["metrics"]["method"]
    scopes, counts = computational_history_scopes(data["decisions"], method, meta, cfg)
    mapped = copy.deepcopy(data)
    mapped["metrics"]["method"] = "closed_nominal"
    actions = WorkScopedActions(shared_actions, method, scopes)
    result = v6.verify_episode_v6(mapped, meta, cfg, actions)
    result["metrics"] = dict(data["metrics"])
    result["v7_audit"] = counts
    return result


def verify_root_v7(root):
    root = Path(root)
    plan = json.loads((root/"plan.json").read_text(encoding="utf-8"))
    assert plan["methods"] and set(plan["methods"]) <= set(METHODS), "Unexpected V7 methods"
    manifest = {name.replace("\\", "/") for name in plan["source_sha256"]}
    assert REQUIRED_SOURCE <= manifest, "Frozen manifest omitted a V7 runtime/audit dependency"
    audited = []

    def checked_episode(*args, **kwargs):
        result = verify_episode_v7(*args, **kwargs)
        audited.append(result)
        return result

    with patch.object(v6.frozen, "verify_episode_v4", side_effect=checked_episode):
        v6.frozen.verify_root_v4(root)
    path = root/"independent_verification.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report["frozen_v4_verifier_sha256"] = report["verifier_sha256"]
    report["frozen_v6_verifier_sha256"] = hashlib.sha256(Path(v6.__file__).read_bytes()).hexdigest()
    report["verifier_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for version in (6, 7):
        keys = sorted({key for row in audited for key in row[f"v{version}_audit"]})
        report[f"v{version}_audit_counts"] = {
            key: sum(row[f"v{version}_audit"].get(key, 0) for row in audited) for key in keys}
    report.update(v7_methods=list(plan["methods"]), raw_input_files_modified=False,
        frozen_method_mapping="in-memory metrics.method to closed_nominal only",
        actual_v7_source_hashes_checked=True,
        observable_history_and_completed_work_scoped_policies_checked=True,
        elapsed_wall_time_excluded_from_causal_scope=True,
        completed_candidate_observation_groups_independently_recomputed=True,
        all_selected_feedback_branches_dynamics_safety_and_long_cost_checked=True,
        nominal_seed_sources_and_fixed_loss_deadlines_checked=True,
        timing_phases_are_measured_counters_and_may_overlap=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {key: value for key, value in report.items() if key != "prediction_hashes"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?")
    args = parser.parse_args()
    if args.root:
        print(json.dumps(verify_root_v7(args.root), indent=2))
    else:
        print(json.dumps(dict(kind="work_scoped_budget_audits_ready", methods=METHODS)))


if __name__ == "__main__":
    main()
