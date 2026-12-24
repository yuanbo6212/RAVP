"""Independent E1 audits for motion-library closure and continuation policies.

The frozen V4 verifier supplies continuous cubic dynamics, geometry, observable
history, deadline, and metric checks.  This module adds the V6 distinction
between a complete evaluated feedback policy, a stored conditional policy, and
a nominal warm-start seed.  Raw traces and all frozen source files are read
unchanged.  Nominal seeds are admitted only as source trajectories: their
original safety scope is the causally selected observation group, whereas a
warm-start prefix is rechecked against the current observable belief by V4.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import verify_windows_v4 as frozen


METHODS = tuple(f"{library}_{memory}" for library in ("open", "closed")
                for memory in ("none", "nominal", "conditional"))
_FROZEN_VERIFY_EPISODE = frozen.verify_episode_v4
REQUIRED_SOURCE = {
    "ravp/planner_v2.py", "ravp/planner_refined_v3.py",
    "ravp/planner_active_v4.py", "ravp/planner_flow_v5.py",
    "ravp/planner_shift_v6.py", "ravp/scenes_v2.py",
    "ravp/dynamics_v2.py", "ravp/dynamics_refined_v3.py",
    "ravp/windows_v2.py",
    "ravp/recovery_memory_v4.py", "ravp/trajectory_features_v4.py",
    "ravp/flow_candidates_v5.py", "ravp/flow_candidates_v6.py",
    "experiments/run_windows_v4.py", "experiments/run_windows_v5.py",
    "experiments/run_shift_v6.py", "experiments/verify_windows_v2.py",
    "experiments/verify_windows_v4.py", "experiments/verify_windows_v6.py",
}


def _same(actual, expected, label, tolerance=2e-7):
    """Finite numerical equality without shape broadcasting."""
    a = np.asarray(actual, dtype=float)
    b = np.asarray(expected, dtype=float)
    assert a.shape == b.shape, label + " shape differs"
    assert np.isfinite(a).all() and np.isfinite(b).all(), label + " is nonfinite"
    assert np.allclose(a, b, rtol=0, atol=tolerance), label + " differs"


def _mode(method):
    assert method in METHODS, "Unknown V6 method"
    return method.split("_", 1)


def _mass(meta, mask):
    return sum(float(w) for s, w in enumerate(meta["weights"]) if mask & (1 << s))


def _branch_by_mask(branches):
    masks = [int(b["mask"]) for b in branches]
    assert len(masks) == len(set(masks)), "Duplicate policy branch mask"
    return dict(zip(masks, branches))


def _check_header(policy, decision, cfg, label):
    t = float(decision["t"])
    _same(policy["creation_t"], t, label + " creation time", 1e-8)
    _same(policy["start_t"], t + cfg["prefix_s"], label + " start time", 1e-8)
    _same(policy["end_t"], t + cfg["horizon_s"], label + " end time", 1e-8)
    for branch in policy["branches"]:
        states = np.asarray(branch["states"], float)
        assert states.ndim == 2 and states.shape[1] == 5 and len(states) >= 2
        assert np.isfinite(states).all(), label + " has nonfinite states"
        _same(states[0], decision["prefix_states"][-1], label + " common prefix", 1e-8)
        _same(policy["start_t"] + (len(states) - 1) * cfg["dt"],
              policy["end_t"], label + " sample end", 1e-8)


def _same_tail(actual, expected, label):
    assert int(actual["tail_id"]) == int(expected["tail_id"]), label + " tail id differs"
    _same(actual["anchor"], expected["anchor"], label + " anchor", 1e-8)
    if "states" in actual and "states" in expected:
        _same(actual["states"], expected["states"], label + " immutable states", 1e-8)


def audit_continuation_trace(decisions, cfg, meta, method):
    """Check V6 continuation ancestry independently of the planner/memory.

    A nominal memory has root-mask coverage for *seed lookup*, not a claim of
    old-root safety.  Its actual originating observation group is checked
    separately and does not gate lookup following a different observation.
    """
    library, memory_mode = _mode(method)
    dt = float(cfg["dt"])
    n = int(round(float(cfg["prefix_s"]) / dt))
    memory = None
    policies = {}
    counts = dict(installed_policies=0, retained_prefixes=0, kept_incumbents=0,
                  ancestry_ids=0, nominal_seed_policies=0, nominal_warmstart_prefixes=0,
                  conditional_retained_prefixes=0, nominal_cross_group_prefixes=0)
    for decision in decisions:
        info = decision["info"]
        assert info["library_mode"] == library, "Trace library mode differs from method"
        assert info["memory_mode"] == memory_mode, "Trace memory mode differs from method"
        t, mask = float(decision["t"]), int(decision["mask"])
        if "root_mask" in info:
            assert int(info["root_mask"]) == mask, "Declared root mask differs"
        installed = info.get("installed_policy")
        seed = info.get("stored_seed")
        if memory_mode == "none":
            assert installed is None and seed is None, "none method stored a continuation"
        elif memory_mode == "nominal":
            assert installed is None, "Nominal seed mislabeled as an admitted conditional policy"
        else:
            assert seed is None, "Conditional method stored a nominal seed"

        branch, index, available = None, None, False
        if memory is not None:
            matches = [b for b in memory["branches"] if mask & int(b["mask"]) == mask]
            if len(matches) == 1:
                branch = matches[0]
                offset = (t - memory["start_t"]) / dt
                index = int(round(offset))
                states = np.asarray(branch["states"], float)
                available = (index >= 0 and abs(offset-index) <= 1e-6
                             and index+n < len(states)
                             and np.allclose(decision["state"], states[index], rtol=0, atol=1e-6))
        assert bool(info.get("retention_available", False)) == bool(available), \
            "Declared continuation availability differs from observable suffix compatibility"
        kind = info.get("prefix_kind", "constant_acceleration")
        ancestral = kind in ("retained_polynomial", "retained_cubic", "nominal_warmstart")
        if ancestral:
            assert available and memory is not None, "Warm/retained prefix has no compatible source"
            if kind == "nominal_warmstart":
                assert memory_mode == "nominal", "Nominal prefix used outside nominal arm"
                counts["nominal_warmstart_prefixes"] += 1
                if mask & int(memory["nominal_branch_mask"]) != mask:
                    counts["nominal_cross_group_prefixes"] += 1
            else:
                assert memory_mode == "conditional", "Conditional retained prefix used in wrong arm"
                counts["conditional_retained_prefixes"] += 1
            assert info["origin_policy_id"] == memory["policy_id"], "Continuation source id changed"
            assert info["origin_policy_id"] in policies, "Continuation references an unissued source"
            for key, source in (("origin_creation_t", "creation_t"),
                                ("origin_start_t", "start_t"), ("origin_end_t", "end_t")):
                _same(info[key], memory[source], "Continuation absolute " + source, 1e-8)
            assert info["slice_start_index"] == index, "Continuation sample offset changed"
            assert int(info["branch_mask"]) == int(branch["mask"]), "Continuation lookup mask changed"
            assert mask & int(branch["mask"]) == mask, "Continuation lookup excludes current belief"
            _same_tail(info, branch, "Continuation")
            assert info["source_deadline"] == memory["source_deadline"], "Source deadline changed"
            _same(decision["prefix_states"], np.asarray(branch["states"])[index:index+n+1],
                  "Continuation prefix is not an exact old slice", 1e-8)
            assert t + cfg["prefix_s"] <= memory["end_t"] + 1e-8, "Continuation extended its old end"
            counts["retained_prefixes"] += 1
        else:
            assert kind == "constant_acceleration", "Unknown V6 prefix kind"

        if info.get("retention_kept", False):
            assert ancestral, "Kept incumbent did not execute its own prefix"
            assert installed is None and seed is None, "Kept incumbent refreshed its source"
            assert info.get("incumbent_cost") is not None, "Kept incumbent has no evaluated cost"
            _same(info["cost"], info["incumbent_cost"], "Kept incumbent cost", 1e-8)
            evaluated = info.get("evaluated_policy")
            assert evaluated is not None, "Kept incumbent has no full evaluated continuation"
            remainder = np.asarray(branch["states"])[index+n:]
            for evaluated_branch in evaluated["branches"]:
                length = min(len(remainder), len(evaluated_branch["states"]))
                _same(np.asarray(evaluated_branch["states"])[:length], remainder[:length],
                      "Kept incumbent changed its original remaining curve", 1e-8)
            counts["kept_incumbents"] += 1

        issued = seed if memory_mode == "nominal" else installed
        if issued is None:
            continue
        evaluated = info.get("evaluated_policy")
        assert evaluated is not None, "Stored source lacks a full evaluated policy"
        _check_header(issued, decision, cfg, "Stored continuation")
        assert issued["source_deadline"] == decision["tracking"]["deadline"], \
            "Stored source deadline differs from current task clock"
        assert frozen.retention_policy_digest(issued["creation_t"], issued["branches"]) == issued["policy_id"], \
            "Stored continuation id does not hash its immutable states"
        assert issued["policy_id"] not in policies, "An old source id was reissued"
        full = _branch_by_mask(evaluated["branches"])
        stored = _branch_by_mask(issued["branches"])
        if memory_mode == "nominal":
            assert int(issued["root_mask"]) == mask, "Nominal lookup root mask differs"
            assert len(stored) == 1 and list(stored) == [mask], "Nominal lookup must contain one root-mask seed"
            nominal = min(full, key=lambda g: (-_mass(meta, g), g))
            assert int(issued["nominal_branch_mask"]) == nominal, \
                "Nominal source is not the causal maximum-mass observation group"
            if info.get("nominal_branch_mask") is not None:
                assert int(info["nominal_branch_mask"]) == nominal, "Nominal branch declaration differs"
            _same_tail(stored[mask], full[nominal], "Nominal seed source")
            counts["nominal_seed_policies"] += 1
        else:
            assert sorted(stored) == sorted(full), "Conditional source omitted evaluated observation branches"
            for g in full:
                _same_tail(stored[g], full[g], "Conditional source")
            counts["installed_policies"] += 1
        policies[issued["policy_id"]] = issued
        memory = issued
    counts["ancestry_ids"] = len(policies)
    return counts


def _long_cost(states, start_t, group, meta, cfg):
    states = np.asarray(states, float)
    times = float(start_t) + np.arange(len(states)) * cfg["dt"]
    _, detections, _ = frozen.observation_tokens_scalar(meta, states[1:].tolist(), times[1:].tolist())
    detections = np.asarray(detections, bool)
    ids = [s for s in range(len(meta["weights"])) if group & (1 << s)]
    weights = np.array([meta["weights"][s] for s in ids], float)
    weights /= weights.sum()
    loss = np.sum(~detections[:, ids], axis=0) * cfg["dt"]
    path = np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1).sum()
    energy = np.sum(np.diff(states[:, 2:4], axis=0)**2) / cfg["dt"]
    return float(loss @ weights + .01*path + .002*energy)


def audit_evaluated_policies(decisions, meta, cfg):
    """Validate every selected feedback tail, including none/nominal arms."""
    adapted = []
    counts = dict(evaluated_policies=0, evaluated_branches=0,
                  evaluated_curve_intervals=0, evaluated_world_curve_intervals=0,
                  independently_recomputed_policy_costs=0)
    for decision in decisions:
        info = decision["info"]
        evaluated = info.get("evaluated_policy")
        if info.get("fallback", False):
            assert evaluated is None, "Fallback declared a complete evaluated policy"
            continue
        assert evaluated is not None, "Selected feedback policy has no full branch states"
        _check_header(evaluated, decision, cfg, "Evaluated policy")
        root = int(decision["mask"])
        assert int(evaluated["root_mask"]) == root, "Evaluated root mask differs"
        branches = _branch_by_mask(evaluated["branches"])
        groups = sorted(int(g) for g in info["observation_partition"])
        assert sorted(branches) == groups, "Evaluated branches do not cover the observable partition"
        for records in (info["tails"], info["selected_tail_records"]):
            selected = _branch_by_mask(records)
            assert sorted(selected) == groups, "Selected metadata omitted feedback branches"
            for g in groups:
                _same_tail(selected[g], branches[g], "Selected branch metadata")
                _same(selected[g]["cost"], branches[g]["cost"], "Selected branch cost")
        total = 0.
        full_branches = []
        for g, branch in branches.items():
            assert g > 0 and g & root == g and _mass(meta, g) > 0, "Invalid evaluated belief group"
            states = np.vstack((np.asarray(decision["prefix_states"], float),
                                np.asarray(branch["states"], float)[1:]))
            value = _long_cost(states, decision["t"], g, meta, cfg)
            _same(branch["cost"], value, "Independent long visibility/motion objective")
            total += _mass(meta, g) / _mass(meta, root) * value
            full_branches.append(dict(branch, states=states.tolist()))
        _same(info["cost"], total, "Expected selected feedback policy cost")
        # Include the entire shared prefix even when mission termination makes
        # its final sensing samples unexecuted.  Its admission covered all root
        # worlds, and the selected feedback groups together cover that root.
        full_policy = dict(evaluated, start_t=float(decision["t"]), branches=full_branches)
        adapted.append(dict(mask=root, info=dict(installed_policy=full_policy)))
        counts["evaluated_policies"] += 1
        counts["independently_recomputed_policy_costs"] += 1
    geometry = frozen.audit_installed_tails(adapted, meta, cfg)
    counts["evaluated_branches"] = geometry["installed_branches"]
    counts["evaluated_curve_intervals"] = geometry["installed_curve_intervals"]
    counts["evaluated_world_curve_intervals"] = geometry["installed_world_curve_intervals"]
    return counts


def audit_nominal_source_safety(decisions, meta, cfg):
    """Validate a seed in the observation group that originally generated it."""
    adapted = []
    for decision in decisions:
        seed = decision["info"].get("stored_seed")
        if seed is None:
            continue
        branch = dict(seed["branches"][0], mask=int(seed["nominal_branch_mask"]))
        policy = dict(seed, branches=[branch])
        adapted.append(dict(mask=int(seed["root_mask"]), info=dict(installed_policy=policy)))
    result = frozen.audit_installed_tails(adapted, meta, cfg)
    return {"nominal_source_"+k: v for k, v in result.items()}


def verify_episode_v6(data, meta, cfg, shared_actions):
    method = data["metrics"]["method"]
    _mode(method)
    provenance = audit_continuation_trace(data["decisions"], cfg, meta, method)
    evaluated = audit_evaluated_policies(data["decisions"], meta, cfg)
    nominal = audit_nominal_source_safety(data["decisions"], meta, cfg)
    # Only V6 storage/provenance semantics differ.  Every physical, sensory,
    # history, deadline, metric and installed-conditional check stays frozen.
    with patch.object(frozen, "audit_retention_trace", return_value=dict(provenance)):
        result = _FROZEN_VERIFY_EPISODE(data, meta, cfg, shared_actions)
    for decision in data["decisions"]:
        # A shared observable history must determine the proposed future policy
        # and seed as well as the immediately executed physical prefix.
        scope = (meta["family"], meta["seed"], method, decision["history_key"])
        info = decision["info"]
        causal = {key: info.get(key) for key in
                  ("evaluated_policy", "installed_policy", "stored_seed", "cost",
                   "retention_available", "retention_kept", "nominal_branch_mask")}
        signature = hashlib.sha256(json.dumps(causal, sort_keys=True, separators=(",", ":"),
                                              allow_nan=False).encode()).hexdigest()
        previous = shared_actions[scope].setdefault("v6_policy_signature", signature)
        assert previous == signature, "Same observable history issued different future policies or seeds"
    result["v6_audit"] = dict(provenance, **evaluated, **nominal)
    return result


def verify_root_v6(root):
    root = Path(root)
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    assert plan["methods"] and set(plan["methods"]) <= set(METHODS), "Unexpected E1 arms"
    manifest = {name.replace("\\", "/") for name in plan["source_sha256"]}
    assert REQUIRED_SOURCE <= manifest, "Frozen manifest omitted a V6 runtime/audit dependency"
    audited = []

    def checked_episode(*args, **kwargs):
        result = verify_episode_v6(*args, **kwargs)
        audited.append(result)
        return result

    with patch.object(frozen, "verify_episode_v4", side_effect=checked_episode):
        frozen.verify_root_v4(root)
    path = root / "independent_verification.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report["frozen_verifier_sha256"] = report["verifier_sha256"]
    report["verifier_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    keys = sorted({key for a in audited for key in a["v6_audit"]})
    report["v6_audit_counts"] = {key: sum(a["v6_audit"].get(key, 0) for a in audited) for key in keys}
    report.update(e1_feedback_methods=list(plan["methods"]),
                  raw_trace_modified=False,
                  nominal_group_selected_by_prior_mass_and_mask=True,
                  nominal_original_group_safety_checked=True,
                  nominal_current_belief_prefix_safety_checked=True,
                  same_observable_history_future_policies_checked=True,
                  all_evaluated_feedback_branches_dynamics_and_safety_checked=True,
                  shared_long_visibility_motion_objective_independently_recomputed=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {k: v for k, v in report.items() if k != "prediction_hashes"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?")
    args = parser.parse_args()
    if args.root:
        print(json.dumps(verify_root_v6(args.root), indent=2))
    else:
        print(json.dumps(dict(kind="v6_feedback_and_nominal_seed_audits_ready", methods=METHODS)))


if __name__ == "__main__":
    main()
