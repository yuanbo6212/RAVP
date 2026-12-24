"""Independent V8 audit on the explicit held-out geometry inventory.

V7's frozen work-scoped physical/observation/cost audit is reused after two
in-memory label substitutions. Raw V8 names remain the cross-run causal scope,
aggregate identity and file receipt. No planner or scene generator is imported.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import MutableMapping
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import verify_budget_v7 as v7

METHOD_MAP = {"interleaved_100": "uniform_100", "visibility_100": "window_100",
              "window_100": "window_100", "full_nominal": "full_nominal"}
FAMILIES = ("easy", "static_corner", "dynamic_crossing", "mixed_gate", "hard", "covered_passage")
REQUIRED_SOURCE = v7.REQUIRED_SOURCE | {
    "ravp/scenes_generalization_v8.py", "ravp/planner_search_v8.py",
    "experiments/run_generalization_v8.py", "experiments/verify_search_v8.py",
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def geometry_entries(plan):
    """The declared list is authoritative; no family/seed Cartesian expansion."""
    geometries = plan["geometries"]
    assert isinstance(geometries, list) and geometries, "Empty explicit geometry inventory"
    result, identities, folders = [], set(), set()
    for original in geometries:
        entry = dict(original)
        family, index, seed = entry["family"], entry["index"], entry["seed"]
        assert family in FAMILIES and isinstance(index, int) and not isinstance(index, bool) and index >= 0
        assert isinstance(seed, int) and seed == 1000+index, "Held-out seed/index mismatch"
        identity = (family, seed)
        assert identity not in identities, "Duplicated declared geometry"
        identities.add(identity)
        folder = entry.get("geometry_id", f"{family}_{seed:03d}")
        assert folder == f"{family}_{seed:03d}", "Geometry folder identity differs"
        assert folder not in folders
        folders.add(folder)
        entry["geometry_id"] = folder
        result.append(entry)
    if "geometry_count" in plan:
        assert plan["geometry_count"] == len(result), "Declared geometry count differs"
    if plan.get("stage") == "locked_generalization":
        assert identities == {(family, 1000+index) for family in FAMILIES for index in range(10)}, \
            "Formal held-out inventory differs from the locked 60 maps"
        assert set(plan["methods"]) == set(METHOD_MAP)
        assert plan["modes"] == list(range(6))
    return result


class OriginalMethodScope(MutableMapping):
    """Keep visibility and window histories distinct despite their V7 alias."""
    def __init__(self, storage, actual_method, mapped_method):
        self.storage, self.actual_method, self.mapped_method = storage, actual_method, mapped_method

    def _key(self, key):
        family, seed, method, history, work = key
        assert method == self.mapped_method, "Unexpected method in frozen work scope"
        return family, seed, self.actual_method, history, work

    def __getitem__(self, key):
        return self.storage[self._key(key)]

    def __setitem__(self, key, value):
        self.storage[self._key(key)] = value

    def __delitem__(self, key):
        del self.storage[self._key(key)]

    def __iter__(self):
        raise TypeError("Method-scoped audit view uses explicit keys")

    def __len__(self):
        return len(self.storage)


def verify_episode_v8(data, meta, cfg, shared_actions):
    method = data["metrics"]["method"]
    assert method in METHOD_MAP, "Unknown V8 method"
    mapped_method = METHOD_MAP[method]
    actual_search = "full" if method == "full_nominal" else method.rsplit("_", 1)[0]
    mapped_search, _ = v7.method_config(mapped_method)
    mapped = copy.deepcopy(data)
    mapped["metrics"]["method"] = mapped_method
    for original, decision in zip(data["decisions"], mapped["decisions"]):
        assert original["info"]["search_mode"] == actual_search, "Raw V8 ordering label differs"
        decision["info"]["search_mode"] = mapped_search
    storage = OriginalMethodScope(shared_actions, method, mapped_method)
    result = v7.verify_episode_v7(mapped, meta, cfg, storage)
    result["metrics"] = dict(data["metrics"])
    result["decision_records"] = data["decisions"]
    return result


def audit_generation_manifest(manifest, metadata, entry):
    """Bind accepted metadata to the complete recorded physical-admission log."""
    for key in ("family", "index", "seed"):
        assert manifest[key] == entry[key], "Scene generation identity differs"
    attempts = manifest["attempts"]
    assert attempts and len(attempts) == manifest["accepted_attempt"], "Generation attempt log incomplete"
    assert manifest["rejection_count"] == len(attempts)-1
    rejection_reasons = Counter()
    for number, attempt in enumerate(attempts, 1):
        assert attempt["attempt"] == number, "Generation attempts are not consecutive"
        assert digest(attempt["candidate_metadata"]) == attempt["candidate_sha256"], "Trial metadata hash differs"
        if number < len(attempts):
            assert attempt["reasons"], "An accepted trial was skipped"
            rejection_reasons.update(attempt["reasons"])
        else:
            assert attempt["reasons"] == [], "Selected scene failed its recorded physical admission"
            assert attempt["candidate_metadata"] == metadata, "Accepted scene differs from audited World"
    assert dict(rejection_reasons) == manifest["rejection_reasons"]
    assert manifest["accepted_world_sha256"] == digest(metadata)
    assert manifest["accepted_traffic"] == attempts[-1]["traffic"]
    return len(attempts)


def scalar_physical_signature(metadata, cfg):
    physical = {key: value for key, value in metadata.items() if key not in ("family", "seed")}
    times = np.arange(int(round(cfg["episode_s"]/cfg["dt"]))+1)*cfg["dt"]
    target, bus = [], []
    for time in times:
        positions, centres, _ = v7.v6.frozen.predict_world_scalar(metadata, float(time))
        target.append(positions)
        bus.append(centres)
    return digest(dict(world=physical, sensor_times=times.tolist(), target=target, bus=bus))


def audit_scene_inventory(root, plan, geometries):
    root = Path(root)
    inventory = read(root/"scene_manifest.json")
    records = {entry["geometry_id"]: entry for entry in inventory["geometries"]}
    assert len(records) == len(inventory["geometries"]) == len(geometries)
    assert set(records) == {g["geometry_id"] for g in geometries}, "Prepared scenes differ from explicit inventory"
    assert inventory["geometry_count"] == len(geometries)
    signatures = [record["physical_sha256"] for record in records.values()]
    assert len(set(signatures)) == inventory["unique_physical_worlds"] == len(geometries)
    assert inventory["duplicate_physical_worlds"] == []
    result, receipts, attempts, independent_signatures = {}, [], 0, set()
    for entry in geometries:
        case = root/entry["geometry_id"]
        metadata = read(case/"world.json")
        generation = read(case/"scene_manifest.json")
        record = records[entry["geometry_id"]]
        for key in ("family", "index", "seed", "geometry_id"):
            assert record[key] == entry[key], "Prepared scene identity differs"
        assert metadata["family"] == entry["family"] and metadata["seed"] == entry["seed"]
        assert file_digest(case/"world.json") == record["world_sha256"]
        assert file_digest(case/"scene_manifest.json") == record["scene_manifest_sha256"]
        assert digest(metadata) == record["metadata_sha256"]
        assert generation == record["generation_manifest"]
        attempts += audit_generation_manifest(generation, metadata, entry)
        independent = scalar_physical_signature(metadata, plan["config"])
        assert independent not in independent_signatures, "Independent scalar reference found duplicate physical worlds"
        independent_signatures.add(independent)
        result[entry["geometry_id"]] = metadata
        receipts.append(dict(geometry_id=entry["geometry_id"], world_sha256=record["world_sha256"],
                             scene_manifest_sha256=record["scene_manifest_sha256"],
                             declared_physical_sha256=record["physical_sha256"],
                             independent_scalar_physical_sha256=independent))
    if "suite_manifest_sha256" in plan:
        assert file_digest(root/"suite_manifest.json") == plan["suite_manifest_sha256"]
        suite = read(root/"suite_manifest.json")
        assert suite["maps"] == 60 and len(suite["entries"]) == 60
        assert digest([entry["world"] for entry in suite["entries"]]) == suite["suite_world_sha256"]
        suite_worlds = {(e["world"]["family"], e["world"]["seed"]): e for e in suite["entries"]}
        assert set(suite_worlds) == {(f, 1000+i) for f in FAMILIES for i in range(10)}
        for entry in geometries:
            key = (entry["family"], entry["seed"])
            if key in suite_worlds:
                assert result[entry["geometry_id"]] == suite_worlds[key]["world"], "Prepared formal scene differs from prespecified suite"
                assert records[entry["geometry_id"]]["generation_manifest"] == suite_worlds[key]["generation"]
    return result, receipts, attempts


def audit_summary(summary, audited, plan, geometries):
    equal = v7.v6.frozen._equal
    assert summary["status"] == "completed"
    assert summary["episode_count"] == len(audited)
    assert summary["geometry_count"] == len(geometries)
    families = list(dict.fromkeys(g["family"] for g in geometries))
    expected = {(family, method) for family in families+["all"] for method in plan["methods"]}
    assert len(summary["table"]) == len(expected)
    assert {(r["family"], r["method"]) for r in summary["table"]} == expected
    for row in summary["table"]:
        selected = [a for a in audited if a["metrics"]["method"] == row["method"] and
                    (row["family"] == "all" or a["world"]["family"] == row["family"])]
        weights = np.array([a["world"]["weights"][a["metrics"]["mode"]] for a in selected])
        weights /= weights.sum()
        equal(row["episodes"], len(selected), "Summary episode count")
        for key, metric in (("mission_success", "mission_success"), ("path_m", "path_m"),
                            ("visible_fraction", "visible_fraction"),
                            ("mean_max_no_detection_s", "max_no_detection_s")):
            equal(row[key], float(sum(w*a["metrics"][metric] for w, a in zip(weights, selected))), "Summary "+key)
        for key, metric in (("deadline_failures", "deadline_failed"), ("lost_episodes", "lost"),
                            ("recovered_episodes", "recovered"),
                            ("nonterminal_feedback_decisions", "nonterminal_feedback_decisions")):
            equal(row[key], sum(a["metrics"][metric] for a in selected), "Summary "+key)
        equal(row["execution_failures"], sum(a["metrics"]["execution_failure"] is not None for a in selected), "Summary execution failures")
        infos = [d["info"] for a in selected for d in a["decision_records"]]
        for field, timing in (("planning_uncached_ms_p95", "wall_ms"), ("planning_external_ms_p95", "external_total_ms")):
            equal(row[field], float(np.percentile([i[timing] for i in infos], 95)) if infos else None, "Summary "+field)
        for field, timing in (("planning_uncached_ms_mean", "wall_ms"), ("planning_external_ms_mean", "external_total_ms")):
            if field in row:
                equal(row[field], float(np.mean([i[timing] for i in infos])) if infos else None, "Summary "+field)
        budget = row["budget_timing"]
        budgeted = [i for i in infos if i["budget_ms"] is not None]
        equal(budget["calls"], len(infos), "Budget calls")
        equal(budget["budgeted_calls"], len(budgeted), "Budgeted calls")
        equal(budget["external_budget_exceeded_calls"], sum(i["external_total_ms"] > i["budget_ms"]+1e-9 for i in budgeted), "External budget exceedances")
        assert budget["stop_reasons"] == dict(Counter(i["stop_reason"] for i in infos))


def verify_root_v8(root):
    root = Path(root)
    plan = read(root/"plan.json")
    geometries = geometry_entries(plan)
    assert plan["methods"] and len(set(plan["methods"])) == len(plan["methods"])
    assert set(plan["methods"]) <= set(METHOD_MAP)
    assert plan["modes"] and len(set(plan["modes"])) == len(plan["modes"])
    source = Path(__file__).resolve().parents[1]
    manifest = {name.replace("\\", "/"): value for name, value in plan["source_sha256"].items()}
    assert REQUIRED_SOURCE <= set(manifest), "Frozen manifest omitted a V8 runtime/audit dependency"
    for name, expected in manifest.items():
        assert file_digest(source/name) == expected, "Frozen source changed: "+name
    if "protocol_sha256" in plan:
        assert file_digest(source/"docs/GENERALIZATION_PROTOCOL_V8_20261117.md") == plan["protocol_sha256"]
    metadata, scene_receipts, attempts = audit_scene_inventory(root, plan, geometries)
    audited, records, shared = [], [], {}
    for geometry in geometries:
        case = root/geometry["geometry_id"]
        for method in plan["methods"]:
            for mode in plan["modes"]:
                path = case/f"{method}_mode{mode}.json"
                data = read(path)
                assert data["metrics"]["method"] == method and data["metrics"]["mode"] == mode
                result = verify_episode_v8(data, metadata[geometry["geometry_id"]], plan["config"], shared)
                audited.append(result)
                records.append(dict(file=path.relative_to(root).as_posix(), sha256=file_digest(path)))
    expected_episodes = len(geometries)*len(plan["methods"])*len(plan["modes"])
    assert len(records) == expected_episodes
    complete = read(root/"complete.json")
    assert complete["status"] == "completed" and complete["episodes"] == expected_episodes
    assert complete["geometries"] == len(geometries)
    audit_summary(read(root/"summary.json"), audited, plan, geometries)
    with (root/"episodes.csv").open(encoding="utf-8", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    expected_keys = {(g["family"], g["seed"], method, mode) for g in geometries
                     for method in plan["methods"] for mode in plan["modes"]}
    csv_keys = [(r["family"], int(r["seed"]), r["method"], int(r["mode"])) for r in csv_rows]
    assert len(csv_keys) == len(set(csv_keys)) == expected_episodes and set(csv_keys) == expected_keys
    report = dict(status="passed", stage=plan["stage"], geometry_count=len(geometries),
        authoritative_inventory="plan.geometries", episodes=len(records),
        audited_sensor_frames=sum(a["frames"] for a in audited),
        audited_decisions=sum(a["decisions"] for a in audited),
        fixed_deadline_continuations=sum(a["deadline_checks"] for a in audited),
        shared_history_groups=len(shared), raw_v8_method_scopes_preserved=True,
        in_memory_method_mapping=METHOD_MAP, raw_input_files_modified=False,
        physical_observation_partition_cost_deadline_and_provenance_checks="frozen V6/V7",
        completed_candidate_groups_independently_recomputed=True,
        all_evaluated_feedback_branches_dynamics_and_safety_checked=True,
        scenario_weighted_long_costs_independently_recomputed=True,
        scene_generation_attempts=attempts, scene_acceptance_logs_and_world_hashes_checked=True,
        independent_scalar_physical_uniqueness_checked=True,
        all_declared_conditions_preserved=True, all_policy_source_hashes_unchanged=True,
        verifier_sha256=file_digest(__file__), frozen_v7_verifier_sha256=file_digest(v7.__file__),
        prediction_hashes=records, scene_receipts=scene_receipts,
        input_receipt_sha256={name: file_digest(root/name) for name in
            ("plan.json", "summary.json", "episodes.csv", "complete.json", "scene_manifest.json", "suite_manifest.json")})
    for version in (6, 7):
        keys = sorted({key for a in audited for key in a[f"v{version}_audit"]})
        report[f"v{version}_audit_counts"] = {key: sum(a[f"v{version}_audit"].get(key, 0) for a in audited) for key in keys}
    with (root/"independent_verification.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    return {key: value for key, value in report.items() if key != "prediction_hashes"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?")
    args = parser.parse_args()
    if args.root:
        print(json.dumps(verify_root_v8(args.root), indent=2))
    else:
        print(json.dumps(dict(kind="explicit_inventory_search_audit_ready", method_mapping=METHOD_MAP)))


if __name__ == "__main__":
    main()
