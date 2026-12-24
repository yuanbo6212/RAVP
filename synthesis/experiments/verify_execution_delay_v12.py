"""Independent event-time and physical replay audit for V12 latency runs.

No execution runner or planner is imported. Waiting commands, replay offsets,
sensor evidence, task clocks and metrics are reconstructed from raw records.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import verify_windows_v4 as cubic
from experiments import verify_windows_v2 as scalar
from experiments import verify_search_v8 as maps

CONDITIONS = tuple(f"{arm}_d{delay}" for delay in (0, 100, 200, 400)
                   for arm in ("stale", "compensated"))
REQUIRED_SOURCE = {
    "ravp/dynamics_v2.py", "ravp/dynamics_refined_v3.py", "ravp/windows_v2.py",
    "ravp/scenes_v2.py", "ravp/scenes_generalization_v8.py", "ravp/planner_v2.py",
    "ravp/planner_refined_v3.py", "ravp/planner_active_v4.py", "ravp/planner_flow_v5.py",
    "ravp/planner_shift_v6.py", "ravp/planner_budget_v7.py", "ravp/planner_search_v8.py",
    "ravp/planner_prefix_guard_v10.py", "ravp/flow_candidates_v5.py", "ravp/flow_candidates_v6.py",
    "ravp/recovery_memory_v4.py", "ravp/trajectory_features_v4.py",
    "experiments/run_shift_v6.py", "experiments/run_budget_v7.py", "experiments/run_generalization_v8.py"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def equal(actual, expected, label):
    scalar._equal(actual, expected, label)


def same(actual, expected, label, tol=2e-7):
    a, b = np.asarray(actual, float), np.asarray(expected, float)
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), label+" shape/finite"
    assert np.allclose(a, b, rtol=0, atol=tol), label


def latency_ticks(milliseconds, dt):
    assert math.isfinite(milliseconds) and milliseconds >= 0
    return max(1, math.ceil(milliseconds/(1000*dt)-1e-10))


def pending_reference(buffer, start_tick, tick, count, dt):
    assert tick >= start_tick
    output = []
    for absolute_tick in range(tick, tick+count+1):
        index = absolute_tick-start_tick
        if index < len(buffer):
            value = np.asarray(buffer[index], float).copy()
        else:
            value = np.asarray(buffer[-1], float).copy()
            value[:2] += value[2:4]*(index-len(buffer)+1)*dt
        output.append(value)
    return np.asarray(output)


def replay_reference(template, actual, dt):
    source = np.asarray(template, float)
    assert source.ndim == 2 and source.shape[1] == 5 and len(source) >= 2
    output = []
    dp = np.asarray(actual[:2])-source[0, :2]
    dv = np.asarray(actual[2:4])-source[0, 2:4]
    dyaw = actual[4]-source[0, 4]
    for index, sample in enumerate(source):
        value = sample.copy()
        value[:2] += dp+index*dt*dv
        value[2:4] += dv
        value[4] += dyaw
        output.append(value)
    output[0] = np.asarray(actual, float).copy()
    return np.asarray(output)


def dynamics_reference(start, end, dt):
    coefficients = cubic.hermite_unit_coefficients(start, end, dt)
    extrema = cubic.continuous_cubic_extrema(coefficients, dt)
    speed, acceleration = extrema["max_speed"], extrema["max_acceleration"]
    yaw = abs(end[4]-start[4])/dt
    return dict(valid=bool(speed <= 3.+1e-8 and acceleration <= 1.5+1e-8 and yaw <= math.pi/3+1e-8),
                max_speed=speed, max_accel=acceleration, max_yaw_rate=yaw)


def chord_clearance_reference(meta, cfg, start, end, t0, t1, mode):
    margin = cfg["margin"]+(1.5+meta["bus_amax"])*(t1-t0)**2/8
    p0, p1 = [*start[:2], meta["altitude"]], [*end[:2], meta["altitude"]]
    for lo, hi in meta["static"]:
        if scalar.segment_box_scalar(p0, p1, [x-margin for x in lo], [x+margin for x in hi]):
            return False
    _, bus0, _ = scalar.predict_world_scalar(meta, t0)
    _, bus1, _ = scalar.predict_world_scalar(meta, t1)
    relative0 = [p0[j]-bus0[mode][j] for j in range(3)]
    relative1 = [p1[j]-bus1[mode][j] for j in range(3)]
    for half in meta["bus_half"]:
        if scalar.segment_box_scalar(relative0, relative1,
                [-x-margin for x in half], [x+margin for x in half]):
            return False
    return True


def selected_template(decision, meta, cfg):
    info, template = decision["info"], decision["template_states"]
    assert template is not None
    same(template[0], decision["planned_state"], "Template does not start at solver's planned state")
    steps = round(cfg["prefix_s"]/cfg["dt"])
    assert len(template) >= steps+1
    prefix = template[:steps+1]
    times = decision["planned_t"]+np.arange(1, steps+1)*cfg["dt"]
    tokens, _, _ = scalar.observation_tokens_scalar(meta, prefix[1:], times.tolist())
    groups = scalar._partition_masks(tokens, int(decision["mask"]))
    equal(sorted(info["observation_partition"]), sorted(groups), "Snapshot-conditioned solver partition")
    hashes = [hashlib.sha256(repr(scalar._repr_tokens(h)).encode()).hexdigest() for h in tokens]
    equal(info["per_mode_observation_hash"], hashes, "Solver forecast evidence hashes")
    policy = info.get("evaluated_policy")
    if policy is None:
        assert decision["selected_branch"] is None and info["fallback"]
        assert len(template) == steps+1
        return None
    assert int(policy["root_mask"]) == int(decision["mask"])
    equal(sorted(int(b["mask"]) for b in policy["branches"]), sorted(groups), "Full solver-policy groups")
    mass = lambda mask: sum(w for index, w in enumerate(meta["weights"]) if mask & (1 << index))
    branch = min(policy["branches"], key=lambda b: (-mass(int(b["mask"])), int(b["mask"])))
    expected = np.vstack((prefix, np.asarray(branch["states"])[1:]))
    same(template, expected, "Template differs from causal maximum-mass nominal branch")
    selected = dict(mask=int(policy["root_mask"]), tail_id=int(branch["tail_id"]),
                    anchor=branch["anchor"], nominal_branch_mask=int(branch["mask"]))
    equal(decision["selected_branch"], selected, "Chosen nominal branch")
    return selected


def check_seed_source(info, template, seed, planned_t, planned_state, mask, cfg):
    available, index = False, None
    head, dt = round(cfg["prefix_s"]/cfg["dt"]), cfg["dt"]
    if seed is not None and mask & seed["branches"][0]["mask"] == mask:
        offset = (planned_t-seed["start_t"])/dt
        index = round(offset)
        states = np.asarray(seed["branches"][0]["states"], float)
        available = (index >= 0 and abs(index-offset) <= 1e-6 and index+head < len(states)
                     and np.allclose(states[index], planned_state, rtol=0, atol=1e-6))
    equal(info["retention_available"], bool(available), "Physically issued seed lookup at planned time")
    if info.get("prefix_kind") == "nominal_warmstart":
        assert available and seed is not None
        assert info["origin_policy_id"] == seed["policy_id"]
        for key, field in (("origin_creation_t", "creation_t"), ("origin_start_t", "start_t"),
                           ("origin_end_t", "end_t"), ("source_deadline", "source_deadline")):
            equal(info[key], seed[field], "Issued source "+field)
        equal(info["slice_start_index"], index, "Issued source slice index")
        same(template[:head+1], np.asarray(seed["branches"][0]["states"])[index:index+head+1],
             "Solver old prefix does not equal physically issued source")


def audit_runtime_call_source(project, filename, source_text=None):
    tree = ast.parse(source_text if source_text is not None else (Path(project)/filename).read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == "decide"
             and isinstance(node.func.value, ast.Name) and node.func.value.id == "planner"]
    assert len(calls) == 1
    call = calls[0]
    assert len(call.args) == 5 and not call.keywords
    assert isinstance(call.args[0], ast.Constant) and call.args[0].value == "window_100"
    for index, name in ((2, "solve_state"), (3, "snapshot_mask"), (4, "solver_status")):
        assert isinstance(call.args[index], ast.Name) and call.args[index].id == name
    assert not any(isinstance(node, ast.Name) and node.id == "mode" for arg in call.args for node in ast.walk(arg)), \
        "Actual world mode enters planner call"
    return True


def verify_episode_v12(data, meta, cfg, shared_solves=None):
    metrics = data["metrics"]
    arm, transport, mode = metrics["arm"], int(metrics["transport_ms"]), int(metrics["mode"])
    assert arm in ("stale", "compensated") and transport in (0, 100, 200, 400)
    assert metrics["method"] == f"{arm}_d{transport}" and mode in range(6)
    dt = float(cfg["dt"])
    assert dt == .1
    total, head = round(cfg["episode_s"]/dt), round(cfg["prefix_s"]/dt)
    state, tick = np.asarray(meta["initial"], float), 0
    buffer, buffer_start = state[None].copy(), 0
    tracking, mask = scalar._fresh_tracking(), 63
    initial, _, _ = scalar.observation_tokens_scalar(meta, [state.tolist()], [0.])
    mask = scalar._mask_update(initial, mask, mode)
    history = hashlib.sha256(repr(scalar._repr_tokens(initial[mode])).encode()).hexdigest()
    sensors, decisions = data["sensors"], data["decisions"]
    events, sensor_index, path, run, maxrun, failure = [], 0, 0., 0, 0, None
    issued_seed = None
    counts = Counter()

    def stopped():
        return tick >= total or tracking["failed"] or failure is not None

    def advance_reference(states, phase, request_id):
        nonlocal state, tick, tracking, mask, history, sensor_index, path, run, maxrun, failure
        same(states[0], state, "A pending/replayed segment does not start continuously")
        for target_state in states[1:]:
            if stopped():
                break
            assert sensor_index < len(sensors), "Missing live sensor frame"
            sample = sensors[sensor_index]
            now = (tick+1)*dt
            equal(sample["t"], now, "Live sensor time")
            equal(sample["phase"], phase, "Waiting/committed phase")
            equal(sample["request_id"], request_id, "Sensor request source")
            same(sample["state"], target_state, "Applied continuous control state")
            dynamics = dynamics_reference(state, target_state, dt)
            for key, value in dynamics.items():
                equal(sample["dynamics"][key], value, "Continuous dynamics "+key)
            safe = chord_clearance_reference(meta, cfg, state, target_state, tick*dt, now, mode)
            equal(sample["safe"], safe, "Independent inflated-chord clearance")
            if safe:
                cubic.audit_committed_cubic_safety(meta, cfg, state, target_state, tick*dt, now, 1 << mode)
            current, detection, bus = scalar.observation_tokens_scalar(meta, [target_state.tolist()], [now])
            observations = [tokens[0] for tokens in current]
            equal(sample["observation"], observations[mode], "Scalar camera token")
            equal(sample["target_detection"], bool(detection[0][mode]), "Target confirmation")
            equal(sample["bus_detection"], bool(bus[0][mode]), "Occluder detection")
            equal(sample["mask_before"], mask, "Live prior belief")
            mask = scalar._mask_update(observations, mask, mode)
            assert mask & (1 << mode)
            equal(sample["mask_after"], mask, "Live posterior belief")
            old_deadline = tracking["deadline"]
            tracking = scalar._tracking_reference(tracking, bool(detection[0][mode]), now, cfg)
            equal(sample["tracking"], tracking, "Live deadline automaton")
            if old_deadline is not None:
                equal(tracking["deadline"], old_deadline, "Uninterrupted loss absolute deadline")
                counts["deadline_continuations"] += 1
            seen = bool(detection[0][mode])
            run = 0 if seen else run+1
            maxrun = max(maxrun, run)
            path += float(np.linalg.norm(target_state[:2]-state[:2]))
            token = scalar._repr_tokens([observations[mode]])[0]
            history = hashlib.sha256((history+repr((now, request_id, phase, token))).encode()).hexdigest()
            equal(sample["history_key"], history, "Causal live-history hash")
            equal(sample["reset_after_recovery"], tracking["recovered"], "Recovery reset")
            state, tick, sensor_index = target_state.copy(), tick+1, sensor_index+1
            counts[phase+"_frames"] += 1
            counts["continuous_intervals"] += 1
            if phase == "waiting" and tick > buffer_start+len(buffer)-1:
                counts["waiting_unbuffered_coast_frames"] += 1
            if tracking["recovered"]:
                events.append(dict(first_miss=tracking["first_miss"], trigger=tracking["loss_trigger"],
                    deadline=tracking["deadline"], recovered_at=now,
                    recovery_time_s=now-tracking["first_miss"]))
                tracking = scalar._fresh_tracking()
            if not safe:
                failure = "clearance_violation"
            elif not dynamics["valid"]:
                failure = "dynamics_violation"

    for request_id, decision in enumerate(decisions):
        assert not stopped(), "Request issued after episode termination"
        equal(decision["request_id"], request_id, "Request sequence")
        equal(decision["t"], tick*dt, "Snapshot time")
        same(decision["state"], state, "Snapshot state")
        equal(decision["mask"], mask, "Snapshot belief")
        equal(decision["tracking"], tracking, "Snapshot task status")
        equal(decision["history_key"], history, "Snapshot available history")
        assert decision["arm"] == arm and decision["transport_ms"] == transport
        equal(decision["pending_start_t"], buffer_start*dt, "Already issued buffer start")
        same(decision["pending_buffer"], buffer, "Already issued immutable command buffer")
        reserved = latency_ticks(100+transport, dt)
        equal(decision["reserved_steps"], reserved, "Advertised completion reserve")
        forecast = pending_reference(buffer, buffer_start, tick, reserved, dt)
        planned_tick = tick+reserved if arm == "compensated" else tick
        planned_state = forecast[-1] if arm == "compensated" else state
        equal(decision["planned_t"], planned_tick*dt, "Causal planning time")
        same(decision["planned_state"], planned_state, "Causal pending-state forecast")
        equal(decision["planned_tracking"], tracking, "Solver may use snapshot status only")
        elapsed = decision["external_total_ms"]
        assert math.isfinite(elapsed) and elapsed >= 0.
        wait = latency_ticks(elapsed+transport, dt)
        release_tick = tick+wait
        equal(decision["wait_steps"], wait, "Measured physical delay ticks")
        equal(decision["release_t"], release_tick*dt, "Quantized release time")
        equal(decision["continuous_arrival_t"], tick*dt+(elapsed+transport)/1000, "Continuous arrival time")
        equal(decision["quantization_ms"], wait*dt*1000-elapsed-transport, "Release quantization")
        waiting = pending_reference(buffer, buffer_start, tick, wait, dt)
        same(decision["waiting_states"], waiting, "Known controls throughout solver/transport wait")
        if decision["solver_error"] is None:
            branch = selected_template(decision, meta, cfg)
            check_seed_source(decision["info"], decision["template_states"], issued_seed,
                decision["planned_t"], planned_state, mask, cfg)
            if shared_solves is not None:
                causal_input = dict(planned_t=decision["planned_t"], planned_state=decision["planned_state"],
                    mask=decision["mask"], tracking=decision["tracking"], issued_seed=issued_seed,
                    completed_ids=decision["info"].get("completed_candidate_ids"),
                    stop_reason=decision["info"].get("stop_reason"))
                key = (meta["family"], meta["seed"], arm, transport, decision["history_key"],
                       maps.digest(causal_input))
                value = maps.digest(dict(template=decision["template_states"], branch=branch,
                    evaluated_policy=decision["info"].get("evaluated_policy")))
                if key in shared_solves:
                    assert shared_solves[key] == value, "Same causal solve input/work produced different policy"
                else:
                    shared_solves[key] = value
        else:
            assert decision["template_states"] is None and decision["selected_branch"] is None
            branch = None
        advance_reference(waiting, "waiting", request_id)
        counts["requests"] += 1
        counts["late_releases"] += wait > reserved
        if stopped():
            assert decision["execution_states"] is None and decision["release_state"] is None
            counts["canceled_before_execution"] += 1
            continue
        assert tick == release_tick
        if decision["solver_error"] is not None:
            failure = "planner_error: "+decision["solver_error"]
            assert decision["execution_states"] is None
            continue
        same(decision["release_state"], state, "Actual release state")
        equal(decision["release_mask"], mask, "Live release belief")
        equal(decision["release_tracking"], tracking, "Live release task status")
        applied = replay_reference(decision["template_states"], state, dt)
        same(decision["execution_states"], applied, "Same-command physical replay/reanchoring")
        valid_seed = bool(branch is not None and all(dynamics_reference(a, b, dt)["valid"]
                         for a, b in zip(applied, applied[1:])))
        equal(decision["issued_seed_dynamics_valid"], valid_seed, "Future warmstart eligibility")
        buffer, buffer_start = applied, tick
        issued_seed = None
        if valid_seed and len(applied)-head >= 2:
            branches = [dict(mask=int(decision["mask"]), states=applied[head:].tolist(),
                             tail_id=branch["tail_id"], anchor=branch["anchor"])]
            issued_seed = dict(creation_t=tick*dt, start_t=(tick+head)*dt,
                end_t=(tick+len(applied)-1)*dt, source_deadline=decision["tracking"]["deadline"],
                branches=branches, policy_id=cubic.retention_policy_digest(tick*dt, branches))
        counts["released_buffers"] += 1
        counts["short_buffers"] += len(applied) == head+1
        committed = head
        if "committed_steps" in decision:
            committed = min(head, max(0, len(applied)-1-reserved))
            equal(decision["committed_steps"], committed, "Reserved next-request buffer coverage")
            equal(decision["pending_coverage_steps"], len(applied)-1-committed, "Remaining issued control coverage")
            counts["scheduled_early_requests"] += committed < head
        advance_reference(pending_reference(buffer, buffer_start, tick, committed, dt), "committed", request_id)
    assert stopped(), "Episode stopped without task end, deadline or recorded physical/planner failure"
    assert sensor_index == len(sensors), "Unaccounted live sensor frames"
    equal(data["final_tracking"], tracking, "Final live task status")
    equal(data["recovery_events"], events, "Actual recovery events")
    latencies = [d["external_total_ms"] for d in decisions]
    expected = dict(method=f"{arm}_d{transport}", arm=arm, transport_ms=transport, mode=mode,
        mission_success=failure is None and not tracking["failed"] and not tracking["lost"] and tracking["misses"] == 0,
        end_time=tick*dt, path_m=path, max_no_detection_s=maxrun*dt,
        visible_fraction=sum(s["target_detection"] for s in sensors)/max(1, len(sensors)),
        lost=bool(tracking["lost"] or events), recovered=bool(events), recovery_events=len(events),
        deadline_failed=bool(tracking["failed"]), execution_failure=failure,
        clearance_violations=sum(not s["safe"] for s in sensors),
        dynamics_violations=sum(not s["dynamics"]["valid"] for s in sensors),
        planning_calls=len(decisions), external_p95_ms=float(np.percentile(latencies, 95)) if latencies else None,
        waiting_sensor_steps=counts["waiting_frames"], late_releases=counts["late_releases"])
    equal(metrics, expected, "Recomputed actual-latency metrics")
    return dict(metrics=expected, counts=dict(counts), events=events,
                sensor_frames=len(sensors), decisions=len(decisions))


def verify_root(root, source_archive=None, receipt_name="independent_verification.json"):
    root = Path(root)
    plan = read(root/"plan.json")
    revision = plan["revision"]
    assert revision in ("actual_execution_delay_v12", "pending_command_coverage_v13")
    is_schedule = revision == "pending_command_coverage_v13"
    runtime = "ravp/execution_schedule_v13.py" if is_schedule else "ravp/execution_delay_v12.py"
    runner = "experiments/run_execution_schedule_v13.py" if is_schedule else "experiments/run_execution_delay_v12.py"
    project = Path(__file__).resolve().parents[1]
    required = REQUIRED_SOURCE | {runtime, runner}
    manifest = {name.replace("\\", "/"): value for name, value in plan["source_sha256"].items()}
    assert required <= set(manifest), "Run manifest omitted an execution/runtime dependency"
    archive = None
    if source_archive is not None:
        with zipfile.ZipFile(source_archive) as frozen_archive:
            assert set(manifest) <= set(frozen_archive.namelist()), "Frozen archive omitted recorded source"
            archive = {name: frozen_archive.read(name) for name in manifest}
    for name, expected in manifest.items():
        actual = sha(project/name) if archive is None else hashlib.sha256(archive[name]).hexdigest()
        assert actual == expected, "Recorded source changed: "+name
    for name in ("experiments/verify_windows_v2.py", "experiments/verify_windows_v4.py", "experiments/verify_search_v8.py"):
        if name in manifest:
            assert sha(project/name) == manifest[name], "Loaded independent helper differs from recorded version: "+name
    protocol = "docs/EXECUTION_SCHEDULE_PROTOCOL_V13_20261118.md" if is_schedule else "docs/EXECUTION_DELAY_PROTOCOL_V12_20261117.md"
    if plan["protocol_sha256"] is not None:
        assert sha(project/protocol) == plan["protocol_sha256"], "Locked protocol changed"
    else:
        assert plan["stage"] == "technical", "Formal experiment omitted its locked protocol"
    audit_runtime_call_source(project, runtime, None if archive is None else archive[runtime].decode("utf-8"))
    geometries = maps.geometry_entries(plan)
    assert plan["conditions"] and len(set(plan["conditions"])) == len(plan["conditions"])
    assert set(plan["conditions"]) <= set(CONDITIONS)
    assert plan["modes"] and len(set(plan["modes"])) == len(plan["modes"])
    assert all(mode in range(6) for mode in plan["modes"])
    if plan["stage"] == "locked_delay":
        assert {(g["family"], g["index"]) for g in geometries} == {(f, i) for f in maps.FAMILIES for i in (22, 23)}
        assert set(plan["conditions"]) == set(CONDITIONS) and plan["modes"] == list(range(6))
    metadata, scene_receipts, attempts = maps.audit_scene_inventory(root, plan, geometries)
    audited, records, totals, expected_rows, shared = [], [], Counter(), {}, {}
    for geometry in geometries:
        case = root/geometry["geometry_id"]
        meta = metadata[geometry["geometry_id"]]
        for condition in plan["conditions"]:
            for mode in plan["modes"]:
                path = case/f"{condition}_mode{mode}.json"
                data = read(path)
                assert data["metrics"]["method"] == condition and data["metrics"]["mode"] == mode
                for decision in data["decisions"]:
                    if decision["execution_states"] is not None:
                        assert ("committed_steps" in decision) == is_schedule, "Execution schedule label/schema mismatch"
                result = verify_episode_v12(data, meta, plan["config"], shared)
                audited.append(result)
                totals.update(result["counts"])
                key = (geometry["family"], geometry["seed"], condition, mode)
                expected_rows[key] = dict(geometry, weight=float(meta["weights"][mode]), **result["metrics"])
                records.append(dict(file=path.relative_to(root).as_posix(), sha256=sha(path)))
    expected_count = len(geometries)*len(plan["conditions"])*len(plan["modes"])
    complete, summary = read(root/"complete.json"), read(root/"summary.json")
    assert complete["status"] == summary["status"] == "completed"
    assert complete["episodes"] == summary["episodes"] == len(audited) == expected_count
    rows = summary["rows"]
    keys = [(r["family"], r["seed"], r["method"], r["mode"]) for r in rows]
    assert len(keys) == len(set(keys)) == expected_count and set(keys) == set(expected_rows)
    for row, key in zip(rows, keys):
        equal(row, expected_rows[key], "Raw summary row")
    failures = Counter(a["metrics"]["execution_failure"] for a in audited if a["metrics"]["execution_failure"] is not None)
    report = dict(status="passed", revision=revision, stage=plan["stage"],
        geometry_count=len(geometries), episodes=len(audited), counts=dict(totals),
        audited_sensor_frames=sum(a["sensor_frames"] for a in audited),
        audited_requests=sum(a["decisions"] for a in audited), execution_failure_counts=dict(failures),
        shared_causal_solver_input_work_groups=len(shared),
        request_snapshot_pending_forecast_and_release_ceil_recomputed=True,
        waiting_observations_excluded_from_completed_solver_inputs=True,
        source_planner_call_has_no_actual_mode_argument=True,
        continuous_command_replay_and_no_teleportation_checked=True,
        live_scalar_camera_mask_and_absolute_loss_clocks_recomputed=True,
        physical_failures_retained_and_recomputed=True,
        issued_warmstart_source_hashes_reconstructed=True,
        original_solver_stored_seed_distinguished_from_released_buffer=True,
        coast_after_buffer_exhaustion_reconstructed=True,
        reserved_buffer_schedule_formula_checked=is_schedule,
        scene_generation_attempts=attempts, scene_receipts=scene_receipts,
        all_recorded_source_hashes_unchanged=True,
        verifier_in_run_manifest="experiments/verify_execution_delay_v12.py" in manifest,
        source_validation="current_workspace" if archive is None else "frozen_source_archive",
        source_archive_sha256=None if archive is None else sha(source_archive),
        verifier_sha256=sha(__file__), scalar_verifier_sha256=sha(scalar.__file__),
        cubic_verifier_sha256=sha(cubic.__file__), prediction_hashes=records,
        input_receipt_sha256={name: sha(root/name) for name in
            ("plan.json", "scene_manifest.json", "summary.json", "complete.json")})
    assert Path(receipt_name).name == receipt_name and receipt_name.endswith(".json")
    with (root/receipt_name).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    return {key: value for key, value in report.items() if key != "prediction_hashes"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--source-archive")
    parser.add_argument("--receipt-name", default="independent_verification.json")
    args = parser.parse_args()
    print(json.dumps(verify_root(args.root, args.source_archive, args.receipt_name), indent=2))


if __name__ == "__main__":
    main()
