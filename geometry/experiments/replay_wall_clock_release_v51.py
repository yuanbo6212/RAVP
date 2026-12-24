"""Apply the V50 command payload on a wall-clock or fixed-slot release clock."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from inspect import getsource
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments.analyze_corridor_v40 import check_baseline
from experiments.replay_reachable_split_v43 import execute
from experiments.verify_reposition_physics_v25 import clean, read, sha
from experiments.verify_windows_v2 import observation_tokens_scalar
from experiments.verify_windows_v4 import audit_committed_cubic_safety, audit_cubic_segment
from ravp import execution_recovery_resume_v21 as runtime, planner_corridor_v40
from ravp.joint_refinement_v50 import build_corridor
from ravp.observation_aligned_cadence_v47 import Planner


MAPS = ("hard_4414","hard_4415","hard_4418","hard_4419")
ARM = "joint_survey_v50"
ARMS = ("fixed_slot","wall_clock")


def adapted_runtime(arm, initial_overhead_ms):
    """Keep the native scheduler loop, with a different application tick."""
    source = getsource(runtime.resume_episode)
    changes = {
        "        elapsed = (time.perf_counter()-started)*1000":
        """        caller_only_ms = (time.perf_counter()-started)*1000
        overhead_target_ms = EXTRA_INITIAL_MS if request_id==source_request+1 else 0.
        if overhead_target_ms:
            time.sleep(overhead_target_ms/1000)
        elapsed = (time.perf_counter()-started)*1000 if overhead_target_ms else caller_only_ms
        consumed = max(COMPUTE_SLOT_MS,elapsed) if USE_WALL else COMPUTE_SLOT_MS
        actual_wait = release_steps(TRANSPORT_MS+consumed,c.dt)
        actual_release = (tick+actual_wait)*c.dt
        forecast_pending = pending
        if actual_wait!=reserved:
            pending = buffer_slice(buffer,buffer_start,tick,actual_wait,c.dt)""",
        "            continuous_arrival_t=t+(COMPUTE_SLOT_MS+TRANSPORT_MS)/1000,\n"
        "            release_t=solve_t,wait_steps=reserved,quantization_ms=reserved*c.dt*1000-COMPUTE_SLOT_MS-TRANSPORT_MS,":
        """            continuous_arrival_t=t+(consumed+TRANSPORT_MS)/1000,
            release_t=actual_release,wait_steps=actual_wait,quantization_ms=actual_wait*c.dt*1000-consumed-TRANSPORT_MS,
            planner_only_ms=caller_only_ms,compute_wall_used_ms=consumed,extra_initial_ms=overhead_target_ms,
            forecast_waiting_states=forecast_pending,""",
    }
    for old,new in changes.items():
        assert source.count(old)==1
        source = source.replace(old,new)
    env = dict(vars(runtime),V21Planner=Planner,USE_WALL=arm=="wall_clock",EXTRA_INITIAL_MS=initial_overhead_ms)
    exec(compile(source,__file__,"exec"),env)
    return env["resume_episode"]


def selected_inputs(folders, maps):
    result = []
    pins = {}
    for folder in folders:
        plan,done,roster = (read(folder/f"{item}.json") for item in ("plan","complete","roster_v42"))
        assert roster["cohort"]=="replay49" and done["status"]=="completed" and done["frozen_sources_unchanged"]
        assert roster["plan_sha256"]==sha(folder/"plan.json")
        assert plan["source_sha256"]=={p:sha(ROOT/p) for p in plan["source_sha256"]}
        assert plan["methods"]==["projection_survey_v49",ARM]
        assert (plan["transport_ms"],plan["compute_slot_ms"],plan["work_quota"])==(200,100,24)
        files = {r["checkpoint_id"]:r for r in done["completed_files"] if r["method"]==ARM}
        for entry in plan["checkpoints"]:
            if entry["geometry_id"] not in maps:
                continue
            archived = files[entry["checkpoint_id"]]
            paths = tuple(folder/f for f in (entry["input_checkpoint_file"],entry["world_file"],archived["file"]))
            assert tuple(sha(p) for p in paths)==(entry["checkpoint_sha256"],entry["world_sha256"],archived["sha256"])
            result.append((entry,plan["config"],paths,archived["sha256"]))
        pins[folder.name] = dict(plan_sha256=sha(folder/"plan.json"),complete_sha256=sha(folder/"complete.json"))
    assert {(r[0]["geometry_id"],r[0]["source_mode"]) for r in result}=={
        (name,mode) for name in maps for mode in range(6)}
    return result,pins


def continuation(buffer,origin,t,wait,dt):
    """Reconstruct the already issued command and coast past its recorded end."""
    start = round((t-origin)/dt)
    last = len(buffer)-1
    trace = []
    for tick in range(start,start+wait+1):
        index = min(tick,last)
        state = np.asarray(buffer[index],float).copy()
        state[:2] += (tick-index)*dt*state[2:4]
        trace.append(state)
    return np.array(trace)


def audit(raw,meta,anchor,cfg,arm):
    dt = cfg["dt"]
    mode = int(raw["metrics"]["mode"])
    inherited = raw["resume"]["inherited_requests"]
    assert raw["decisions"][:inherited]==anchor["prefix_decisions"]
    assert raw["sensors"][:len(anchor["prefix_sensors"])]==anchor["prefix_sensors"]
    fresh = raw["decisions"][inherited:]
    states = np.asarray([meta["initial"],*[s["state"] for s in raw["sensors"]]])
    times = np.arange(len(states))*dt
    tokens,visible,_ = observation_tokens_scalar(meta,states,times)
    cubic_failures = []
    for k,(a,b) in enumerate(zip(states,states[1:])):
        sample = raw["sensors"][k]
        assert sample["target_detection"]==bool(visible[k+1][mode])
        assert sample["observation"]==clean(tokens[mode][k+1])
        try:
            audit_cubic_segment(a,b,dt)
            audit_committed_cubic_safety(meta,cfg,a,b,times[k],times[k+1],1<<mode)
        except AssertionError as exc:
            cubic_failures.append(dict(tick=k+1,detail=str(exc)))
    request_times = []
    for q in fresh:
        assert q["reserved_steps"]==3 and q["transport_ms"]==200 and q["modeled_compute_ms"]==100
        assert len(q["forecast_waiting_states"])==4
        start = round(q["t"]/dt)
        scheduled = start+q["reserved_steps"]
        compute = max(100,q["external_total_ms"]) if arm=="wall_clock" else 100
        delay = max(1,math.ceil((compute+200)/(1000*dt)-1e-10))
        assert q["compute_wall_used_ms"]==compute and q["wait_steps"]==delay
        assert math.isclose(q["planned_t"],scheduled*dt) and math.isclose(q["release_t"],(start+delay)*dt)
        assert q["continuous_arrival_t"]<=q["release_t"]+1e-9
        pending = continuation(q["pending_buffer"],q["pending_start_t"],q["t"],delay,dt)
        np.testing.assert_allclose(q["waiting_states"],pending,atol=1e-9,rtol=0.)
        np.testing.assert_allclose(q["forecast_waiting_states"],pending[:4],atol=1e-9,rtol=0.)
        np.testing.assert_allclose(q["planned_state"],pending[3],atol=1e-9,rtol=0.)
        bound = min(delay+1,len(states)-start)
        np.testing.assert_allclose(states[start:start+bound],pending[:bound],atol=1e-9,rtol=0.)
        ledger = q["info"].get("candidate_work")
        if ledger is not None:
            assert ledger["exact_evaluated"]+sum(v for k,v in ledger.items() if k.endswith("_charge"))==ledger["total"]<=24
        actual_shift = None
        if q["execution_states"] is not None:
            actual = np.asarray(q["release_state"])
            template = np.asarray(q["template_states"])
            execution = np.asarray(q["execution_states"])
            tau = np.arange(len(template))*dt
            change = actual-template[0]
            expected = template.copy()
            expected[:,:2] += change[:2]+tau[:,None]*change[2:4]
            expected[:,2:] += change[2:]
            np.testing.assert_allclose(expected,execution,atol=1e-9,rtol=0.)
            actual_shift = np.r_[np.linalg.norm(change[:2]),np.linalg.norm(change[2:4]),abs(change[4])]
        early = q["info"].get("early_window",{})
        request_times.append(dict(request_s=q["t"],nominal_release_s=q["planned_t"],actual_release_s=q["release_t"],
            slip_ms=round((q["release_t"]-q["planned_t"])*1000,8),wait_steps=delay,
            planner_wall_ms=q["planner_only_ms"],counted_wall_ms=q["external_total_ms"],
            applied=q["execution_states"] is not None,reanchor_pos_vel_yaw=actual_shift,
            mask_request=q["mask"],mask_release=q["release_mask"],candidate_units=None if ledger is None else ledger["total"],
            early_stage=early.get("stage"),early_issued=early.get("issued",False),early_reason=early.get("reason")))
    events = raw["recovery_events"]
    losses = [s["t"] for s in raw["sensors"] if s["tracking"]["loss_trigger"]==s["t"]]
    return dict(success=raw["metrics"]["mission_success"],secondary=len(losses)>1,losses=losses,
                uninterrupted=not losses,first_confirm_s=events[0]["recovered_at"] if events else None,
                first_confirmation_delay_s=events[0]["recovery_time_s"] if events else None,
                physical_execution_failure=raw["metrics"]["execution_failure"],cubic_failures=cubic_failures,
                physical_intervals=len(states)-1,requests=request_times)


def first_slip_pair(fixed,wall):
    """Find the last identical payload shared by the two causal executions."""
    fi = fixed["resume"]["inherited_requests"]
    wi = wall["resume"]["inherited_requests"]
    assert fi==wi
    for a,b in zip(fixed["decisions"][fi:],wall["decisions"][wi:]):
        for k in ("t","planned_t","state","mask","tracking","planned_state","planned_mode_tracking",
                  "planned_mode_raw_miss_count","template_states"):
            assert a[k]==b[k], k
        if a["release_t"]!=b["release_t"]:
            assert a["release_t"]<b["release_t"]
            return dict(shared_template_through_request_s=b["t"],first_slip_ms=round(
                (b["release_t"]-b["planned_t"])*1000,8))
    check_baseline(wall,fixed)
    return dict(shared_template_through_request_s=None,first_slip_ms=None)


def job(spec):
    source,settings,repeats,out = spec
    entry,cfg,paths,digest = source
    anchor,meta,reference = map(read,paths)
    arm_builder = reference["decisions"][reference["resume"]["inherited_requests"]]["info"]["early_window"]
    assert arm_builder["issued"]
    assert arm_builder["corridor"]["v48_dispatch"] in ("handover_repair","view_repair")
    name,mode = entry["geometry_id"],entry["source_mode"]
    rows = []
    for stress in settings:
        for repetition in range(repeats):
            controls,counts = {},{}
            order = ARMS if (mode+repetition)%2==0 else tuple(reversed(ARMS))
            for arm in order:
                loop = adapted_runtime(arm,stress)
                with (patch.object(runtime,"resume_episode",loop),
                      patch.object(planner_corridor_v40,"Planner",Planner)):
                    raw = clean(execute(build_corridor,meta,cfg,anchor))
                if arm=="fixed_slot":
                    check_baseline(raw,reference)
                controls[arm] = raw
                filename = f"{name}_mode{mode}_{stress:g}ms_repeat{repetition}_{arm}.json.gz"
                file = out/filename
                with gzip.open(file,"wt",encoding="utf8") as stream:
                    json.dump(raw,stream,ensure_ascii=False,allow_nan=False,separators=(",",":"))
                counts[arm] = dict(file=filename,sha256=sha(file),**audit(raw,meta,anchor,cfg,arm))
            pair = first_slip_pair(controls["fixed_slot"],controls["wall_clock"])
            rows.append(dict(geometry=name,mode=mode,stress_ms=stress,repetition=repetition,source_v50_sha256=digest,
                             builder=arm_builder["corridor"]["v48_dispatch"],**pair,**counts))
    print(name,mode,[(r["stress_ms"],r["first_slip_ms"],r["wall_clock"]["success"]) for r in rows],flush=True)
    return rows


def summarize(rows):
    summary = {}
    for setting in sorted({r["stress_ms"] for r in rows}):
        subset = [r for r in rows if r["stress_ms"]==setting]
        same = [r for r in subset if r["first_slip_ms"] is None]
        report = dict(episodes=len(subset),on_time_episodes=len(same),slipping_episodes=len(subset)-len(same))
        for arm in ARMS:
            trials = [r[arm] for r in subset]
            calls = [q for r in trials for q in r["requests"]]
            confirm = [r["first_confirmation_delay_s"] for r in trials if r["first_confirmation_delay_s"] is not None]
            report[arm] = dict(success=sum(r["success"] for r in trials),secondary=sum(r["secondary"] for r in trials),
                uninterrupted=sum(r["uninterrupted"] for r in trials),
                execution_failures=sum(r["physical_execution_failure"] is not None for r in trials),
                cubic_failures=sum(len(r["cubic_failures"]) for r in trials),caller_p95_ms=float(np.quantile(
                    [q["counted_wall_ms"] for q in calls],.95)),
                first_caller_p95_ms=float(np.quantile([r["requests"][0]["counted_wall_ms"] for r in trials],.95)),
                planner_only_p95_ms=float(np.quantile([q["planner_wall_ms"] for q in calls],.95)),
                first_confirmation_p95_s=float(np.quantile(confirm,.95)) if confirm else None,
                calls=len(calls),clock_overruns=sum(q["counted_wall_ms"]>100 for q in calls),
                slip_histogram_ms=Counter(q["slip_ms"] for q in calls))
        summary[setting] = report
    return summary


def run(args):
    sources,pins = selected_inputs(args.folders,args.maps)
    args.out.mkdir(parents=True,exist_ok=False)
    rows = []
    jobs = [(src,args.extra_initial_ms,args.repeats,args.out) for src in sources]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(job,j) for j in jobs]):
            rows.extend(future.result())
    assert len(rows)==len(sources)*len(args.extra_initial_ms)*args.repeats
    rows.sort(key=lambda r:(r["geometry"],r["mode"],r["stress_ms"],r["repetition"]))
    report = dict(schema="v51_measured_wall_clock_release_replay",checker_sha256=sha(__file__),
        scheduler_source_sha256=sha(runtime.__file__),input_sha256=pins,
        rounding="max(1, ceil((200 ms + max(100 ms, measured caller time))/100 ms - 1e-10)). "
                 "Fixed-slot arm substitutes 100 ms for the max term. No change to the planned payload.",
        scope="The planner always forecasts to the nominal 300ms release. Extra elapsed ticks execute the "
              "previous buffer or its native coast. Late delivery re-anchors the unchanged physical command "
              "to the realized release state. All subsequent calls use actual simulation timestamps.",
        imposed_overhead="Extra elapsed time is introduced only at the first request via actual wall-clock sleep, "
                        "with the same requested dwell in both arms. It is measured separately from planner-only time.",
        summary=summarize(rows),rows=rows)
    with (args.out/"summary.json").open("x",encoding="utf8") as stream:
        json.dump(clean(report),stream,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps(clean(report["summary"]),ensure_ascii=False),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folders",type=Path,nargs=2,required=True)
    parser.add_argument("--maps",nargs="+",default=MAPS)
    parser.add_argument("--extra-initial-ms",type=float,nargs="+",default=(0.,35.))
    parser.add_argument("--repeats",type=int,default=2)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args())
