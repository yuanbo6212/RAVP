"""Replay a late bridge against the fixed and measured V51 execution clocks."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from inspect import getsource
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments import replay_wall_clock_release_v51 as baseline
from experiments.analyze_corridor_v40 import check_baseline
from experiments.replay_reachable_split_v43 import execute
from experiments.verify_reposition_physics_v25 import chamber, clean, read, sha
from experiments.verify_windows_v2 import observation_tokens_scalar
from ravp import execution_recovery_resume_v21 as runtime, planner_corridor_v40
from ravp.joint_refinement_v50 import build_corridor
from ravp.late_bridge_v52 import repair
from ravp.observation_aligned_cadence_v47 import Planner


ARMS = (*baseline.ARMS,"late_bridge")


def plan_bridge(planner,info,t,pending,mask,tracking,raw_misses,reserved):
    contract = planner._early_contract
    if contract is None:
        return None
    ledger = info["candidate_work"]
    started = perf_counter()
    result,note = repair(planner,contract,t,pending,mask,tracking,raw_misses,
                         reserved,ledger["cap"]-ledger["total"])
    note["bridge_ms"] = (perf_counter()-started)*1000
    ledger["bridge_prefix_charge"] = note["prefix_charge"]
    ledger["bridge_revalidation_charge"] = note["row_charge"]
    ledger["total"] += note["prefix_charge"]+note["row_charge"]
    assert ledger["total"]<=ledger["cap"]==24
    info["late_bridge"] = dict(note,used=False)
    return result


def adapted_runtime(stress_ms):
    source = getsource(runtime.resume_episode)
    replacements = {
        "        elapsed = (time.perf_counter()-started)*1000":
        """        caller_only_ms = (time.perf_counter()-started)*1000
        imposed_ms = EXTRA_INITIAL_MS if request_id==source_request+1 else 0.
        if imposed_ms:
            time.sleep(imposed_ms/1000)
        elapsed = (time.perf_counter()-started)*1000 if imposed_ms else caller_only_ms
        spent = max(COMPUTE_SLOT_MS,elapsed)
        initial_wait = release_steps(TRANSPORT_MS+spent,c.dt)
        forecast_pending = pending
        base_template = template
        base_branch = branch
        selected_bridge = None
        if initial_wait>reserved and request_id==source_request+1 and template is not None:
            proposed = buffer_slice(buffer,buffer_start,tick,initial_wait,c.dt)
            selected_bridge = PLAN_BRIDGE(planner,info,t,proposed,snapshot_mask,snapshot_status,run,reserved)
            elapsed = (time.perf_counter()-started)*1000
            spent = max(COMPUTE_SLOT_MS,elapsed)
        actual_wait = release_steps(TRANSPORT_MS+spent,c.dt)
        release_t = (tick+actual_wait)*c.dt
        if actual_wait!=reserved:
            pending = buffer_slice(buffer,buffer_start,tick,actual_wait,c.dt)
        if selected_bridge is not None:
            note = info['late_bridge']
            if actual_wait==initial_wait:
                template,planner._early_contract = selected_bridge
                contract = planner._early_contract
                count = round((note['joined_s']-release_t)/c.dt)+1
                note.update(used=True,origin_s=release_t,corrected_prefix=contract['bank'][contract['root'],:count])
                branch = dict(branch, anchor=template[-1,:2]) if branch is not None else None
            else:
                note.update(result='bridge_changed_release_tick',original_wait_ticks=initial_wait,
                            completed_wait_ticks=actual_wait)""",
        "            continuous_arrival_t=t+(COMPUTE_SLOT_MS+TRANSPORT_MS)/1000,\n"
        "            release_t=solve_t,wait_steps=reserved,quantization_ms=reserved*c.dt*1000-COMPUTE_SLOT_MS-TRANSPORT_MS,":
        """            continuous_arrival_t=t+(spent+TRANSPORT_MS)/1000,
            release_t=release_t,wait_steps=actual_wait,quantization_ms=actual_wait*c.dt*1000-spent-TRANSPORT_MS,
            planner_only_ms=caller_only_ms,compute_wall_used_ms=spent,extra_initial_ms=imposed_ms,
            forecast_waiting_states=forecast_pending,unslipped_template=base_template,unslipped_branch=base_branch,""",
    }
    for old,new in replacements.items():
        assert source.count(old)==1
        source = source.replace(old,new)
    env = dict(vars(runtime),V21Planner=Planner,EXTRA_INITIAL_MS=stress_ms,PLAN_BRIDGE=plan_bridge)
    exec(compile(source,__file__,"exec"),env)
    return env["resume_episode"]


def bridge_verify(raw,meta,cfg):
    decisions = raw["decisions"][raw["resume"]["inherited_requests"]:]
    q = decisions[0]
    note = q["info"].get("late_bridge")
    if note is None:
        return dict(attempted=False,used=False)
    if not note["used"]:
        return dict(note,attempted=True)
    dt = cfg["dt"]
    trace = q["info"]["early_window"]
    native = trace["selection"]
    base = np.asarray(trace["paths"])
    offset = q["wait_steps"]-q["reserved_steps"]
    corrected = np.asarray(note["corrected_prefix"])
    world_mode = raw["metrics"]["mode"]
    assert q["release_t"]==note["origin_s"]
    np.testing.assert_allclose(q["release_state"],corrected[0],rtol=0.,atol=1e-10)
    np.testing.assert_allclose(corrected[-1],base[native["root"],offset+len(corrected)-1],rtol=0.,atol=1e-10)
    split = round((note["preserved_split_s"]-note["origin_s"])/dt)
    common = base[native["root"],offset:].copy()
    common[:len(corrected)] = corrected
    request_cut = split-q["reserved_steps"]
    measured = np.vstack((q["waiting_states"],common[1:request_cut+1]))
    clock = (round(q["t"]/dt)+np.arange(len(measured)))*dt
    tokens,_,_ = observation_tokens_scalar(meta,measured,clock)
    groups = {}
    for mode,history in enumerate(tokens):
        if q["mask"]&(1<<mode):
            groups.setdefault(history,[]).append(mode)
    assert sorted(groups.values())==sorted(note["observed_groups"])
    cubic_path_world_intervals = 0
    for mode,row in enumerate(native["assignment"]):
        if not q["mask"]&(1<<mode):
            continue
        row = base[row,offset:].copy()
        row[:len(corrected)] = corrected
        visible,losses,events,final,prior = chamber(
            meta,cfg,row,note["origin_s"],mode,task=note["planned_mode_tracking"][mode])
        assert len(losses)+int(prior)==len(events)<=1
        assert visible[-1][1] and not any(final[k] for k in ("lost","failed","misses"))
        cubic_path_world_intervals += len(visible)
    arrival = round(note["origin_s"]/dt)
    later = next((d for d in decisions[1:] if d["wait_steps"]>d["reserved_steps"]),None)
    preserved_count = split+1 if later is None else min(split+1,round((later["planned_t"]-note["origin_s"])/dt)+1)
    remaining = raw["sensors"][arrival-1:arrival+preserved_count-1]
    assert len(remaining)==preserved_count
    np.testing.assert_allclose([s["state"] for s in remaining],common[:preserved_count],rtol=0.,atol=1e-9)
    armed_at = next((d for d in decisions if abs(d["release_t"]-note["preserved_split_s"])<1.e-8),None)
    stage = (armed_at["info"].get("early_window",{}) if armed_at is not None else {})
    retained = stage.get("stage")=="suffix" and stage.get("issued")
    if later is None:
        assert retained and armed_at["mask"]&(1<<world_mode)
    return {**note,"attempted":True,"corrected_prefix":None,
            "independent_world_intervals":cubic_path_world_intervals,"actually_issued_original_split":bool(retained),
            "observed_request_mask":None if armed_at is None else armed_at["mask"]}


def job(spec):
    source,settings,repeats,out = spec
    entry,cfg,paths,digest = source
    anchor,meta,reference = map(read,paths)
    name,mode = entry["geometry_id"],entry["source_mode"]
    builder = reference["decisions"][reference["resume"]["inherited_requests"]]["info"]["early_window"]
    assert builder["issued"] and builder["corridor"]["v48_dispatch"] in ("handover_repair","view_repair")
    rows = []
    for stress in settings:
        for repetition in range(repeats):
            raw_arms, audited = {},{}
            order = ARMS[(mode+repetition)%3:]+ARMS[:(mode+repetition)%3]
            for arm in order:
                loop = adapted_runtime(stress) if arm=="late_bridge" else baseline.adapted_runtime(arm,stress)
                with (patch.object(runtime,"resume_episode",loop),
                      patch.object(planner_corridor_v40,"Planner",Planner)):
                    raw = clean(execute(build_corridor,meta,cfg,anchor))
                if arm=="fixed_slot":
                    check_baseline(raw,reference)
                raw_arms[arm] = raw
                filename = out/f"{name}_mode{mode}_{stress:g}ms_repeat{repetition}_{arm}.json.gz"
                with gzip.open(filename,"wt",encoding="utf8") as f:
                    json.dump(raw,f,ensure_ascii=False,allow_nan=False,separators=(",",":"))
                result = baseline.audit(raw,meta,anchor,cfg,"wall_clock" if arm=="late_bridge" else arm)
                if arm=="late_bridge":
                    result["bridge"] = bridge_verify(raw,meta,cfg)
                audited[arm] = dict(file=filename.name,sha256=sha(filename),**result)
            same = baseline.first_slip_pair(raw_arms["fixed_slot"],raw_arms["wall_clock"])
            left,right = [raw_arms[k]["decisions"][raw_arms[k]["resume"]["inherited_requests"]]
                          for k in ("fixed_slot","late_bridge")]
            assert left["template_states"]==right["unslipped_template"] and left["planned_state"]==right["planned_state"]
            if not audited["late_bridge"]["bridge"]["attempted"] and all(
                    q["slip_ms"]==0 for q in audited["late_bridge"]["requests"]):
                check_baseline(raw_arms["late_bridge"],raw_arms["fixed_slot"])
            rows.append(dict(geometry=name,mode=mode,stress_ms=stress,repetition=repetition,
                        source_v50_sha256=digest,**same,**audited))
    print(name,mode,[((r["stress_ms"],r["late_bridge"]["bridge"].get("result"),
                      r["late_bridge"]["success"])) for r in rows],flush=True)
    return rows


def summarize(rows):
    result = baseline.summarize(rows)
    for stress,measures in result.items():
        cells = [r for r in rows if r["stress_ms"]==stress]
        runs = [r["late_bridge"] for r in cells]
        candidate = [r["bridge"] for r in runs if r["bridge"]["attempted"]]
        calls = [q for r in runs for q in r["requests"]]
        first_confirm = [q["first_confirmation_delay_s"] for q in runs if q["first_confirmation_delay_s"] is not None]
        wins = Counter(int(r["late_bridge"]["success"])-int(r["wall_clock"]["success"]) for r in cells)
        measures["late_bridge"] = dict(success=sum(r["success"] for r in runs),secondary=sum(r["secondary"] for r in runs),
            uninterrupted=sum(r["uninterrupted"] for r in runs), execution_failures=sum(
                r["physical_execution_failure"] is not None for r in runs),
            cubic_failures=sum(len(r["cubic_failures"]) for r in runs),
            caller_p95_ms=float(np.quantile([q["counted_wall_ms"] for q in calls],.95)),
            first_caller_p95_ms=float(np.quantile([r["requests"][0]["counted_wall_ms"] for r in runs],.95)),
            first_confirmation_p95_s=float(np.quantile(first_confirm,.95)) if first_confirm else None,
            calls=len(calls),clock_overruns=sum(q["counted_wall_ms"]>100 for q in calls),
            slip_histogram_ms=Counter(q["slip_ms"] for q in calls),
            bridge_attempts=len(candidate),bridge_used=sum(r["used"] for r in candidate),
            result_counts=Counter(r["result"] for r in candidate),
            bridge_work_p95_ms=float(np.quantile([r["bridge_ms"] for r in candidate],.95)) if candidate else None,
            extra_units=Counter(r["prefix_charge"]+r["row_charge"] for r in candidate),
            paired_wins_over_wall=wins[1],paired_losses_over_wall=wins[-1])
    return result


def run(args):
    samples,pins = baseline.selected_inputs(args.folders,args.maps)
    args.out.mkdir(parents=True,exist_ok=False)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(job,(src,args.extra_initial_ms,args.repeats,args.out)) for src in samples]
        for future in as_completed(jobs):
            rows.extend(future.result())
    assert len(rows)==len(samples)*len(args.extra_initial_ms)*args.repeats
    rows.sort(key=lambda r:(r["geometry"],r["mode"],r["stress_ms"],r["repetition"]))
    result = dict(schema="v52_causal_wall_clock_late_rejoin",source_sha256=sha(__file__),
        helper_sha256=sha(ROOT/"ravp/late_bridge_v52.py"),runtime_sha256=sha(runtime.__file__),
        inputs=pins,scope="First-release-only measured-clock bridge, using the already issued buffer and "
              "an admitted common approach. Verification is performed before dispatch and counted in latency and Q24. "
              "Candidate is adopted only if completion still matches its tested release tick.",
        summary=summarize(rows),rows=rows)
    with (args.out/"summary.json").open("x",encoding="utf8") as stream:
        json.dump(clean(result),stream,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps(clean(result["summary"]),ensure_ascii=False),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folders",type=Path,nargs=2,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--maps",nargs="+",default=baseline.MAPS)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--extra-initial-ms",type=float,nargs="+",default=(0.,35.))
    run(p.parse_args())
