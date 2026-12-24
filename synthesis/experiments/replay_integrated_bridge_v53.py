"""Pair measured release and causal bridging with a frozen online planner."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from importlib import import_module
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments import replay_late_bridge_v52 as bridge
from experiments import replay_wall_clock_release_v51 as wall
from experiments.analyze_corridor_v40 import check_baseline
from experiments.replay_reachable_split_v43 import execute
from experiments.verify_reposition_physics_v25 import clean, read, sha
from ravp import execution_recovery_resume_v21 as runtime, planner_corridor_v40
from ravp.observation_aligned_cadence_v47 import Planner


MAPS = ("hard_5314","hard_5315","hard_5318","hard_5319")
ARMS = bridge.ARMS


def source_cases(folders, maps, archive_arm, cohort):
    jobs,pins = [],{}
    for folder in folders:
        plan,finished,roster = (read(folder/f"{key}.json") for key in ("plan","complete","roster_v42"))
        assert roster["cohort"]==cohort and finished["status"]=="completed" and finished["frozen_sources_unchanged"]
        assert roster["plan_sha256"]==sha(folder/"plan.json")
        assert plan["source_sha256"]=={name:sha(ROOT/name) for name in plan["source_sha256"]}
        assert archive_arm in plan["methods"]
        assert (plan["transport_ms"],plan["compute_slot_ms"],plan["work_quota"])==(200,100,24)
        inventory = {e["checkpoint_id"]:e for e in finished["completed_files"] if e["method"]==archive_arm}
        for sample in plan["checkpoints"]:
            if sample["geometry_id"] not in maps:
                continue
            row = inventory[sample["checkpoint_id"]]
            paths = tuple(folder/f for f in (sample["input_checkpoint_file"],sample["world_file"],row["file"]))
            assert tuple(sha(p) for p in paths)==(sample["checkpoint_sha256"],sample["world_sha256"],row["sha256"])
            jobs.append((sample,plan["config"],paths,row["sha256"]))
        pins[folder.name] = dict(plan_sha256=sha(folder/"plan.json"),complete_sha256=sha(folder/"complete.json"))
    assert {(r[0]["geometry_id"],r[0]["source_mode"]) for r in jobs}=={
        (m,s) for m in maps for s in range(6)}
    return jobs,pins


def compare_join(raw,fixed,proof,cfg):
    if not proof["used"]:
        return None
    dt = cfg["dt"]
    start = round(proof["joined_s"]/dt)-1
    late = raw["sensors"][start:]
    original = fixed["sensors"][start:]
    future_slips = [q["planned_t"] for q in raw["decisions"][raw["resume"]["inherited_requests"]+1:]
                    if q["wait_steps"]>q["reserved_steps"]]
    if future_slips:
        kept = max(0,round(min(future_slips)/dt)-start)
        late,original = late[:kept],original[:kept]
    np.testing.assert_allclose([s["state"] for s in late],[s["state"] for s in original],rtol=0.,atol=1e-9)
    assert [s["target_detection"] for s in late]==[s["target_detection"] for s in original]
    return dict(bitwise_state_equal=all(a["state"]==b["state"] for a,b in zip(late,original,strict=True)),
                confirmed_events_equal=raw["recovery_events"]==fixed["recovery_events"],
                post_join_samples=len(late),later_slip_s=min(future_slips) if future_slips else None)


def evaluate(job):
    selected,builder_module,bridge_module,settings,repetitions,output = job
    entry,cfg,paths,digest = selected
    build = import_module(builder_module).build_corridor
    fix = import_module(bridge_module).repair
    anchor,meta,old = map(read,paths)
    name,mode = entry["geometry_id"],entry["source_mode"]
    first = old["decisions"][old["resume"]["inherited_requests"]]["info"]["early_window"]
    assert first["issued"] and first["corridor"]["online_survey"]
    rows = []
    with patch.object(bridge,"repair",fix):
        for stress in settings:
            for repetition in range(repetitions):
                controls,audits = {},{}
                rotation = (mode+repetition)%len(ARMS)
                for arm in ARMS[rotation:]+ARMS[:rotation]:
                    scheduler = bridge.adapted_runtime(stress) if arm=="late_bridge" else wall.adapted_runtime(arm,stress)
                    with (patch.object(runtime,"resume_episode",scheduler),
                          patch.object(planner_corridor_v40,"Planner",Planner)):
                        raw = clean(execute(build,meta,cfg,anchor))
                    if arm=="fixed_slot":
                        check_baseline(raw,old)
                    controls[arm] = raw
                    audit = wall.audit(raw,meta,anchor,cfg,"wall_clock" if arm=="late_bridge" else arm)
                    if arm=="late_bridge":
                        audit["bridge"] = bridge.bridge_verify(raw,meta,cfg)
                    file = output/f"{name}_mode{mode}_{stress:g}ms_repeat{repetition}_{arm}.json.gz"
                    with gzip.open(file,"wt",encoding="utf8") as stream:
                        json.dump(raw,stream,ensure_ascii=False,allow_nan=False,separators=(",",":"))
                    audits[arm] = dict(file=file.name,sha256=sha(file),**audit)
                pair = wall.first_slip_pair(controls["fixed_slot"],controls["wall_clock"])
                left,right = [controls[k]["decisions"][controls[k]["resume"]["inherited_requests"]]
                              for k in ("fixed_slot","late_bridge")]
                assert left["template_states"]==right["unslipped_template"]
                assert left["planned_state"]==right["planned_state"] and left["waiting_states"]==right["forecast_waiting_states"]
                proof = audits["late_bridge"]["bridge"]
                proof["post_join"] = compare_join(controls["late_bridge"],controls["fixed_slot"],proof,cfg)
                if not proof["attempted"] and all(q["slip_ms"]==0 for q in audits["late_bridge"]["requests"]):
                    check_baseline(controls["late_bridge"],controls["fixed_slot"])
                rows.append(dict(geometry=name,mode=mode,stress_ms=stress,repetition=repetition,
                    source_record_sha256=digest,selection=first["corridor"]["v48_dispatch"],
                    original_split_s=first["corridor"]["split_release_s"],**pair,**audits))
    print(name,mode,[(r["stress_ms"],r["late_bridge"]["bridge"].get("result"),r["late_bridge"]["success"])
                     for r in rows],flush=True)
    return rows


def summary_rows(rows):
    outcomes = bridge.summarize(rows)
    for stress,data in outcomes.items():
        selected = [r for r in rows if r["stress_ms"]==stress]
        attempted = [r["late_bridge"]["bridge"] for r in selected if r["late_bridge"]["bridge"]["used"]]
        data["late_bridge"].update(
            exact_post_join=sum(p["post_join"]["bitwise_state_equal"] for p in attempted),
            same_confirmation_history=sum(p["post_join"]["confirmed_events_equal"] for p in attempted),
            exercised_splits=Counter(round(p["preserved_split_s"],3) for p in attempted),
            independently_verified_world_intervals=sum(p["independent_world_intervals"] for p in attempted),
            peak_work=max(q["candidate_units"] for r in selected for q in r["late_bridge"]["requests"]
                          if q["candidate_units"] is not None))
    return outcomes


def run(args):
    seeds,pins = source_cases(args.folders,args.maps,args.archive_arm,args.cohort)
    args.out.mkdir(parents=True,exist_ok=False)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(evaluate,(s,args.builder,args.bridge,args.extra_initial_ms,args.repeats,args.out)) for s in seeds]
        for future in as_completed(jobs):
            rows.extend(future.result())
    assert len(rows)==len(seeds)*len(args.extra_initial_ms)*args.repeats
    rows.sort(key=lambda r:(r["geometry"],r["mode"],r["stress_ms"],r["repetition"]))
    report = dict(schema="v53_integrated_measured_release",checker_sha256=sha(__file__),
        runtime_sha256=sha(runtime.__file__),source_pins=pins,nominal_builder=args.builder,
        nominal_builder_sha256=sha(import_module(args.builder).__file__),bridge_module=args.bridge,
        bridge_sha256=sha(import_module(args.bridge).__file__),
        timing="Applied time is computed from measured caller time including the bridge, after the 100 ms floor, "
               "plus 200 ms transport, rounded up to a 100 ms flight tick. Fixed arm retains the 300 ms schedule. "
               "Extra wall dwell is a first-call treatment stress with the same dwell in every arm.",
        causal_scope="The bridge uses only already issued pending controls for its starting state and a "
                     "native-admitted trunk. Live replanning continues from the executed state.",
        summary=summary_rows(rows),rows=rows)
    with (args.out/"summary.json").open("x",encoding="utf8") as stream:
        json.dump(clean(report),stream,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps(clean(report["summary"]),ensure_ascii=False),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folders",nargs=2,type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--maps",nargs="+",default=MAPS)
    cli.add_argument("--builder",default="ravp.online_handover_v52")
    cli.add_argument("--bridge",default="ravp.late_bridge_v52")
    cli.add_argument("--archive-arm",default="online_handover_v52")
    cli.add_argument("--cohort",default="development_v52")
    cli.add_argument("--extra-initial-ms",nargs="+",type=float,default=(0.,35.))
    cli.add_argument("--repeats",type=int,default=2)
    cli.add_argument("--workers",type=int,default=2)
    run(cli.parse_args())
