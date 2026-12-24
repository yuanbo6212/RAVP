"""Pressure the first two requests with measured caller overhead."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from inspect import getsource
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments import replay_integrated_bridge_v53 as integrated
from experiments.verify_reposition_physics_v25 import clean, sha


def with_second_dwell(launcher,second_ms):
    before = "EXTRA_INITIAL_MS if request_id==source_request+1 else 0."
    after = ("EXTRA_INITIAL_MS if request_id==source_request+1 else "
             "EXTRA_SECOND_MS if request_id==source_request+2 else 0.")
    source = getsource(launcher)
    assert source.count(before)==1
    bindings = launcher.__globals__.copy()
    exec(compile(source.replace(before,after),__file__,"exec"),bindings)
    changed = bindings["adapted_runtime"]

    def launch(*args):
        scheduler = changed(*args)
        scheduler.__globals__["EXTRA_SECOND_MS"] = second_ms
        return scheduler
    return launch


def evaluate(spec):
    case,second_ms,output = spec
    baseline = with_second_dwell(integrated.wall.adapted_runtime,second_ms)
    repair = with_second_dwell(integrated.bridge.adapted_runtime,second_ms)
    with (patch.object(integrated.wall,"adapted_runtime",baseline),
          patch.object(integrated.bridge,"adapted_runtime",repair)):
        return integrated.evaluate((case,"ravp.online_handover_v52","ravp.late_bridge_v53",(35.,),1,output))


def summarize(rows):
    summary = {}
    for arm in integrated.ARMS:
        values = [r[arm] for r in rows]
        issued = [q for q in values if q.get("bridge",{}).get("used")]
        cut = Counter()
        clocks = Counter()
        for r in values:
            q = r["requests"][1]
            clocks[(round(q["request_s"],1),round(q["nominal_release_s"],1),round(q["actual_release_s"],1))]+=1
            description = (round(q["request_s"],1),round(q["actual_release_s"],1),q["early_stage"])
            cut[description] += 1
        summary[arm] = dict(success=sum(q["success"] for q in values),count=len(values),
            second_overrun_count=sum(q["requests"][1]["counted_wall_ms"]>100 for q in values),
            first_slips=Counter(q["requests"][0]["slip_ms"] for q in values),
            second_slips=Counter(q["requests"][1]["slip_ms"] for q in values),
            second_request_and_releases=[dict(request_s=k[0],nominal_s=k[1],applied_s=k[2],cases=v)
                                         for k,v in sorted(clocks.items())],
            second_planner_stages=[dict(request_s=k[0],applied_s=k[1],stage=k[2],cases=v)
                                   for k,v in sorted(cut.items())],
            initial_bridge_used=len(issued),
            original_split_preserved=sum(q["bridge"]["actually_issued_original_split"] for q in issued),
            cubic_failures=sum(len(q["cubic_failures"]) for q in values),
            physical_failures=sum(q["physical_execution_failure"] is not None for q in values))
    return summary


def run(args):
    cases,pins = integrated.source_cases(args.folders,integrated.MAPS,"online_handover_v52","development_v52")
    args.out.mkdir(parents=True,exist_ok=False)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done in as_completed([pool.submit(evaluate,(r,args.second_overhead_ms,args.out)) for r in cases]):
            rows.extend(done.result())
    rows.sort(key=lambda r:(r["geometry"],r["mode"]))
    assert len(rows)==24
    data = dict(schema="v53_two_consecutive_measured_overruns",source_sha256=sha(__file__),
                integrated_checker_sha256=sha(integrated.__file__),input_pins=pins,
                overhead_ms_by_fresh_request=(35.,args.second_overhead_ms),
                timing="Overhead is imposed at the first two request ordinals in every arm. "
                       "The existing bridge is armed only for the first release.",
                summary=summarize(rows),rows=rows)
    with (args.out/"summary.json").open("x",encoding="utf8") as stream:
        json.dump(clean(data),stream,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps(clean(data["summary"]),ensure_ascii=False),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folders",nargs=2,type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--second-overhead-ms",type=float,default=105.)
    parser.add_argument("--workers",type=int,default=2)
    run(parser.parse_args())
