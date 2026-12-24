"""Exercise a shared-frame reservation through two measured release overruns."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from importlib import import_module
from inspect import getsource
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from experiments import replay_integrated_bridge_v53 as prior
from experiments.replay_double_overrun_v53 import with_second_dwell
from experiments.analyze_corridor_v40 import check_baseline
from experiments.replay_reachable_split_v43 import execute
from experiments.verify_reposition_physics_v25 import clean, read, sha
from ravp import execution_recovery_resume_v21 as runtime, planner_corridor_v40
from ravp.observation_aligned_cadence_v47 import Planner
from ravp.retained_common_v54 import release_common,stage_common


ARMS = ("fixed_slot","wall_clock","first_bridge","retained_common")
STRESS = {"natural":(0.,0.),"one_overrun":(35.,0.),"two_overruns":(35.,105.)}


def retained_runtime(first_ms,second_ms):
    source = getsource(runtime.resume_episode)
    changes = {
        "        elapsed = (time.perf_counter()-started)*1000":
        """        caller_only_ms = (time.perf_counter()-started)*1000
        ordinal = request_id-source_request
        imposed_ms = FIRST_MS if ordinal==1 else SECOND_MS if ordinal==2 else 0.
        if imposed_ms:
            time.sleep(imposed_ms/1000)
        elapsed = (time.perf_counter()-started)*1000 if imposed_ms else caller_only_ms
        initial_wait = release_steps(TRANSPORT_MS+max(COMPUTE_SLOT_MS,elapsed),c.dt)
        forecast_pending = pending
        base_template,base_branch = template,branch
        selected_bridge = None
        if initial_wait>reserved and ordinal==1 and template is not None:
            late = buffer_slice(buffer,buffer_start,tick,initial_wait,c.dt)
            selected_bridge = PLAN_BRIDGE(planner,info,t,late,snapshot_mask,snapshot_status,run,reserved)
        if selected_bridge is None:
            contract = planner._early_contract
            prepared_tick = round(solve_t/c.dt)
        else:
            template,contract = selected_bridge
            prepared_tick = tick+initial_wait
        template,retained = STAGE_COMMON(
            planner,info,template,contract,prepared_tick,reserved,snapshot_mask)
        if retained is not None and branch is not None:
            branch = dict(branch,anchor=template[-1,:2])
        elapsed = (time.perf_counter()-started)*1000 if selected_bridge is not None or retained is not None else elapsed
        if selected_bridge is None and 'late_bridge' in info:
            elapsed = (time.perf_counter()-started)*1000
        spent = max(COMPUTE_SLOT_MS,elapsed)
        actual_wait = release_steps(TRANSPORT_MS+spent,c.dt)
        release_t = (tick+actual_wait)*c.dt
        if actual_wait!=reserved:
            pending = buffer_slice(buffer,buffer_start,tick,actual_wait,c.dt)
        if selected_bridge is not None:
            note = info['late_bridge']
            if actual_wait==initial_wait:
                planner._early_contract = contract
                count = round((note['joined_s']-release_t)/c.dt)+1
                note.update(used=True,origin_s=release_t,corrected_prefix=contract['bank'][contract['root'],:count])
                if branch is not None:
                    branch = dict(branch,anchor=template[-1,:2])
            else:
                retained = None
                template,branch = base_template,base_branch
                note.update(result='bridge_changed_release_tick',original_wait_ticks=initial_wait,
                            completed_wait_ticks=actual_wait)""",
        "            continuous_arrival_t=t+(COMPUTE_SLOT_MS+TRANSPORT_MS)/1000,\n"
        "            release_t=solve_t,wait_steps=reserved,quantization_ms=reserved*c.dt*1000-COMPUTE_SLOT_MS-TRANSPORT_MS,":
        """            continuous_arrival_t=t+(spent+TRANSPORT_MS)/1000,
            release_t=release_t,wait_steps=actual_wait,quantization_ms=actual_wait*c.dt*1000-spent-TRANSPORT_MS,
            planner_only_ms=caller_only_ms,compute_wall_used_ms=spent,extra_initial_ms=imposed_ms,
            forecast_waiting_states=forecast_pending,unslipped_template=base_template,
            unslipped_branch=base_branch,retained_common=retained,""",
        "        buffer = replay(np.asarray(decision['template_states'],float),state,c.dt)":
        """        cut_template = np.asarray(decision['template_states'],float)
        if decision['request_id']>source_request:
            cut_template = RELEASE_COMMON(planner,decision,state,tick,mask)
            decision['applied_template'] = cut_template
        buffer = replay(cut_template,state,c.dt)""",
        "        commit = min(prefix_steps,max(0,len(buffer)-1-decision['reserved_steps']))":
        """        commit = min(prefix_steps,max(0,len(buffer)-1-decision['reserved_steps']),
                     decision.get('retained_commit_cap',prefix_steps))""",
    }
    for old,new in changes.items():
        assert source.count(old)==1
        source = source.replace(old,new)
    bindings = dict(vars(runtime),V21Planner=Planner,FIRST_MS=first_ms,SECOND_MS=second_ms,
        PLAN_BRIDGE=prior.bridge.plan_bridge,STAGE_COMMON=stage_common,RELEASE_COMMON=release_common)
    exec(compile(source,__file__,"exec"),bindings)
    return bindings["resume_episode"]


def audit_retention(raw,fixed,meta,anchor,cfg):
    inherited = raw["resume"]["inherited_requests"]
    fresh = raw["decisions"][inherited:]
    audited = {**raw,"decisions":raw["decisions"][:inherited]+[
        dict(q,template_states=q.get("applied_template",q["template_states"])) for q in fresh]}
    report = prior.wall.audit(audited,meta,anchor,cfg,"wall_clock")
    bridge = prior.bridge.bridge_verify(raw,meta,cfg)
    notes = []
    dt = cfg["dt"]
    for i,q in enumerate(fresh):
        stamp = q.get("retained_common")
        release = q.get("retained_release")
        if stamp is None:
            assert release is None
            continue
        assert stamp["certified_extra_tick"]<=stamp["split_tick"]
        assert stamp["request_mask"]==q["mask"]
        assert q["info"]["candidate_work"]["retained_common_charge"]==1
        if release and release["used"]:
            assert i>0 and release["elapsed_ticks"]==1 and release["actual_tick"]==round(q["release_t"]/dt)
            preceding = fresh[i-1]
            previous = preceding["retained_common"]
            assert previous is not None and release["actual_tick"]<=previous["certified_extra_tick"]
            assert (release["realized_mask"]==q["release_mask"] and
                    release["realized_mask"]&stamp["request_mask"]==release["realized_mask"])
            np.testing.assert_allclose(q["applied_template"],q["template_states"][1:],atol=0.,rtol=0.)
            np.testing.assert_allclose(q["release_state"],q["template_states"][1],atol=1e-9,rtol=0.)
            assert q["committed_steps"]==stamp["original_commit"]-1
            j = release["actual_tick"]-round(preceding["release_t"]/dt)
            np.testing.assert_allclose(q["release_state"],preceding["execution_states"][j],atol=1e-9,rtol=0.)
        notes.append(dict(request_s=q["t"],release_s=q["release_t"],stamp=stamp,release=release))
    absorbed = sum(bool(q.get("retained_release",{}).get("used")) for q in fresh)
    nonabsorbed = [q for i,q in enumerate(fresh) if q["wait_steps"]>q["reserved_steps"] and not
                   (i==0 and bridge["used"]) and not q.get("retained_release",{}).get("used")]
    join = None
    if bridge["used"] and not nonabsorbed:
        first = fresh[0]
        tick = round(bridge["joined_s"]/dt)-1
        original = fixed["sensors"][tick:]
        executed = raw["sensors"][tick:]
        assert len(executed)==len(original)>0
        np.testing.assert_allclose([s["state"] for s in executed],[s["state"] for s in original],
                                   atol=1e-9,rtol=0.)
        assert raw["recovery_events"]==fixed["recovery_events"]
        assert bridge["actually_issued_original_split"]
        join = dict(samples=len(executed),identical=all(a["state"]==b["state"] for a,b in zip(executed,original)),
                    recovery_events_equal=True,initial_commit=first["committed_steps"])
        original_fresh = fixed["decisions"][fixed["resume"]["inherited_requests"]:]
        assert [q["t"] for q in fresh]==[q["t"] for q in original_fresh]
    return dict(report,bridge=bridge,retention_notes=notes,absorbed_slips=absorbed,
                unabsorbed_request_times=[q["t"] for q in nonabsorbed],post_join=join)


def replay(spec):
    sample,builder_module,bridge_module,settings,out = spec
    entry,cfg,files,digest = sample
    anchor,meta,archive = map(read,files)
    name,mode = entry["geometry_id"],entry["source_mode"]
    method = import_module(builder_module).build_corridor
    fix = import_module(bridge_module).repair
    controls = []
    with patch.object(prior.bridge,"repair",fix):
        for condition in settings:
            first,second = STRESS[condition]
            native = with_second_dwell(prior.wall.adapted_runtime,second)
            first_only = with_second_dwell(prior.bridge.adapted_runtime,second)
            raw_arms = {}
            offset = mode%len(ARMS)
            for arm in ARMS[offset:]+ARMS[:offset]:
                if arm=="retained_common":
                    loop = retained_runtime(first,second)
                elif arm=="first_bridge":
                    loop = first_only(first)
                else:
                    loop = native(arm,first)
                with (patch.object(runtime,"resume_episode",loop),
                      patch.object(planner_corridor_v40,"Planner",Planner)):
                    raw_arms[arm] = clean(execute(method,meta,cfg,anchor))
            fixed = raw_arms["fixed_slot"]
            check_baseline(fixed,archive)
            audit = {"fixed_slot":prior.wall.audit(fixed,meta,anchor,cfg,"fixed_slot")}
            for arm in ("wall_clock","first_bridge"):
                raw = raw_arms[arm]
                audit[arm] = prior.wall.audit(raw,meta,anchor,cfg,"wall_clock")
                if arm=="first_bridge":
                    audit[arm]["bridge"] = prior.bridge.bridge_verify(raw,meta,cfg)
            raw = raw_arms["retained_common"]
            audit["retained_common"] = audit_retention(raw,fixed,meta,anchor,cfg)
            slip = prior.wall.first_slip_pair(fixed,raw_arms["wall_clock"])
            inherited = raw["resume"]["inherited_requests"]
            assert fixed["decisions"][inherited]["template_states"]==raw["decisions"][inherited]["unslipped_template"]
            for arm,episode in raw_arms.items():
                path = out/f"{name}_mode{mode}_{condition}_{arm}.json.gz"
                with gzip.open(path,"wt",encoding="utf8") as stream:
                    json.dump(episode,stream,ensure_ascii=False,allow_nan=False,separators=(",",":"))
                audit[arm].update(file=path.name,sha256=sha(path))
            controls.append(dict(geometry=name,mode=mode,condition=condition,source_record_sha256=digest,
                                 **slip,**audit))
    print(name,mode,[(r["condition"],r["retained_common"]["absorbed_slips"],r["retained_common"]["success"])
                     for r in controls],flush=True)
    return controls


def summarize(rows):
    summary = {}
    for condition in sorted({r["condition"] for r in rows}):
        chosen = [r for r in rows if r["condition"]==condition]
        tab = {}
        for arm in ARMS:
            runs = [r[arm] for r in chosen]
            calls = [q for r in runs for q in r["requests"]]
            q2 = [r["requests"][1] for r in runs]
            clocks = Counter((round(q["request_s"],1),round(q["nominal_release_s"],1),round(q["actual_release_s"],1))
                             for q in q2)
            tab[arm] = dict(tasks=len(runs),success=sum(r["success"] for r in runs),
                secondaries=sum(r["secondary"] for r in runs),failed_dynamics_or_clearance=sum(
                    bool(r["physical_execution_failure"]) for r in runs),
                cubic_violations=sum(len(r["cubic_failures"]) for r in runs),
                first_slip_histogram=Counter(r["requests"][0]["slip_ms"] for r in runs),
                second_slip_histogram=Counter(q["slip_ms"] for q in q2),
                second_request_clocks=[dict(request_s=k[0],nominal_release_s=k[1],actual_release_s=k[2],count=v)
                                       for k,v in sorted(clocks.items())],
                original_split_from_bridge=sum(r.get("bridge",{}).get("actually_issued_original_split",False) for r in runs),
                total_active_bridges=sum(r.get("bridge",{}).get("used",False) for r in runs),
                absorbed_slips=sum(r.get("absorbed_slips",0) for r in runs),
                exact_after_join=sum(bool((r.get("post_join") or {}).get("identical")) for r in runs),
                all_call_p95_ms=float(np.quantile([q["counted_wall_ms"] for q in calls],.95)),
                first_call_p95_ms=float(np.quantile([r["requests"][0]["counted_wall_ms"] for r in runs],.95)),
                second_call_p95_ms=float(np.quantile([q["counted_wall_ms"] for q in q2],.95)),
                peak_work=max(q["candidate_units"] for q in calls if q["candidate_units"] is not None))
        summary[condition] = tab
    return summary


def run(args):
    seeds,pins = prior.source_cases(args.folders,args.maps,args.archive_arm,args.cohort)
    args.out.mkdir(parents=True,exist_ok=False)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(replay,(case,args.builder,args.bridge,args.conditions,args.out)) for case in seeds]
        for job in as_completed(jobs):
            rows.extend(job.result())
    assert len(rows)==len(seeds)*len(args.conditions)
    rows.sort(key=lambda r:(r["condition"],r["geometry"],r["mode"]))
    payload = dict(schema="v54_causal_common_command_retention",source_sha256=sha(__file__),
        runtime_sha256=sha(runtime.__file__),retention_helper_sha256=sha(ROOT/"ravp/retained_common_v54.py"),
        candidate_builder=args.builder,candidate_builder_sha256=sha(import_module(args.builder).__file__),
        bridge=args.bridge,bridge_sha256=sha(import_module(args.bridge).__file__),archives=pins,
        timing="All arms retain 200ms transport and nominal 100ms compute. Actual-clock arms round up "
               "measured overruns by 100ms. The first two fresh requests receive the same specified dwell in every arm.",
        scopes="Retention certifies one extra shared sample without extending authorized commit. Late trimming "
               "uses current physical state and observation support. One exact candidate unit is charged per preparation.",
        stress_ms_by_request={c:STRESS[c] for c in args.conditions},summary=summarize(rows),rows=rows)
    with (args.out/"summary.json").open("x",encoding="utf8") as stream:
        json.dump(clean(payload),stream,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps(clean(payload["summary"]),ensure_ascii=False),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folders",type=Path,nargs=2,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--maps",nargs="+",default=prior.MAPS)
    parser.add_argument("--builder",default="ravp.online_handover_v52")
    parser.add_argument("--bridge",default="ravp.late_bridge_v53")
    parser.add_argument("--archive-arm",default="online_handover_v52")
    parser.add_argument("--cohort",default="development_v52")
    parser.add_argument("--conditions",nargs="+",choices=STRESS,default=tuple(STRESS))
    parser.add_argument("--workers",type=int,default=2)
    run(parser.parse_args())
