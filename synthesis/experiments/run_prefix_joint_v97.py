"""Compare two branch-capable planners on the 96 registered V92 starts."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import run_prefix_wall_v96 as panel
from ravp import prefix_joint_v97 as method


ARMS = method.ARMS
ARM_SPECS = {arm: (arm, method.CAP_MS) for arm in ARMS}
IO = panel.IO
branch_fields = ("generated", "structured", "branch_followed")
SOURCES = (
    "experiments/run_prefix_joint_v97.py",
    "experiments/run_prefix_wall_v96.py",
    "ravp/prefix_joint_v97.py",
    "ravp/prefix_window_v96.py",
)


def run_block(spec):
    with patch.multiple(panel, ARM_SPECS=ARM_SPECS, method=method):
        return panel.run_block(spec)


def verify(spec):
    row, out, case, config, anchor = spec
    checked = panel.verify((row, out, case, config, anchor, ARMS))
    pools = set()
    for arm in ARMS:
        recorded = row[arm]
        raw = panel.audit.read_replay(out, recorded)
        request = IO.boundary.fresh(raw)[0]
        worker = raw["v67_completed_worker"]
        portfolio = request["info"]["v67_portfolio"]
        work = request["info"]["candidate_work"]
        search = worker["search"]
        attempts = search.get("survey_lp_attempts", [])
        programs = search.get("survey_programs", [])
        assert worker == recorded["worker_completed"] and portfolio == recorded["portfolio"]
        assert worker["prefix_order"] == arm and work["total"] <= 24
        assert worker["charge"] + portfolio["fallback"]["charge"] <= work["total"]
        assert len(attempts) == search["lp"] <= 2 and len(programs) <= search["recipes"] <= 72
        assert not programs or worker.get("ranking")
        if worker.get("ranking"):
            pools.add(worker["ranking"]["pool_sha256"])
        for program in programs:
            assert program["retained"] == (arm == "joint_observation")
            assert program["survey_faces"] > 0 and all(program["terminal_ticks"])
        for attempt in attempts:
            assert attempt["cut"] > attempt["step"]
            assert all(tick >= attempt["cut"] for group in attempt["terminal_ticks"] for tick in group)
        if portfolio["selection"] == "structured":
            assert attempts[-1]["partition_passed"] and worker["generated"]
            assert portfolio["structured"] == worker
            assert portfolio["received_ms"] <= request["info"]["kbs_first_wall"]["receipt_ms"]
            assert portfolio["certified_ready_ms"] <= request["info"]["kbs_first_wall"]["commit_ms"]
        branch = panel.TRIAL.branch_ledger(raw, case["world"], config["dt"])
        checked[arm].update(
            generated=bool(worker["generated"]),
            structured=portfolio["selection"] == "structured",
            branch_followed=any(
                command["kind"] != "common" and command["physically_followed"]
                for command in branch["commands"]
            ),
            worker_status=search["status"],
            worker_screens=search.get("screens", {}),
            programs=len(programs),
            attempts=attempts,
            branch_ledger=branch,
        )
    assert len(pools) <= 1
    return checked


def summarize(checked, rows, arm):
    samples = [row[arm] for row in checked]
    attempts = [attempt for row in samples for attempt in row["attempts"]]
    screens = Counter()
    for sample in samples:
        screens.update(sample["worker_screens"])
    return dict(panel.audit.summarize(checked, arm), first_wall=panel.wall_summary(rows, arm),
        **{field: sum(sample[field] for sample in samples) for field in branch_fields},
        worker_status=Counter(sample["worker_status"] for sample in samples), worker_screens=screens,
        optical_programs=sum(sample["programs"] for sample in samples),
        lp_attempts=len(attempts), lp_feasible=sum(attempt["solved"] for attempt in attempts),
        partition_passed=sum(attempt.get("partition_passed", False) for attempt in attempts),
        partition_rejected=sum(attempt.get("partition_passed") is False for attempt in attempts))


def run(args):
    jobs, pins, frozen, reference = panel.frozen_inputs(args)
    if args.smoke:
        jobs, pins = jobs[:2], pins[:2]
    if args.cores:
        assert 2 <= len(args.cores) <= 8 and len(set(args.cores)) == len(args.cores)
        assert set(args.cores) <= os.sched_getaffinity(0)
        cores = list(zip(args.cores[::2], args.cores[1::2], strict=True))
    else:
        cores = [(None, None)]
    args.out.mkdir(parents=True, exist_ok=False)
    registration = args.out / "registration.json"
    IO.write(registration, IO.clean(dict(
        schema="kbs_v97_shared_observation_constraint",
        smoke=args.smoke, inputs=pins, arms=ARMS, core_pairs=cores,
        original_registration_sha256=IO.sha(args.reference / "registration.json"),
        original_raw_summary_sha256=IO.sha(reference), lock_sha256=IO.sha(args.lock),
        anchor_summary_sha256=IO.sha(args.eligibility / "summary.json"),
        source_sha256={path: IO.sha(ROOT/path) for path in (*frozen["sources"], *SOURCES)},
        channel=panel.CHANNEL, transport_ms=200, nominal_reservation_ms=100,
        candidate_cap=24, recipes=72, max_lp=2, first_gates=method.thresholds(method.CAP_MS),
        comparator="Drop only the designated shared survey sight-line inequalities in the first synthesis "
        "program and its projection screen. Both arms use the same ordered recipes, cut enumeration, "
        "terminal inequalities, clearance, dynamics, exact observation partition, native online "
        "observation-conditioned selection, actuation and fallback. No phase or actor inputs change.",
        outcomes=("complete task", "uninterrupted or timely first confirmation", "synthesized bank",
                  "structured first decision admitted", "physically followed continuation", "planning P95"),
        analysis="Paired layout bootstrap with all registered starts retained, including fallback and failures.",
        start_utc=datetime.now(timezone.utc).isoformat(),
    )))
    specs = [(jobs[i::len(cores)], args.out, caller, worker, ARMS)
             for i, (caller, worker) in enumerate(cores) if i < len(jobs)]
    if len(specs) == 1:
        rows = run_block(specs[0])
    else:
        with ProcessPoolExecutor(max_workers=len(specs)) as pool:
            rows = [row for group in pool.map(run_block, specs) for row in group]
    rows.sort(key=lambda row: (row["geometry"], row["mode"]))
    assert len(rows) == len(jobs)
    ledger = args.out / "raw_summary.json"
    IO.write(ledger, IO.clean(dict(registration_sha256=IO.sha(registration), rows=rows)))

    mapping = {(case["geometry"], mode): (case, cfg, anchor) for _, case, mode, cfg, anchor, _ in jobs}
    audit_jobs = [(row, args.out, *mapping[row["geometry"], row["mode"]]) for row in rows]
    with ProcessPoolExecutor(max_workers=len(specs)) as pool:
        checked = list(pool.map(verify, audit_jobs))
    audit = panel.audit
    metrics = {arm: summarize(checked, rows, arm) for arm in ARMS}
    paired = {}
    if not args.smoke:
        with patch.multiple(audit, ARMS=ARMS, TREATMENT=ARMS[1],
                           RATE_FIELDS=(*audit.RATE_FIELDS, *branch_fields),
                           INTERVAL_FIELDS=(*audit.INTERVAL_FIELDS, *branch_fields)):
            paired = audit.paired(checked, 20000)[ARMS[0]]
    IO.write(args.out / "summary.json", IO.clean(dict(
        schema="kbs_v97_shared_observation_results", registration_sha256=IO.sha(registration),
        raw_summary_sha256=IO.sha(ledger), starts=len(rows), episodes=len(rows)*len(ARMS),
        independently_replayed=True, arms=ARMS, metrics=metrics, paired=paired,
        branch_traces=[dict(geometry=row["geometry"], mode=row["mode"],
                          **{arm: row[arm]["branch_ledger"] for arm in ARMS}) for row in checked],
    )))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for arg in ("lock", "eligibility", "reference", "out"):
        cli.add_argument(f"--{arg}", type=Path, required=True)
    cli.add_argument("--cores", nargs="+", type=int)
    cli.add_argument("--smoke", action="store_true")
    run(cli.parse_args())
