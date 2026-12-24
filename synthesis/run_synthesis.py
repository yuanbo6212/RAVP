"""Reproduce the shared-view synthesis and observation-group comparisons."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
LOCK = ROOT / "v92_native_holdout_registration.json"
ANCHORS = ROOT / "inputs/anchors"
REFERENCE = ROOT / "inputs/reference"
ORIGINAL = ROOT / "archive/joint_panel"
COVERAGE = ROOT / "archive/coverage"
SYNTHESIS_ENTRY = ROOT / "experiments/run_prefix_joint_v97.py"
COVERAGE_ENTRY = ROOT / "experiments/replay_group_coverage_v99.py"
LABELS = {
    "incidental_observation": "Without shared-view constraints",
    "joint_observation": "Joint synthesis",
}


def check_inputs(v97):
    io = v97.IO
    registration = io.read(ORIGINAL / "registration.json")
    for name, digest in registration["source_sha256"].items():
        if io.sha(ROOT / name) != digest:
            raise SystemExit(f"Frozen source differs from its receipt: {name}")
    receipts = (
        ("lock_sha256", LOCK),
        ("anchor_summary_sha256", ANCHORS / "summary.json"),
        ("original_registration_sha256", REFERENCE / "registration.json"),

    )
    for key, path in receipts:
        if io.sha(path) != registration[key]:
            raise SystemExit(f"Frozen input differs from its receipt: {path.name}")
    # The public input retains the first-request digests, without flight outcomes.
    allowed = {registration["original_raw_summary_sha256"],
               "bde9df2f64642ab55ec4888700d5b2e5b64a609a3462a301f20b003268a5672d"}
    if io.sha(REFERENCE / "raw_summary.json") not in allowed:
        raise SystemExit("Unrecognized reference input.")
    coverage = io.read(COVERAGE / "summary.json")
    if io.sha(COVERAGE_ENTRY) != coverage["runner_sha256"]:
        raise SystemExit("Coverage source differs from its receipt.")


def summarize_archive(v97, workers):
    io = v97.IO
    jobs, _, _, _ = v97.panel.frozen_inputs(
        SimpleNamespace(lock=LOCK, eligibility=ANCHORS, reference=REFERENCE)
    )
    mapping = {(case["geometry"], mode): (case, cfg, anchor)
               for _, case, mode, cfg, anchor, _ in jobs}
    raw = io.read(ORIGINAL / "raw_summary.json")
    stored = io.read(ORIGINAL / "summary.json")
    assert raw["registration_sha256"] == io.sha(ORIGINAL / "registration.json")
    assert stored["raw_summary_sha256"] == io.sha(ORIGINAL / "raw_summary.json")
    rows = raw["rows"]
    assert len(rows) == len(mapping) == 96
    assert {(row["geometry"], row["mode"]) for row in rows} == set(mapping)
    replay = [(row, ORIGINAL, *mapping[row["geometry"], row["mode"]]) for row in rows]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        checked = list(pool.map(v97.verify, replay))

    audit = v97.panel.audit
    for arm in v97.ARMS:
        result = v97.summarize(checked, rows, arm)
        if json.loads(json.dumps(io.clean(result))) != stored["metrics"][arm]:
            raise SystemExit(f"Recomputed archived metrics differ for {LABELS[arm]}.")
        print(f"{LABELS[arm]}: {result['success']}/96 complete, "
              f"{result['generated']}/96 banks, {result['branch_followed']}/96 executed, "
              f"all-call P95 {result['plan_p95_ms']:.2f} ms", flush=True)

    with patch.multiple(audit, ARMS=v97.ARMS, TREATMENT=v97.ARMS[1],
                        RATE_FIELDS=(*audit.RATE_FIELDS, *v97.branch_fields),
                        INTERVAL_FIELDS=(*audit.INTERVAL_FIELDS, *v97.branch_fields)):
        paired = audit.paired(checked, 20000)[v97.ARMS[0]]
    if paired != stored["paired"]:
        raise SystemExit("Recomputed paired intervals differ from the archive.")
    effect = paired["intervals"]["success"]
    lower, upper = (100 * value for value in effect["ci95"])
    print(f"Completion difference: {effect['delta'] * 100:+.2f} pp [{lower:.2f}, {upper:.2f}]", flush=True)


def run_coverage(v97, out, workers, *, smoke=False):
    cmd = [sys.executable, str(COVERAGE_ENTRY), "--lock", str(LOCK),
           "--archive", str(ORIGINAL), "--out", str(out), "--workers", str(workers)]
    if smoke:
        cmd.append("--smoke")
    proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, text=True, encoding="utf-8")
    if proc.returncode:
        print(proc.stdout)
        proc.check_returncode()
    result = v97.IO.read(out / "summary.json")
    if not smoke and result != v97.IO.read(COVERAGE / "summary.json"):
        raise SystemExit("Recomputed coverage metrics differ from the archive.")
    for arm, summary in result["metrics"].items():
        print(f"{LABELS[arm]}: {summary['strict_admissible']}/{summary['feasible_attempts']} "
              f"pass the six-history rule, {summary['coverage_admissible']}/"
              f"{summary['feasible_attempts']} pass group coverage", flush=True)


def choose_cores(requested):
    allowed = sorted(os.sched_getaffinity(0))
    if requested:
        if len(set(requested)) != len(requested) or not set(requested) <= set(allowed):
            raise SystemExit(f"Choose distinct CPU IDs from the allowed set: {allowed}")
        return requested
    siblings = {}
    for cpu in allowed:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        siblings.setdefault(path.read_text().strip() if path.is_file() else str(cpu), cpu)
    chosen = list(siblings.values())
    if len(chosen) < 2:
        chosen = allowed
    return chosen[:min(8, len(chosen) // 2 * 2)]


def run_closed_loop(out, cores, *, smoke=False):
    command = [sys.executable, str(SYNTHESIS_ENTRY), "--lock", str(LOCK),
               "--eligibility", str(ANCHORS), "--reference", str(REFERENCE), "--out", str(out),
               "--cores", *(str(cpu) for cpu in cores)]
    if smoke:
        command.append("--smoke")
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    verify = modes.add_parser("verify", help="Recheck 192 flights and all 178 feasible LP solutions.")
    verify.add_argument("--workers", type=int, default=4)
    coverage = modes.add_parser("coverage", help="Recompute observation-group coverage from the archived flights.")
    coverage.add_argument("--out", type=Path, required=True)
    coverage.add_argument("--workers", type=int, default=4)
    smoke = modes.add_parser("smoke", help="Run two closed-loop pairs.")
    full = modes.add_parser("full", help="Run all 96 matched closed-loop starts with both methods.")
    for run in (smoke, full):
        run.add_argument("--out", type=Path, required=True)
        run.add_argument("--cores", nargs="+", type=int)
    args = parser.parse_args()

    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"
    from experiments import run_prefix_joint_v97 as v97

    if args.mode in ("verify", "coverage") and not (ORIGINAL / "raw_summary.json").is_file():
        parser.error("This mode requires the original flight archive. See synthesis/README.md.")
    check_inputs(v97)
    if args.mode in ("verify", "coverage") and args.workers < 1:
        parser.error("--workers must be positive.")
    if args.mode == "verify":
        summarize_archive(v97, args.workers)
        with TemporaryDirectory(prefix="ravp_synthesis_") as temp:
            run_coverage(v97, Path(temp) / "coverage", args.workers)
        return
    if args.mode == "coverage":
        run_coverage(v97, args.out.resolve(), args.workers)
        return
    if not hasattr(os, "sched_getaffinity"):
        parser.error("The timed runner requires Linux CPU affinity.")
    cores = choose_cores(args.cores)
    if len(cores) not in (2, 4, 6, 8):
        parser.error("Use two, four, six, or eight allowed CPU IDs.")
    out = args.out.resolve()
    if args.mode == "smoke":
        out.mkdir(parents=True, exist_ok=False)
        run_closed_loop(out / "closed_loop", cores[:2], smoke=True)
    else:
        run_closed_loop(out, cores)


if __name__ == "__main__":
    main()
