"""Replay the archived geometric results or run the locked benchmark on Linux."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
LOCK = ROOT / "v92_native_holdout_registration.json"
ANCHORS = ROOT / "results/v92_native_holdout_complete"
CALIBRATION = ROOT / "results/v77_structural_closed/registration.json"
DEVELOPMENT = ROOT / "v76_structural_panel"
ARCHIVED_NATIVE = ROOT / "results/v92_native_holdout_pairs"
ARCHIVED_BPOD = ROOT / "results/v95_bpod_q24"
SMOKE_CASE = ("mixed_structural_920100", 0)
LABELS = {
    "late_gate_v69": "RAVP",
    "dense_q24": "Dense Q24",
    "bpod_entropy_q24": "BPOD-style J1",
    "bpod_detection_q24": "BPOD-style J2",
}


def check_sources(bpod):
    for folder in (ARCHIVED_NATIVE, ARCHIVED_BPOD):
        registration = bpod.IO.read(folder / "registration.json")
        for relative_path, expected in registration["sources"].items():
            if bpod.IO.sha(ROOT / relative_path) != expected:
                raise SystemExit(f"Frozen source differs from its receipt: {relative_path}")


def frozen_jobs(bpod):
    jobs, _ = bpod.inputs(LOCK, ANCHORS, smoke=False)
    return {(case["geometry"], mode): (case, cfg, anchor) for case, mode, cfg, anchor in jobs}


def archived_tasks(bpod, folder, names, jobs):
    raw = bpod.IO.read(folder / "raw_summary.json")
    if raw["registration_sha256"] != bpod.IO.sha(folder / "registration.json"):
        raise SystemExit(f"Run registration differs from its ledger: {folder.name}")
    return [
        (row, folder, names, *jobs[row["geometry"], row["mode"]])
        for row in raw["rows"]
    ]


def replay_archive(bpod, workers):
    import numpy as np

    check_sources(bpod)
    jobs = frozen_jobs(bpod)
    native_arms = tuple(bpod.IO.read(ARCHIVED_NATIVE / "registration.json")["arms"])
    archive = bpod.IO.read(ARCHIVED_BPOD / "summary.json")
    paired_receipt = bpod.IO.read(ARCHIVED_BPOD / "registration.json")
    for filename, expected in paired_receipt["existing_experiment_hashes"].items():
        if bpod.IO.sha(ARCHIVED_NATIVE / filename) != expected:
            raise SystemExit(f"Archived native comparator does not match: {filename}")

    with ProcessPoolExecutor(max_workers=workers) as pool:
        native = pool.map(bpod.verify, archived_tasks(bpod, ARCHIVED_NATIVE, native_arms, jobs))
        native = {(row["geometry"], row["mode"]): row for row in native}
        belief = pool.map(bpod.verify, archived_tasks(bpod, ARCHIVED_BPOD, bpod.ARMS, jobs))
        rows = []
        for row in belief:
            matched = native[row["geometry"], row["mode"]]
            assert row["input_sha256"] == matched["input_sha256"]
            rows.append(dict(row, **{arm: matched[arm] for arm in native_arms}))

    if len(rows) != len(jobs):
        raise SystemExit("The archived matrix is incomplete.")
    print("Method                Completed    First P95 (ms)    All calls P95 (ms)")
    for arm, label in LABELS.items():
        result = bpod.audit.summarize(rows, arm)
        expected = archive["metrics"][arm]
        if result != expected:
            raise SystemExit(f"Recomputed archive metrics differ for {label}.")
        print(
            f"{label:<20} {result['success']:>3}/{len(rows)}"
            f" {result['first_plan_p95_ms']:>16.2f} {result['plan_p95_ms']:>20.2f}"
        )

    layouts = sorted({row["geometry"] for row in rows})
    samples = np.random.default_rng(7601).integers(len(layouts), size=(20000, len(layouts)))
    for arm, label in LABELS.items():
        if arm == "late_gate_v69":
            continue
        differences = np.array([
            np.mean([
                row["late_gate_v69"]["success"] - row[arm]["success"]
                for row in rows if row["geometry"] == layout
            ])
            for layout in layouts
        ])
        interval = np.quantile(differences[samples].mean(axis=1), [.025, .975])
        expected = archive["paired_v69_minus_baseline"][arm]["intervals"]["success"]
        if not (np.isclose(differences.mean(), expected["delta"])
                and np.allclose(interval, expected["ci95"])):
            raise SystemExit(f"Recomputed completion interval differs for {label}.")
        lower, upper = 100 * interval
        print(f"RAVP minus {label}: {differences.mean() * 100:+.2f} pp [{lower:.2f}, {upper:.2f}]")


def pick_cores(requested):
    available = sorted(os.sched_getaffinity(0))
    if requested:
        if len(set(requested)) != len(requested) or not set(requested) <= set(available):
            raise SystemExit(f"Choose distinct CPU IDs from the allowed set: {available}")
        return requested

    physical_cores = {}
    for cpu in available:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        sibling_group = topology.read_text().strip() if topology.is_file() else str(cpu)
        physical_cores.setdefault(sibling_group, cpu)
    selected = list(physical_cores.values())
    if len(selected) < 2:
        selected = available
    count = min(len(selected) // 2 * 2, 6)
    return selected[:count]


def smoke_run(bpod, out, cores):
    from experiments import run_native_holdout_pairs_v92 as native

    check_sources(bpod)
    case, cfg, anchor = frozen_jobs(bpod)[SMOKE_CASE]
    out.mkdir(parents=True, exist_ok=False)
    bpod.build(out)
    dev, _ = bpod.inputs(DEVELOPMENT / "registration.json", DEVELOPMENT / "anchors", smoke=True)
    bpod.check_kernel(bpod.load_world(dev[0][0]["world"]))

    caller, search = cores[:2]
    _, mode = SMOKE_CASE
    paired_job = (0, case, mode, cfg, anchor)
    with ProcessPoolExecutor(max_workers=1) as pool:
        native_row, = pool.submit(
            native.trial.run_block, ([paired_job], native.CHANNEL, out, caller, search)
        ).result()
        belief_row, = pool.submit(bpod.run_core, ([paired_job], out, caller)).result()
    combined = {}
    for row, arms in ((native_row, native.ARMS), (belief_row, bpod.ARMS)):
        verified = bpod.verify((row, out, arms, case, cfg, anchor))
        combined.update({arm: verified[arm] for arm in arms})
    input_hashes = {
        row[arm]["first_input_sha256"]
        for row, arms in ((native_row, native.ARMS), (belief_row, bpod.ARMS))
        for arm in arms
    }
    if len(input_hashes) != 1:
        raise SystemExit("The smoke arms used different first-request inputs.")
    bpod.IO.write(out / "smoke_summary.json", bpod.IO.clean(combined))
    for arm, label in LABELS.items():
        print(f"{label}: complete={combined[arm]['success']}, "
              f"first release={combined[arm]['first_release_s']:.1f} s")


def full_run(bpod, out, cores):
    check_sources(bpod)
    out.mkdir(parents=True, exist_ok=False)
    native = out / "native"
    prior = [str(cpu) for cpu in cores]
    subprocess.run([
        sys.executable, str(ROOT / "experiments/run_native_holdout_pairs_v92.py"),
        "--lock", str(LOCK), "--eligibility", str(ANCHORS),
        "--calibration", str(CALIBRATION), "--out", str(native), "--cores", *prior,
    ], cwd=ROOT, check=True)
    subprocess.run([
        sys.executable, str(ROOT / "experiments/run_bpod_holdout_v95.py"),
        "--lock", str(LOCK), "--anchors", str(ANCHORS), "--old", str(native),
        "--dev-lock", str(DEVELOPMENT / "registration.json"),
        "--dev-anchors", str(DEVELOPMENT / "anchors"),
        "--out", str(out / "bpod"), "--cores", *prior,
    ], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("verify", help="Check all 384 archived flights and reproduce Table 1 (requires the flight archive).")
    replay.add_argument("--workers", type=int, default=2)
    for action in ("smoke", "full"):
        command = commands.add_parser(action)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--cores", type=int, nargs="+")
    args = parser.parse_args()

    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"
    from experiments import run_bpod_holdout_v95 as bpod

    if args.command == "verify":
        if not all((p / "raw_summary.json").is_file() for p in (ARCHIVED_NATIVE, ARCHIVED_BPOD)):
            parser.error("This mode requires the original flight archive. See geometry/README.md.")
        if args.workers < 1:
            parser.error("--workers must be positive.")
        replay_archive(bpod, args.workers)
        return
    if not hasattr(os, "sched_getaffinity"):
        parser.error("The timed runners require Linux CPU affinity.")
    cores = pick_cores(args.cores)
    if len(cores) not in (2, 4, 6):
        parser.error("Use two, four or six allowed CPU IDs.")
    print(f"CPU IDs: {cores}", flush=True)
    if args.command == "smoke":
        smoke_run(bpod, args.out.resolve(), cores)
    else:
        full_run(bpod, args.out.resolve(), cores)


if __name__ == "__main__":
    main()
