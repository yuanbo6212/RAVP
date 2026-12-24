"""Section 6.8. Compute nominal margins from the registered layout 7654 example."""
from itertools import product
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "simulation" / "experiments"))
from run_wait_branch_boundary_v98 import (
    Case, FIXTURE, MODES, PREFIX_INDEX, TEMPLATES, TEMPLATE_DIRECTORY,
    DECELERATIONS, YAW_OFFSETS, ROOT_TICK, BASE_TRANSPORT_TICKS,
    candidate, load_bank, read,
)


def margins():
    fixture = read(FIXTURE)
    case = Case(fixture, MODES)
    files = [TEMPLATE_DIRECTORY / f"{name}.json" for name in TEMPLATES]
    bank = load_bank(files, case.dt, len(case.times) - 1)
    settings = list(product(DECELERATIONS, YAW_OFFSETS))[PREFIX_INDEX]
    shared = candidate(case, bank, *settings)
    # The registered pair has no covering fallback or common action.
    if shared["fallback"] or any(len(group) == 2 for group in shared["cover"].values()):
        raise ValueError("This example requires distinct commands.")
    last = [max(t for (_, t), group in shared["cover"].items() if i in group)
            for i in range(len(MODES))]
    observe = runpy.run_path(str(ROOT / "geometry/experiments/verify_windows_v2.py"))
    histories, _, _ = observe["observation_tokens_scalar"](
        fixture["world"], shared["path"], case.times
    )
    a, b = (histories[m] for m in MODES)
    with_vehicle = next(t for t, (x, y) in enumerate(zip(a, b, strict=True)) if x != y)
    target_only = shared["first_discrimination_tick"]
    for label, split in (("Target", target_only), ("Target and vehicle", with_vehicle)):
        submit = max(ROOT_TICK, split)
        if not shared["prefix_ok"][submit]:
            raise ValueError("Infeasible approach at submission.")
        margin = min(last) - submit - BASE_TRANSPORT_TICKS
        yield label, split * case.dt, submit * case.dt, margin * case.dt


if __name__ == "__main__":
    print("Layout 7654, modes 0 and 3. Times in seconds.")
    print(f"{'Observations':<20} {'Distinct':>8} {'Submit':>8} {'Margin':>8}")
    for label, split, submit, margin in margins():
        print(f"{label:<20} {split:8.1f} {submit:8.1f} {margin:8.1f}")
