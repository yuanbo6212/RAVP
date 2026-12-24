"""Evaluate a branch-only delay boundary using frozen 7654 flight inputs."""
from __future__ import annotations

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np

from run_delay_margin_v98 import (
    BASE_TRANSPORT_TICKS,
    DECELERATIONS,
    RELEASES,
    ROOT,
    ROOT_TICK,
    TEMPLATES,
    YAW_OFFSETS,
    Case,
    candidate,
    candidate_record,
    continuation,
    digest,
    execute,
    process_response,
    read,
    replay,
    write,
)

FIXTURE = ROOT / "results/v90_gazebo_late_7654/v90_late/frozen_fixture_7654.json"
TEMPLATE_DIRECTORY = ROOT / "results/v92_matched_handoff_7654_smoke"
MODES = (0, 3)
PREFIX_INDEX = 1
SEED = 981204
DRAWS = 24


def load_bank(template_files, dt, task_end):
    bank = {}
    for name, file in zip(TEMPLATES, template_files, strict=True):
        data = read(file)
        first = round(data["timestamps_s"][0] / dt)
        last = round(data["timestamps_s"][-1] / dt)
        assert first <= min(RELEASES) and last == task_end
        states = np.asarray(data["states"])
        assert len(states) == last - first + 1
        for tick in RELEASES:
            bank[name, tick] = states[tick-first:]
    return bank


def fixed_action(prefix, bank, case, delay, motion_safe):
    """Optimize a root submission among actions physically feasible in both modes."""
    eligible = [a for a in motion_safe if a[1] >= ROOT_TICK+BASE_TRANSPORT_TICKS+delay]
    weights = case.fixture["world"]["weights"]
    return min(eligible, key=lambda a: (
        -sum(weights[case.modes[i]] for i in prefix["cover"][a]), a[1], a[0]))


def execute_fixed(case, bank, path, mode, action, delay, response):
    waiting = process_response(path[ROOT_TICK:], response, case.dt)
    path = np.vstack((path[:ROOT_TICK], waiting))
    _, activation = action
    anchored = replay(bank[action], path[activation], case.dt)
    path = np.vstack((path[:activation], process_response(anchored, response, case.dt)))
    outcome = case.outcomes(path, all(case.motion(path)))[mode]
    return dict(outcome, action=action, submitted_tick=ROOT_TICK,
                receipt_tick=ROOT_TICK+BASE_TRANSPORT_TICKS+delay)


def panel(rows, arm):
    executions = [row[arm] for row in rows]
    return dict(
        activations=sum(row["action"] is not None for row in executions),
        physical_pass=sum(row["physical"] for row in executions),
        complete=sum(row["complete"] for row in executions),
        both_modes_complete=sum(
            all(row[arm]["complete"] for row in rows if row["draw"] == draw)
            for draw in range(DRAWS)),
        by_mode={mode: sum(row["mode"] == mode and row[arm]["complete"] for row in rows)
                 for mode in MODES},
    )


def run(out):
    case = Case(read(FIXTURE), MODES)
    template_files = [TEMPLATE_DIRECTORY / f"{name}.json" for name in TEMPLATES]
    bank = load_bank(template_files, case.dt, len(case.times)-1)
    brake, yaw = tuple(product(DECELERATIONS, YAW_OFFSETS))[PREFIX_INDEX]
    prefix = candidate(case, bank, brake, yaw)
    assert not prefix["fallback"] and all(len(coverage) < 2 for coverage in prefix["cover"].values())
    assert prefix["first_discrimination_tick"] == 68 and prefix["individual_bound_ticks"] == [13, 11]
    boundary = prefix["B_ticks"]
    assert boundary == 11
    delays = (boundary-1, boundary, boundary+1)

    motion_safe = []
    for action in bank:
        path = continuation(prefix["path"], action, bank, case.dt)
        if all(row["physical"] for row in case.outcomes(path, all(case.motion(path)))):
            motion_safe.append(action)
    fixed_actions = {delay: fixed_action(prefix, bank, case, delay, motion_safe) for delay in delays}
    source = Path(__file__).with_name("run_delay_margin_v98.py")
    write(out / "registration.json", dict(
        schema="v98_branch_only_boundary",
        files_sha256={p.relative_to(ROOT).as_posix(): digest(p)
                      for p in (FIXTURE, *template_files, source, Path(__file__).resolve())},
        modes=MODES, prefix_index=PREFIX_INDEX, root_tick=ROOT_TICK,
        base_transport_ticks=BASE_TRANSPORT_TICKS, dt_s=case.dt,
        forecast=candidate_record(prefix, PREFIX_INDEX),
        fixed_actions=fixed_actions, delay_ticks=delays,
        seed=SEED, draws=DRAWS, phase_ticks=(-.35, .35), acceleration_scale=(.99, 1.01),
    ))

    def evaluate(realized, mode, delay, response):
        return dict(
            wait_then_choose=execute(case, realized, bank, prefix, mode, delay, response),
            fixed_at_root=execute_fixed(realized, bank, prefix["path"], mode,
                                        fixed_actions[delay], delay, response),
        )

    nominal = {delay: {mode: evaluate(case, i, delay, 1.) for i, mode in enumerate(MODES)}
               for delay in delays}
    for delay, outcome in nominal.items():
        waiting = [outcome[mode]["wait_then_choose"] for mode in MODES]
        assert sum(row["complete"] for row in waiting) == (2 if delay <= boundary else 1)
        assert waiting[0]["submitted_tick"] == prefix["first_discrimination_tick"]
        assert sum(outcome[mode]["fixed_at_root"]["complete"] for mode in MODES) == 1
        if delay <= boundary:
            assert waiting[0]["action"][0] != waiting[1]["action"][0]
            assert waiting[0]["submitted_tick"] == waiting[1]["submitted_tick"]
        else:
            assert waiting[1]["action"] is None

    rng = np.random.default_rng(SEED)
    rows = []
    for draw in range(DRAWS):
        phase, response = float(rng.uniform(-.35, .35)), float(rng.uniform(.99, 1.01))
        realized = Case(case.fixture, MODES, phase)
        for delay, (i, mode) in product(delays, enumerate(MODES)):
            rows.append(dict(draw=draw, mode=mode, delay_ticks=delay, actor_phase_ticks=phase,
                             acceleration_scale=response, **evaluate(realized, i, delay, response)))
    write(out / "rollouts.json", dict(registration_sha256=digest(out / "registration.json"), rows=rows))
    arms = ("wait_then_choose", "fixed_at_root")
    summary = {delay: {arm: panel([r for r in rows if r["delay_ticks"] == delay], arm)
                       for arm in arms} for delay in delays}
    write(out / "summary.json", dict(nominal=nominal, perturbed=summary))
    print(summary, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args().out)
