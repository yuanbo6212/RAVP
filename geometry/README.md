# Held-out geometric tracking benchmark

This component runs the four planners compared in Table 1. It contains 16 synthetic layouts with six joint target and occluder motion combinations per layout and the frozen inputs at 0.8 s. Each planner has 24 candidate evaluations, a 100 ms computation reservation and 200 ms of command transport. The first command runs no earlier than 1.1 s.

## Setup

Use Python 3.12 with the NumPy and SciPy versions in `requirements.txt`. The archived runs used Linux on an AMD Ryzen 9 9950X. The tested reference environment is Ubuntu 24.04, Python 3.12.3, NumPy 1.26.4, SciPy 1.11.4, and g++ 13.3.0. Timed runs use Linux CPU affinity. Install g++ to compile the BPOD-style scoring kernel for fresh runs.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

## Verify archived flights and replay observation groups

The commands in this section require the recorded flights, available from the corresponding author on request. Place the original benchmark subdirectories in `results/`, preserving the registered paths. For new simulations, proceed directly to [Run the planners](#run-the-planners).

```sh
python run_geometry.py verify
python replay_banks.py --geometry . --registry v92_native_holdout_registration.json --output banks.json
```

The verifier checks the frozen source and anchor hashes, reads and validates each archived flight, and recomputes the table and layout-paired 95% intervals. It uses the planning times from those flights. The second command reconstructs the observation partitions and coverage matrices in Table 4 with submission and activation held fixed. To explore a single bank without the flight archive, run [the example](../examples/decision_value.py).

| Method | Completed | First planning P95 (ms) | All planning P95 (ms) |
| --- | ---: | ---: | ---: |
| RAVP | 85/96 | 91.90 | 77.33 |
| Dense Q24 | 52/96 | 80.34 | 73.57 |
| BPOD-style J1 | 44/96 | 82.77 | 77.64 |
| BPOD-style J2 | 50/96 | 82.39 | 77.67 |

## Run the planners

```sh
python run_geometry.py smoke --out geometry-smoke
python run_geometry.py full --out geometry-full
```

The smoke command runs all four methods on one common frozen start. It validates the recorded controls, timing, clearance, observation processing, and first-request match. The full command runs all 96 starts for each method and writes the new summary to `geometry-full/bpod/summary.json`.

The runner selects up to six allowed logical CPU IDs, preferring separate physical cores. You can supply two, four, or six allowed IDs with `--cores`. Use an idle machine for timing comparisons. Wall time determines whether a command meets its submission gate and when it can begin. Fresh execution can therefore change both planning times and completion counts.

## Files

- `v92_native_holdout_registration.json` defines the layout roster and task parameters.
- `results/v92_native_holdout_complete/` holds the frozen start manifest and its 96 starting states.
- `results/v92_native_holdout_pairs/` and `results/v95_bpod_q24/` contain run registrations. The optional archive adds the per-flight ledgers, trajectories and summaries.
- `v76_structural_panel/` contains the separate development fixture for checking the compiled detector.
- `experiments/run_native_holdout_pairs_v92.py` and `experiments/run_bpod_holdout_v95.py` are the original experiment entry points. The helper delegates to these runners and their replay checks.
