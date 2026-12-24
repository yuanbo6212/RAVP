# Shared-view synthesis and observation-group coverage

This component reproduces the matched synthesis ablation and the observation-group coverage check in Section 6.4 and Table 5. The repository includes 96 synthetic starts, per-start input digests and the deterministic candidate replay code. The layouts and actors are synthetic.

## Install

Use Python 3.12, NumPy 1.26.4, and SciPy 1.11.4. Fresh closed-loop runs require Linux CPU affinity. No external simulator or compiler is needed.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the archived results

This verification and the `coverage` command use the original 192 recorded flights, available from the corresponding author on request. Restore the original `archive/joint_panel/` directory for those commands. New runs use only the included inputs.

```sh
python run_synthesis.py verify
```

The command checks the frozen code and inputs, replays every archived flight and recalculates Table 5 with paired layout resampling. It then reconstructs the original feasible linear programs and evaluates both continuation libraries and both scoring rules.

| Metric | Shared-view constraints omitted | Joint synthesis |
| --- | ---: | ---: |
| Tasks completed | 58/96 | 74/96 |
| Continuation banks generated | 0/96 | 69/96 |
| Observation-conditioned continuations executed | 0/96 | 40/96 |
| Geometrically feasible linear-program solutions | 109 | 69 |
| Feasible solutions passing group coverage | 0/109 | 69/69 |
| Feasible solutions passing the six-history rule | 0/109 | 69/69 |

The paired completion difference is +16.67 percentage points, with a 95% interval of [8.33, 26.04].

## Run the synthesis experiment

```sh
python run_synthesis.py smoke --out synthesis-smoke
python run_synthesis.py full --out synthesis-full
# Optional, with the original archive
python run_synthesis.py coverage --out coverage-recheck
```

The smoke command executes both planners from two common starts. The full command executes both planners on every start. The coverage command reconstructs the archived candidates and saves their detailed checks. Each command writes to a new output directory.

The runner selects up to eight logical CPU IDs, preferring separate physical cores. Supply two, four, six, or eight allowed IDs with `--cores` to control placement. In fresh flights, measured construction and certification times affect which command is issued and when it begins.

## Inputs and outputs

- `v92_native_holdout_registration.json` defines the layouts and task protocol.
- `inputs/anchors/` contains the exact 96 starting records. `inputs/reference/` pins the first-request state shared by both arms.
- `archive/joint_panel/` contains the registration for the ablation. `archive/coverage/` contains the aggregate coverage summary.
- `experiments/run_prefix_joint_v97.py` and `experiments/replay_group_coverage_v99.py` are the frozen experiment entry points.
