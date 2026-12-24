<div align="center">

# RAVP

**The decision value of observations in deadline-constrained active UAV tracking**

Bo Yuan · Yaoru Sun · Chenglong Xu · Xun Yang · Xuejie Yang  
Tongji University

[Quick start](#quick-start) · [Method](#method) · [Reproduction guide](#reproduction-guide) · [Results](#results) · [Citation](#citation)

</div>

When a target disappears behind a building, the camera may see a passing vehicle before it sees the target again. **When does that observation change where the UAV should fly?**

Recoverability-Aware Viewpoint Planning (RAVP) couples the flight path used to gather evidence with the paths that can still reach a confirmation window. Each command takes time to arrive. The UAV continues along the shared approach until the new command takes effect.

## Quick start

The first example uses only the Python standard library. It reads the seven-row completion matrix from Figure 2, represented directly in [the example](examples/decision_value.py), and searches for the smallest set of continuations that covers all six modes.

```bash
git clone https://github.com/yuanbo6212/RAVP.git
cd RAVP
python -m venv .venv
source .venv/bin/activate
python verify_release.py
python examples/decision_value.py
```

Use Python 3.11 or 3.12. In Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

| Observations available at submission | Groups | Modes covered | Gain over a fixed choice |
|:---|---:|---:|---:|
| Fixed choice | 1 | 2/6 | 0 pp |
| Full history through 6.7 s | 2 | 2/6 | 0 pp |
| Target through 6.8 s | 4 | **6/6** | **66.67 pp** |
| Full history through 6.8 s | 6 | **6/6** | **66.67 pp** |

Rows **1, 4 and 6** suffice. Separating the last two ambiguous pairs leaves the choice of a successful row unchanged.

The second example uses the stored approach and continuation templates for layout 7654. It computes visibility, finds the first distinguishable observations and checks all 36 continuation and activation combinations.

```bash
python -m pip install -r simulation/requirements.txt
python examples/delay_margin.py
```

| Observation channel | First distinction | Earliest submission | Nominal extra delay |
|:---|---:|---:|---:|
| Target | 6.8 s | 6.8 s | 1.1 s |
| Target and vehicle | 1.6 s | 5.3 s | **2.6 s** |

This case has two joint motions. Each vehicle direction identifies a different target route. The command can be submitted at 5.3 s, the first permitted time. The earlier evidence therefore buys 1.5 s of delivery time. In the six-mode example, either direction is compatible with all three target routes.

## Method

```mermaid
flowchart LR
    A["Shared approach"] --> B["Delivered observations"]
    B --> C["Group compatible motions"]
    C --> D{"One feasible continuation per group?"}
    D -->|Yes| E["Submit and buffer"]
    D -->|No| F["Wait if feasible or use fallback"]
    F --> B
    E --> G["Activate from the reached state"]
    G --> H["Check confirmation deadlines"]
```

At a fixed submission time, the decision value is the difference between the best completion probability attainable with the observations and the best probability attainable with one fixed command. If an action is optimal for every observation group, the difference is zero.

For a shared approach with one buffered command, the delay margin measures how much additional transport time still permits completion in every considered mode. The [fixed-library solver](simulation/experiments/run_delay_margin_v98.py) evaluates the two-mode case. The [online Gazebo planner](simulation/experiments/gazebo_online_windows_v93.py) groups predicted motions and selects a continuation from delivered RGB-D measurements.

## Reproduction guide

| Question | Entry point | Environment |
|:---|:---|:---|
| Which observations change coverage? | [Six-mode example](examples/decision_value.py) · [Full archive replay](geometry/replay_banks.py) | Python · original logs for full replay |
| How much time does earlier evidence buy? | [Delay example](examples/delay_margin.py) · [Perturbation and ranking studies](simulation/README.md#fixed-library-theory) | Python + NumPy |
| How do the four geometric planners compare? | [Geometric tracking](geometry/README.md) | Linux · Python 3.12 · C++17 |
| What changes when the shared view is constrained? | [Joint synthesis](synthesis/README.md) | Linux · Python 3.12 · SciPy |
| How does the planner execute in closed loop? | [Gazebo setup](simulation/README.md#gazebo-closed-loop-runs) · [Six-wall map](simulation/README.md#public-six-wall-scene) | Ubuntu 24.04 · Gazebo Harmonic |

Run each component from its own directory. The source snapshots retain their original filenames because the experiment registrations check the files by digest. Use a fresh output directory for each run. Timing results depend on processor load and the command scheduler.

### Results

The geometric comparison uses the same 96 starts for every method. Each layout combines three target motions with two occluder directions. A task requires timely confirmation after every loss, terminal tracking, and compliance with the flight constraints.

| Planner | Tasks completed | Detection rate | All-call planning P95 |
|:---|---:|---:|---:|
| **RAVP** | **85/96** | **87.16%** | 77.33 ms |
| Dense Q24 | 52/96 | 86.94% | 73.57 ms |
| BPOD-style J2 | 50/96 | 87.00% | 77.67 ms |
| BPOD-style J1 | 44/96 | 86.95% | 77.64 ms |

RAVP and Dense Q24 differed by 21 detections across 9,600 samples per planner. Over the final two ticks, they recorded 171 and 110 detections respectively. The timing of these observations determined whether a second detection arrived before the deadline.

In the separate public-map comparison, the online window planner and its fixed-continuation control completed the same six of 16 clips.

## Code, data and weights

- RAVP uses geometric prediction and trajectory optimization. It requires no trained weights.
- Synthetic initial states, scenario definitions and fixed continuation templates are included. The underlying flight logs and research data are available from the corresponding author on request.
- The optional [UAST adapter](simulation/README.md#adapted-uast) uses the authors' checkpoint. The downloader checks the pinned SHA-256 digest. See [provenance and license notices](simulation/third_party/UAST/PROVENANCE.md).
- The [six-wall exporter](simulation/experiments/public_masnavi_assets.py) reconstructs inputs from a pinned public source. Native Elastic Tracker and Eva-Tracker runs use their respective external environments.

## Citation

If you use this implementation, please cite the manuscript and identify the repository revision. [Citation metadata](CITATION.cff) is available for reference managers.

```bibtex
@unpublished{yuan_ravp,
  title  = {The decision value of observations in deadline-constrained active {UAV} tracking},
  author = {Yuan, Bo and Sun, Yaoru and Xu, Chenglong and Yang, Xun and Yang, Xuejie},
  note   = {Research manuscript},
  url    = {https://github.com/yuanbo6212/RAVP}
}
```

## Acknowledgments

This research was sponsored by the China National Scientific Seafloor Observatory (2017-000030-73-01-002437).
