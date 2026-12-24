# RAVP simulation reproduction

The fixed-library experiments reproduce the transport-delay analysis with the submitted scenario and continuation libraries. The Gazebo entry points run the online window planner, its fixed-continuation control, Dense Q24 and the adapted UAST checkpoint on the common RGB-D collector. The frozen input files and copied source files retain their SHA-256 hashes.

## Fixed-library theory

Use Python 3.11 or 3.12 and install the NumPy version in requirements.txt. Run all commands from this simulation directory. The following short experiment evaluates a shared segment that requires two different continuations after the observation separates the modes.

~~~sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python experiments/run_wait_branch_boundary_v98.py --out runs/wait_boundary
~~~

The fixed-library boundary is 1.1 seconds of added transport in the nominal two-mode case. At 1.2 seconds one mode can no longer activate a continuation. The short run also reports matched perturbation results. Windows PowerShell users can activate with .venv/Scripts/Activate.ps1.

To regenerate the fixed-library segment-selection results and all strict ranking reversals, use fresh output paths.

~~~sh
python experiments/run_delay_margin_v98.py register --out runs/delay_margin
python experiments/run_delay_margin_v98.py forecast --out runs/delay_margin
python experiments/run_delay_margin_v98.py evaluate --out runs/delay_margin
python experiments/summarize_delay_margin_v98.py --in runs/delay_margin

python experiments/run_delay_reversal_v98.py register --source runs/delay_margin --out runs/rank_reversals
python experiments/run_delay_reversal_v98.py run --source runs/delay_margin --out runs/rank_reversals
~~~

The main panel uses four fixed-library contexts, two modes in each context and 24 paired perturbation draws per delay. The nominal witness in layout 7655 has the same first distinguishing observation at 7.0 seconds for both selected segments, with added-delay margins of 2.0 and 2.7 seconds. The reversal runner evaluates the 33 registered segment pairs. Compare task outcomes and tick counts across machines. Wall-clock measurements and hashes of newly generated forecasts vary with execution.

The executable margin specialization treats two scenarios, a fixed 200 ms base transport, and a shared segment followed by one buffered command. It implements the two-scenario reduction of the manuscript's history-tree recursion. The input files contain the frozen continuation templates used by these experiments.

## Gazebo closed-loop runs

Use Linux with a working Gazebo Harmonic headless Ogre2 renderer and its Python bindings. The tested installation used Ubuntu 24.04, Gazebo Sim 8.15.0, Python 3.12.3, gz-msgs10 10.4.0 and gz-transport13 13.6.0. Follow the [Gazebo Harmonic binary installation guide](https://gazebosim.org/docs/harmonic/install_ubuntu/) to configure the Ubuntu package repository. The Python environment must be able to import the system Gazebo bindings. A virtual environment created with --system-site-packages keeps them available.

~~~sh
sudo apt install gz-harmonic python3-gz-msgs10 python3-gz-transport13 python3-venv
python3 -m venv --system-site-packages .venv-gazebo
. .venv-gazebo/bin/activate
python -m pip install -r requirements.txt
python -c 'from gz.msgs10.twist_pb2 import Twist; from gz.transport13 import Node'
gz sim --version
~~~

The environment starts a simulated quadrotor at a fixed height and scores delivered color-marker RGB-D observations. A 100 ms compute reservation, 200 ms command transport and 100 ms execution grid are used by these common-interface methods. The operating system and rendering load affect observed scheduling and wall-clock planning times.

Run one synthetic development case and score its trace. The output path for a flight must not already exist.

~~~sh
export PYTHONPATH=.:experiments
python experiments/run_gazebo_main_v93.py \
  --registration results/v93_gazebo_main/registration.json \
  --case mixed_development_93000 --arm window_online --output runs/gazebo/demo_window
python audit_run.py --registration results/v93_gazebo_main/registration.json \
  --run runs/gazebo/demo_window
~~~

To run the eight synthetic scored cases with three planners, use the frozen scored case list.

~~~sh
registration=results/v93_gazebo_main/registration.json
for case in $(python -c 'import json; print(*json.load(open("results/v93_gazebo_main/registration.json"))["scored_cases"])'); do
  for arm in window_online fixed_suffix_q24 dense_q24; do
    out="runs/gazebo/synthetic/$case/$arm"
    mkdir -p "$(dirname "$out")"
    python experiments/run_gazebo_main_v93.py --registration "$registration" \
      --case "$case" --arm "$arm" --output "$out"
    python audit_run.py --registration "$registration" --run "$out" > "$out/audit.json"
  done
done
~~~

The audit confirms matching registry and world hashes, observation delivery order, command timing, tracking outcomes, actor replay and the measured motion envelope. Exit status 2 identifies an actor route outside the fixed tolerance. A flight can pass the audit and fail the tracking task. The independent audit consumes delivered frame records, 50 Hz truth and execution logs. Gazebo's raw RGB-D arrays are retained by the collector for inspection.

## Public six-wall scene

The two recorded source command logs and the six wall models come from the public release by [Masnavi et al.](https://doi.org/10.1109/LRA.2022.3190087). The exporter downloads pinned assets from [the source repository](https://github.com/Houman-HM/cem_batch_projection_vis_planner/tree/0dcd2635af7c376c8082958d6b985a4f292bff55). It can also consume a local copy of the source package through its --source-root argument.

~~~sh
python experiments/public_masnavi_assets.py --output runs/masnavi/assets.json
python experiments/register_gazebo_public_six_wall.py \
  --assets runs/masnavi/assets.json --output runs/masnavi/registration.json
sha256sum runs/masnavi/registration.json

python experiments/run_gazebo_main_v93.py --registration runs/masnavi/registration.json \
  --case masnavi_target_vel_05_01 --arm window_online --output runs/gazebo/masnavi_demo_window
python audit_run.py --registration runs/masnavi/registration.json \
  --run runs/gazebo/masnavi_demo_window
~~~

The expected registration SHA-256 is 39479b9fa0cbc06af608fe41a192f4b2b4959821361ec34ebb013ef3ec6105be. The registration records the pinned commit and asset digests, exact wall poses and dimensions, eight 14-second clip intervals and the common initial states. Use that registration's scored_cases to run the full three-arm loop above. Cross-method timing is most interpretable when all arms run under the same CPU and simulator load.

## Adapted UAST

Install the optional CPU model dependencies with requirements-uast.txt in the Gazebo environment and make OpenCV available through Ubuntu's python3-opencv package. The pinned UAST author tree is expected at third_party/UAST/UAST, with the checkpoint at third_party/UAST/UAST/saved/UAST_track/epoch50.pth. See the accompanying author-source and weight provenance. The expected weights SHA-256 is bb8a6a431bebdaea2781ee1b70ca9cfb40537caa654ca3c87ccf202e51d1703b.

~~~sh
# Fetch the optional checkpoint from the authors at the pinned commit.
python fetch_uast.py
sudo apt install python3-opencv
python -m pip install -r requirements-uast.txt
export PYTHONPATH=.:experiments
export UAST_AUTHOR_COMMIT=1fcf5e0d34fc2cb2a0b7cf66d83374f39adb61bf
python -m experiments.run_gazebo_uast_v93 --author-root third_party/UAST/UAST \
  --registration results/v93_gazebo_main/registration.json --case mixed_development_93000 \
  --output runs/gazebo/demo_uast
python audit_run.py --registration results/v93_gazebo_main/registration.json \
  --run runs/gazebo/demo_uast
~~~

The adapter runs the checkpoint, trained trajectory scoring and decoding on CPU. The archived benchmark used PyTorch 2.4.1+cpu. This release uses the patched PyTorch 2.6.0+cpu requirements for the checkpoint loader. It obtains the target mask from the common marker front end and uses the same planar command executor as the other common-interface arms.

This component covers fixed-library theory experiments and the common-interface online Gazebo comparison. The [joint-synthesis component](../synthesis/README.md) reproduces the 96-task geometric study. The native ROS-based Elastic Tracker and Eva-Tracker comparisons use separate runtime environments. The recorded flight logs are available on request.
