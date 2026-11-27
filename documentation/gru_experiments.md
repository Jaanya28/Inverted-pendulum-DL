# Reproducing the GRU experiments

Read `gru_results.md` for completed results and limitations. Existing raw files and the original Webots world are preserved.

## Setup

From the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

The exact environment of the completed run is recorded in `results/gru/environment.json`.

## Run experiments

```bash
.venv/bin/python run_experiments.py
.venv/bin/python run_streaming.py
.venv/bin/python experiments/audit_dynamics.py
.venv/bin/python experiments/build_report.py
```

The main runner resumes identical saved configurations. It does not overwrite checkpoints with different configurations or datasets. To run a different protocol, use a new output directory in the runner and preserve the old results. Do not tune against the saved test scores; new design decisions motivated by those scores require a new held-out test set.

For one model:

```bash
.venv/bin/python train_gru.py --subset A --output results/gru/manual_A
.venv/bin/python evaluate_gru.py results/gru/manual_A --episodes 4
```

Alternatively pass `--config path/to/config.json` to `train_gru.py`. Checkpoints contain the state dictionary, architecture configuration, feature/target scaling and dataset checksum. `evaluate_gru.load_run` and `evaluate_gru.infer` reload fixed-window estimators. Streaming checkpoints are separate and require carrying the recurrent hidden state, as shown in `run_streaming.py`.

## Core design

The fixed-window estimator predicts current angle and velocity from measurements at or before the window endpoint. The torque column is shifted by one sample within each episode because the controller records a newly computed command beside the state used to compute it. Same-row torque is a separately labeled ablation.

Features A–G are defined in `preprocess.py`. The mask is an additional input identifying missing/stale sensor updates. Constant physical sensor channels are excluded. Neither timestamps, episode IDs nor true state columns enter the network.

Input and output normalization use episodes 1–3 only. Windows never cross episode boundaries. Noise is applied to episode streams before windowing, with identical seeded corruptions across compared models. Targets are never corrupted.

The GRU has one recurrent layer and a small dense output head. Architecture alternatives include LSTM, temporal CNN, a current-sample MLP and a flattened-window MLP. The CNN receives only a past/current window; its within-window convolution padding does not expose future samples outside that window.

Training uses Adam, gradient clipping at norm 1, and validation early stopping. All configurations use standardized validation MSE for checkpoint selection, including Huber-loss training. Hyperparameter comparisons are bounded rather than a complete factorial search. Validation windows use the same common scoring interval as test windows.

The selected A/B configurations both use 50 samples, 32 GRU hidden units, one layer, batch 32, learning rate 0.001, weight decay 0.0001 and MSE. Runs use CPU with two PyTorch threads and deterministic algorithms.

## Fresh simulation suite

```bash
.venv/bin/python simulation/generate_gru_scenarios.py
.venv/bin/python simulation/generate_gru_scenarios.py --webots /path/to/Webots.app/Contents/MacOS/webots
.venv/bin/python evaluate_fresh_simulations.py
```

The generator prepares 21 isolated scenarios: 20 changes to the existing geometry and one corrected upright-rod geometry. It does not edit the original world. Each scenario has its own world, configuration, CSV destination, status and log. The collector refuses to overwrite an existing CSV and records settling failures or trajectories exceeding 1.2 rad as failures. Partial/unstable trajectories are excluded from the complete-episode evaluation and recorded explicitly.

The initial angular velocity scenarios use the Supervisor velocity setter and require validation after the simulator runs. The corrected geometry rotates both visual and collision cylinder poses, leaving IMU frames unchanged. This suite is prepared but has not yet produced successful runs in this environment.

Webots flags follow the [official startup documentation](https://cyberbotics.com/doc/guide/starting-webots). The [R2025a cylinder reference](https://raw.githubusercontent.com/cyberbotics/webots/R2025a/docs/reference/cylinder.md) establishes the geometry convention behind the inertia finding.

## Test coverage

`tests/test_gru_pipeline.py` checks causal, episode-local windows; train-only normalization; torque alignment; unchanged targets under corruption; finite masked inputs; checkpoint reload equivalence for all seven model kinds; and rejection of episode 5 in training/validation. Pytest collection excludes Webots-only controller scripts, which must run inside the simulator.
