# MLP estimator baseline

This feedforward baseline estimates the fixed-pivot pendulum's angle and angular velocity from the current sensor sample and aligned torque. Its package contains `model.py`, `train.py`, and saved runs under `results/`.

## Run

From the repository root

```bash
python3 -m models.mlp.train
```

The default creates a new timestamped run under `models/mlp/results/`. Direct execution with `python3 models/mlp/train.py` also works. Specify a new output directory to name a run

```bash
python3 -m models.mlp.train \
  --output-dir models/mlp/results/my_run \
  --hidden-size 64 \
  --epochs 100 \
  --patience 15 \
  --batch-size 256 \
  --learning-rate 0.001 \
  --seed 42
```

The MLP reuses the existing `SequenceEstimator(kind="mlp")` implementation in `gru_model.py`. Training, data validation, normalization and evaluation share the implementations in `models/training.py` and `models/inference.py` with the LSTM package.

## Noise trained run

The additional run in `results/noise_augmented_seed42/` uses Gaussian acceleration noise with SD 0.15 m/s² on X/Y and gyro noise with SD 0.03 rad/s on Z. Noise is resampled each epoch on training episodes 1–3, with consistent values on overlapping rows. Targets, previous torque, training-only normalization and clean validation episode 4 are preserved. The run completed 100 epochs and selected epoch 99. The clean baseline remains separately available.

```bash
python3 -m models.mlp.train --noise-augmentation --output-dir models/mlp/results/my_noisy_run
```

`--acc-noise-std`, `--gyro-noise-std` and `--noise-seed` control augmentation. The [noise-training comparison](../../results/model_comparison/noise_training_seed42/README.md) records clean/noisy test errors and comparison with both EKFs.

## Architecture and data

| Setting | Value |
| --- | --- |
| Features | `acc_x`, `acc_y`, `gyro_z`, `interval_torque` |
| Network | Linear 4 to 64, ReLU, linear 64 to 2 |
| Trainable parameters | 450 |
| Outputs | Angle in rad, angular velocity in rad/s |
| Training episodes | 1, 2, 3 |
| Validation episode | 4 |
| Testing episode | 5 |
| Evaluated windows | 8,851 training, 2,950 validation, 2,951 test |

The input interface accepts the same normalized `(batch, 50, 4)` tensors as the LSTM. The dense network reads the final sample of each window. The preceding samples establish common target timestamps for the comparison. This is the current-sample MLP baseline already defined by the repository's estimator factory. The saved LSTM processes all 50 samples.

Input normalization uses the preprocessing statistics fitted on episodes 1–3. The two reference-state columns supply targets. The shared loader verifies the artifact hashes, explicit feature order, normalized values, episode boundaries and endpoint target alignment.

Training uses Adam with learning rate 0.001, weight decay 0.00001, batch size 256, gradient clipping at norm 1, and a maximum of 100 epochs. The loss gives equal weight to squared errors divided by each target's training population variance. Training target means and scales are fixed buffers in the model, whose public output uses physical units.

Validation loss selects the checkpoint with an improvement threshold of 0.000001 and patience of 15 epochs. Final test evaluation follows checkpoint selection. The initial run uses seed 42, two CPU threads and deterministic PyTorch operations.

## First completed run

The initial result is in `results/baseline_seed42/`. The run completed 100 epochs and selected epoch 100. Validation loss was still improving at the training limit. This records an initial baseline with the declared training budget.

| Split | Angle RMSE (rad) | Angular velocity RMSE (rad/s) | Angle MAE (rad) | Angular velocity MAE (rad/s) |
| --- | ---: | ---: | ---: | ---: |
| Training | 0.012409477 | 0.002853753 | 0.008317891 | 0.002212647 |
| Validation | 0.012376418 | 0.002879542 | 0.008307772 | 0.002237650 |
| Testing | 0.011962485 | 0.002876399 | 0.007964382 | 0.002221283 |

The single-window CPU forward pass measured approximately 0.0132 ms over 200 repetitions after warm-up. This timing covers model evaluation on an already normalized tensor. Data loading, normalization and controller execution are separate costs, and runtime varies with system load.

The saved LSTM and MLP runs use identical prepared datasets and test endpoints, covering episode 5 from 0.50 to 30.00 s. The following scores come from the saved baseline metrics.

| Estimator | Angle RMSE (rad) | Angular velocity RMSE (rad/s) |
| --- | ---: | ---: |
| MLP, current sample | 0.011962485 | 0.002876399 |
| LSTM, 50 samples | 0.000493434 | 0.000867637 |
| Saved EKF, original torque timing | 0.001490541 | 0.000202097 |

The EKF figures use the prior prediction CSV from commit `d9d1002`. Its accelerometer correction uses the original torque timing. The learned models use `interval_torque`. This preserves the earlier baseline's comparison conditions. Its preprocessing and provenance are documented alongside the LSTM results. [LSTM baseline documentation](../lstm/README.md)

The [current MLP, LSTM and EKF comparison](../../results/model_comparison/current_baselines/README.md) evaluates the saved neural checkpoints against the current EKF implementation with synchronized previous-command inputs. It uses common episode-5 timestamps from 2.05 s and includes repeated sensor perturbations, signed bias and drift tests. Use that report for the current EKF ranking.

The broader GRU experiment collection uses its own feature subsets, augmentation settings and scoring interval. This MLP run follows the prepared-data protocol used by the dedicated LSTM package. Model capacity and input history also differ between these baselines.

## Outputs

Each completed run contains the following files.

| File | Contents |
| --- | --- |
| `model.pt` | Best weights, model identity, architecture, target scaling, input normalization and provenance |
| `history.csv` | Training and validation loss per epoch |
| `metrics.csv` | Physical-unit RMSE and MAE per split |
| `predictions.csv` | Per-endpoint estimates, targets, errors and optional EKF predictions |
| `learning_curve.png` | Training and validation loss curves |
| `test_predictions.png` | Test trajectories and errors |
| `run.json` | Configuration, selected epoch, timing, metrics and dataset/source/artifact hashes |

The completed run includes the same legacy EKF predictions as the dedicated LSTM baseline. It was invoked with

```bash
python3 -m models.mlp.train \
  --output-dir models/mlp/results/baseline_seed42 \
  --ekf-predictions results/temp/ekf_d9d1002_original_timing.csv \
  --ekf-label "EKF saved (original torque timing)"
```

The LSTM documentation shows how to extract that CSV from the saved commit. Future runs can supply another EKF CSV through `--ekf-predictions`. Matching requires unique episode/time pairs, complete endpoint coverage and agreeing reference targets.

## Inference

From the repository root

```python
from pathlib import Path
import numpy as np
from models.mlp import load_estimator, predict_windows

model, checkpoint = load_estimator(
    Path("models/mlp/results/baseline_seed42/model.pt")
)
with np.load("dataset/processed/test.npz", allow_pickle=False) as data:
    estimates = predict_windows(model, data["X"])
```

The output columns are angle and angular velocity in physical units. For physical-unit input windows, normalize them using the saved feature ordering and training statistics

```python
from models.mlp import normalize_windows

normalized = normalize_windows(physical_windows, checkpoint["normalization"])
estimates = predict_windows(model, normalized)
```

## Scope and checks

This run uses the five preliminary fixed-pivot simulation episodes. The angular-velocity reference equals `gyro_z` exactly, so a direct gyro copy has zero velocity RMSE on these recordings. Generalization to different physical parameters, noisy sensors and cart-pole states requires additional datasets and evaluation.

The model tests cover dependence on the final sample, batch independence, checkpoint/model-family validation, validation-only checkpoint selection, training-only target statistics and legacy LSTM checkpoint compatibility. Existing LSTM and preprocessing regressions also exercise the shared training pipeline.

```bash
python3 -m unittest discover -s tests -p 'test_mlp.py' -v
python3 -m unittest discover -s tests -p 'test_lstm.py' -v
python3 -m unittest discover -s tests -p 'test_preprocessing.py' -v
```
