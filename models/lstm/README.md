# LSTM estimator baseline

This baseline estimates angle and angular velocity from the existing fixed-pivot pendulum recordings. It uses the prepared 50-sample sequences. The adaptive-selector proposal also requires cart position and velocity, which require additional data.

The model folder contains `model.py` for architecture and inference, `train.py` for training and evaluation, and `results/` for saved runs.

Training, data checks and evaluation are shared with the MLP through `models/training.py`. Batched inference and input normalization use `models/inference.py`.

## Run training

Install the project dependencies and run from the repository root

```bash
python3 -m pip install -r requirements.txt
python3 -m models.lstm.train
```

The default command creates a new timestamped directory under `models/lstm/results/`. Direct execution with `python3 models/lstm/train.py` is also supported. An explicit run can be created with

```bash
python3 -m models.lstm.train \
  --output-dir models/lstm/results/my_lstm_run \
  --hidden-size 64 \
  --num-layers 1 \
  --epochs 100 \
  --patience 15 \
  --batch-size 256 \
  --learning-rate 0.001 \
  --seed 42 \
  --threads 2
```

The output directory must be new. Each run keeps its own weights and results. Default data paths resolve relative to the repository. `--data-dir` can point to another complete export from `scripts/preprocessing.py` with the same signal schema and episode split.

## Architecture and input contract

| Component | Initial baseline |
| --- | --- |
| Inputs | `acc_x`, `acc_y`, `gyro_z`, `interval_torque` |
| Window | 50 samples, including the current sample |
| Input tensor | `(batch, 50, 4)` |
| Recurrent layer | One unidirectional LSTM, 64 hidden units |
| Readout | Linear layer from the final recurrent output to two values |
| Output order | `true_theta`, `true_omega` |
| Output units | rad, rad/s |
| Trainable parameters | 18,050 |

The LSTM processes each sequence in chronological order. Hidden and cell states start from zero for every window. Independent windows can be shuffled during training, while the time order inside each window stays fixed. Predictions depend only on the 50 sensor/input samples ending at the target time.

The model uses the preprocessing normalization parameters fitted on episodes 1–3. Prepared `X` arrays already contain the normalized features. The model's input construction uses an explicit four-feature list. Reference states are separate training targets and evaluation labels. Episode identifiers and timestamps supply alignment metadata.

Before training, the loader verifies the preprocessing artifact hashes and checks each split against its physical-unit CSV. It verifies feature and target ordering, finite values, episode membership, every window boundary, target timestamps, target values, and the normalized feature values.

## Training and checkpoint selection

| Setting | Value |
| --- | --- |
| Training episodes | 1, 2, 3, comprising 8,851 windows |
| Validation episode | 4, comprising 2,950 windows |
| Test episode | 5, comprising 2,951 windows |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Weight decay | 0.00001 |
| Batch size | 256 |
| Maximum epochs | 100 |
| Early-stopping patience | 15 epochs |
| Minimum validation-loss improvement | 0.000001 |
| Gradient clipping | Global gradient norm at 1.0 |
| Execution | CPU with two PyTorch threads |

Training minimizes the average squared error divided by each target's training population variance. This gives the two output states equal weight relative to their training variation. Target means and scales use the 8,851 training endpoints exclusively. Constant training targets receive a scale of one. Fixed target-normalization buffers inside the model convert the readout into physical units, and the saved predictions use those physical units.

The training loop saves a checkpoint whenever validation loss improves by the stated minimum. Early stopping counts epochs since the last accepted improvement. Final evaluation reloads this checkpoint. The test split enters evaluation after checkpoint selection. It contributes to the final score and plots.

The run seeds Python, NumPy, PyTorch, and the training DataLoader, and enables deterministic PyTorch algorithms. Exact reproduction depends on the recorded software, platform, and execution settings. The completed run uses Python 3.12.4, PyTorch 2.10.0, NumPy 2.3.5, and pandas 3.0.2.

## First completed run

Artifacts are saved under `models/lstm/results/baseline_seed42/`. Validation selected epoch 82. Training stopped at epoch 97. The test support is episode 5 from 0.50 to 30.00 s, comprising 2,951 window endpoints.

| Split | Angle RMSE (rad) | Angular velocity RMSE (rad/s) | Angle MAE (rad) | Angular velocity MAE (rad/s) |
| --- | ---: | ---: | ---: | ---: |
| Training | 0.000455192 | 0.000917161 | 0.000354954 | 0.000708961 |
| Validation | 0.000422787 | 0.000913619 | 0.000335559 | 0.000717374 |
| Testing | 0.000493434 | 0.000867637 | 0.000363441 | 0.000668295 |

The checkpoint has 18,050 trainable parameters. The first run measured approximately 0.316 ms for a single-window CPU forward pass after warm-up. This timing covers recomputing the complete 50-sample window from already normalized inputs. File loading, normalization, window assembly and controller execution are separate costs. Runtime measurements vary with system load.

## Noise trained run

An additional LSTM trained with Gaussian sensor noise is saved in `results/noise_augmented_seed42/`. It selected epoch 36 and stopped at epoch 51. The noise standard deviations are 0.15 m/s² for acceleration X/Y and 0.03 rad/s for gyro Z, with fresh, overlapping-row-consistent noise each epoch. Episodes 1–3 supply training inputs, while targets, torque, normalization and clean episode-4 validation are preserved. The original clean-trained checkpoint remains available.

```bash
python3 -m models.lstm.train --noise-augmentation --output-dir models/lstm/results/my_noisy_run
```

The [noise-training comparison](../../results/model_comparison/noise_training_seed42/README.md) records the new model's accuracy on clean and corrupted inputs against the clean-trained LSTM, both MLPs and both EKFs. `--acc-noise-std`, `--gyro-noise-std` and `--noise-seed` control augmentation.

## EKF comparison

The trainer accepts an optional physical-unit EKF prediction CSV

```bash
python3 -m models.lstm.train \
  --output-dir models/lstm/results/comparison_run \
  --ekf-predictions /path/to/ekf_results.csv \
  --ekf-label "EKF run description"
```

The required columns are `episode_id`, `timestamp`, `theta_est`, `omega_est`, `true_theta`, and `true_omega`. Extra columns are allowed. The evaluator matches by episode and timestamp rounded to five decimal places, consistent with the source logger. It requires unique keys, complete endpoint coverage, finite values, and matching reference targets. A reference-target tolerance of 5e-9 accommodates the saved CSV precision.

The first run uses the existing EKF predictions from commit `d9d1002`, file `results/final_handoff/ekf_results.csv`. To extract that exact reference locally

```python
from pathlib import Path
import subprocess

destination = Path("results/temp/ekf_d9d1002_original_timing.csv")
destination.parent.mkdir(parents=True, exist_ok=True)
content = subprocess.run(
    ["git", "show", "d9d1002:results/final_handoff/ekf_results.csv"],
    check=True,
    capture_output=True,
).stdout
destination.write_bytes(content)
```

The completed baseline was generated with

```bash
python3 -m models.lstm.train \
  --output-dir models/lstm/results/baseline_seed42 \
  --ekf-predictions results/temp/ekf_d9d1002_original_timing.csv \
  --ekf-label "EKF saved (original torque timing)"
```

Use a new output directory to repeat this command. The run records the reference file's SHA-256 digest and label. Predictions from both models appear together in `predictions.csv`.

| Model on the same episode-5 endpoints | Angle RMSE (rad) | Angular velocity RMSE (rad/s) | Angle MAE (rad) | Angular velocity MAE (rad/s) |
| --- | ---: | ---: | ---: | ---: |
| LSTM | 0.000493434 | 0.000867637 | 0.000363441 | 0.000668295 |
| Saved EKF with original torque timing | 0.001490541 | 0.000202097 | 0.001280482 | 0.000149839 |

These historical scores use the same reference targets and timestamps. The saved EKF applies the current logged torque in its accelerometer correction. The LSTM uses `interval_torque`, the command applied during the interval ending at the measurement. The EKF's model and tuning come from the saved branch. [Preprocessing documentation](../../documentation/preprocessing.md)

The [current MLP, LSTM and EKF comparison](../../results/model_comparison/current_baselines/README.md) uses the current EKF implementation with synchronized previous-command inputs, common episode-5 timestamps from 2.05 s and repeated sensor perturbations. Use that report for the current EKF ranking.

The earlier EKF aggregate scores covered all five full episodes, including the initial 49 samples of each run. The table here restricts evaluation to episode 5 at the LSTM's endpoints.

## Saved artifacts

| File | Contents |
| --- | --- |
| `model.pt` | Best weights, architecture, input normalization, target-normalization buffers, training configuration and provenance |
| `history.csv` | Per-epoch training and validation losses with elapsed times |
| `metrics.csv` | Physical-unit RMSE and MAE for each split and available estimator |
| `predictions.csv` | Episode/time metadata, predictions, reference targets, pointwise errors and optional EKF estimates |
| `learning_curve.png` | Training and validation loss over epochs |
| `test_predictions.png` | Test trajectories and errors, with optional supplied EKF predictions |
| `run.json` | Run status, settings, dataset/code hashes, selected epoch, metrics, software versions and artifact hashes |

The best checkpoint and history are written during training. Model and summary writes use temporary files and atomic replacement. A failed run retains its checkpoint and records a failed status. A completed run records hashes for every deliverable. Each run has an exclusive new output directory, preventing concurrent runs from replacing each other's files.

## Load the trained estimator

From the repository root, prepared sequences can be scored with

```python
from pathlib import Path
import numpy as np
from models.lstm import load_estimator, predict_windows

model, checkpoint = load_estimator(
    Path("models/lstm/results/baseline_seed42/model.pt")
)
with np.load("dataset/processed/test.npz", allow_pickle=False) as data:
    estimated_states = predict_windows(model, data["X"])
```

`estimated_states` has shape `(2951, 2)` and contains angle in radians and angular velocity in rad/s. The loader restores a CPU model using `weights_only=True`.

For physical-unit windows, arrange the features in `checkpoint["feature_names"]` order and apply the saved normalization

```python
from models.lstm import normalize_windows

# physical_windows has shape (batch, 50, 4) in the saved feature order.
normalized = normalize_windows(physical_windows, checkpoint["normalization"])
estimated_states = predict_windows(model, normalized)
```

## Verification and interpretation

Run the regression suite from the repository root

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

The LSTM tests cover window independence under batch reordering, checkpoint reload, physical-input normalization, training-only target statistics, validation-driven checkpoint selection, tampered feature names, episode crossings, prepared-data hashes, and EKF timestamp/reference matching. The existing preprocessing tests also run in this suite.

The available dataset has ideal sensor readings. In particular, `gyro_z` equals `true_omega` exactly, and the direct gyro copy has zero velocity RMSE on the test endpoints. The learned model's angular-rate output therefore measures its ability to reproduce an already available sensor signal under this collection setup.

The first result is one seed on five related simulated trajectories with the same nominal physical setup. The feedback torque depends on the reference state, so the inputs reflect the data-collection controller. The adaptive-selection proposal's tests of changing friction, realistic noise, outages and unseen operating combinations require further datasets and experiments. The present results report offline estimation accuracy.

## Implementation references

The model follows the documented PyTorch LSTM input/output convention and uses the final output of a unidirectional recurrent layer. [PyTorch LSTM documentation](https://docs.pytorch.org/docs/2.10/generated/torch.nn.LSTM.html)

The run controls random seeds and requests deterministic operations. PyTorch describes the platform and version dependencies of reproducibility. [PyTorch reproducibility documentation](https://docs.pytorch.org/docs/2.10/notes/randomness.html)

Checkpoint loading reconstructs the model and restores its `state_dict`. [PyTorch checkpoint documentation](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
