# Vanilla RNN baseline

This baseline follows the dedicated `models/lstm` training pipeline, replacing the LSTM layer with a basic tanh RNN. It predicts pendulum angle and angular velocity at the end of each window. This is a completed clean-data, gyro-included experiment, not a no-gyro or sensor-noise experiment.

## Protocol

- Inputs, in order: `acc_x`, `acc_y`, `gyro_z`, `interval_torque`.
- Each input is a causal 50-sample window; hidden state resets for each window.
- Architecture: one tanh RNN layer with 64 hidden units, followed by a linear two-output head; 4,610 trainable parameters.
- Outputs: `true_theta` in radians and `true_omega` in radians/second.
- Episodes 1–3 train (8,851 windows), episode 4 validates (2,950), episode 5 tests (2,951). Windows never cross episode boundaries.
- Input normalization and target scaling use training data only. Training minimizes equally weighted standardized target MSE.
- Adam, learning rate 0.001, weight decay 0.00001, batch size 256, gradient clipping 1.0, seed 42, two CPU threads.
- Maximum 100 epochs, early stopping after 15 epochs without sufficient validation improvement. No test-based checkpoint selection or tuning.

The saved run stopped after 72 epochs and selected epoch 57 using validation loss. Source and prepared-data hashes, software versions, settings, checkpoint and output hashes are recorded in `results/baseline_seed42/run.json`.

## Held-out results

The comparison verifies matching data hashes, prediction hashes, reference values and episode/timestamp coverage. Both models are scored on exactly the same 2,951 episode-5 endpoints, from 0.50 to 30.00 seconds.

| Model | Angle RMSE (rad) | Angle MAE (rad) | Angular velocity RMSE (rad/s) | Angular velocity MAE (rad/s) |
|---|---:|---:|---:|---:|
| RNN | 0.00115523 | 0.00094542 | 0.00130677 | 0.00108041 |
| LSTM | 0.00049343 | 0.00036344 | 0.00086764 | 0.00066829 |

Lower is better. MAE is the average absolute error; RMSE gives larger errors more weight. The LSTM has lower errors on both outputs in this comparison. The RNN is smaller: 4,610 versus 18,050 parameters, approximately 74.5% fewer. Parameter count alone does not establish a speed advantage.

This compares the newly added dedicated LSTM baseline, not the earlier LSTM experiment in the GRU suite. The saved models use identical training configuration and data, but different software environments (RNN: Python 3.13.5/PyTorch 2.15.0; LSTM: Python 3.12.4/PyTorch 2.10.0). These are single-seed results, not evidence of universal architecture superiority. Older GRU/EKF scores use a different scoring interval and should not be ranked directly against this table.

On this test data, `gyro_z` exactly matches true angular velocity: directly copying it has zero angular-velocity RMSE. Consequently, small neural-network velocity errors do not demonstrate temporal inference or noise rejection. No-gyro tests, noisy sensors, multiple seeds and fresh trajectories remain necessary before making stronger claims.

## Reproduce

From the repository root, with `requirements.txt` installed and prepared data available:

```bash
python -m models.rnn.train --output-dir models/rnn/results/reproduction_seed42
python -m models.rnn.compare_lstm --rnn-dir models/rnn/results/reproduction_seed42 --output-dir models/rnn/results/comparison_reproduction
python -m pytest -q
```

Use a new output directory for each run. Training refuses to overwrite saved results. Data preparation is documented in [preprocessing.md](../../documentation/preprocessing.md).

## Saved deliverables

`results/baseline_seed42/` contains `model.pt`, `history.csv`, `metrics.csv`, `predictions.csv`, `learning_curve.png`, `test_predictions.png`, and `run.json`. `results/comparison_lstm_seed42/` contains matching predictions, comparison metrics, provenance and `test_comparison.png`.

![Training and validation loss](results/baseline_seed42/learning_curve.png)

![RNN and LSTM test predictions and errors](results/comparison_lstm_seed42/test_comparison.png)

## Load the saved model

```python
import numpy as np
from pathlib import Path
from models.rnn import load_estimator, predict_windows

model, checkpoint = load_estimator(Path("models/rnn/results/baseline_seed42/model.pt"))
with np.load("dataset/processed/test.npz") as data:
    predictions = predict_windows(model, data["X"])
# predictions[:, 0]: angle in rad; predictions[:, 1]: angular velocity in rad/s
```

Prepared NPZ windows are already normalized; do not normalize them again. For physical-unit windows, use `normalize_windows` with the checkpoint's saved input normalization and feature order.
