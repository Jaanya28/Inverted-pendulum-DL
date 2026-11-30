# Noise trained MLP and LSTM results

Both additional models have been trained and saved separately from the clean baselines. On combined accelerometer and gyro noise, training with Gaussian noise reduced angle RMSE by 81.2% for MLP and 87.5% for LSTM. Velocity RMSE improved by 17.5% and 74.9%, respectively. Clean-input accuracy decreased for both models.

The comparison now includes six estimators across the original 84 cases. The noise-aware EKF remains strongest on combined random sensor noise. Noise-trained LSTM wins the default bias and drift cases, while noise-trained MLP wins several severe offset cases in both directions. These observations come from one simulated physical trajectory with synthetic perturbations.

## Training protocol

| Setting | Value |
|---|---|
| Training, validation, test episodes | 1–3, 4, 5 |
| Training acceleration noise | Independent zero-mean Gaussian SD 0.15 m/s² on X and Y |
| Training gyro noise | Independent zero-mean Gaussian SD 0.03 rad/s on Z |
| Training torque | Unchanged, with the existing previous-command alignment |
| Targets | Unchanged `true_theta` and `true_omega`, used only as targets |
| Input normalization | Original clean training-set statistics, reused without refitting |
| Noise sampling | Fresh stream each epoch, one value per source row and feature |
| Overlapping windows | Shared rows receive the same noise within an epoch |
| Augmentation seed | 10042, independent of test corruption seeds 910–919 |
| Model seed | 42 for both models |
| Checkpoint selection | Clean episode 4, matching the original baselines |
| Training budget | At most 100 epochs, patience 15, batch size 256, Adam learning rate 0.001 |
| Architecture | Unchanged MLP 4–64–2 and one-layer LSTM with 64 hidden units |

Every training window receives noisy sensor inputs. Noise is added through the saved feature scales, equivalent to adding it in physical units before normalization. Source arrays, targets, episode boundaries and the clean validation set are preserved. No bias, drift, dropout, delay or torque noise was added during these training runs. Those conditions remain separate stress tests.

| Model | Epochs completed | Selected epoch | Saved checkpoint |
|---|---:|---:|---|
| MLP noise-trained | 100 | 99 | [model.pt](../../../models/mlp/results/noise_augmented_seed42/model.pt) |
| LSTM noise-trained | 51 | 36 | [model.pt](../../../models/lstm/results/noise_augmented_seed42/model.pt) |

The LSTM stopped after 15 epochs without the required validation improvement. The clean baseline checkpoints remain unchanged. Each new run includes its checkpoint, augmentation settings, history, clean-input metrics and predictions, plots, software versions and source/artifact hashes.

## Clean and noisy test errors

Each cell is angle RMSE in rad / angular-velocity RMSE in rad/s. All estimators are scored on the same 2,796 episode-5 timestamps from 2.05 through 30.00 s. Noise rows average per-trial RMSE over 10 corruption seeds. The 3x test uses three times the training noise standard deviation.

| Estimator | Clean inputs | Combined noise 1x | Combined noise 3x |
|---|---:|---:|---:|
| MLP clean-trained | 0.011940 / 0.002840 | 0.118366 / 0.036179 | 0.309006 / 0.101967 |
| MLP noise-trained | 0.021910 / 0.005442 | 0.022302 / 0.029834 | 0.023984 / 0.088199 |
| LSTM clean-trained | 0.000433 / 0.000851 | 0.026389 / 0.041710 | 0.060348 / 0.113045 |
| LSTM noise-trained | 0.001339 / 0.003234 | 0.003305 / 0.010460 | 0.014849 / 0.033822 |
| EKF clean-calibrated | 2.22e-6 / 6.76e-7 | 6.912398 / 0.024425 | 20.421446 / 0.061942 |
| EKF noise-aware | 0.000014 / 0.000049 | 0.002016 / 0.008295 | 0.006051 / 0.024898 |

The individual model-run `metrics.csv` files score the original prepared endpoints from 0.50 s. Their clean test scores differ slightly from this common 2.05 s comparison. Large clean-EKF angle errors include full-turn branch selection. [The original comparison](../current_baselines/README.md) explains the unwrapped primary metric and wrapped orientation diagnostic.

![Clean and noise-trained model errors compared with both EKFs](noise_training_comparison.png)

## Updated performance patterns

“Best overall” uses the original joint MSE, with squared errors divided by the training target variances and equal weight for the two states. Per-state rankings can differ.

| Condition | Best overall among the six estimators |
|---|---|
| Clean inputs | Clean-calibrated EKF |
| Combined random sensor noise at 1x and 3x | Noise-aware EKF in all 10 trials at each level |
| Default fixed sensor bias | Noise-trained LSTM, joint MSE 0.00976 versus noise-aware EKF 0.02655 |
| Default sensor drift | Noise-trained LSTM, joint MSE 0.01331 versus clean EKF 0.02167 |
| Noisy logged torque | Clean-trained LSTM in all 10 trials |
| Sensor delay of 30 ms | Clean-trained LSTM by joint score, although noise-trained LSTM has lower angle error |
| Known missing or slower sensor updates | Clean-calibrated EKF |
| Several severe signed offsets | Noise-trained MLP at bias -3, -2, +3 and drift -3, -2, +2, +3 |

Noise training mainly improves the neural models' resistance to acceleration noise in these tests. It does not improve every condition. With gyro-only noise, both noise-trained models have higher joint error than their clean-trained counterparts. Clean-input, dropout and torque-noise joint errors also increase. Keeping both clean and noise-trained checkpoints preserves these tradeoffs for later selector experiments.

The neural models use the same Gaussian noise levels as the EKF benchmark, but the noise-aware EKF calibration additionally included fixed bias and random dropouts. All EKF covariance settings remain frozen. EKF retains its state through the episode and receives a validity flag, while the neural models use their existing four inputs. The matched simulator physics, exact clean gyro reference, single model seed and single physical test trajectory limit generalization claims. No selector has been trained or validated by these runs.

## Reproduction

From the repository root, choose new run directories to preserve the completed results.

```bash
python3 -m models.mlp.train --noise-augmentation --output-dir models/mlp/results/noise_reproduction_seed42
python3 -m models.lstm.train --noise-augmentation --output-dir models/lstm/results/noise_reproduction_seed42
```

The evaluation script uses the saved `noise_augmented_seed42` checkpoints and the hash-verified original benchmark. It evaluates both new models on the identical 84 cases and reuses the unchanged clean/EKF scores.

```bash
python3 analysis/compare_noise_training.py --output-dir results/model_comparison/noise_training_reproduction
```

The new comparison contains 504 metric rows with zero numerical failures. [metrics.csv](metrics.csv), [summary.csv](summary.csv) and [trial_winners.csv](trial_winners.csv) retain all conditions. [training_effect.csv](training_effect.csv) pairs each family across training regimes, with positive improvement percentages meaning lower error. [representative_predictions.csv](representative_predictions.csv) saves clean and combined-noise estimates for the first test corruption seed. [protocol.json](protocol.json) and [run.json](run.json) record provenance, completion and artifact hashes.

Verification covers the unchanged clean checkpoint hashes, reproducible epoch noise, shared noise on overlapping rows, correct physical noise scales, untouched source arrays/targets/validation, checkpoint augmentation metadata and the existing model/preprocessing regressions. The targeted suite passes 28 tests.
