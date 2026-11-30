# MLP LSTM and EKF comparison

This report compares the original clean-trained neural baselines. The additional noise-trained models and updated six-estimator ranking are in the [noise-training results](../noise_training_seed42/README.md).

The frozen baselines show different strengths on held-out episode 5. The clean-calibrated EKF wins on clean data and known missing or stale measurements. The noise-aware EKF wins most random sensor-noise trials. LSTM wins with noisy logged torque and a 30 ms sensor delay. MLP has a narrower advantage under severe bias or drift in one tested direction. Reversing that direction changes the ranking.

These are exploratory results on one simulated trajectory. They suggest conditions worth testing for the proposed selector, rather than validated switching rules.

## Observed patterns

“Best overall” means the lowest joint standardized MSE across angle and angular velocity. Each state error is divided by its training-set standard deviation before squaring and averaging. Per-state winners can differ.

| Condition | Best overall | Evidence and qualification |
|---|---|---|
| Clean sensors | EKF clean | Angle RMSE 2.22e-6 rad and velocity RMSE 6.76e-7 rad/s on closely matched simulator physics. |
| Added acceleration and gyro noise | EKF noise-aware | Wins all 10 trials at both 1x and 3x noise. Acceleration-only noise gives 7/10 wins and gyro-only noise gives 9/10. |
| Missing or slower sensor updates | EKF clean | Wins all 10 dropout trials and the 50/25 Hz cases. EKF receives a validity flag and can propagate the matched dynamics between updates. The neural checkpoints do not receive that flag. |
| Noisy logged torque | LSTM | Lowest angle and velocity errors in all 10 trials with torque-noise SD 0.1 N m. This corrupts the estimator input, without changing the physical trajectory. |
| 30 ms sensor delay | LSTM | Lowest angle and velocity errors in this single deterministic delay case. |
| Severe positive-direction bias or drift | MLP | Best joint score at bias multipliers +2 and +3 and drift +3. Reversing those offsets makes an EKF configuration better. |

The MLP's earlier advantage over LSTM under the default bias and drift remains, but an EKF configuration has a lower joint error in both default cases. At default bias, MLP has the lowest velocity RMSE while noise-aware EKF has the lowest angle RMSE. At default drift, clean EKF has the best joint score and velocity RMSE, while noise-aware EKF has the best angle RMSE.

## Representative errors

Each cell is angle RMSE in rad / angular-velocity RMSE in rad/s. Stochastic rows average the RMSE over 10 corruption seeds. Other rows use one deterministic perturbation.

| Condition | MLP | LSTM | EKF clean | EKF noise-aware |
|---|---:|---:|---:|---:|
| Clean | 0.011940 / 0.002840 | 0.000433 / 0.000851 | 2.22e-6 / 6.76e-7 | 0.000014 / 0.000049 |
| Combined noise 1x | 0.118366 / 0.036179 | 0.026389 / 0.041710 | 6.912398 / 0.024425 | 0.002016 / 0.008295 |
| Combined noise 3x | 0.309006 / 0.101967 | 0.060348 / 0.113045 | 20.421446 / 0.061942 | 0.006051 / 0.024898 |
| Torque input noise | 0.015870 / 0.004707 | 0.001333 / 0.004122 | 13.509723 / 0.008673 | 0.003555 / 0.015658 |
| Sensor delay 30 ms | 0.014759 / 0.030896 | 0.007485 / 0.030148 | 289.026454 / 0.031444 | 0.010605 / 0.043532 |
| Bias +3 | 0.043700 / 0.106468 | 0.173035 / 0.218042 | 22.046968 / 0.086890 | 0.045708 / 0.188147 |
| Bias -3 | 0.322688 / 0.106297 | 0.106608 / 0.164447 | 22.052959 / 0.086267 | 0.041095 / 0.169149 |
| Drift +3 | 0.049805 / 0.137141 | 0.161458 / 0.205118 | 0.061418 / 0.114215 | 0.055388 / 0.228063 |
| Drift -3 | 0.356921 / 0.121155 | 0.100659 / 0.174855 | 0.061008 / 0.114164 | 0.047319 / 0.194789 |

Large clean-EKF angle errors include selection of a different full-turn branch. The primary score measures unwrapped joint-angle error, matching the prediction targets. Wrapped orientation error is also recorded. For example, under 30 ms delay, the clean EKF's unwrapped angle RMSE is 289.026454 rad, but wrapped RMSE is 0.008467 rad. LSTM's angle RMSE is still smaller at 0.007485 rad. The large raw EKF errors should not all be interpreted as equally large orientation errors. No outputs were adjusted using the test targets.

![Angle and angular velocity errors across the core conditions](condition_comparison.png)

![Direction and severity sensitivity for bias and drift](bias_drift_sweep.png)

## Evaluation protocol

- Training episodes remain 1–3, validation episode 4, and test episode 5. No models were retrained or tuned during this comparison.
- All four estimators use acceleration X/Y, gyro Z and the previous torque command. Ground-truth angle and velocity remain targets only.
- MLP uses the latest sample through a 4–64–2 feedforward network. LSTM uses a 50-sample history with 64 hidden units. Both checkpoints are the saved seed-42 runs with training-only normalization.
- Both EKFs use the current `ekf_model.py` and frozen `A_clean` / `A_augmented` configurations from the existing EKF experiment. The noise-aware configuration was calibrated with synthetic augmentation on training episodes. Both use validation-selected fixed covariances, without online covariance adaptation. The neural baselines were trained on clean data.
- EKF starts from mean [0, 0] and covariance diag(0.25², 1²), and retains its state through the episode. LSTM resets its hidden state for every 50-sample window. MLP has no temporal state.
- Every model is scored on the same 2,796 timestamps from 2.05 through 30.00 s. All perturbations are applied to the full episode before creating windows. Targets and scored timestamps are verified identical across every case.
- Joint MSE is `mean(((prediction - target) / training_target_std)**2)` over samples and both outputs. The saved target scales are 0.1219956502 rad and 0.3076420128 rad/s.
- The run contains 84 cases and 336 model evaluations, with zero numerical failures. Ten stochastic corruption seeds, 910–919, are repetitions of noise on the same trajectory, rather than independent physical episodes or model training seeds.
- These scores use the current EKF physics and previous-command alignment. Older EKF rows in the individual neural training folders come from a different EKF implementation and protocol and should not be mixed into this table.

## Perturbation definitions

| Condition | Definition |
|---|---|
| Acceleration noise 1x | Independent Gaussian SD 0.15 m/s² on acceleration X and Y. |
| Gyro noise 1x | Gaussian SD 0.03 rad/s on gyro Z. |
| Combined noise | Both noise sources at multiplier 1 or 3. |
| Bias | Constant offsets of (+0.15 m/s², -0.10 m/s², +0.03 rad/s), multiplied by the signed scale. |
| Drift | Linear ramps ending at (+0.30 m/s², -0.20 m/s², +0.06 rad/s), multiplied by the signed scale. |
| Dropout | 5% random missing sensor readings plus 0.2 s bursts, filled using the latest available reading. |
| Delay | All three sensor channels delayed by three 100 Hz samples. |
| Slower updates | Sensor readings held between 50 Hz or 25 Hz updates. |
| Torque noise | Gaussian SD 0.1 N m added to the logged command before applying its one-step lag. |

Bias and drift each use scales -3, -2, -1, -0.5, -0.25, +0.25, +0.5, +1, +2 and +3. A positive scale describes the direction of the entire vector, including the negative Y offset. For bias +3, the offsets are (+0.45, -0.30, +0.09) in the units above. For drift +3, the ramp ends at (+0.90, -0.60, +0.18).

## Interpretation for the selector

The covariance settings change the EKF's ranking substantially. The clean configuration has extremely small measurement variances and can become unreliable under corruption. The noise-aware configuration is a stronger reference for sensor-noise comparisons. Comparing against only the clean EKF would overstate the neural models' advantage.

The tests support investigating sensor timing, command reliability and persistent offsets as possible selector inputs. The offset direction effect means “bias present” alone is insufficient to select MLP. Ground-truth errors and the known synthetic condition labels must not become deployed selector inputs.

This benchmark uses nearly noise-free original data with gyro Z exactly equal to ground-truth velocity, matched simulation physics and the original world geometry. Missing-data comparisons additionally differ in validity-flag access. The three MLP wins are specific to this offset vector and trajectory. New physical trajectories, varied sensor biases, physics mismatch and closed-loop control are needed to validate any proposed switching rule. Existing episode-1 provenance and simulator-geometry limitations are described in the [EKF report](../../../documentation/ekf_comparison.md).

## Reproduction and artifacts

Run from the repository root with the saved checkpoints and existing EKF calibration files. Choose a new output directory to preserve this run.

```bash
python3 analysis/compare_estimators.py --output-dir results/model_comparison/reproduction
```

- [protocol.json](protocol.json) records dataset, code, checkpoint and EKF configuration hashes, seeds, physics and software versions.
- [metrics.csv](metrics.csv) contains every case and estimator, including both primary and wrapped angle diagnostics.
- [summary.csv](summary.csv) contains means and standard deviations by condition, scale and estimator.
- [trial_winners.csv](trial_winners.csv) records angle, velocity and joint winners separately.
- [run.json](run.json) records completion and artifact hashes. The clean EKF scores reproduce the previously saved EKF benchmark at the same timestamps.
