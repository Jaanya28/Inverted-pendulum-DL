# EKF versus GRU

The comparison uses the existing simulated dataset, not newly generated or corrected-geometry data. Both methods use the same channels and previous torque, and are scored on identical episode-5 timestamps from 2.05 s.

## Clean test results

| Inputs | Method | Output | RMSE | MAE |
|---|---|---|---:|---:|
| A | EKF | true_omega (rad/s) | 0.00000068 | 0.00000047 |
| A | GRU | true_omega (rad/s) | 0.00301547 | 0.00236746 |
| A | EKF | true_theta (rad) | 0.00000222 | 0.00000178 |
| A | GRU | true_theta (rad) | 0.00128306 | 0.00103685 |
| B | EKF | true_omega (rad/s) | 0.00150251 | 0.00093446 |
| B | GRU | true_omega (rad/s) | 0.01782077 | 0.01269820 |
| B | EKF | true_theta (rad) | 0.00037976 | 0.00027582 |
| B | GRU | true_theta (rad) | 0.00402328 | 0.00305204 |

GRU values average five saved training seeds. EKF is deterministic and has one result per configuration, so no artificial seed standard deviation is reported.

## Limited-history sensitivity

These filters reset their mean and covariance at the beginning of every 50-sample window. They reuse the streaming-selected covariance settings; this is a sensitivity check, not a separately optimized windowed EKF.

| Inputs | Output | 50-sample EKF RMSE |
|---|---|---:|
| A | true_omega | 0.00000072 |
| A | true_theta | 0.00000424 |
| B | true_omega | 0.03119062 |
| B | true_theta | 0.03548327 |

## Combined sensor-noise test

Acceleration noise SD 0.15 m/s² and gyro noise SD 0.03 rad/s; identical corrupted input streams. Clean means clean-trained GRU or clean-residual-calibrated EKF; augmented means the synthetic augmentation calibration/training.

| Inputs | Method | Calibration/training | Output | RMSE |
|---|---|---|---|---:|
| A | EKF | augmented | true_omega | 0.00838651 |
| A | GRU | augmented | true_omega | 0.03178106 |
| A | EKF | augmented | true_theta | 0.00203837 |
| A | GRU | augmented | true_theta | 0.01247624 |
| A | EKF | clean | true_omega | 0.03071485 |
| A | GRU | clean | true_omega | 0.03696536 |
| A | EKF | clean | true_theta | 3.14159091 |
| A | GRU | clean | true_theta | 0.01631107 |
| B | EKF | augmented | true_omega | 0.36927379 |
| B | GRU | augmented | true_omega | 0.07127671 |
| B | EKF | augmented | true_theta | 0.14398212 |
| B | GRU | augmented | true_theta | 0.01384195 |
| B | EKF | clean | true_omega | 0.42224805 |
| B | GRU | clean | true_omega | 0.18679721 |
| B | EKF | clean | true_theta | 6.26954501 |
| B | GRU | clean | true_theta | 0.03605700 |

## Observed tradeoffs

- The streaming EKF is substantially more accurate on clean A and B for this closely matched simulator.
- In no-gyro B, resetting the EKF every 50 samples worsens its result; the selected GRU is more accurate than this reset EKF. The reset EKF was not separately retuned.
- The clean-calibrated EKF is overconfident under added noise. Some angle estimates select an incorrect nonlinear branch, including offsets near a full revolution.
- With augmented calibration/training, EKF is stronger in the combined-noise A test; GRU is stronger in the combined-noise B test. These rankings are conditional, not universal.
- Primary angle errors are unwrapped joint-angle errors, matching the original GRU task. `wrapped_angle_rmse` is an additional orientation-only diagnostic, and `angle_branch_fraction` records errors exceeding pi. Full-revolution offsets can inflate unwrapped errors while representing similar orientation. No state estimates were altered after seeing test results.

## Protocol

- A: accelerometer X/Y + gyro Z + previous torque. B: accelerometer X/Y + previous torque.
- Physical constants come from the existing world: mass 0.5 kg, sensor radius 0.55 m, cylinder radius 0.035 m, gravity 9.81 m/s² and timestep 0.01 s.
- Existing geometry has cylinder axis parallel to hinge Z. Inertia is m*r_sensor² + m*r_cylinder²/2 = 0.15155625 kg m². This is not the intended upright-rod inertia.
- Process residuals and measurement residuals are calibrated using episodes 1–3 only. No dynamics coefficients are fitted to episode 5.
- Each A/B and clean/augmented covariance calibration has 16 Q/R scale candidates selected on clean episode 4, using target-standardized MSE.
- Clean and augmented covariance calibrations are separate. Augmented calibration uses the same synthetic augmentation family as the GRU, with seed 10000. It is a stress-test calibration, not a real sensor specification.
- All configurations are frozen before test evaluation. No GRUs are retrained, and no EKF parameters are changed based on test results.
- Episode 5 results were already known from the earlier GRU work. This is a validation-tuned comparison on an existing benchmark, not a newly blinded test.
- Initial EKF mean is [0, 0], with covariance diag(0.25², 1²). True initial states are never supplied.
- Main EKF carries its state through each episode; the GRU uses its selected 50-sample window. EKF_window50 resets the filter for each window as an equal-history sensitivity check.
- The measurement function approximates the IMU acceleration using finite-step tangential velocities projected into the current body frame, plus gravity reaction. Its mismatch is measured on training data and represented in R.
- Joseph-form covariance updates and linear solves are used. Missing/stale measurements identified by the shared validity mask skip the EKF observation update; prediction continues.
- Twelve corruption conditions reproduce the saved GRU experiments, including noise, bias, drift, dropout, delay, slower sensor updates and torque noise. EKF covariances stay fixed across conditions.
- Torque uncertainty is not modeled as a shared process/measurement noise cross-covariance; the torque-noise scenario is a sensitivity test of this simplified EKF.
- Invalid/divergent candidates are recorded. The filter does not use the feedback-control equation to reconstruct the targets.

## Interpretation limits

This EKF has access to the simulator physics and geometry, whereas the GRU learns from examples. Performance on this nearly noise-free, closely matched simulator can strongly favor a model-based filter. That does not establish the same ranking under unknown physics or on real hardware. The direct gyro remains an exact velocity baseline for clean A. B removes that direct measurement, but feedback torque still contains state-related information for both methods. Episode-1 provenance and the original world geometry limitations remain unchanged.

## Files

- `comparison_metrics.csv`: every evaluated method, subset, condition and seed.
- `comparison_summary.csv`: means and seed variability, with distinct configurations kept separate.
- `calibration.json`, `validation_search.json`, `frozen_ekf_configs.json`, `protocol.json`: calibration and selection evidence.
- `predictions/`: all EKF prediction CSVs and truth/GRU/EKF overlay plots.
- `clean_rmse_comparison.png`: clean-test summary figure.
- `documentation/ekf_comparison.md`: a copy of this report.

Run `.venv/bin/python compare_ekf_gru.py` from the repository root. It reuses frozen configs and refuses dataset/protocol changes in an existing output directory.

References: [EKF equations](https://hankyang.seas.harvard.edu/OptimalControlEstimation/output-feedback.html), [R2025a cylinder geometry](https://raw.githubusercontent.com/cyberbotics/webots/R2025a/docs/reference/cylinder.md).
