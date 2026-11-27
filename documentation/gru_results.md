# GRU experiment results

**Update:** The EKF comparison has now been implemented and evaluated on the existing dataset. See [EKF versus GRU](ekf_comparison.md). The original GRU-study status and pending-work statements below describe the earlier handoff; fresh-simulation validation is still pending.

Status: 200 main-suite fitted runs and six streaming GRU runs completed. Fresh Webots scenario generation timed out without producing samples. No fresh-simulation or EKF performance is claimed.

## Clean held-out episode 5

Mean errors across five training seeds. Standard deviations reflect initialization variability on the same test episode, not uncertainty over new physical scenarios.

| Inputs | Training | Output | RMSE mean ± SD | MAE mean |
|---|---|---|---:|---:|
| A | Clean | Velocity (rad/s) | 0.003015 ± 0.000470 | 0.002367 |
| A | Clean | Angle (rad) | 0.001283 ± 0.000169 | 0.001037 |
| A | Augmented | Velocity (rad/s) | 0.028140 ± 0.005474 | 0.026535 |
| A | Augmented | Angle (rad) | 0.010260 ± 0.001912 | 0.008494 |
| B | Clean | Velocity (rad/s) | 0.017821 ± 0.005211 | 0.012698 |
| B | Clean | Angle (rad) | 0.004023 ± 0.000808 | 0.003052 |
| B | Augmented | Velocity (rad/s) | 0.060877 ± 0.033727 | 0.048619 |
| B | Augmented | Angle (rad) | 0.013299 ± 0.006984 | 0.010720 |

A uses accelerometer X/Y, gyro Z, previous torque and a validity mask. B omits gyro Z. All primary models are causal and use no ground-truth values as inputs.

## Findings

- Removing gyro Z worsens both outputs but the GRU still estimates both states on the held-out trajectory.
- Direct gyro velocity has zero error on the clean saved data. The GRU does not improve this already-perfect measurement.
- The current-sample MLP is weaker than the selected GRU, particularly for no-gyro velocity. This supports the usefulness of history in this dataset.
- The windowed MLP is competitive: with gyro, its mean angle RMSE is about 0.00124 rad, comparable to the selected GRU. Recurrence is not uniquely necessary for good clean-data performance.
- Shuffling historical samples worsens final GRU predictions, but this also creates distribution shift and is not standalone proof of physical reasoning.
- Augmentation improves several synthetic noise/bias conditions but reduces clean-data accuracy. It is not a universal improvement.
- No claim of real-hardware generalization is supported by these five similar simulated episodes.

## Critical provenance and physics findings

The handoff has 14,997 rows. In episode 1, 806 shared timestamps differ from the retained raw episode, and the raw file contains one extra endpoint. Episodes 2–5 match numerically. No reconstruction source is present; the handoff was used as supplied and original data were not changed.

The original world offsets a Cylinder along Y but does not rotate it. [Webots R2025a defines the cylinder axis along local Z](https://raw.githubusercontent.com/cyberbotics/webots/R2025a/docs/reference/cylinder.md). Its hinge inertia therefore matches an offset axial cylinder, not the documented upright rod. The training-only fitted acceleration coefficients closely match that actual geometry. A corrected visual/collision geometry is prepared as a separate scenario; it has not been simulated successfully.

## What ran

| Family | Fitted runs |
|---|---:|
| baseline | 36 |
| cross_validation | 6 |
| final | 20 |
| history | 30 |
| sensor_ablation | 21 |
| shuffled_history_training | 6 |
| single_target | 12 |
| torque_timing | 9 |
| tuning | 60 |
| Additional streaming GRUs | 6 |

The main suite stores 2,604 metric rows including transient/later segments, robustness conditions, and the direct gyro baseline. The streaming suite stores another 36 metric rows. Deterministic mean/ridge baselines are repeated under seed labels for a uniform schedule; these are not independent stochastic estimates.

## Evaluation protocol

- Training episodes 1–3; validation episode 4; held-out test episode 5.
- Joint GRU configurations selected by mean validation standardized MSE across three seeds; five final seeds for each A/B and clean/augmented combination.
- Fixed selected configurations additionally checked with held-out episodes 1, 2 and 3 using the remaining development episodes for training. This is a sensitivity check, not nested unbiased cross-validation.
- All comparative metrics begin at 2.05 s, accommodating 200-sample windows. The first two seconds are not scored; the reported transient segment is 2.05–5 s.
- Training windows stride by five samples for compute efficiency; evaluation windows stride by one. Window candidates are 1, 10, 25, 50, 100 and 200 samples.
- Bounded search: maximum 35 epochs, patience seven, gradient clipping, train-only input/target standardization. This is not exhaustive optimization.
- Sensor noise is synthetic, not calibrated to hardware. Acceleration noise SD 0.15 m/s²; gyro noise SD 0.03 rad/s; high-noise condition triples both.
- Fixed biases: +0.15/-0.10 m/s² and +0.03 rad/s. Drift ramps to +0.30/-0.20 m/s² and +0.06 rad/s. Augmentation includes the same fixed biases, so the bias test is a matched condition.
- Dropout uses 5% random missing readings plus 0.2-second bursts, causal forward filling and an explicit validity mask. Delays are 30 ms. Torque noise SD is 0.1 N m.
- Rate50/rate25 mean slower sensor updates with causal holding on a 100 Hz estimator clock, not retraining at a different timestep.
- Historical-order shuffle is a diagnostic. Stateful streaming is trained separately with 100-step truncated backpropagation and episode resets.
- Inference latency is a short CPU microbenchmark, not a deployment guarantee.
- Original suite targets were inverse-transformed from float32 training arrays for scoring; this adds only numerical rounding. The evaluation script now reads original target values directly.

## Artifacts and reproducibility

- `results/gru/handoff/A/` and `B/`: fixed seed-zero clean models, scalers, config, loss curves, prediction CSVs, metrics and plots.
- `results/gru/runs/`: every model and its configuration, checkpoint, training history and evaluations.
- `results/gru/experiment_summary.csv`: full main-suite per-run metrics.
- `results/gru/aggregate_metrics.csv`: aggregation across seeds of identical configurations. Different tuning configurations are never pooled.
- `results/gru/streaming/`: additional stateful experiments.
- `results/gru/environment.json`, `dataset_audit.json`, `dynamics_audit.json`, `frozen_selection.json`, `test_protocol.json`: provenance and protocol.
- `documentation/gru_experiments.md`: commands and implementation details.

## Remaining work

Webots R2025a was downloaded and its version verified, but batch collection timed out without controller output. The attempted interface inspection also stalled and was interrupted. The scenario generator and frozen-model evaluator are implemented; fresh simulation generation and evaluation remain unverified. A physics-consistent EKF implementation and validation are still pending. No EKF or fresh-trajectory results have been fabricated.
