# Data preprocessing and dataset preparation

The pipeline prepares the corrected five-episode Webots export for GRU state estimation and EKF evaluation. It saves synchronized tables in physical units, normalized input windows, separate state targets, training normalization statistics, and an inspection report.

## Reproduce the outputs

From the repository root, with the dependencies in `requirements.txt` installed, run

```bash
python3 scripts/preprocessing.py
```

The default input is `dataset/raw/pendulum_dataset_5episodes_gt.csv`. Default paths are resolved relative to the repository, so the script also works when invoked by absolute path from another directory. Explicit settings can be supplied with

```bash
python3 scripts/preprocessing.py \
  --dataset dataset/raw/pendulum_dataset_5episodes_gt.csv \
  --output-dir dataset/processed \
  --window-length 50 \
  --stride 1 \
  --dt 0.01 \
  --transient-seconds 1.0
```

The pipeline is deterministic. Feature selection, statistics, and diagnostic thresholds use training episodes. Samples retain their chronological order. The report records the source and script SHA-256 digests, Git revision, library versions, UTC generation time, settings, and output hashes. The script hash identifies the implementation even when its changes have yet to be committed.

## Timestamp and episode validation

The source contains 14,997 numeric, finite rows. Each episode occupies a contiguous block. The script checks required columns, integer episode identifiers, the exact episode set, and strictly increasing timestamps within every episode. Adjacent samples must differ by 0.01 s within an absolute tolerance of 1e-7 s. Invalid records, duplicate timestamps, sampling gaps, and interleaved episodes cause an error before publication.

| Episode | Rows | First time (s) | Last time (s) | Initial measured angle (rad) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 2,999 | 0.01 | 29.99 | -0.14948656 |
| 2 | 2,999 | 0.01 | 29.99 | -0.07415504 |
| 3 | 3,000 | 0.01 | 30.00 | 0.00131264 |
| 4 | 2,999 | 0.01 | 29.99 | 0.07664632 |
| 5 | 3,000 | 0.01 | 30.00 | 0.15211164 |

Time resets at each episode boundary. The one-sample differences at the end of the runs are compatible with the collector's floating-point duration comparison. Every observed sampling interval is valid. All finite observations and their timestamps are retained. Each episode keeps its original length.

## Signal schema and synchronization

| Column | Meaning | Unit |
| --- | --- | --- |
| `timestamp` | Time since recording began within the episode | s |
| `acc_x`, `acc_y`, `acc_z` | Body-frame accelerometer readings | m/s² |
| `gyro_x`, `gyro_y`, `gyro_z` | Body-frame angular-rate readings | rad/s |
| `torque` | Motor command issued after reading this row's sensors | N m |
| `true_theta` | Position-sensor reference angle | rad |
| `true_omega` | Supervisor reference angular velocity about world Z | rad/s |
| `episode_id` | Simulation-run identifier | integer |
| `interval_torque` | Command applied over the interval ending at this sample | N m |
| `is_initial_transient` | Sample time is at or before the inspection cutoff | boolean |

In `simulation/webots/controllers/pendulum_controller/pendulum_controller.py`, each loop advances the simulation, reads sensors, computes a new torque, then logs both. Consequently the logged `torque[k]` drives the next simulation interval. The derived `interval_torque[k]` equals `torque[k-1]` within the same episode. The first value is 0 N m, matching the collector's explicit torque setting before recording. This initial value is specific to this collector and must be reviewed for exports produced by a different controller.

All original columns are preserved in the prepared CSVs. Synchronization adds the aligned torque column. Sensor values and target values keep their original sample times.

For EKF propagation from sample k to k+1, use the logged `torque[k]`. For an accelerometer measurement model at sample k, use `interval_torque[k]`. The sensor model and noise covariance use the CSV's physical units. Reset the filter state and covariance at each episode boundary.

The pre-existing EKF on `origin/feature/ekf-baseline` uses current-row `torque` in its accelerometer correction. Consuming the prepared tables requires its correction call to use `interval_torque`, while its prediction continues to use the preceding logged command. That estimator integration remains separate from this data pipeline.

## Startup inspection

The first second is an inspection interval selected for this pipeline. It is recorded by `is_initial_transient`, and its samples remain available for training and scoring. It is a fixed diagnostic cutoff rather than an automatically estimated settling time. The default flags 100 samples in each episode.

| Episode | Startup `acc_x` minimum (m/s²) | Startup `acc_x` maximum (m/s²) | Largest absolute `acc_x` step (m/s²) | Step time (s) |
| --- | ---: | ---: | ---: | ---: |
| 1 | -9.345642 | 2.542056 | 9.335784 | 0.02 |
| 2 | -9.009999 | 2.498625 | 9.004250 | 0.02 |
| 3 | -5.649234 | 2.078034 | 5.647491 | 0.02 |
| 4 | -2.090744 | 1.705774 | 0.319066 | 0.02 |
| 5 | -2.472166 | 7.213838 | 7.207429 | 0.02 |

The largest acceleration steps occur immediately after the first feedback torque command takes effect. Their timing is consistent with the transition into torque control and excitation. Episode 4 has a much smaller initial step. These observations support preserving the startup response as part of the experiment. Per-episode signal ranges and population statistics for the first second and later samples are saved in `preprocessing_report.json`.

## Constant channels and input selection

`acc_z`, `gyro_x`, and `gyro_y` are exactly zero in all five episodes. The world constrains motion to rotation about Z with gravity in the XY plane, and the IMU has no configured noise. Those channels are consistent with the planar setup.

Feature selection uses only episodes 1, 2, and 3. Channels with a training range at or below 1e-12 are excluded from the input arrays. Their training values and per-episode ranges remain recorded for inspection. The resulting input order is

```python
["acc_x", "acc_y", "gyro_z", "interval_torque"]
```

The target order is

```python
["true_theta", "true_omega"]
```

The input arrays are built from the explicit feature list. Targets, episode identifiers, timestamps, transient flags, and the current command are available separately. The CSVs retain the full sensor schema for physical models and inspection.

## Unusual values and outlier policy

The report applies Tukey outer fences, Q1 - 3×IQR and Q3 + 3×IQR, to each candidate input channel and the original torque command. Quartiles are fitted using training episodes only. Each episode records flag counts, up to ten flagged timestamps per channel, and the largest adjacent-sample change.

The training-derived `acc_x` fences are approximately [-8.975291, 9.043839] m/s². Episodes 1 and 2 each flag the sample at 0.02 s. Their initial commands at 0.01 s and aligned torques at 0.02 s also exceed the respective outer fences. Episodes 3–5 have zero outer-fence flags. A statistical fence can leave a visible startup spike unflagged, as occurs in episodes 3 and 5.

Across the full dataset, `acc_y` spans 9.462308 to 9.814710 m/s², `gyro_z` spans -0.687401 to 0.775929 rad/s, and commanded torque spans -1.988844 to 2.576376 N m. Every command is within the collector's ±9.5 N m limit. Accelerometer readings include gravity and rotational acceleration, so acceleration magnitude is evaluated together with the simulated motion.

All flagged values are retained. The pipeline preserves the observed distribution, sampling rate, and waveform. Smoothing, clipping, synthetic noise, and interpolation are outside the applied transformations. Rejected timing or nonfinite values require investigation at the source.

## Episode split and normalization

| Split | Episodes | Physical rows | Windows | Input shape | Target shape |
| --- | --- | ---: | ---: | --- | --- |
| Training | 1, 2, 3 | 8,998 | 8,851 | `(8851, 50, 4)` | `(8851, 2)` |
| Validation | 4 | 2,999 | 2,950 | `(2950, 50, 4)` | `(2950, 2)` |
| Testing | 5 | 3,000 | 2,951 | `(2951, 50, 4)` | `(2951, 2)` |

For each retained feature, normalized value = (physical value - training mean) / training standard deviation. Statistics use all 8,998 training rows once, before overlapping windows are created. The standard deviation uses ddof=0. Every split uses these same stored statistics. Training values can be recovered as normalized value × standard deviation + mean, subject to float32 rounding in the input arrays.

| Feature | Training mean | Training population standard deviation |
| --- | ---: | ---: |
| `acc_x` | 0.009894457873 | 1.680451596321 |
| `acc_y` | 9.684710983968 | 0.066765402809 |
| `gyro_z` | 0.000074807718 | 0.310893220189 |
| `interval_torque` | -0.002720819205 | 0.462483996443 |

Targets retain their physical units and float64 representation. The normalization file records feature order, statistics, training episodes and count, excluded constants, target order and units, and source digest.

## Sliding windows and target alignment

The default window length is 50 samples at 100 Hz. The first and last timestamps within a window are 0.49 s apart. The stride is one sample. A window contains only past and current samples relative to its target.

For episode rows i through i+49, `X` contains the four normalized features at those rows and `y` contains the two reference states at row i+49. This implements current-state estimation. Each episode contributes floor((N - length) / stride) + 1 windows. Windows are constructed independently within each episode after assigning the splits. Every episode must be at least as long as the requested window.

The first 49 samples of each episode provide history for the first target. The CSVs retain those rows for EKF initialization and startup inspection. For a direct GRU/EKF metric comparison, score EKF estimates at the NPZ's `window_end_row` indices in the corresponding split CSV. Metrics can additionally use the saved transient flags when a specified startup exclusion is desired.

The `includes_initial_transient` array is true if any input sample is within the inspection interval. To identify targets inside that interval, index the CSV's `is_initial_transient` column using `window_end_row`.

## Saved artifacts and consumption

All generated files are under `dataset/processed/`.

| File | Contents |
| --- | --- |
| `train.csv`, `validation.csv`, `test.csv` | Validated physical-unit rows with aligned torque and transient flags |
| `train.npz`, `validation.npz`, `test.npz` | Normalized input sequences, physical-unit targets, and alignment metadata |
| `normalization_parameters.json` | Training-only feature selection and z-score parameters |
| `preprocessing_report.json` | Timing checks, transient summaries, ranges, outlier flags, settings, provenance, and artifact hashes |

Each NPZ contains the following arrays.

| Key | Shape or type | Meaning |
| --- | --- | --- |
| `X` | `(windows, length, features)`, float32 | Normalized sequence inputs |
| `y` | `(windows, 2)`, float64 | Physical-unit targets at each window endpoint |
| `episode_id` | `(windows,)`, int64 | Episode associated with each window |
| `window_start_row`, `window_end_row` | `(windows,)`, int64 | Zero-based row indices into the matching split CSV |
| `start_timestamp`, `target_timestamp` | `(windows,)`, float64 | Window start and target times within the episode |
| `includes_initial_transient` | `(windows,)`, boolean | At least one sample is within the startup inspection interval |
| `feature_names`, `target_names` | Unicode arrays | Explicit channel order |

Load the sequence arrays with

```python
import numpy as np

with np.load("dataset/processed/train.npz", allow_pickle=False) as data:
    X_train = data["X"]
    y_train = data["y"]
    feature_names = data["feature_names"].tolist()
```

`X_train` is already normalized. `y_train` contains angle in radians and angular velocity in rad/s. Frameworks that train with float32 targets can cast `y_train` when creating tensors.

Load the EKF table with

```python
import pandas as pd

table = pd.read_csv("dataset/processed/test.csv", float_precision="round_trip")
for episode_id, episode in table.groupby("episode_id", sort=False):
    measurements = episode[["acc_x", "acc_y", "gyro_z"]].to_numpy()
    commands = episode["torque"].to_numpy()
    measurement_torques = episode["interval_torque"].to_numpy()
    references = episode[["true_theta", "true_omega"]].to_numpy()
    # Initialize the estimator for this episode, then filter its measurements.
```

CSV export uses 17 significant digits. Pandas' round-trip parser preserves the exported floating-point values. All NPZ arrays load with `allow_pickle=False`.

The pipeline stages all files before replacing generated outputs and uses an exclusive lock to prevent concurrent publication. The report is published last and contains the hashes of the other artifacts. Verify those hashes before consuming outputs from a run that was interrupted during publication. A normal rerun replaces the generated artifacts. If a process is forcibly terminated, verify that it has exited before removing a stale `.preprocessing.lock` and rerunning.

## Verification and interpretation limits

Regression tests cover target exclusion, training-only fitting under perturbed held-out data, episode isolation, target alignment, within-episode torque shifts, invalid timing and schemas, exact CSV round trips, repeated outputs, and preservation of existing artifacts after invalid settings. Run the checks with

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

The tests are also discoverable by `pytest`. The source dataset's SHA-256 digest is `e77738c267a96ce251cd557367d55c34b2d0ef49259a644912dcf300c6fe00e2`.

The saved `gyro_z` and `true_omega` are exactly equal for all 14,997 rows, so copying the gyro yields zero velocity error on these recordings. This property survives preprocessing. `interval_torque` comes from a feedback controller using the preceding true state, so the inputs retain information about that collection policy. These recordings represent five runs of the same excitation family over an angle range of approximately ±0.214 rad. Their episode split measures performance within that simulated collection setting.
