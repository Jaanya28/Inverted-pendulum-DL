#!/usr/bin/env python3
"""Prepare physical-unit episode tables and normalized GRU windows.

Run from any directory. See documentation/preprocessing.md for signal timing,
array shapes, diagnostics, and the decisions behind the default settings.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"train": [1, 2, 3], "validation": [4], "test": [5]}
SENSOR_COLUMNS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
TARGETS = ["true_theta", "true_omega"]
RAW_COLUMNS = ["timestamp", *SENSOR_COLUMNS, "torque", *TARGETS, "episode_id"]
CANDIDATE_FEATURES = [*SENSOR_COLUMNS, "interval_torque"]
UNITS = {
    **{name: "m/s^2" for name in SENSOR_COLUMNS[:3]},
    **{name: "rad/s" for name in SENSOR_COLUMNS[3:]},
    "interval_torque": "N m",
}


def validate_dataset(frame: pd.DataFrame, dt: float) -> pd.DataFrame:
    """Reject invalid timing or values without sorting, resampling, or imputation."""
    missing = set(RAW_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    frame = frame.loc[:, RAW_COLUMNS].apply(pd.to_numeric, errors="raise").copy()
    if frame.empty or not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Dataset must be nonempty and contain only finite numeric values")
    ids = frame["episode_id"].to_numpy()
    if not np.equal(ids, np.floor(ids)).all():
        raise ValueError("Episode IDs must be integers")
    frame["episode_id"] = frame["episode_id"].astype(np.int64)
    if set(frame["episode_id"]) != {1, 2, 3, 4, 5}:
        raise ValueError("Expected exactly episodes 1, 2, 3, 4, and 5")
    starts = frame.loc[frame["episode_id"].ne(frame["episode_id"].shift()), "episode_id"]
    if starts.duplicated().any():
        raise ValueError("Each episode must occupy one contiguous block of rows")
    for episode_id, group in frame.groupby("episode_id", sort=False):
        times = group["timestamp"].to_numpy()
        differences = np.diff(times)
        if len(times) < 2 or times[0] < 0 or np.any(differences <= 0):
            raise ValueError(f"Episode {episode_id} has insufficient or non-increasing timestamps")
        if not np.allclose(differences, dt, rtol=0, atol=1e-7):
            raise ValueError(f"Episode {episode_id} has a sampling gap or a timestep different from {dt}")
    return frame


def align_signals(frame: pd.DataFrame, transient_seconds: float) -> pd.DataFrame:
    """Associate IMU samples with the torque applied over the preceding step."""
    frame = frame.copy()
    # The collector explicitly sets torque to zero before recording begins.
    frame["interval_torque"] = frame.groupby("episode_id", sort=False)["torque"].shift().fillna(0.0)
    frame["is_initial_transient"] = frame["timestamp"] <= transient_seconds
    return frame


def fit_normalization(training: pd.DataFrame) -> dict:
    """Select nonconstant channels and fit population statistics on training rows."""
    features = []
    statistics = {}
    constants = {}
    for name in CANDIDATE_FEATURES:
        values = training[name].to_numpy(dtype=np.float64)
        if np.ptp(values) <= 1e-12:
            constants[name] = {"training_value": float(values[0]), "training_range": float(np.ptp(values))}
            continue
        features.append(name)
        statistics[name] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "unit": UNITS[name],
        }
    if not features:
        raise ValueError("No varying input features remain in the training data")
    return {
        "schema_version": 1,
        "method": "z_score",
        "formula": "(x - mean) / std",
        "std_ddof": 0,
        "training_episodes": SPLITS["train"],
        "training_rows": len(training),
        "feature_names": features,
        "statistics": statistics,
        "dropped_constant_features": constants,
        "constant_range_tolerance": 1e-12,
        "target_names": TARGETS,
        "target_units": ["rad", "rad/s"],
        "targets_normalized": False,
    }


def make_windows(frame: pd.DataFrame, normalization: dict, length: int, stride: int) -> dict:
    """Build causal windows with a current-state target at each window's end."""
    features = normalization["feature_names"]
    means = np.array([normalization["statistics"][name]["mean"] for name in features])
    scales = np.array([normalization["statistics"][name]["std"] for name in features])
    chunks = []
    for episode_id, group in frame.groupby("episode_id", sort=False):
        if len(group) < length:
            raise ValueError(f"Episode {episode_id} is shorter than window length {length}")
        values = (group[features].to_numpy(dtype=np.float64) - means) / scales
        # NumPy places the sliding axis last, so transpose to [window, time, feature].
        windows = np.lib.stride_tricks.sliding_window_view(values, length, axis=0)
        windows = windows.transpose(0, 2, 1)[::stride]
        starts = np.arange(0, len(group) - length + 1, stride)
        ends = starts + length - 1
        rows = group.index.to_numpy()
        times = group["timestamp"].to_numpy()
        chunks.append({
            "X": windows.astype(np.float32),
            "y": group[TARGETS].to_numpy(dtype=np.float64)[ends],
            "episode_id": np.full(len(starts), episode_id, dtype=np.int64),
            "window_start_row": rows[starts],
            "window_end_row": rows[ends],
            "start_timestamp": times[starts],
            "target_timestamp": times[ends],
            "includes_initial_transient": group["is_initial_transient"].to_numpy()[starts],
        })
    arrays = {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}
    if not np.isfinite(arrays["X"]).all():
        raise ValueError("Normalization produced nonfinite float32 inputs")
    arrays["feature_names"] = np.array(features)
    arrays["target_names"] = np.array(TARGETS)
    return arrays


def summarize_signals(frame: pd.DataFrame, columns: list[str]) -> dict:
    if frame.empty:
        return {}
    return {
        name: {"min": float(frame[name].min()), "max": float(frame[name].max()),
               "mean": float(frame[name].mean()), "std": float(frame[name].std(ddof=0))}
        for name in columns
    }


def inspect_data(frame: pd.DataFrame, normalization: dict) -> dict:
    """Record startup behavior and flag unusual values using training-only fences."""
    training = frame[frame["episode_id"].isin(SPLITS["train"])]
    columns = [*CANDIDATE_FEATURES, "torque"]
    fences = {}
    for name in columns:
        q1, q3 = training[name].quantile([0.25, 0.75]).to_numpy()
        fences[name] = {"lower": float(q1 - 3 * (q3 - q1)), "upper": float(q3 + 3 * (q3 - q1))}
    episodes = {}
    for episode_id, group in frame.groupby("episode_id", sort=True):
        initial = group[group["is_initial_transient"]]
        later = group[~group["is_initial_transient"]]
        outliers = {}
        for name in columns:
            fence = fences[name]
            unusual = group[(group[name] < fence["lower"]) | (group[name] > fence["upper"])]
            jumps = group[name].diff().abs().dropna()
            jump_row = jumps.idxmax()
            outliers[name] = {
                "count": len(unusual),
                "timestamps_first_10": unusual["timestamp"].head(10).tolist(),
                "largest_absolute_step": float(jumps.loc[jump_row]),
                "largest_step_timestamp": float(group.loc[jump_row, "timestamp"]),
            }
        episodes[str(episode_id)] = {
            "rows": len(group),
            "first_timestamp": float(group["timestamp"].iloc[0]),
            "last_timestamp": float(group["timestamp"].iloc[-1]),
            "initial_theta_rad": float(group["true_theta"].iloc[0]),
            "min_dt": float(group["timestamp"].diff().min()),
            "max_dt": float(group["timestamp"].diff().max()),
            "initial_transient_rows": len(initial),
            "initial_transient_signals": summarize_signals(initial, columns + TARGETS),
            "later_signals": summarize_signals(later, columns + TARGETS),
            "outlier_flags": outliers,
        }
    error = frame["gyro_z"] - frame["true_omega"]
    return {
        "rows": len(frame),
        "validation": {"all_values_finite": True, "timestamps_strictly_increasing_per_episode": True,
                       "uniform_sampling_per_episode": True, "contiguous_episode_blocks": True},
        "signal_ranges": summarize_signals(frame, columns + TARGETS),
        "constant_channel_ranges_by_episode": {
            name: {str(ep): {"min": float(group[name].min()), "max": float(group[name].max())}
                   for ep, group in frame.groupby("episode_id")}
            for name in normalization["dropped_constant_features"]
        },
        "outlier_method": "Training episodes only, Tukey outer fences Q1 - 3*IQR and Q3 + 3*IQR; flag only",
        "outlier_fences": fences,
        "torque_command_limit_exceedances": int((frame["torque"].abs() > 9.5 + 1e-8).sum()),
        "gyro_z_vs_true_omega": {"exact_match": bool((error == 0).all()),
                                 "rmse_rad_s": float(np.sqrt(np.mean(error**2)))},
        "episodes": episodes,
    }


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(dataset: Path, output_dir: Path, window_length: int = 50, stride: int = 1,
        dt: float = 0.01, transient_seconds: float = 1.0) -> dict:
    if window_length < 1 or stride < 1:
        raise ValueError("Window length and stride must be positive integers")
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(transient_seconds) or transient_seconds < 0:
        raise ValueError("Timestep must be positive and transient duration must be nonnegative")
    filenames = [f"{name}.{extension}" for name in SPLITS for extension in ("csv", "npz")]
    filenames += ["normalization_parameters.json", "preprocessing_report.json"]
    if dataset.resolve() in {(output_dir / name).resolve() for name in filenames}:
        raise ValueError("The source dataset cannot also be an output file")
    source_bytes = dataset.read_bytes()
    raw = validate_dataset(pd.read_csv(io.BytesIO(source_bytes), float_precision="round_trip"), dt)
    frame = align_signals(raw, transient_seconds)
    tables = {name: frame[frame["episode_id"].isin(ids)].reset_index(drop=True)
              for name, ids in SPLITS.items()}
    normalization = fit_normalization(tables["train"])
    arrays = {name: make_windows(table, normalization, window_length, stride)
              for name, table in tables.items()}
    normalization["source_sha256"] = sha256(source_bytes)
    report = inspect_data(frame, normalization)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    report.update({
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_file": str(dataset.resolve()),
        "source_sha256": normalization["source_sha256"],
        "script_sha256": sha256(Path(__file__).read_bytes()),
        "git_commit": revision.stdout.strip() if revision.returncode == 0 else None,
        "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "configuration": {"dt_seconds": dt, "window_length": window_length, "stride": stride,
                          "target_alignment": "final sample of each input window",
                          "initial_transient_seconds": transient_seconds,
                          "initial_interval_torque_Nm": 0.0,
                          "torque_alignment": "interval_torque[k] = torque[k-1] within each episode",
                          "rows_removed": 0, "clipping": False, "imputation": False,
                          "resampling": False, "shuffle": False},
        "splits": {name: {"episodes": SPLITS[name], "rows": len(tables[name]),
                          "windows": len(arrays[name]["X"]), "X_shape": list(arrays[name]["X"].shape),
                          "y_shape": list(arrays[name]["y"].shape)} for name in SPLITS},
    })
    output_dir.mkdir(parents=True, exist_ok=True)
    # Concurrent writers fail before publishing. Stage every deliverable first.
    lock = output_dir / ".preprocessing.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise RuntimeError(f"Preprocessing output is locked: {lock}") from error
    os.close(descriptor)
    try:
        with tempfile.TemporaryDirectory(prefix=".preprocessing-", dir=output_dir) as temporary:
            stage = Path(temporary)
            for name, table in tables.items():
                table.to_csv(stage / f"{name}.csv", index=False, float_format="%.17g")
                np.savez_compressed(stage / f"{name}.npz", **arrays[name])
            write_json(stage / "normalization_parameters.json", normalization)
            report["output_sha256"] = {name: sha256((stage / name).read_bytes())
                                       for name in filenames if name != "preprocessing_report.json"}
            write_json(stage / "preprocessing_report.json", report)
            # Publish the report last. Its hashes identify the complete generation.
            for name in filenames:
                os.replace(stage / name, output_dir / name)
    finally:
        lock.unlink()
    for name, info in report["splits"].items():
        print(f"{name}: {info['rows']} rows, X {tuple(info['X_shape'])}, y {tuple(info['y_shape'])}")
    print(f"Saved prepared datasets to {output_dir.resolve()}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset/raw/pendulum_dataset_5episodes_gt.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dataset/processed")
    parser.add_argument("--window-length", type=int, default=50)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--dt", type=float, default=0.01, help="Expected sampling interval in seconds")
    parser.add_argument("--transient-seconds", type=float, default=1.0, help="Flag samples at or before this time; retain them")
    args = parser.parse_args()
    try:
        run(args.dataset, args.output_dir, args.window_length, args.stride, args.dt, args.transient_seconds)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Preprocessing failed: {error}\n")


if __name__ == "__main__":
    main()
