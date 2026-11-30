#!/usr/bin/env python3
"""Compare frozen MLP, LSTM and EKF baselines under controlled sensor changes."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from ekf_model import PendulumPhysics, estimate_episode
from models.inference import predict_windows
from models.lstm import load_estimator as load_lstm
from models.mlp import load_estimator as load_mlp
from preprocess import DATA, TARGETS, prepare, read_data, windows


CONDITIONS = [
    ("clean", 1), ("acc_noise", 1), ("gyro_noise", 1), ("noise", 1),
    ("noise", 3), ("bias", 1), ("drift", 1), ("dropout", 1),
    ("delay", 1), ("rate50", 1), ("rate25", 1), ("torque_noise", 1),
]
STOCHASTIC = {"acc_noise", "gyro_noise", "noise", "dropout", "torque_noise"}
MODELS = ["MLP", "LSTM", "EKF clean", "EKF noise-aware"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def make_cases(trials, seed):
    cases = []
    for condition, scale in CONDITIONS:
        seeds = range(seed, seed + trials) if condition in STOCHASTIC else [seed]
        cases.extend((condition, scale, s) for s in seeds)
    for condition in ["bias", "drift"]:
        for scale in [-3, -2, -1, -0.5, -0.25, 0.25, 0.5, 2, 3]:
            cases.append((condition, scale, seed))
    return cases


def score_predictions(actual, predicted, scales):
    if predicted.shape != actual.shape or not np.isfinite(predicted).all():
        raise FloatingPointError("Estimator returned invalid predictions")
    error = predicted - actual
    rmse = np.sqrt(np.mean(error**2, axis=0))
    mae = np.mean(np.abs(error), axis=0)
    return {
        "angle_rmse_rad": float(rmse[0]), "omega_rmse_rad_s": float(rmse[1]),
        "angle_mae_rad": float(mae[0]), "omega_mae_rad_s": float(mae[1]),
        "joint_standardized_mse": float(np.mean((error / scales)**2)),
        "wrapped_angle_rmse_rad": float(np.sqrt(np.mean(np.arctan2(np.sin(error[:, 0]), np.cos(error[:, 0]))**2))),
        "angle_error_over_pi_fraction": float(np.mean(np.abs(error[:, 0]) > np.pi)),
    }


def summarize(metrics):
    keys = ["condition", "scale", "model"]
    summary = metrics.groupby(keys, sort=False).agg(
        trials=("status", "size"), successful_trials=("status", lambda s: int((s == "ok").sum())),
        samples_per_trial=("samples", "min"),
        angle_rmse_mean=("angle_rmse_rad", "mean"), angle_rmse_std=("angle_rmse_rad", "std"),
        omega_rmse_mean=("omega_rmse_rad_s", "mean"), omega_rmse_std=("omega_rmse_rad_s", "std"),
        joint_mse_mean=("joint_standardized_mse", "mean"),
        branch_fraction_mean=("angle_error_over_pi_fraction", "mean"),
        wrapped_angle_rmse_mean=("wrapped_angle_rmse_rad", "mean"),
    ).reset_index()
    summary[["angle_rmse_std", "omega_rmse_std"]] = summary[["angle_rmse_std", "omega_rmse_std"]].fillna(0)
    winners = []
    for (condition, scale, seed), group in metrics.groupby(["condition", "scale", "corruption_seed"], sort=False):
        good = group[group.status == "ok"]
        row = {"condition": condition, "scale": scale, "corruption_seed": seed}
        for label, column in [("angle", "angle_rmse_rad"), ("omega", "omega_rmse_rad_s"), ("joint", "joint_standardized_mse")]:
            row[label + "_winner"] = good.loc[good[column].idxmin(), "model"] if len(good) else "all failed"
        winners.append(row)
    return summary, pd.DataFrame(winners)


def plot_summary(summary, output):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/pendulum-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Clean", "Acc noise", "Gyro noise", "Noise", "High noise", "Bias", "Drift",
              "Dropouts", "30 ms delay", "50 Hz", "25 Hz", "Torque noise"]
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    x = np.arange(len(CONDITIONS))
    for ax, field, unit in [(axes[0], "angle_rmse_mean", "Angle RMSE (rad)"),
                            (axes[1], "omega_rmse_mean", "Angular velocity RMSE (rad/s)")]:
        for i, name in enumerate(MODELS):
            values = [summary[(summary.model == name) & (summary.condition == c) & (summary.scale == s)][field].iloc[0]
                      for c, s in CONDITIONS]
            ax.bar(x + (i - 1.5) * 0.2, values, width=0.2, label=name)
        ax.set_yscale("log")
        ax.set_ylabel(unit + ", log scale")
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(ncol=4)
    axes[1].set_xticks(x, labels, rotation=25, ha="right")
    fig.suptitle("Frozen estimators on episode 5, 2.05–30.00 s")
    fig.tight_layout()
    fig.savefig(output / "condition_comparison.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, condition in zip(axes, ["bias", "drift"]):
        for name in MODELS:
            group = summary[(summary.model == name) & (summary.condition == condition)].sort_values("scale")
            ax.plot(group.scale, group.joint_mse_mean, marker="o", label=name)
        ax.set(title=condition.capitalize(), xlabel="Signed corruption multiplier", yscale="log")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Joint standardized MSE, log scale")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output / "bias_drift_sweep.png", dpi=160)
    plt.close(fig)


def run(output, trials=10, seed=910):
    if trials < 1:
        raise ValueError("Noise trial count must be positive")
    model_paths = {
        "MLP": ROOT / "models/mlp/results/baseline_seed42/model.pt",
        "LSTM": ROOT / "models/lstm/results/baseline_seed42/model.pt",
    }
    mlp, mc = load_mlp(model_paths["MLP"])
    lstm, lc = load_lstm(model_paths["LSTM"])
    if mc["normalization"] != lc["normalization"] or mlp.config["window_length"] != lstm.config["window_length"]:
        raise ValueError("Neural baseline preprocessing or window lengths differ")
    if not torch.equal(mlp.target_std, lstm.target_std):
        raise ValueError("Neural baselines use different training target scales")
    normalization = mc["normalization"]
    feature_names = ["acc_x", "acc_y", "gyro_z", "interval_torque"]
    if normalization["feature_names"] != feature_names:
        raise ValueError("Unexpected neural input channels")
    if digest(DATA) != normalization["source_sha256"]:
        raise ValueError("Dataset differs from neural training provenance")
    ekf_path = ROOT / "results/ekf_comparison/frozen_ekf_configs.json"
    existing_protocol = json.loads((ekf_path.parent / "protocol.json").read_text())
    if existing_protocol["dataset_sha256"] != digest(DATA):
        raise ValueError("Dataset differs from EKF calibration provenance")
    configs = json.loads(ekf_path.read_text())
    ekfs = {"EKF clean": configs["A_clean"], "EKF noise-aware": configs["A_augmented"]}
    scaler = {
        "features": ["acc_x", "acc_y", "gyro_z", "torque"], "targets": TARGETS,
        "x_mean": [normalization["statistics"][f]["mean"] for f in feature_names],
        "x_std": [normalization["statistics"][f]["std"] for f in feature_names],
        "y_mean": [0, 0], "y_std": [1, 1],
    }
    raw = read_data()
    raw = raw[raw.episode_id == 5].copy()
    scales = mlp.target_std.numpy().astype(float)
    cases = make_cases(trials, seed)
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=False)
    code = [Path(__file__), ROOT / "preprocess.py", ROOT / "ekf_model.py", ROOT / "gru_model.py",
            ROOT / "models/inference.py", ROOT / "models/mlp/model.py", ROOT / "models/lstm/model.py"]
    protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": digest(DATA), "episode": 5, "score_start_s": 2.05,
        "score_end_s": 30.0, "noise_trials": trials, "first_corruption_seed": seed,
        "cases": [{"condition": c, "scale": s, "seed": k} for c, s, k in cases],
        "neural_checkpoints_sha256": {name: digest(p) for name, p in model_paths.items()},
        "ekf_config_sha256": digest(ekf_path), "ekf_configs": ekfs,
        "physics": asdict(PendulumPhysics()), "inertia_kg_m2": PendulumPhysics().inertia,
        "code_sha256": {str(p.relative_to(ROOT)): digest(p) for p in code},
        "joint_score": "Mean squared angle/velocity error divided by training target variances",
        "joint_target_scales": scales.tolist(), "neural_window_length": mlp.config["window_length"],
        "ekf_history": "Streaming filter reset once at the beginning of the episode",
        "availability": "EKF uses sensor_valid to skip stale/missing updates; neural checkpoints have four inputs without a validity flag",
        "torque_alignment": "Previous command, prepare(lag=1), identical for all models",
        "training": "Frozen checkpoints and existing validation-selected EKF configurations",
        "software": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "numpy": np.__version__, "pandas": pd.__version__},
    }
    write_json(output / "protocol.json", protocol)
    write_json(output / "run.json", {"status": "running"})
    rows = []
    start = time.perf_counter()
    baseline_times = None
    baseline_targets = None
    for index, (condition, scale, case_seed) in enumerate(cases):
        frame = prepare(raw, lag=1, corruption=condition, scale=scale, seed=case_seed)
        x, _, meta = windows(frame, [5], scaler, mlp.config["window_length"])
        window_keep = meta.timestamp.to_numpy() >= 2.05
        frame_keep = frame.timestamp.to_numpy() >= 2.05
        x = x[window_keep]
        times = meta.loc[window_keep, "timestamp"].to_numpy()
        actual = frame.loc[frame_keep, TARGETS].to_numpy()
        if not np.array_equal(times, frame.loc[frame_keep, "timestamp"].to_numpy()):
            raise ValueError("Estimator scoring timestamps differ")
        if baseline_times is None:
            baseline_times, baseline_targets = times, actual
        if not np.array_equal(times, baseline_times) or not np.array_equal(actual, baseline_targets):
            raise ValueError("A corruption changed scoring support or reference targets")
        for name in MODELS:
            row = {"condition": condition, "scale": scale, "corruption_seed": case_seed,
                   "model": name, "samples": len(actual), "status": "ok"}
            try:
                if name in ekfs:
                    prediction = estimate_episode(frame, ekfs[name])[frame_keep]
                else:
                    prediction = predict_windows(mlp if name == "MLP" else lstm, x)
                row.update(score_predictions(actual, prediction, scales))
            except (FloatingPointError, np.linalg.LinAlgError) as error:
                row.update(status="failed", failure=str(error))
            rows.append(row)
        if index == 0 or (index + 1) % 10 == 0 or index + 1 == len(cases):
            print(f"Evaluated {index+1}/{len(cases)} cases", flush=True)
    metrics = pd.DataFrame(rows)
    summary, winners = summarize(metrics)
    metrics.to_csv(output / "metrics.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    winners.to_csv(output / "trial_winners.csv", index=False)
    plot_summary(summary, output)
    artifacts = ["protocol.json", "metrics.csv", "summary.csv", "trial_winners.csv",
                 "condition_comparison.png", "bias_drift_sweep.png"]
    write_json(output / "run.json", {
        "status": "complete", "cases": len(cases), "metric_rows": len(metrics),
        "failures": int((metrics.status != "ok").sum()), "elapsed_seconds": time.perf_counter() - start,
        "artifact_sha256": {name: digest(output / name) for name in artifacts},
    })
    core = pd.concat([summary[(summary.condition == c) & (summary.scale == s)] for c, s in CONDITIONS])
    print(core[["condition", "scale", "model", "angle_rmse_mean", "omega_rmse_mean", "joint_mse_mean"]].to_string(index=False))
    print(f"Saved comparison to {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/model_comparison/current_baselines")
    parser.add_argument("--noise-trials", type=int, default=10)
    parser.add_argument("--seed", type=int, default=910)
    args = parser.parse_args()
    run(args.output_dir, args.noise_trials, args.seed)


if __name__ == "__main__":
    main()
