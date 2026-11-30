#!/usr/bin/env python3
"""Evaluate noise-trained checkpoints against the frozen clean/EKF benchmark."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from analysis.compare_estimators import digest, score_predictions, summarize, write_json
from models.inference import predict_windows
from models.lstm import load_estimator as load_lstm
from models.mlp import load_estimator as load_mlp
from preprocess import DATA, TARGETS, prepare, read_data, windows


BASE = ROOT / "results/model_comparison/current_baselines"
MODEL_NAMES = ["MLP clean", "MLP noise-trained", "LSTM clean", "LSTM noise-trained",
               "EKF clean", "EKF noise-aware"]


def training_effect(summary):
    records = []
    for family in ["MLP", "LSTM"]:
        clean = summary[summary.model == family + " clean"]
        noisy = summary[summary.model == family + " noise-trained"]
        merged = clean.merge(noisy, on=["condition", "scale"], suffixes=("_clean", "_noisy"), validate="one_to_one")
        for row in merged.itertuples():
            result = {"family": family, "condition": row.condition, "scale": row.scale}
            for metric, label in [("angle_rmse_mean", "angle"), ("omega_rmse_mean", "omega"), ("joint_mse_mean", "joint")]:
                before, after = getattr(row, metric + "_clean"), getattr(row, metric + "_noisy")
                result[label + "_clean_training"] = before
                result[label + "_noise_training"] = after
                result[label + "_improvement_percent"] = 100 * (before - after) / before
            records.append(result)
    return pd.DataFrame(records)


def plot(summary, output):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/pendulum-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conditions = [("clean", 1), ("noise", 1), ("noise", 3), ("torque_noise", 1)]
    labels = ["Clean test inputs", "Sensor noise 1x", "Sensor noise 3x", "Torque input noise"]
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for ax, field, unit in [(axes[0], "angle_rmse_mean", "Angle RMSE (rad)"),
                            (axes[1], "omega_rmse_mean", "Angular velocity RMSE (rad/s)")]:
        for i, model in enumerate(MODEL_NAMES):
            values = [summary[(summary.model == model) & (summary.condition == c) & (summary.scale == s)][field].iloc[0]
                      for c, s in conditions]
            ax.bar(np.arange(4) + (i - 2.5) * .13, values, width=.13, label=model)
        ax.set_yscale("log")
        ax.set_ylabel(unit + ", log scale")
        ax.grid(axis="y", alpha=.25)
    axes[0].legend(ncol=3)
    axes[1].set_xticks(np.arange(4), labels)
    fig.suptitle("Clean and noise-trained estimators on episode 5, 2.05–30.00 s")
    fig.tight_layout()
    fig.savefig(output / "noise_training_comparison.png", dpi=160)
    plt.close(fig)


def run(output):
    base_run = json.loads((BASE / "run.json").read_text())
    base_protocol = json.loads((BASE / "protocol.json").read_text())
    if base_run["status"] != "complete":
        raise ValueError("Baseline comparison is incomplete")
    for name, expected in base_run["artifact_sha256"].items():
        if digest(BASE / name) != expected:
            raise ValueError(f"Baseline artifact hash mismatch: {name}")
    for name, expected in base_protocol["code_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Baseline inference source changed: {name}")
    if digest(DATA) != base_protocol["dataset_sha256"]:
        raise ValueError("Dataset differs from original comparison")
    base_metrics = pd.read_csv(BASE / "metrics.csv")
    base_metrics["model"] = base_metrics.model.replace({"MLP": "MLP clean", "LSTM": "LSTM clean"})
    models, checkpoints, paths = {}, {}, {}
    for family, loader in [("MLP", load_mlp), ("LSTM", load_lstm)]:
        old_path = ROOT / f"models/{family.lower()}/results/baseline_seed42/model.pt"
        if digest(old_path) != base_protocol["neural_checkpoints_sha256"][family]:
            raise ValueError(f"Clean {family} checkpoint changed")
        name = family + " noise-trained"
        path = ROOT / f"models/{family.lower()}/results/noise_augmented_seed42/model.pt"
        model, checkpoint = loader(path)
        _, clean_checkpoint = loader(old_path)
        if checkpoint["normalization"] != clean_checkpoint["normalization"]:
            raise ValueError("Noise-trained model normalization differs from clean baseline")
        if not np.array_equal(model.target_std.numpy().astype(float), base_protocol["joint_target_scales"]):
            raise ValueError("Target scaling changed between training regimes")
        if model.config["window_length"] != base_protocol["neural_window_length"]:
            raise ValueError("Window length changed between training regimes")
        if "augmentation" not in checkpoint["training_config"]:
            raise ValueError(f"{name} is missing augmentation metadata")
        models[name], checkpoints[name], paths[name] = model, checkpoint, path
    configs = [c["training_config"]["augmentation"] for c in checkpoints.values()]
    if configs[0] != configs[1]:
        raise ValueError("The two noise-trained models use different augmentation")
    normalization = next(iter(checkpoints.values()))["normalization"]
    features = normalization["feature_names"]
    if features != ["acc_x", "acc_y", "gyro_z", "interval_torque"]:
        raise ValueError("Unexpected input features")
    scaler = {"features": ["acc_x", "acc_y", "gyro_z", "torque"], "targets": TARGETS,
              "x_mean": [normalization["statistics"][f]["mean"] for f in features],
              "x_std": [normalization["statistics"][f]["std"] for f in features],
              "y_mean": [0, 0], "y_std": [1, 1]}
    raw = read_data()
    raw = raw[raw.episode_id == 5].copy()
    output.mkdir(parents=True, exist_ok=False)
    code = [Path(__file__), ROOT / "analysis/compare_estimators.py", ROOT / "models/noise.py"]
    protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_protocol_sha256": digest(BASE / "protocol.json"),
        "base_metrics_sha256": digest(BASE / "metrics.csv"),
        "dataset_sha256": digest(DATA), "cases": base_protocol["cases"],
        "score_start_s": base_protocol["score_start_s"], "score_end_s": base_protocol["score_end_s"],
        "joint_target_scales": base_protocol["joint_target_scales"],
        "noise_checkpoint_sha256": {name: digest(path) for name, path in paths.items()},
        "training_run_sha256": {name: digest(path.parent / "run.json") for name, path in paths.items()},
        "augmentation": configs[0], "code_sha256": {str(p.relative_to(ROOT)): digest(p) for p in code},
        "baseline_reuse": "Unchanged clean neural checkpoints and EKF scores from the hash-verified paired benchmark",
        "selection": "Frozen seed-42 checkpoints selected on clean validation episode 4, before noisy test evaluation",
        "limits": "One physical trajectory; repeated synthetic corruption seeds; EKFs alone receive a sensor-validity mask; EKF augmentation calibration includes bias/dropout whereas neural augmentation here is Gaussian noise only",
    }
    write_json(output / "protocol.json", protocol)
    write_json(output / "run.json", {"status": "running"})
    torch.set_num_threads(2)
    start = time.perf_counter()
    rows, predictions = [], []
    reference_times, reference_targets = None, None
    cases = base_protocol["cases"]
    for index, case in enumerate(cases):
        condition, scale, seed = case["condition"], case["scale"], case["seed"]
        frame = prepare(raw, lag=1, corruption=condition, scale=scale, seed=seed)
        x, _, meta = windows(frame, [5], scaler, base_protocol["neural_window_length"])
        keep = meta.timestamp.to_numpy() >= base_protocol["score_start_s"]
        times = meta.loc[keep, "timestamp"].to_numpy()
        reference = frame[frame.timestamp >= base_protocol["score_start_s"]]
        actual = reference[TARGETS].to_numpy()
        if not np.array_equal(times, reference.timestamp.to_numpy()):
            raise ValueError("Scoring timestamps differ")
        if reference_times is None:
            reference_times, reference_targets = times, actual
        if not np.array_equal(times, reference_times) or not np.array_equal(actual, reference_targets):
            raise ValueError("Corruption changed references or scoring support")
        old_rows = base_metrics[(base_metrics.condition == condition) & (base_metrics.scale == scale)
                                & (base_metrics.corruption_seed == seed)]
        if len(old_rows) != 4 or not old_rows.samples.eq(len(actual)).all():
            raise ValueError("Missing paired baseline measurements")
        for name, model in models.items():
            estimates = predict_windows(model, x[keep])
            row = dict(condition=condition, scale=scale, corruption_seed=seed, model=name,
                       samples=len(actual), status="ok")
            row.update(score_predictions(actual, estimates, np.array(base_protocol["joint_target_scales"])))
            rows.append(row)
            if condition in ["clean", "noise"] and seed == base_protocol["first_corruption_seed"]:
                predictions.append(pd.DataFrame(dict(condition=condition, scale=scale, corruption_seed=seed,
                    model=name, episode_id=5, timestamp=times, true_theta=actual[:, 0], true_omega=actual[:, 1],
                    theta_est=estimates[:, 0], omega_est=estimates[:, 1])))
        if (index + 1) % 20 == 0 or index + 1 == len(cases):
            print(f"Evaluated noise-trained models on {index + 1}/{len(cases)} cases", flush=True)
    metrics = pd.concat([base_metrics, pd.DataFrame(rows)], ignore_index=True)
    summary, winners = summarize(metrics)
    metrics.to_csv(output / "metrics.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    winners.to_csv(output / "trial_winners.csv", index=False)
    training_effect(summary).to_csv(output / "training_effect.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "representative_predictions.csv", index=False)
    plot(summary, output)
    artifacts = ["protocol.json", "metrics.csv", "summary.csv", "trial_winners.csv", "training_effect.csv",
                 "representative_predictions.csv", "noise_training_comparison.png"]
    write_json(output / "run.json", {
        "status": "complete", "cases": len(cases), "models": len(MODEL_NAMES), "metric_rows": len(metrics),
        "failures": int(metrics.status.ne("ok").sum()), "elapsed_seconds": time.perf_counter() - start,
        "artifact_sha256": {name: digest(output / name) for name in artifacts},
    })
    print(summary[(summary.condition.isin(["clean", "noise"]))][[
        "condition", "scale", "model", "angle_rmse_mean", "omega_rmse_mean"]].to_string(index=False))
    print(f"Saved comparison to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/model_comparison/noise_training_seed42")
    run(parser.parse_args().output_dir)


if __name__ == "__main__":
    main()
