#!/usr/bin/env python3
"""Train the fixed-pivot pendulum RNN and evaluate a validation-selected checkpoint."""

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models.rnn.model import RNNEstimator, load_estimator, normalize_windows, predict_windows
from scripts.preprocessing import ROOT, SPLITS, TARGETS


FEATURES = ["acc_x", "acc_y", "gyro_z", "interval_torque"]
MODEL_DIR = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_manifest(data_dir):
    report = json.loads((data_dir / "preprocessing_report.json").read_text())
    normalization = json.loads((data_dir / "normalization_parameters.json").read_text())
    for name, expected in report["output_sha256"].items():
        if digest(data_dir / name) != expected:
            raise ValueError(f"Prepared artifact hash mismatch: {name}")
    if normalization["feature_names"] != FEATURES or normalization["target_names"] != TARGETS:
        raise ValueError("Expected the documented four sensor/input features and two separate targets")
    if normalization["training_episodes"] != SPLITS["train"] or normalization["targets_normalized"]:
        raise ValueError("Prepared data must use training-only input normalization and physical-unit targets")
    return report, normalization


def load_split(data_dir, split, normalization, window_length):
    """Check each NPZ against its physical table, including every window boundary."""
    with np.load(data_dir / f"{split}.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    table = pd.read_csv(data_dir / f"{split}.csv", float_precision="round_trip")
    inputs, targets = arrays["X"], arrays["y"]
    if arrays["feature_names"].tolist() != FEATURES or arrays["target_names"].tolist() != TARGETS:
        raise ValueError(f"Unexpected feature or target order in {split}")
    if inputs.ndim != 3 or inputs.shape[1:] != (window_length, len(FEATURES)) or targets.shape != (len(inputs), 2) or len(inputs) == 0:
        raise ValueError(f"Invalid sequence/target shapes in {split}")
    if not np.isfinite(inputs).all() or not np.isfinite(targets).all():
        raise ValueError(f"Nonfinite inputs or targets in {split}")
    if set(arrays["episode_id"]) != set(SPLITS[split]) or set(table.episode_id) != set(SPLITS[split]):
        raise ValueError(f"Incorrect episode partition in {split}")
    starts, ends = arrays["window_start_row"], arrays["window_end_row"]
    if starts.dtype.kind not in "iu" or ends.dtype.kind not in "iu" or starts.shape != (len(inputs),) or ends.shape != (len(inputs),):
        raise ValueError(f"Invalid window row indices in {split}")
    if np.any(starts < 0) or np.any(ends >= len(table)) or not np.equal(ends - starts, window_length - 1).all():
        raise ValueError(f"Invalid window bounds in {split}")
    indices = starts[:, None] + np.arange(window_length)
    if not np.equal(table.episode_id.to_numpy()[indices], arrays["episode_id"][:, None]).all():
        raise ValueError(f"A window crosses an episode boundary in {split}")
    if not np.array_equal(targets, table[TARGETS].to_numpy()[ends]):
        raise ValueError(f"Targets differ from the window endpoints in {split}")
    if not np.array_equal(arrays["target_timestamp"], table.timestamp.to_numpy()[ends]):
        raise ValueError(f"Target timestamps differ from the window endpoints in {split}")
    expected = normalize_windows(table[FEATURES].to_numpy()[indices], normalization)
    if not np.array_equal(inputs, expected):
        raise ValueError(f"Normalized features differ from the physical input columns in {split}")
    return arrays, table


def loss_on_dataset(model, loader):
    model.eval()
    total = 0.0
    with torch.inference_mode():
        for inputs, targets in loader:
            loss = ((model(inputs) - targets) / model.target_std).square().mean()
            total += loss.item() * len(inputs)
    return total / len(loader.dataset)


def train_model(training, validation, normalization, output_dir, config, provenance):
    """Choose weights solely by validation standardized MSE."""
    target_mean = training["y"].mean(axis=0)
    target_std = training["y"].std(axis=0, ddof=0)
    target_std = np.where(target_std > 1e-12, target_std, 1.0)
    model = RNNEstimator(hidden_size=config["hidden_size"], num_layers=config["num_layers"],
                          window_length=training["X"].shape[1], target_mean=target_mean, target_std=target_std)
    generator = torch.Generator().manual_seed(config["seed"])
    train_loader = DataLoader(TensorDataset(torch.from_numpy(training["X"]), torch.tensor(training["y"], dtype=torch.float32)),
                              batch_size=config["batch_size"], shuffle=True, generator=generator)
    validation_loader = DataLoader(TensorDataset(torch.from_numpy(validation["X"]), torch.tensor(validation["y"], dtype=torch.float32)),
                                   batch_size=config["batch_size"], shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=1e-5)
    best_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history = []
    with (output_dir / "history.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["epoch", "train_loss", "validation_loss", "seconds"])
        writer.writeheader()
        for epoch in range(1, config["epochs"] + 1):
            start = time.perf_counter()
            model.train()
            total = 0.0
            for inputs, targets in train_loader:
                optimizer.zero_grad(set_to_none=True)
                loss = ((model(inputs) - targets) / model.target_std).square().mean()
                if not torch.isfinite(loss):
                    raise ValueError("Training loss became nonfinite")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                total += loss.item() * len(inputs)
            val_loss = loss_on_dataset(model, validation_loader)
            if not np.isfinite(val_loss):
                raise ValueError("Validation loss became nonfinite")
            row = {"epoch": epoch, "train_loss": total / len(train_loader.dataset),
                   "validation_loss": val_loss, "seconds": time.perf_counter() - start}
            history.append(row)
            writer.writerow(row)
            file.flush()
            if val_loss < best_loss - 1e-6:
                best_loss, best_epoch, stale_epochs = val_loss, epoch, 0
                checkpoint = {"schema_version": 1, "model_type": "RNN", "model_config": model.config,
                              "state_dict": model.state_dict(), "normalization": normalization,
                              "feature_names": FEATURES, "target_names": TARGETS,
                              "training_config": config, "best_epoch": best_epoch,
                              "validation_loss": best_loss, "provenance": provenance}
                temporary = output_dir / "model.pt.tmp"
                torch.save(checkpoint, temporary)
                os.replace(temporary, output_dir / "model.pt")
            else:
                stale_epochs += 1
            if epoch == 1 or epoch % 5 == 0:
                print(f"Epoch {epoch:3d}  train {row['train_loss']:.6f}  validation {val_loss:.6f}  best epoch {best_epoch}", flush=True)
            if stale_epochs >= config["patience"]:
                print(f"Early stopping at epoch {epoch}", flush=True)
                break
    selected, _ = load_estimator(output_dir / "model.pt")
    return selected, history, best_epoch


def metric_row(model, split, targets, predictions):
    errors = np.asarray(predictions) - np.asarray(targets)
    rmse = np.sqrt(np.mean(errors**2, axis=0))
    mae = np.mean(np.abs(errors), axis=0)
    return {"model": model, "split": split, "samples": len(targets),
            "theta_rmse_rad": float(rmse[0]), "omega_rmse_rad_s": float(rmse[1]),
            "theta_mae_rad": float(mae[0]), "omega_mae_rad_s": float(mae[1])}


def align_ekf_predictions(reference, arrays):
    """Match EKF output by episode and time and verify its reference targets."""
    columns = ["episode_id", "timestamp", "theta_est", "omega_est", *TARGETS]
    if not set(columns).issubset(reference.columns):
        raise ValueError(f"EKF predictions require columns {columns}")
    reference = reference[columns].copy()
    if not np.isfinite(reference.to_numpy()).all():
        raise ValueError("EKF predictions contain nonfinite values")
    reference["timestamp"] = reference["timestamp"].round(5)
    reference = reference.set_index(["episode_id", "timestamp"])
    if not reference.index.is_unique:
        raise ValueError("EKF predictions contain duplicate episode/timestamp pairs")
    wanted = pd.MultiIndex.from_arrays([arrays["episode_id"], arrays["target_timestamp"].round(5)])
    indices = reference.index.get_indexer(wanted)
    if np.any(indices < 0):
        raise ValueError("EKF predictions are missing required RNN evaluation timestamps")
    matched = reference.iloc[indices]
    if not np.allclose(matched[TARGETS].to_numpy(), arrays["y"], rtol=0, atol=5e-9):
        raise ValueError("EKF and RNN reference targets disagree")
    return matched[["theta_est", "omega_est"]].to_numpy()


def plot_results(history, predictions, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = pd.DataFrame(history)
    fig, axis = plt.subplots(figsize=(9, 4.5))
    axis.plot(curves.epoch, curves.train_loss, label="Training")
    axis.plot(curves.epoch, curves.validation_loss, label="Validation")
    axis.set(xlabel="Epoch", ylabel="MSE in training target standard deviations", yscale="log")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "learning_curve.png", dpi=160)
    plt.close(fig)
    test = predictions[predictions.split == "test"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for column, (state, unit) in enumerate([("theta", "rad"), ("omega", "rad/s")]):
        axes[0, column].plot(test.timestamp, test[f"true_{state}"], color="black", label="Reference", linewidth=1.2)
        axes[0, column].plot(test.timestamp, test[f"{state}_est"], label="RNN", linewidth=1, linestyle="--")
        axes[1, column].plot(test.timestamp, test[f"{state}_error"], label="RNN")
        if f"ekf_{state}_est" in test:
            axes[0, column].plot(test.timestamp, test[f"ekf_{state}_est"], label="EKF supplied", alpha=0.75, linewidth=0.9)
            axes[1, column].plot(test.timestamp, test[f"ekf_{state}_est"] - test[f"true_{state}"], label="EKF supplied", alpha=0.75)
        axes[0, column].set_ylabel(f"{state} ({unit})")
        axes[1, column].set(xlabel="Episode time (s)", ylabel=f"Estimation error ({unit})")
        for axis in axes[:, column]:
            axis.grid(alpha=0.25)
            axis.legend()
    fig.suptitle("Test episode 5 at identical window endpoints")
    fig.tight_layout()
    fig.savefig(output_dir / "test_predictions.png", dpi=160)
    plt.close(fig)


def run(args):
    config = {name: getattr(args, name) for name in ["epochs", "patience", "batch_size", "hidden_size", "num_layers", "learning_rate", "seed", "threads"]}
    positive = ["epochs", "patience", "batch_size", "hidden_size", "num_layers", "threads"]
    if any(config[name] < 1 for name in positive) or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("Training dimensions, counts and learning rate must be positive")
    report, normalization = read_manifest(args.data_dir)
    window_length = report["configuration"]["window_length"]
    training, _ = load_split(args.data_dir, "train", normalization, window_length)
    validation, _ = load_split(args.data_dir, "validation", normalization, window_length)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = MODEL_DIR / "results" / datetime.now(timezone.utc).strftime(f"run_%Y%m%dT%H%M%S_%fZ_seed{args.seed}")
    output_dir.mkdir(parents=True, exist_ok=False)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    provenance = {"raw_source_sha256": report["source_sha256"],
                  "prepared_artifact_sha256": report["output_sha256"],
                  "training_script_sha256": digest(Path(__file__)),
                  "model_script_sha256": digest(MODEL_DIR / "model.py"),
                  "git_commit": revision.stdout.strip() if revision.returncode == 0 else None}
    summary = {"status": "training", "model_type": "RNN", "nonlinearity": "tanh",
               "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "config": config, "provenance": provenance,
               "software": {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__, "pandas": pd.__version__},
               "device": "cpu", "split_episodes": SPLITS,
               "loss": "MSE divided by training target population variances, equal weight per state",
               "optimizer": {"name": "Adam", "weight_decay": 1e-5, "gradient_clip_norm": 1.0},
               "window_length": window_length, "feature_names": FEATURES, "target_names": TARGETS}
    write_json(output_dir / "run.json", summary)
    started = time.perf_counter()
    print(f"Training RNN on {len(training['X'])} windows. Outputs: {output_dir}", flush=True)
    try:
        model, history, best_epoch = train_model(training, validation, normalization, output_dir, config, provenance)
        # Final test data enters evaluation after the checkpoint has been selected.
        test, test_table = load_split(args.data_dir, "test", normalization, window_length)
        datasets = {"train": training, "validation": validation, "test": test}
        reference = None
        if args.ekf_predictions is not None:
            reference = pd.read_csv(args.ekf_predictions, float_precision="round_trip")
            summary["ekf_reference"] = {"path": str(args.ekf_predictions.resolve()), "sha256": digest(args.ekf_predictions), "label": args.ekf_label}
        metrics = []
        tables = []
        for split, arrays in datasets.items():
            estimates = predict_windows(model, arrays["X"], args.batch_size)
            metrics.append(metric_row("RNN", split, arrays["y"], estimates))
            table = pd.DataFrame({"split": split, "episode_id": arrays["episode_id"],
                                  "timestamp": arrays["target_timestamp"], "window_end_row": arrays["window_end_row"],
                                  "theta_est": estimates[:, 0], "omega_est": estimates[:, 1],
                                  "true_theta": arrays["y"][:, 0], "true_omega": arrays["y"][:, 1],
                                  "theta_error": estimates[:, 0] - arrays["y"][:, 0],
                                  "omega_error": estimates[:, 1] - arrays["y"][:, 1]})
            if reference is not None:
                ekf_estimates = align_ekf_predictions(reference, arrays)
                metrics.append(metric_row(args.ekf_label, split, arrays["y"], ekf_estimates))
                table[["ekf_theta_est", "ekf_omega_est"]] = ekf_estimates
            tables.append(table)
        predictions = pd.concat(tables, ignore_index=True)
        predictions.to_csv(output_dir / "predictions.csv", index=False, float_format="%.12g")
        pd.DataFrame(metrics).to_csv(output_dir / "metrics.csv", index=False, float_format="%.12g")
        plot_results(history, predictions, output_dir)
        with torch.inference_mode():
            example = torch.from_numpy(test["X"][:1])
            for _ in range(10):
                model(example)
            timing_start = time.perf_counter()
            for _ in range(200):
                model(example)
            milliseconds = 1000 * (time.perf_counter() - timing_start) / 200
        gyro_error = test_table.gyro_z.to_numpy()[test["window_end_row"]] - test["y"][:, 1]
        summary.update({"status": "complete", "best_epoch": best_epoch, "epochs_completed": len(history),
                        "early_stopped": len(history) < args.epochs, "metrics": metrics,
                        "sample_counts": {split: len(arrays["X"]) for split, arrays in datasets.items()},
                        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
                        "cpu_single_window_forward_ms": milliseconds,
                        "timing_repeats": 200, "timing_scope": "Forward pass on one already normalized window, after 10 warm-ups",
                        "test_direct_gyro_omega_rmse_rad_s": float(np.sqrt(np.mean(gyro_error**2))),
                        "elapsed_seconds": time.perf_counter() - started})
        summary["output_sha256"] = {name: digest(output_dir / name) for name in ["model.pt", "history.csv", "metrics.csv", "predictions.csv", "learning_curve.png", "test_predictions.png"]}
        write_json(output_dir / "run.json", summary)
    except Exception as error:
        summary.update({"status": "failed", "error": str(error)})
        write_json(output_dir / "run.json", summary)
        raise
    print(pd.DataFrame(metrics).to_string(index=False), flush=True)
    print(f"Best epoch {best_epoch}. Saved checkpoint and evaluation to {output_dir.resolve()}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "dataset/processed")
    parser.add_argument("--output-dir", type=Path, help="New run directory. Default creates a timestamped run under models/rnn/results")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--ekf-predictions", type=Path, help="Optional physical-unit EKF prediction CSV for matched-time scoring")
    parser.add_argument("--ekf-label", default="EKF supplied", help="Description of the supplied EKF run, including timing convention")
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"RNN run failed: {error}\n")


if __name__ == "__main__":
    main()
