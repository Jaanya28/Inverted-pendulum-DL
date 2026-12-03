"""Compare saved RNN/LSTM predictions on the same prepared window endpoints."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models.rnn.train import ROOT, TARGETS, digest, metric_row, write_json


def compare(rnn_dir, lstm_dir, output_dir):
    rnn_run = json.loads((rnn_dir / "run.json").read_text())
    lstm_run = json.loads((lstm_dir / "run.json").read_text())
    for info in (rnn_run, lstm_run):
        if info["status"] != "complete":
            raise ValueError("Both runs must be complete")
    for key in ("raw_source_sha256", "prepared_artifact_sha256"):
        if rnn_run["provenance"][key] != lstm_run["provenance"][key]:
            raise ValueError("RNN and LSTM must use the same prepared data")
    keys = ["split", "episode_id", "timestamp"]
    tables = {}
    for name, directory, info in [("RNN", rnn_dir, rnn_run), ("LSTM", lstm_dir, lstm_run)]:
        if digest(directory / "predictions.csv") != info["output_sha256"]["predictions.csv"]:
            raise ValueError("Prediction file hash mismatch")
        data = pd.read_csv(directory / "predictions.csv")
        data["timestamp"] = data.timestamp.round(5)
        if data.duplicated(keys).any():
            raise ValueError("Duplicate prediction endpoints")
        if not np.isfinite(data[TARGETS + ["theta_est", "omega_est"]].to_numpy()).all():
            raise ValueError("Nonfinite predictions")
        tables[name] = data[keys + TARGETS + ["theta_est", "omega_est"]]
    matched = tables["RNN"].merge(tables["LSTM"], on=keys, suffixes=("_rnn", "_lstm"), validate="one_to_one")
    if len(matched) != len(tables["RNN"]) or len(matched) != len(tables["LSTM"]):
        raise ValueError("Prediction endpoint coverage differs")
    truth = matched[[t + "_rnn" for t in TARGETS]].to_numpy()
    if not np.allclose(truth, matched[[t + "_lstm" for t in TARGETS]], rtol=0, atol=5e-9):
        raise ValueError("Reference targets differ")
    rows = []
    for split, group in matched.groupby("split", sort=False):
        actual = group[[t + "_rnn" for t in TARGETS]].to_numpy()
        for name, suffix in [("RNN", "rnn"), ("LSTM", "lstm")]:
            estimates = group[["theta_est_" + suffix, "omega_est_" + suffix]].to_numpy()
            rows.append(metric_row(name, split, actual, estimates))
    output_dir.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows).to_csv(output_dir / "metrics.csv", index=False)
    matched.to_csv(output_dir / "matched_predictions.csv", index=False)
    write_json(output_dir / "comparison.json", {
        "rnn_run": str(rnn_dir.relative_to(ROOT)), "lstm_run": str(lstm_dir.relative_to(ROOT)),
        "matched_samples": len(matched), "same_training_config": rnn_run["config"] == lstm_run["config"],
        "same_software": rnn_run["software"] == lstm_run["software"],
        "rnn_software": rnn_run["software"], "lstm_software": lstm_run["software"],
        "parameter_counts": {"RNN": rnn_run["trainable_parameters"], "LSTM": lstm_run["trainable_parameters"]},
        "note": "One seed per model; same data and training settings, different software environments. No test-based tuning."
    })
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    test = matched[matched.split == "test"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for col, (state, unit) in enumerate([("theta", "rad"), ("omega", "rad/s")]):
        actual = test["true_" + state + "_rnn"]
        axes[0, col].plot(test.timestamp, actual, color="black", label="Reference", linewidth=1.2)
        for name, suffix in [("RNN", "rnn"), ("LSTM", "lstm")]:
            values = test[state + "_est_" + suffix]
            axes[0, col].plot(test.timestamp, values, label=name, linewidth=.9, alpha=.8)
            axes[1, col].plot(test.timestamp, values - actual, label=name, linewidth=.9)
        axes[0, col].set_ylabel(f"{state} ({unit})")
        axes[1, col].set(xlabel="Episode time (s)", ylabel=f"Error ({unit})")
        for axis in axes[:, col]:
            axis.grid(alpha=.2)
            axis.legend()
    fig.suptitle("RNN versus new LSTM baseline — identical episode-5 endpoints")
    fig.tight_layout()
    fig.savefig(output_dir / "test_comparison.png", dpi=160)
    plt.close(fig)
    print(pd.DataFrame(rows).to_string(index=False))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rnn-dir", type=Path, default=ROOT / "models/rnn/results/baseline_seed42")
    parser.add_argument("--lstm-dir", type=Path, default=ROOT / "models/lstm/results/baseline_seed42")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models/rnn/results/comparison_lstm_seed42")
    args = parser.parse_args()
    compare(args.rnn_dir.resolve(), args.lstm_dir.resolve(), args.output_dir.resolve())
