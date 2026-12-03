"""Rescore saved clean, gyro-included estimators on identical episode-5 samples."""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/pendulum-matplotlib")
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def main():
    sources = {"EKF": ROOT / "results/ekf_comparison/predictions/A_clean_clean_1/ekf_results.csv"}
    sources.update({name: ROOT / f"models/{name.lower()}/results/baseline_seed42/predictions.csv" for name in ["LSTM", "RNN"]})
    sources.update({f"GRU_seed{s}": ROOT / f"results/gru/runs/final_A_clean_s{s}/test/clean_1/gru_results.csv" for s in range(5)})
    tables = {}
    for name, path in sources.items():
        frame = pd.read_csv(path)
        if "split" in frame:
            frame = frame[frame.split == "test"]
        frame = frame[(frame.episode_id == 5) & (frame.timestamp.round(5) >= 2.05)].copy()
        frame["timestamp"] = frame.timestamp.round(5)
        frame = frame.rename(columns={"theta_est": "pred_true_theta", "omega_est": "pred_true_omega"})
        frame = frame.set_index(["episode_id", "timestamp"]).sort_index()
        if frame.index.has_duplicates:
            raise ValueError(f"Duplicate endpoints: {name}")
        tables[name] = frame
    reference = tables["EKF"]
    rows = []
    predictions = reference[["true_theta", "true_omega"]].copy()
    for name, frame in tables.items():
        if not frame.index.equals(reference.index):
            raise ValueError(f"Endpoint mismatch: {name}")
        # Original GRU exports reconstruct targets from float32 arrays.
        if not np.allclose(frame[["true_theta", "true_omega"]], reference[["true_theta", "true_omega"]], atol=1e-7, rtol=0):
            raise ValueError(f"Reference mismatch: {name}")
        for target in ["true_theta", "true_omega"]:
            pred = frame["pred_" + target].to_numpy()
            if not np.isfinite(pred).all():
                raise ValueError(f"Nonfinite predictions: {name}")
            error = pred - reference[target].to_numpy()
            predictions[name + "_" + target] = pred
            rows.append(dict(model="GRU" if name.startswith("GRU") else name,
                             run=name, output=target, samples=len(error),
                             rmse=np.sqrt(np.mean(error**2)), mae=np.mean(abs(error))))
    metrics = pd.DataFrame(rows)
    summary = metrics.groupby(["model", "output"], sort=False).agg(
        rmse=("rmse", "mean"), mae=("mae", "mean"), rmse_seed_sd=("rmse", "std"), runs=("run", "count")).reset_index()
    out = ROOT / "results/four_estimator_comparison"
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "per_run_metrics.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    predictions.to_csv(out / "matched_predictions.csv")
    protocol = dict(episode=5, start=float(reference.index.get_level_values("timestamp").min()),
                    end=float(reference.index.get_level_values("timestamp").max()), samples=len(reference),
                    inputs="acc_x, acc_y, gyro_z, previous torque; GRU also has a validity mask",
                    notes=["Frozen saved models; no retraining or test-based selection.",
                           "GRU: mean of five per-seed metrics, not an ensemble. LSTM/RNN: one seed each.",
                           "Different training budgets, widths and software; this ranks saved implementations.",
                           "EKF uses simulator physics and full episode history; neural models use 50-sample windows.",
                           "All scores use original EKF CSV reference values, avoiding float32 target reconstruction differences.",
                           "Clean gyro exactly measures angular velocity. No four-way noise/no-gyro comparison is available."],
                    sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources.values()})
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, target, unit in zip(axes, ["true_theta", "true_omega"], ["rad", "rad/s"]):
        values = summary[summary.output == target].set_index("model").loc[["EKF", "LSTM", "RNN", "GRU"]]
        ax.bar(values.index, values.rmse)
        ax.set(yscale="log", ylabel=f"RMSE ({unit}), logarithmic scale", title="Angle" if target == "true_theta" else "Angular velocity")
        ax.grid(axis="y", alpha=.2)
    fig.suptitle(f"Clean episode 5: {len(reference)} matching samples, gyro included")
    fig.tight_layout()
    fig.savefig(out / "rmse_comparison.png", dpi=160)
    plt.close(fig)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
