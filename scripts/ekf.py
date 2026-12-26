#!/usr/bin/env python3
"""Run a nonlinear IMU + torque EKF on the corrected pendulum dataset.

true_theta and true_omega are loaded only after filtering for evaluation.
They are never used in initialisation, prediction, measurement prediction,
innovation, covariance propagation, or correction.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pendulum_dynamics import InvertedPendulumModel, PendulumParameters


Array = np.ndarray
REQUIRED_COLUMNS = {
    "timestamp", "acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z",
    "torque", "true_theta", "true_omega", "episode_id",
}


@dataclass
class EpisodeData:
    episode_id: int
    timestamp: Array
    measurements: Array       # columns: acc_x, acc_y, gyro_z
    torques: Array
    true_theta: Array          # evaluation only
    true_omega: Array          # evaluation only


def load_dataset(dataset_path: Path) -> List[EpisodeData]:
    """Load sensor/input columns and keep ground truth separate for scoring."""
    grouped: Dict[int, list[dict[str, str]]] = {}
    with dataset_path.open(newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
        for row in reader:
            episode_id = int(row["episode_id"])
            grouped.setdefault(episode_id, []).append(row)

    episodes: List[EpisodeData] = []
    for episode_id in sorted(grouped):
        rows = grouped[episode_id]
        timestamp = np.array([float(row["timestamp"]) for row in rows])
        measurements = np.array(
            [[float(row["acc_x"]), float(row["acc_y"]), float(row["gyro_z"])] for row in rows]
        )
        torques = np.array([float(row["torque"]) for row in rows])
        # These are deliberately kept in a separate evaluation-only structure.
        true_theta = np.array([float(row["true_theta"]) for row in rows])
        true_omega = np.array([float(row["true_omega"]) for row in rows])
        if len(timestamp) > 1 and not np.allclose(np.diff(timestamp), np.diff(timestamp)[0], atol=1e-9):
            raise ValueError(f"Episode {episode_id} is not uniformly sampled")
        episodes.append(EpisodeData(episode_id, timestamp, measurements, torques, true_theta, true_omega))
    return episodes


class ExtendedKalmanFilter:
    """EKF with state [theta, omega] and measurement [acc_x, acc_y, gyro_z]."""

    def __init__(
        self,
        model: InvertedPendulumModel,
        initial_state: Array,
        initial_covariance: Array,
        process_covariance: Array,
        measurement_covariance: Array,
    ):
        self.model = model
        self.state = np.asarray(initial_state, dtype=float).copy()
        self.covariance = np.asarray(initial_covariance, dtype=float).copy()
        self.Q = np.asarray(process_covariance, dtype=float)
        self.R = np.asarray(measurement_covariance, dtype=float)

    @staticmethod
    def _symmetrize(matrix: Array) -> Array:
        return 0.5 * (matrix + matrix.T)

    def predict(self, torque: float) -> Tuple[Array, Array]:
        """Nonlinear RK4 state prediction and first-order covariance prediction."""
        prior_state = self.state.copy()
        self.state = self.model.step_rk4(prior_state, torque)
        F = self.model.transition_jacobian(prior_state, torque)
        self.covariance = self._symmetrize(F @ self.covariance @ F.T + self.Q)
        return self.state.copy(), self.covariance.copy()

    def correct(self, measurement: Array, torque: float) -> Tuple[Array, Array]:
        """Correct with actual IMU measurements using the Joseph form."""
        z = np.asarray(measurement, dtype=float)
        H = self.model.measurement_jacobian(self.state, torque)
        innovation = z - self.model.measurement(self.state, torque)
        S = H @ self.covariance @ H.T + self.R
        K = np.linalg.solve(S, H @ self.covariance).T
        self.state = self.state + K @ innovation
        identity = np.eye(2)
        residual_map = identity - K @ H
        self.covariance = self._symmetrize(
            residual_map @ self.covariance @ residual_map.T + K @ self.R @ K.T
        )
        return self.state.copy(), self.covariance.copy()


def create_filter(model: InvertedPendulumModel) -> ExtendedKalmanFilter:
    """Return baseline tuning for the corrected dataset."""
    return ExtendedKalmanFilter(
        model=model,
        initial_state=np.zeros(2),
        initial_covariance=np.diag([0.30**2, 0.50**2]),
        process_covariance=np.diag([2e-7, 5e-5]),
        measurement_covariance=np.diag([0.20**2, 0.08**2, 0.02**2]),
    )


def filter_episode(episode: EpisodeData, model: InvertedPendulumModel) -> Array:
    """Filter one episode, resetting state/covariance at its start."""
    ekf = create_filter(model)
    # Initial angular rate uses only the first gyro sensor sample.
    ekf.state[1] = episode.measurements[0, 2]
    estimates = np.empty((len(episode.timestamp), 2), dtype=float)

    # No reference state is used here. The first sample is corrected directly;
    # later samples use the previous known torque for prediction.
    ekf.correct(episode.measurements[0], episode.torques[0])
    estimates[0] = ekf.state
    for k in range(1, len(episode.timestamp)):
        ekf.predict(episode.torques[k - 1])
        ekf.correct(episode.measurements[k], episode.torques[k])
        estimates[k] = ekf.state
    return estimates


def calculate_metrics(errors: Array) -> Tuple[Array, Array]:
    """Return per-state RMSE and MAE."""
    return np.sqrt(np.mean(errors**2, axis=0)), np.mean(np.abs(errors), axis=0)


def write_results(episodes: Iterable[EpisodeData], estimates_by_episode: Dict[int, Array], output_path: Path) -> None:
    """Write estimates, references, and pointwise errors for every sample."""
    with output_path.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "episode_id", "timestamp", "theta_est", "omega_est", "true_theta", "true_omega",
            "theta_error", "omega_error",
        ])
        for episode in episodes:
            estimates = estimates_by_episode[episode.episode_id]
            for k, timestamp in enumerate(episode.timestamp):
                theta_error, omega_error = estimates[k] - [episode.true_theta[k], episode.true_omega[k]]
                writer.writerow([
                    episode.episode_id, f"{timestamp:.8f}", f"{estimates[k, 0]:.10f}",
                    f"{estimates[k, 1]:.10f}", f"{episode.true_theta[k]:.10f}",
                    f"{episode.true_omega[k]:.10f}", f"{theta_error:.10f}",
                    f"{omega_error:.10f}",
                ])


def write_metrics(episodes: Iterable[EpisodeData], estimates_by_episode: Dict[int, Array], output_path: Path) -> None:
    """Write per-episode and all-sample RMSE/MAE metrics."""
    all_errors = []
    with output_path.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["episode_id", "theta_rmse_rad", "omega_rmse_rad_s", "theta_mae_rad", "omega_mae_rad_s"])
        for episode in episodes:
            errors = estimates_by_episode[episode.episode_id] - np.column_stack([episode.true_theta, episode.true_omega])
            rmse, mae = calculate_metrics(errors)
            all_errors.append(errors)
            writer.writerow([episode.episode_id, *[f"{value:.10f}" for value in (*rmse, *mae)]])
        total_rmse, total_mae = calculate_metrics(np.vstack(all_errors))
        writer.writerow(["all", *[f"{value:.10f}" for value in (*total_rmse, *total_mae)]])


def plot_episode_results(episodes: Iterable[EpisodeData], estimates_by_episode: Dict[int, Array], output_path: Path) -> None:
    """Plot EKF estimates versus reference states."""
    episodes = list(episodes)
    fig, axes = plt.subplots(len(episodes), 2, figsize=(13, 3.0 * len(episodes)), sharex=False)
    axes = np.atleast_2d(axes)
    for row, episode in enumerate(episodes):
        estimates = estimates_by_episode[episode.episode_id]
        theta_axis, omega_axis = axes[row]
        theta_axis.plot(episode.timestamp, episode.true_theta, color="black", linewidth=1.2, label="ground truth")
        theta_axis.plot(episode.timestamp, estimates[:, 0], color="#1f77b4", linewidth=0.9, linestyle="--", label="EKF")
        omega_axis.plot(episode.timestamp, episode.true_omega, color="black", linewidth=1.2, label="ground truth")
        omega_axis.plot(episode.timestamp, estimates[:, 1], color="#d62728", linewidth=0.9, linestyle="--", label="EKF")
        theta_axis.set_ylabel(r"$\theta$ (rad)")
        omega_axis.set_ylabel(r"$\omega$ (rad/s)")
        theta_axis.set_title(f"Episode {episode.episode_id}: angle")
        omega_axis.set_title(f"Episode {episode.episode_id}: angular velocity")
        theta_axis.grid(alpha=0.25)
        omega_axis.grid(alpha=0.25)
        theta_axis.legend(frameon=False)
        omega_axis.legend(frameon=False)
        theta_axis.set_xlabel("time (s)")
        omega_axis.set_xlabel("time (s)")
    fig.suptitle("Dataset EKF estimates versus reference states", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_episode_metrics(episodes: Iterable[EpisodeData], estimates_by_episode: Dict[int, Array], output_path: Path) -> None:
    """Plot per-episode RMSE and MAE."""
    episode_ids, rmses, maes = [], [], []
    for episode in episodes:
        errors = estimates_by_episode[episode.episode_id] - np.column_stack([episode.true_theta, episode.true_omega])
        rmse_values, mae_values = calculate_metrics(errors)
        episode_ids.append(str(episode.episode_id))
        rmses.append(rmse_values)
        maes.append(mae_values)
    rmses, maes = np.array(rmses), np.array(maes)
    x = np.arange(len(episode_ids))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, values, title, ylabel in [
        (axes[0], rmses, "RMSE by episode", "RMSE"),
        (axes[1], maes, "MAE by episode", "MAE"),
    ]:
        axis.bar(x - width / 2, values[:, 0], width, label=r"$\theta$", color="#1f77b4")
        axis.bar(x + width / 2, values[:, 1], width, label=r"$\omega$", color="#d62728")
        axis.set_xticks(x, episode_ids)
        axis.set_xlabel("episode")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run(dataset_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    episodes = load_dataset(dataset_path)
    model = InvertedPendulumModel(PendulumParameters())
    estimates_by_episode = {episode.episode_id: filter_episode(episode, model) for episode in episodes}
    write_results(episodes, estimates_by_episode, output_dir / "ekf_results.csv")
    write_metrics(episodes, estimates_by_episode, output_dir / "ekf_metrics.csv")
    plot_episode_results(episodes, estimates_by_episode, output_dir / "ekf_angle_omega.png")
    plot_episode_metrics(episodes, estimates_by_episode, output_dir / "ekf_error_metrics.png")

    all_errors = np.vstack([
        estimates_by_episode[episode.episode_id] - np.column_stack([episode.true_theta, episode.true_omega])
        for episode in episodes
    ])
    rmse_values, mae_values = calculate_metrics(all_errors)
    print("Dataset EKF evaluation (ground truth used only after filtering)")
    print(f"samples: {len(all_errors)} across {len(episodes)} episodes")
    print(f"theta RMSE: {rmse_values[0]:.8f} rad | theta MAE: {mae_values[0]:.8f} rad")
    print(f"omega RMSE: {rmse_values[1]:.8f} rad/s | omega MAE: {mae_values[1]:.8f} rad/s")
    print(f"saved results to: {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path,
        default=Path("/Users/raaghavsaboo/Downloads/final_handoff/pendulum_dataset_5episodes_gt.csv"),
        help="path to the corrected pendulum CSV",
    )
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    run(args.dataset, args.output_dir)


if __name__ == "__main__":
    main()
