"""Training-only Gaussian sensor noise shared by overlapping windows."""

import numpy as np
import torch
from torch.utils.data import Dataset


FEATURES = ["acc_x", "acc_y", "gyro_z", "interval_torque"]


def noise_configuration(acc_std, gyro_std, seed):
    values = np.asarray([acc_std, acc_std, gyro_std, 0.0], dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0) or not np.any(values > 0):
        raise ValueError("Noise standard deviations must be finite, nonnegative and not all zero")
    if seed < 0:
        raise ValueError("Noise seed must be nonnegative")
    return {
        "kind": "gaussian_sensor_noise", "seed": int(seed),
        "physical_std": dict(zip(FEATURES, values.tolist())),
        "units": ["m/s^2", "m/s^2", "rad/s", "N m"],
        "sampling": "One noise value per source row and feature, resampled every epoch",
        "rng": "numpy.default_rng(SeedSequence([noise_seed, zero_based_epoch]))",
        "scope": "Training episodes only; validation and final baseline evaluation stay clean",
        "targets": "Unchanged physical-unit reference states",
    }


class NoisyWindowDataset(Dataset):
    """Add physical-unit noise through the saved clean training normalization.

    Windows that overlap in the source table receive identical noise on their
    shared rows within an epoch. No stored input or target array is modified.
    """

    def __init__(self, arrays, normalization, config):
        if normalization["feature_names"] != FEATURES:
            raise ValueError("Unexpected feature order for sensor augmentation")
        self.inputs = torch.from_numpy(arrays["X"])
        self.targets = torch.tensor(arrays["y"], dtype=torch.float32)
        self.starts = np.asarray(arrays["window_start_row"])
        self.ends = np.asarray(arrays["window_end_row"])
        if (self.starts.dtype.kind not in "iu" or self.ends.dtype.kind not in "iu"
                or self.starts.shape != (len(self.inputs),) or self.ends.shape != self.starts.shape
                or np.any(self.starts < 0)
                or not np.all(self.ends - self.starts == self.inputs.shape[1] - 1)):
            raise ValueError("Invalid source-row boundaries for sensor augmentation")
        self.rows = int(self.ends.max()) + 1
        self.seed = int(config["seed"])
        physical_std = np.array([config["physical_std"][name] for name in FEATURES])
        scales = np.array([normalization["statistics"][name]["std"] for name in FEATURES])
        if (not np.isfinite(scales).all() or np.any(scales <= 0)
                or not np.isfinite(physical_std).all() or np.any(physical_std < 0)):
            raise ValueError("Invalid feature or noise scales")
        self.normalized_std = physical_std / scales
        self.set_epoch(0)

    def set_epoch(self, epoch):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch]))
        self.noise = torch.from_numpy(
            (rng.normal(size=(self.rows, len(FEATURES))) * self.normalized_std).astype(np.float32)
        )

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        start, end = int(self.starts[index]), int(self.ends[index]) + 1
        return self.inputs[index] + self.noise[start:end], self.targets[index]
