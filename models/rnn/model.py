"""RNN estimator and checkpoint inference for normalized pendulum windows."""

from pathlib import Path

import numpy as np
import torch
from torch import nn


class RNNEstimator(nn.Module):
    """Estimate [theta, omega] in physical units at the final input sample."""

    def __init__(self, input_size=4, hidden_size=64, num_layers=1, window_length=50,
                 target_mean=None, target_std=None):
        super().__init__()
        self.config = {"input_size": input_size, "hidden_size": hidden_size,
                       "num_layers": num_layers, "window_length": window_length}
        if any(value < 1 for value in self.config.values()):
            raise ValueError("Model dimensions must be positive")
        self.recurrent = nn.RNN(input_size, hidden_size, num_layers,
                                nonlinearity="tanh", batch_first=True)
        self.output = nn.Linear(hidden_size, 2)
        mean = torch.as_tensor([0.0, 0.0] if target_mean is None else target_mean, dtype=torch.float32)
        std = torch.as_tensor([1.0, 1.0] if target_std is None else target_std, dtype=torch.float32)
        if mean.shape != (2,) or std.shape != (2,) or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError("Target statistics must contain two finite means and positive scales")
        self.register_buffer("target_mean", mean)
        self.register_buffer("target_std", std)

    def forward(self, windows):
        if windows.ndim != 3 or tuple(windows.shape[1:]) != (self.config["window_length"], self.config["input_size"]):
            raise ValueError("Expected inputs with shape [batch, window_length, input_size]")
        # Omitting initial states resets hidden history for every window.
        sequence, _ = self.recurrent(windows)
        standardized = self.output(sequence[:, -1, :])
        return standardized * self.target_std + self.target_mean


@torch.inference_mode()
def predict_windows(model, windows, batch_size=256):
    """Return physical-unit predictions for already normalized windows on CPU."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    inputs = torch.as_tensor(np.asarray(windows, dtype=np.float32))
    if len(inputs) == 0 or not torch.isfinite(inputs).all():
        raise ValueError("Input windows must be nonempty and finite")
    model.eval()
    return torch.cat([model(batch) for batch in inputs.split(batch_size)]).numpy().astype(np.float64)


def load_estimator(checkpoint_path: Path):
    """Load a self-contained CPU checkpoint with its feature normalization."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("schema_version") != 1 or checkpoint.get("model_type") != "RNN":
        raise ValueError("Unsupported RNN checkpoint schema")
    model = RNNEstimator(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def normalize_windows(physical_windows, normalization):
    """Transform physical inputs in the saved feature order using training stats."""
    values = np.asarray(physical_windows, dtype=np.float64)
    features = normalization["feature_names"]
    if values.ndim != 3 or values.shape[-1] != len(features) or not np.isfinite(values).all():
        raise ValueError("Physical input windows have invalid shape or nonfinite values")
    means = np.array([normalization["statistics"][name]["mean"] for name in features])
    scales = np.array([normalization["statistics"][name]["std"] for name in features])
    return ((values - means) / scales).astype(np.float32)
