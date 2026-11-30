"""LSTM estimator and checkpoint inference for normalized pendulum windows."""

from pathlib import Path

import torch
from torch import nn

from models.inference import normalize_windows, predict_windows


class LSTMEstimator(nn.Module):
    """Estimate [theta, omega] in physical units at the final input sample."""

    def __init__(self, input_size=4, hidden_size=64, num_layers=1, window_length=50,
                 target_mean=None, target_std=None):
        super().__init__()
        self.config = {"input_size": input_size, "hidden_size": hidden_size,
                       "num_layers": num_layers, "window_length": window_length}
        if any(value < 1 for value in self.config.values()):
            raise ValueError("Model dimensions must be positive")
        self.recurrent = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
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
        # Omitting initial states resets hidden/cell history for every window.
        sequence, _ = self.recurrent(windows)
        standardized = self.output(sequence[:, -1, :])
        return standardized * self.target_std + self.target_mean


def load_estimator(checkpoint_path: Path):
    """Load a self-contained CPU checkpoint with its feature normalization."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("schema_version") != 1 or checkpoint.get("model_type", "LSTM") != "LSTM":
        raise ValueError("Unsupported LSTM checkpoint schema")
    model = LSTMEstimator(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint
