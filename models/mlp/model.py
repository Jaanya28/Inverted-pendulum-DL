"""Feedforward pendulum estimation from the final sample of an input window."""

from pathlib import Path

import torch
from torch import nn

from gru_model import SequenceEstimator
from models.inference import normalize_windows, predict_windows


class MLPEstimator(nn.Module):
    """Use four current inputs to estimate [theta, omega] in physical units."""

    def __init__(self, input_size=4, hidden_size=64, num_layers=1, window_length=50,
                 target_mean=None, target_std=None):
        super().__init__()
        self.config = {"input_size": input_size, "hidden_size": hidden_size,
                       "num_layers": num_layers, "window_length": window_length}
        if any(value < 1 for value in self.config.values()) or num_layers != 1:
            raise ValueError("MLP dimensions must be positive, with one hidden layer")
        self.estimator = SequenceEstimator(
            "mlp", input_size, window_length, hidden=hidden_size, layers=1,
            output_size=2, dropout=0.0,
        )
        mean = torch.as_tensor([0.0, 0.0] if target_mean is None else target_mean, dtype=torch.float32)
        std = torch.as_tensor([1.0, 1.0] if target_std is None else target_std, dtype=torch.float32)
        if (mean.shape != (2,) or std.shape != (2,) or not torch.isfinite(mean).all()
                or not torch.isfinite(std).all() or (std <= 0).any()):
            raise ValueError("Target statistics must contain two finite means and positive scales")
        self.register_buffer("target_mean", mean)
        self.register_buffer("target_std", std)

    def forward(self, windows):
        expected = (self.config["window_length"], self.config["input_size"])
        if windows.ndim != 3 or tuple(windows.shape[1:]) != expected:
            raise ValueError("Expected inputs with shape [batch, window_length, input_size]")
        standardized = self.estimator(windows)
        return standardized * self.target_std + self.target_mean


def load_estimator(checkpoint_path: Path):
    """Restore an MLP checkpoint together with its saved input normalization."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("schema_version") != 1 or checkpoint.get("model_type") != "MLP":
        raise ValueError("Unsupported MLP checkpoint schema or model type")
    model = MLPEstimator(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint
