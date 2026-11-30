"""Batched CPU inference and training-statistic input normalization."""

import numpy as np
import torch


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



def normalize_windows(physical_windows, normalization):
    """Transform physical inputs in the saved feature order using training stats."""
    values = np.asarray(physical_windows, dtype=np.float64)
    features = normalization["feature_names"]
    if values.ndim != 3 or values.shape[-1] != len(features) or not np.isfinite(values).all():
        raise ValueError("Physical input windows have invalid shape or nonfinite values")
    means = np.array([normalization["statistics"][name]["mean"] for name in features])
    scales = np.array([normalization["statistics"][name]["std"] for name in features])
    return ((values - means) / scales).astype(np.float32)
