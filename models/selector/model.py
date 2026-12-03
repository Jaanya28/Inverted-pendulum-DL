"""Small causal error predictor and state-pair switching policy."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CANDIDATES = ["RNN", "GRU", "LSTM", "MLP", "EKF"]


class TemporalSelector(nn.Module):
    """Two causal convolutions; output log(1 + standardized error) per expert.

    Kernel 3, dilations 1 and 2 give a seven-sample receptive field. No future
    samples or ground truth are inputs. Full sequence output enables causality tests.
    """
    def __init__(self, input_size, channels=16):
        super().__init__()
        self.config = dict(input_size=input_size, channels=channels)
        self.conv1 = nn.Conv1d(input_size, channels, 3)
        self.conv2 = nn.Conv1d(channels, channels, 3, dilation=2)
        self.head = nn.Conv1d(channels, len(CANDIDATES), 1)

    def sequence(self, x):
        z = x.transpose(1, 2)
        z = F.relu(self.conv1(F.pad(z, (2, 0))))
        z = F.relu(self.conv2(F.pad(z, (4, 0))))
        return F.softplus(self.head(z)).transpose(1, 2)

    def forward(self, x):
        return self.sequence(x)[:, -1]


def error_targets(predictions, truth, scales):
    """Ground truth is used only to form supervised training/evaluation targets."""
    return np.log1p(np.mean(((predictions - truth[:, None, :]) / scales)**2, axis=-1))


def choose(scores, margin=0., hold=1):
    """Choose whole state pairs, retaining current expert unless improvement suffices."""
    scores = np.asarray(scores)
    if scores.ndim != 2 or scores.shape[1] != 5 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Expected finite [samples, five experts] scores")
    if margin < 0 or hold < 1:
        raise ValueError("Invalid switching settings")
    current = int(scores[0].argmin())
    last_switch = 0
    selected = []
    for t, row in enumerate(scores):
        best = int(row.argmin())
        if t - last_switch >= hold and row[best] < row[current] * (1 - margin):
            if best != current:
                current, last_switch = best, t
        selected.append(current)
    return np.array(selected)


def features(sensor_inputs, predictions):
    """No truth, episode ID, condition label or time enters this direct sensor path."""
    sensors = np.asarray(sensor_inputs)
    predictions = np.asarray(predictions)
    if predictions.shape != (len(sensors), 5, 2) or sensors.ndim != 2:
        raise ValueError("Invalid selector input shape")
    return np.concatenate([sensors, predictions.reshape(len(sensors), 10)], axis=1)
