"""Regression coverage for feedforward inputs and shared estimator training."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.lstm import load_estimator as load_lstm
from models.mlp import MLPEstimator, load_estimator, predict_windows
from models.mlp import train


class MLPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_predictions_use_the_final_sample(self):
        model = MLPEstimator(hidden_size=8, window_length=5)
        windows = np.random.default_rng(6).normal(size=(6, 5, 4)).astype(np.float32)
        expected = predict_windows(model, windows)
        changed = windows.copy()
        changed[:, :-1] = 10000.0
        np.testing.assert_array_equal(expected, predict_windows(model, changed))
        self.assertEqual(expected.shape, (6, 2))

    def test_batch_and_call_order_do_not_change_estimates(self):
        torch.manual_seed(9)
        model = MLPEstimator(hidden_size=8, window_length=5)
        windows = np.random.default_rng(9).normal(size=(6, 5, 4)).astype(np.float32)
        batch = predict_windows(model, windows)
        singles = np.vstack([predict_windows(model, window[None]) for window in windows])
        backwards = predict_windows(model, windows[::-1].copy())[::-1]
        np.testing.assert_allclose(batch, singles, atol=1e-7)
        np.testing.assert_allclose(batch, backwards, atol=1e-7)

    def test_checkpoint_reload_and_model_type_validation(self):
        model = MLPEstimator(hidden_size=8, window_length=3, target_mean=[0.1, 0.2], target_std=[0.3, 0.4])
        windows = np.ones((4, 3, 4), dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            torch.save({"schema_version": 1, "model_type": "MLP", "model_config": model.config,
                        "state_dict": model.state_dict()}, checkpoint)
            restored, _ = load_estimator(checkpoint)
            np.testing.assert_array_equal(predict_windows(model, windows), predict_windows(restored, windows))
            with self.assertRaises(ValueError):
                load_lstm(checkpoint)
            torch.save({"schema_version": 1, "model_config": model.config, "state_dict": model.state_dict()}, checkpoint)
            with self.assertRaises(ValueError):
                load_estimator(checkpoint)

    def test_validation_selection_and_training_only_target_statistics(self):
        generator = np.random.default_rng(7)
        training = {"X": generator.normal(size=(12, 3, 4)).astype(np.float32),
                    "y": generator.normal(size=(12, 2))}
        validation = {"X": generator.normal(size=(6, 3, 4)).astype(np.float32),
                      "y": generator.normal(size=(6, 2)) + 1000}
        config = {"epochs": 5, "patience": 1, "batch_size": 4, "hidden_size": 8,
                  "num_layers": 1, "learning_rate": 0.001, "seed": 42, "threads": 1}
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(train, "loss_on_dataset", side_effect=[0.1, 0.2]):
                with contextlib.redirect_stdout(io.StringIO()):
                    selected, history, epoch = train.train_model(training, validation, {}, Path(directory), config, {})
            self.assertEqual(epoch, 1)
            self.assertEqual(len(history), 2)
            _, saved = load_estimator(Path(directory) / "model.pt")
            self.assertEqual(saved["model_type"], "MLP")
            self.assertEqual(saved["best_epoch"], 1)
            np.testing.assert_allclose(selected.target_mean.numpy(), training["y"].mean(axis=0), rtol=1e-6)
            np.testing.assert_allclose(selected.target_std.numpy(), training["y"].std(axis=0), rtol=1e-6)

    def test_legacy_lstm_checkpoint_still_matches_saved_predictions(self):
        model, _ = load_lstm(ROOT / "models/lstm/results/baseline_seed42/model.pt")
        with np.load(ROOT / "dataset/processed/test.npz", allow_pickle=False) as data:
            estimates = predict_windows(model, data["X"][:20])
        saved = pd.read_csv(ROOT / "models/lstm/results/baseline_seed42/predictions.csv")
        expected = saved[saved.split == "test"][["theta_est", "omega_est"]].head(20).to_numpy()
        np.testing.assert_allclose(estimates, expected, atol=1e-7, rtol=0)

    def test_invalid_architecture_and_window_shapes_are_rejected(self):
        with self.assertRaises(ValueError):
            MLPEstimator(num_layers=2)
        with self.assertRaises(ValueError):
            MLPEstimator(target_std=[1.0, 0.0])
        with self.assertRaises(ValueError):
            predict_windows(MLPEstimator(), np.zeros((2, 49, 4), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
