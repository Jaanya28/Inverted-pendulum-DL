"""Checks for independent windows, validation selection, and matched EKF scoring."""

import contextlib
import io
import json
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
from scripts import preprocessing
from models.rnn import train as train_rnn
from models.rnn import RNNEstimator, load_estimator, normalize_windows, predict_windows


class RNNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temporary = tempfile.TemporaryDirectory()
        cls.directory = Path(cls.temporary.name)
        source = pd.read_csv(ROOT / "dataset/raw/pendulum_dataset_5episodes_gt.csv", float_precision="round_trip")
        source = source.groupby("episode_id", sort=False).head(8)
        raw_path = cls.directory / "source.csv"
        source.to_csv(raw_path, index=False)
        cls.data_dir = cls.directory / "prepared"
        with contextlib.redirect_stdout(io.StringIO()):
            preprocessing.run(raw_path, cls.data_dir, window_length=3)
        _, cls.normalization = train_rnn.read_manifest(cls.data_dir)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_window_predictions_are_independent_of_batch_and_call_order(self):
        torch.manual_seed(17)
        model = RNNEstimator(hidden_size=8, window_length=3)
        windows = np.random.default_rng(10).normal(size=(5, 3, 4)).astype(np.float32)
        batched = predict_windows(model, windows)
        individual = np.vstack([predict_windows(model, windows[i:i + 1]) for i in range(5)])
        reversed_predictions = predict_windows(model, windows[::-1].copy())[::-1]
        np.testing.assert_allclose(batched, individual, atol=1e-7, rtol=1e-6)
        np.testing.assert_allclose(batched, reversed_predictions, atol=1e-7, rtol=1e-6)

    def test_physical_input_normalization_and_checkpoint_roundtrip(self):
        arrays, table = train_rnn.load_split(self.data_dir, "train", self.normalization, 3)
        indices = arrays["window_start_row"][:, None] + np.arange(3)
        normalized = normalize_windows(table[train_rnn.FEATURES].to_numpy()[indices], self.normalization)
        np.testing.assert_array_equal(normalized, arrays["X"])
        model = RNNEstimator(hidden_size=8, window_length=3, target_mean=[0.2, 0.4], target_std=[0.1, 0.3])
        checkpoint = self.directory / "roundtrip.pt"
        torch.save({"schema_version": 1, "model_type": "RNN", "model_config": model.config, "state_dict": model.state_dict(),
                    "normalization": self.normalization}, checkpoint)
        restored, metadata = load_estimator(checkpoint)
        np.testing.assert_array_equal(predict_windows(model, normalized), predict_windows(restored, normalized))
        self.assertEqual(metadata["normalization"]["feature_names"], train_rnn.FEATURES)

    def test_vanilla_tanh_architecture_and_checkpoint_identity(self):
        model = RNNEstimator(hidden_size=64)
        self.assertIsInstance(model.recurrent, torch.nn.RNN)
        self.assertEqual(model.recurrent.nonlinearity, "tanh")
        self.assertEqual(sum(p.numel() for p in model.parameters()), 4610)
        checkpoint = self.directory / "wrong_model.pt"
        torch.save({"schema_version": 1, "model_type": "LSTM",
                    "model_config": model.config, "state_dict": model.state_dict()}, checkpoint)
        with self.assertRaisesRegex(ValueError, "checkpoint schema"):
            load_estimator(checkpoint)

    def test_validation_selects_checkpoint_and_training_alone_sets_target_scales(self):
        training, _ = train_rnn.load_split(self.data_dir, "train", self.normalization, 3)
        validation, _ = train_rnn.load_split(self.data_dir, "validation", self.normalization, 3)
        validation["y"] = validation["y"] + 1000.0
        config = {"epochs": 5, "patience": 2, "batch_size": 8, "hidden_size": 4,
                  "num_layers": 1, "learning_rate": 1e-3, "seed": 4, "threads": 1}
        directory = self.directory / "training"
        directory.mkdir()
        with patch.object(train_rnn, "loss_on_dataset", side_effect=[0.1, 0.3, 0.4]):
            with contextlib.redirect_stdout(io.StringIO()):
                selected, history, epoch = train_rnn.train_model(training, validation, self.normalization, directory, config, {})
        self.assertEqual(epoch, 1)
        self.assertEqual(len(history), 3)
        _, checkpoint = load_estimator(directory / "model.pt")
        self.assertEqual(checkpoint["best_epoch"], 1)
        self.assertEqual(checkpoint["validation_loss"], 0.1)
        np.testing.assert_allclose(selected.target_mean.numpy(), training["y"].mean(axis=0), rtol=1e-6)
        np.testing.assert_allclose(selected.target_std.numpy(), training["y"].std(axis=0), rtol=1e-6)

    def test_tampered_target_order_and_episode_boundaries_are_rejected(self):
        arrays, _ = train_rnn.load_split(self.data_dir, "train", self.normalization, 3)
        altered = self.directory / "tampered"
        altered.mkdir()
        (altered / "train.csv").write_bytes((self.data_dir / "train.csv").read_bytes())
        leaked = {**arrays, "feature_names": np.array(["acc_x", "acc_y", "gyro_z", "true_theta"])}
        np.savez_compressed(altered / "train.npz", **leaked)
        with self.assertRaisesRegex(ValueError, "feature or target order"):
            train_rnn.load_split(altered, "train", self.normalization, 3)
        crossed = {name: value.copy() for name, value in arrays.items()}
        crossed["window_start_row"][0] = 7
        crossed["window_end_row"][0] = 9
        np.savez_compressed(altered / "train.npz", **crossed)
        with self.assertRaisesRegex(ValueError, "crosses an episode"):
            train_rnn.load_split(altered, "train", self.normalization, 3)

    def test_manifest_detects_modified_artifacts(self):
        changed = self.directory / "manifest"
        changed.mkdir()
        for name in ["normalization_parameters.json", "preprocessing_report.json"]:
            (changed / name).write_bytes((self.data_dir / name).read_bytes())
        report = json.loads((changed / "preprocessing_report.json").read_text())
        report["output_sha256"] = {"train.csv": "wrong"}
        (changed / "preprocessing_report.json").write_text(json.dumps(report))
        (changed / "train.csv").write_bytes((self.data_dir / "train.csv").read_bytes())
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            train_rnn.read_manifest(changed)

    def test_ekf_alignment_uses_episode_and_time_and_checks_references(self):
        arrays, _ = train_rnn.load_split(self.data_dir, "test", self.normalization, 3)
        reference = pd.DataFrame({"episode_id": arrays["episode_id"], "timestamp": arrays["target_timestamp"],
                                  "theta_est": arrays["y"][:, 0] + 0.01, "omega_est": arrays["y"][:, 1] - 0.02,
                                  "true_theta": arrays["y"][:, 0], "true_omega": arrays["y"][:, 1]})
        matched = train_rnn.align_ekf_predictions(reference.iloc[::-1], arrays)
        np.testing.assert_allclose(matched - arrays["y"], np.tile([0.01, -0.02], (len(matched), 1)), atol=1e-12)
        metric = train_rnn.metric_row("EKF", "test", arrays["y"], matched)
        self.assertAlmostEqual(metric["theta_rmse_rad"], 0.01)
        self.assertAlmostEqual(metric["omega_mae_rad_s"], 0.02)
        for changed in [reference.iloc[1:], pd.concat([reference, reference.iloc[:1]])]:
            with self.assertRaises(ValueError):
                train_rnn.align_ekf_predictions(changed, arrays)
        changed = reference.copy()
        changed["true_theta"] += 0.1
        with self.assertRaisesRegex(ValueError, "reference targets disagree"):
            train_rnn.align_ekf_predictions(changed, arrays)


if __name__ == "__main__":
    unittest.main()
