"""Regression checks for leakage, torque timing, and episode isolation."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("preprocessing", ROOT / "scripts/preprocessing.py")
preprocessing = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preprocessing)


def sample_data():
    rows = []
    for episode_id in range(1, 6):
        for k in range(6):
            rows.append({
                "timestamp": (k + 1) * 0.01,
                "acc_x": episode_id + k * 0.1,
                "acc_y": 9.8 + k * 0.001,
                "acc_z": 0.0,
                "gyro_x": 0.0,
                "gyro_y": 0.0,
                "gyro_z": episode_id * 0.01 + k * 0.001,
                "torque": episode_id * 0.1 + k * 0.02,
                "true_theta": episode_id * 0.1 + k * 0.002,
                "true_omega": episode_id * 0.01 + k * 0.001,
                "episode_id": episode_id,
            })
    return pd.DataFrame(rows, columns=preprocessing.RAW_COLUMNS)


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.raw = sample_data()
        self.prepared = preprocessing.align_signals(preprocessing.validate_dataset(self.raw, 0.01), 0.02)
        self.training = self.prepared[self.prepared.episode_id.isin([1, 2, 3])].reset_index(drop=True)

    def test_torque_is_shifted_inside_each_episode(self):
        for _, group in self.prepared.groupby("episode_id"):
            self.assertEqual(group.interval_torque.iloc[0], 0.0)
            np.testing.assert_array_equal(group.interval_torque.iloc[1:], group.torque.iloc[:-1])
        np.testing.assert_array_equal(self.prepared.torque, self.raw.torque)

    def test_training_only_statistics_and_feature_selection(self):
        reference = preprocessing.fit_normalization(self.training)
        altered = self.prepared.copy()
        held_out = altered.episode_id.isin([4, 5])
        altered.loc[held_out, preprocessing.CANDIDATE_FEATURES] += 1000.0
        fitted = preprocessing.fit_normalization(altered[altered.episode_id.isin([1, 2, 3])])
        self.assertEqual(reference, fitted)
        self.assertEqual(reference["feature_names"], ["acc_x", "acc_y", "gyro_z", "interval_torque"])
        self.assertEqual(set(reference["dropped_constant_features"]), {"acc_z", "gyro_x", "gyro_y"})
        features = reference["feature_names"]
        mean = np.array([reference["statistics"][name]["mean"] for name in features])
        std = np.array([reference["statistics"][name]["std"] for name in features])
        normalized = (self.training[features].to_numpy() - mean) / std
        np.testing.assert_allclose(normalized.mean(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(normalized.std(axis=0, ddof=0), 1, atol=1e-12)

    def test_windows_never_cross_episodes_and_targets_match_endpoint(self):
        parameters = preprocessing.fit_normalization(self.training)
        arrays = preprocessing.make_windows(self.training, parameters, length=3, stride=2)
        self.assertEqual(arrays["X"].shape, (6, 3, 4))
        self.assertEqual(arrays["y"].shape, (6, 2))
        for i, (start, end) in enumerate(zip(arrays["window_start_row"], arrays["window_end_row"])):
            block = self.training.iloc[start:end + 1]
            self.assertEqual(block.episode_id.nunique(), 1)
            self.assertEqual(block.episode_id.iloc[0], arrays["episode_id"][i])
            np.testing.assert_array_equal(arrays["y"][i], block[preprocessing.TARGETS].iloc[-1])
            self.assertEqual(arrays["target_timestamp"][i], block.timestamp.iloc[-1])

    def test_targets_do_not_affect_inputs(self):
        parameters = preprocessing.fit_normalization(self.training)
        before = preprocessing.make_windows(self.training, parameters, 3, 1)
        changed = self.training.copy()
        changed[preprocessing.TARGETS] += 500.0
        after = preprocessing.make_windows(changed, preprocessing.fit_normalization(changed), 3, 1)
        np.testing.assert_array_equal(before["X"], after["X"])
        np.testing.assert_allclose(after["y"] - before["y"], 500.0)

    def test_invalid_timing_and_interleaved_episodes_are_rejected(self):
        for value in [0.01, 0.015, 0.04]:
            with self.subTest(second_timestamp=value):
                changed = self.raw.copy()
                changed.loc[1, "timestamp"] = value
                with self.assertRaises(ValueError):
                    preprocessing.validate_dataset(changed, 0.01)
        interleaved = pd.concat([self.raw.iloc[:2], self.raw.iloc[6:12], self.raw.iloc[2:6], self.raw.iloc[12:]])
        with self.assertRaisesRegex(ValueError, "contiguous"):
            preprocessing.validate_dataset(interleaved, 0.01)

    def test_missing_nonfinite_and_wrong_episodes_are_rejected(self):
        bad_frames = [self.raw.drop(columns="true_theta"), self.raw[self.raw.episode_id != 5]]
        for value in [np.nan, np.inf]:
            changed = self.raw.copy()
            changed.loc[0, "acc_x"] = value
            bad_frames.append(changed)
        fractional_id = self.raw.copy()
        fractional_id["episode_id"] = fractional_id.episode_id.astype(float)
        fractional_id.loc[0, "episode_id"] = 1.5
        bad_frames.append(fractional_id)
        for frame in bad_frames:
            with self.assertRaises(ValueError):
                preprocessing.validate_dataset(frame, 0.01)

    def test_pipeline_outputs_roundtrip_and_repeat(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            source = directory / "source.csv"
            output = directory / "processed"
            self.raw.to_csv(source, index=False)
            source_bytes = source.read_bytes()
            report = preprocessing.run(source, output, window_length=3, stride=2, transient_seconds=0)
            self.assertEqual(source.read_bytes(), source_bytes)
            self.assertEqual(report["splits"]["train"]["windows"], 6)
            self.assertEqual(report["splits"]["validation"]["windows"], 2)
            self.assertEqual(report["splits"]["test"]["windows"], 2)
            parameters = json.loads((output / "normalization_parameters.json").read_text())
            self.assertFalse(parameters["targets_normalized"])
            for split, ids in preprocessing.SPLITS.items():
                table = pd.read_csv(output / f"{split}.csv", float_precision="round_trip")
                self.assertEqual(set(table.episode_id), set(ids))
                with np.load(output / f"{split}.npz", allow_pickle=False) as arrays:
                    self.assertEqual(arrays["X"].dtype, np.float32)
                    np.testing.assert_array_equal(arrays["y"], table[preprocessing.TARGETS].iloc[arrays["window_end_row"]])
            first_hashes = report["output_sha256"]
            repeated = preprocessing.run(source, output, window_length=3, stride=2, transient_seconds=0)
            self.assertEqual(first_hashes, repeated["output_sha256"])
            for name, digest in first_hashes.items():
                self.assertEqual(hashlib.sha256((output / name).read_bytes()).hexdigest(), digest)
            self.assertFalse((output / ".preprocessing.lock").exists())
            altered = self.raw.copy()
            held_out = altered.episode_id.isin([4, 5])
            altered.loc[held_out, preprocessing.SENSOR_COLUMNS] += 1000.0
            altered.loc[held_out, "torque"] += 1000.0
            altered.to_csv(source, index=False)
            changed_output = directory / "altered"
            preprocessing.run(source, changed_output, window_length=3, stride=2)
            changed_parameters = json.loads((changed_output / "normalization_parameters.json").read_text())
            self.assertEqual(parameters["statistics"], changed_parameters["statistics"])
            self.assertEqual(parameters["feature_names"], changed_parameters["feature_names"])
            with np.load(output / "train.npz") as first, np.load(changed_output / "train.npz") as second:
                np.testing.assert_array_equal(first["X"], second["X"])

    def test_invalid_window_settings_leave_existing_outputs_intact(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            source = directory / "source.csv"
            output = directory / "processed"
            self.raw.to_csv(source, index=False)
            preprocessing.run(source, output, window_length=3)
            before = {p.name: p.read_bytes() for p in output.iterdir()}
            for length, stride in [(7, 1), (0, 1), (3, 0)]:
                with self.assertRaises(ValueError):
                    preprocessing.run(source, output, window_length=length, stride=stride)
            self.assertEqual(before, {p.name: p.read_bytes() for p in output.iterdir()})


if __name__ == "__main__":
    unittest.main()
