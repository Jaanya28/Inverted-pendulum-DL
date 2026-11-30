"""Check causal augmentation, clean reference preservation and checkpoint metadata."""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.noise import FEATURES, NoisyWindowDataset, noise_configuration
from models.mlp import train
from models.mlp.model import load_estimator


class NoiseTrainingTests(unittest.TestCase):
    def setUp(self):
        self.normalization = {"feature_names": FEATURES,
                              "statistics": {name: {"std": scale} for name, scale in zip(FEATURES, [2, 3, 4, 5])}}
        self.arrays = {"X": np.zeros((2, 3, 4), dtype=np.float32), "y": np.array([[1., 2.], [3., 4.]]),
                       "window_start_row": np.array([0, 1]), "window_end_row": np.array([2, 3])}
        self.config = noise_configuration(.15, .03, 10042)

    def test_shared_rows_match_and_inputs_targets_torque_are_preserved(self):
        original = {k: v.copy() for k, v in self.arrays.items()}
        dataset = NoisyWindowDataset(self.arrays, self.normalization, self.config)
        first, target = dataset[0]
        second, _ = dataset[1]
        torch.testing.assert_close(first[1:], second[:-1], rtol=0, atol=0)
        torch.testing.assert_close(first[:, 3], torch.zeros(3), rtol=0, atol=0)
        np.testing.assert_array_equal(target.numpy(), original['y'][0])
        self.assertTrue(torch.any(first[:, :3] != 0))
        for key in original:
            np.testing.assert_array_equal(self.arrays[key], original[key])

    def test_epoch_reproducibility_and_physical_noise_scale(self):
        a = NoisyWindowDataset(self.arrays, self.normalization, self.config)
        b = NoisyWindowDataset(self.arrays, self.normalization, self.config)
        torch.testing.assert_close(a.noise, b.noise, rtol=0, atol=0)
        first = a.noise.clone()
        a.set_epoch(1)
        self.assertFalse(torch.equal(first, a.noise))
        a.set_epoch(0)
        torch.testing.assert_close(first, a.noise, rtol=0, atol=0)
        raw = np.random.default_rng(np.random.SeedSequence([10042, 0])).normal(size=(4, 4))
        expected = (raw * [.15 / 2, .15 / 3, .03 / 4, 0]).astype(np.float32)
        np.testing.assert_array_equal(first.numpy(), expected)

    def test_invalid_noise_configuration_is_rejected(self):
        for acc, gyro, seed in [(-.1, .03, 1), (float('nan'), .03, 1), (0, 0, 1), (.15, .03, -1)]:
            with self.assertRaises(ValueError):
                noise_configuration(acc, gyro, seed)

    def test_noisy_training_saves_regime_and_keeps_validation_clean(self):
        torch.set_num_threads(1)
        validation = {"X": np.ones((2, 3, 4), dtype=np.float32), "y": self.arrays['y'].copy()}
        original = validation['X'].copy()
        config = {"epochs": 2, "patience": 2, "batch_size": 2, "hidden_size": 4,
                  "num_layers": 1, "learning_rate": .001, "seed": 42, "augmentation": self.config}
        with tempfile.TemporaryDirectory() as directory:
            with contextlib.redirect_stdout(io.StringIO()):
                train.train_model(self.arrays, validation, self.normalization, Path(directory), config, {})
            _, checkpoint = load_estimator(Path(directory) / 'model.pt')
            self.assertEqual(checkpoint['training_config']['augmentation'], self.config)
        np.testing.assert_array_equal(validation['X'], original)


if __name__ == '__main__':
    unittest.main()
