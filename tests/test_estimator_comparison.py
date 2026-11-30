"""Checks for paired evaluation and the meaning of the reported scores."""

from collections import Counter
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.compare_estimators import make_cases, score_predictions, summarize


class EstimatorComparisonTests(unittest.TestCase):
    def test_joint_score_uses_supplied_training_scales(self):
        actual = np.array([[1.0, 3.0], [2.0, 4.0]])
        prediction = actual + [2.0, 1.0]
        scores = score_predictions(actual, prediction, np.array([2.0, 1.0]))
        self.assertEqual(scores['angle_rmse_rad'], 2.0)
        self.assertEqual(scores['omega_rmse_rad_s'], 1.0)
        self.assertEqual(scores['joint_standardized_mse'], 1.0)

    def test_wrapping_is_diagnostic_and_preserves_primary_error(self):
        scores = score_predictions(np.zeros((2, 2)),
                                   np.array([[2 * np.pi, 0.0]] * 2), np.ones(2))
        self.assertAlmostEqual(scores['angle_rmse_rad'], 2 * np.pi)
        self.assertAlmostEqual(scores['wrapped_angle_rmse_rad'], 0.0)
        self.assertEqual(scores['angle_error_over_pi_fraction'], 1.0)
        with self.assertRaises(FloatingPointError):
            score_predictions(np.zeros((2, 2)), np.full((2, 2), np.nan), np.ones(2))

    def test_case_grid_has_repeated_noise_and_signed_offsets(self):
        cases = make_cases(trials=10, seed=910)
        self.assertEqual(len(cases), 84)
        self.assertEqual(len(set(cases)), 84)
        counts = Counter((condition, scale) for condition, scale, _ in cases)
        self.assertEqual(counts['noise', 1], 10)
        self.assertEqual(counts['noise', 3], 10)
        self.assertEqual(counts['dropout', 1], 10)
        self.assertEqual(counts['clean', 1], 1)
        for condition in ['bias', 'drift']:
            self.assertEqual(sorted(s for c, s in counts if c == condition),
                             [-3, -2, -1, -.5, -.25, .25, .5, 1, 2, 3])

    def test_state_and_joint_winners_are_reported_separately(self):
        rows = []
        for model, error in [('angle specialist', [.1, 10.0]),
                             ('velocity specialist', [2.0, .1]),
                             ('balanced', [1.0, 1.0])]:
            scores = score_predictions(np.zeros((1, 2)), np.array([error]), np.ones(2))
            rows.append(dict(condition='clean', scale=1, corruption_seed=910,
                             model=model, status='ok', samples=1, **scores))
        _, winners = summarize(pd.DataFrame(rows))
        row = winners.iloc[0]
        self.assertEqual(row.angle_winner, 'angle specialist')
        self.assertEqual(row.omega_winner, 'velocity specialist')
        self.assertEqual(row.joint_winner, 'balanced')


if __name__ == '__main__':
    unittest.main()
