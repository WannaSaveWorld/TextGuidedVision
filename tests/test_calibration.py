import unittest
import numpy as np
from scripts.calibrate_masks import fit, score, features


class CalibrationTests(unittest.TestCase):
    def test_regularized_fractional_fit_orders_separable_examples(self):
        x = np.arange(5, dtype=float).reshape(-1, 1)
        weights = fit(x, np.array([0, 0, .3, .7, 1.0]))
        ranked = score(x, weights)
        self.assertTrue(np.all(np.diff(ranked) > 0))
        self.assertTrue(np.all((ranked > 0) & (ranked < 1)))

    def test_empty_predictions_keep_feature_width(self):
        self.assertEqual(features([]).shape, (0, 7))
