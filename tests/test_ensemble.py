import unittest

import numpy as np

from window_light.ensemble import simplex_weights


class EnsembleTests(unittest.TestCase):
    def test_simplex_grid_weights_are_complete_and_normalized(self):
        weights = list(simplex_weights(member_count=3, resolution=4))

        self.assertEqual(len(weights), 15)
        self.assertTrue(any(np.allclose(weight, [0.5, 0.25, 0.25]) for weight in weights))
        for weight in weights:
            self.assertAlmostEqual(float(weight.sum()), 1.0)
            self.assertTrue(np.all(weight >= 0.0))

    def test_single_member_has_full_weight(self):
        weights = list(simplex_weights(member_count=1, resolution=10))

        self.assertEqual(len(weights), 1)
        np.testing.assert_allclose(weights[0], [1.0])


if __name__ == "__main__":
    unittest.main()
