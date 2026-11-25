import unittest

import numpy as np

from window_light.geometric_baseline import geometric_features


class GeometricBaselineTests(unittest.TestCase):
    def test_features_ignore_rotation_and_translation(self):
        numbers = np.asarray([[6, 8, 1]])
        positions = np.asarray([[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [-0.4, 0.8, 0.0]]])
        mask = np.ones((1, 3), dtype=bool)
        angle = 0.61
        rotation = np.asarray(
            [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
        )
        transformed = positions @ rotation.T + np.asarray([2.0, -1.0, 4.0])
        np.testing.assert_allclose(
            geometric_features(numbers, positions, mask),
            geometric_features(numbers, transformed, mask),
            rtol=1e-10,
            atol=1e-10,
        )


if __name__ == "__main__":
    unittest.main()
