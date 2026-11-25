import unittest

import numpy as np
import torch

from window_light.geometric_baseline import geometric_features
from window_light.geometric_mlp import FeatureMLP, FeatureMLPConfig


class GeometricMLPTests(unittest.TestCase):
    def test_predictor_returns_one_value_per_molecule(self):
        model = FeatureMLP(FeatureMLPConfig(input_dim=12, hidden_dim=8, bottleneck_dim=4, dropout=0.0))
        self.assertEqual(model(torch.zeros(3, 12)).shape, (3,))

    def test_bag_of_bonds_features_preserve_rotation_and_translation(self):
        numbers = np.asarray([[6, 8, 1]])
        positions = np.asarray([[[0.0, 0.0, 0.0], [1.2, 0.1, 0.0], [0.2, 0.8, 0.3]]])
        mask = np.ones((1, 3), dtype=bool)
        angle = 0.41
        rotation = np.asarray(
            [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
        )
        transformed = positions @ rotation.T + np.asarray([2.0, -1.0, 0.5])

        original = geometric_features(numbers, positions, mask, max_atoms=3, bag_features=4)
        moved = geometric_features(numbers, transformed, mask, max_atoms=3, bag_features=4)

        np.testing.assert_allclose(original, moved, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
