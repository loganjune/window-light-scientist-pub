import unittest

import numpy as np
import torch

from window_light.dipole_vector import (
    DipoleVectorConfig,
    DipoleVectorModel,
    atomic_environment_features,
)


class DipoleVectorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.numbers = np.asarray([[6, 6, 1, 8, 0]])
        self.positions = np.asarray(
            [[[0.0, 0.0, 0.0], [1.2, 0.1, 0.2], [-0.4, 0.8, 0.1], [0.2, -0.7, 0.5], [0.0, 0.0, 0.0]]],
            dtype=np.float32,
        )
        self.mask = self.numbers != 0
        self.features = atomic_environment_features(self.numbers, self.positions, self.mask)
        self.model = DipoleVectorModel(
            DipoleVectorConfig(input_dim=self.features.shape[-1], hidden_dim=16, layers=2, dropout=0.0)
        ).eval()

    def test_atomic_environment_ignores_rotation_reflection_and_translation(self):
        angle = 0.63
        transform = np.asarray(
            [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, -1.0]],
            dtype=np.float32,
        )
        moved = self.positions @ transform.T + np.asarray([2.0, -1.0, 3.0], dtype=np.float32)
        moved_features = atomic_environment_features(self.numbers, moved, self.mask)
        np.testing.assert_allclose(self.features, moved_features, atol=2e-5, rtol=2e-5)

    def test_vector_is_equivariant_and_magnitude_is_invariant(self):
        angle = 0.41
        transform = np.asarray(
            [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, -1.0]],
            dtype=np.float32,
        )
        moved = self.positions @ transform.T + np.asarray([-1.0, 0.7, 2.5], dtype=np.float32)
        moved_features = atomic_environment_features(self.numbers, moved, self.mask)
        with torch.no_grad():
            vector, magnitude, charges = self.model(
                torch.from_numpy(self.features),
                torch.from_numpy(self.positions),
                torch.from_numpy(self.mask),
            )
            moved_vector, moved_magnitude, moved_charges = self.model(
                torch.from_numpy(moved_features),
                torch.from_numpy(moved),
                torch.from_numpy(self.mask),
            )
        torch.testing.assert_close(moved_charges, charges, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(moved_vector.numpy(), vector.numpy() @ transform.T, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(moved_magnitude, magnitude, atol=2e-5, rtol=2e-5)

    def test_latent_charges_are_neutral_and_magnitude_cannot_be_negative(self):
        with torch.no_grad():
            _, magnitude, charges = self.model(
                torch.from_numpy(self.features),
                torch.from_numpy(self.positions),
                torch.from_numpy(self.mask),
            )
        self.assertAlmostEqual(float(charges.sum()), 0.0, places=6)
        self.assertGreaterEqual(float(magnitude.item()), 0.0)
        self.assertEqual(float(charges[0, -1]), 0.0)


if __name__ == "__main__":
    unittest.main()
