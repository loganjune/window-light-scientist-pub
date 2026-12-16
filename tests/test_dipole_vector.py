import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from window_light.data import Molecule, save_dataset
from window_light.dipole_vector import (
    DipoleVectorConfig,
    DipoleVectorModel,
    atomic_environment_features,
    main,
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

    def test_fresh_training_reports_baseline_without_ensemble(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "sample.npz"
            card = root / "card.json"
            molecules = [
                Molecule(str(i), self.numbers[0, :4], self.positions[0, :4], i / 1000)
                for i in range(20)
            ]
            save_dataset(molecules, dataset, "mu", seed=7)
            args = [
                "window-light-dipole", "--dataset", str(dataset), "--epochs", "1",
                "--ensemble", str(root / "absent.json"), "--output", str(root / "model.pt"),
                "--model-card", str(card),
            ]
            with patch("sys.argv", args):
                main()
            evaluation = json.loads(card.read_text())["evaluation"]
            self.assertIsNone(evaluation["previous_ensemble"])
            with np.load(dataset) as data:
                train_mean = data["targets"][data["split"] == 0].mean()
                expected = np.abs(data["targets"][data["split"] == 2] - train_mean).mean()
            self.assertAlmostEqual(evaluation["element_count_baseline"]["mae"], expected)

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
