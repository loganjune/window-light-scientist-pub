import unittest

import torch

from window_light.model import ModelConfig, MolecularEGNN, symmetry_audit


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.model = MolecularEGNN(ModelConfig(hidden_dim=16, layers=2))
        self.atomic_numbers = torch.tensor([[6, 1, 8, 0], [7, 1, 1, 9]])
        self.positions = torch.randn(2, 4, 3)
        self.mask = self.atomic_numbers != 0

    def test_scalar_prediction_is_invariant_and_coordinates_are_equivariant(self):
        audit = symmetry_audit(self.model, self.atomic_numbers, self.positions, self.mask)
        self.assertLess(audit["prediction_max_abs_error"], 2e-5)
        self.assertLess(audit["coordinate_max_abs_error"], 2e-5)

    def test_padding_coordinates_do_not_change_prediction(self):
        first = self.model.predict(self.atomic_numbers, self.positions, self.mask)
        changed = self.positions.clone()
        changed[0, 3] = torch.tensor([900.0, -400.0, 123.0])
        second = self.model.predict(self.atomic_numbers, changed, self.mask)
        torch.testing.assert_close(first, second)

    def test_richer_distance_and_pooling_model_preserves_symmetry(self):
        model = MolecularEGNN(
            ModelConfig(hidden_dim=16, layers=2, radial_features=8, pooling="mean_sum")
        )
        audit = symmetry_audit(model, self.atomic_numbers, self.positions, self.mask)
        self.assertLess(audit["prediction_max_abs_error"], 2e-5)
        self.assertLess(audit["coordinate_max_abs_error"], 2e-5)


if __name__ == "__main__":
    unittest.main()
