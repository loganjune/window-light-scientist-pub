import unittest

from window_light.server import validate_molecule


class ServerValidationTests(unittest.TestCase):
    def test_accepts_supported_atoms(self):
        numbers, positions = validate_molecule({"atomic_numbers": [6, 1], "positions": [[0, 0, 0], [0, 0, 1]]})
        self.assertEqual(numbers, [6, 1])
        self.assertEqual(positions[1], [0.0, 0.0, 1.0])

    def test_rejects_unsupported_atom(self):
        with self.assertRaisesRegex(ValueError, "supports H, C, N, O and F"):
            validate_molecule({"atomic_numbers": [12], "positions": [[0, 0, 0]]})

    def test_rejects_nonfinite_coordinates(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_molecule({"atomic_numbers": [1], "positions": [[0, 0, float("nan")]]})


if __name__ == "__main__":
    unittest.main()
