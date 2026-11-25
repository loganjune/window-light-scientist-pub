import tempfile
import unittest
from pathlib import Path

import numpy as np

from window_light.data import (
    Molecule,
    MoleculeDataset,
    deterministic_split,
    growth_stable_split,
    parse_xyz,
    save_dataset,
    select_member_indices,
    valid_archive,
)


SAMPLE_XYZ = """3
gdb 1 1.0 2.0 3.0 4.25 5.0 -0.2 0.1 0.3 6.0 0.5 -1.0 -0.9 -0.8 -0.7 7.0
C 0.0 0.0 0.0 0.0
H 0.0 0.0 1.0 0.0
O 1.0 0.0 0.0 0.0
"""


class DataTests(unittest.TestCase):
    def test_parse_qm9_target_offset(self):
        molecule = parse_xyz(SAMPLE_XYZ, target="mu", name="sample")
        self.assertEqual(molecule.atomic_numbers.tolist(), [6, 1, 8])
        self.assertAlmostEqual(molecule.target, 4.25)

    def test_split_is_deterministic_and_complete(self):
        first = deterministic_split(100, seed=11)
        second = deterministic_split(100, seed=11)
        np.testing.assert_array_equal(first, second)
        self.assertEqual([(first == value).sum() for value in range(3)], [80, 10, 10])

    def test_archive_sample_is_reproducible_and_spans_collection(self):
        first = select_member_indices(1000, 50, sample_seed=13)
        second = select_member_indices(1000, 50, sample_seed=13)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(np.unique(first)), 50)
        self.assertGreater(first.max(), 900)

    def test_growing_dataset_does_not_move_existing_holdouts(self):
        original = growth_stable_split(2000, seed=7)
        expanded = growth_stable_split(5000, seed=7)
        np.testing.assert_array_equal(original, expanded[:2000])
        self.assertEqual([(expanded == value).sum() for value in range(3)], [4000, 500, 500])

    def test_saved_dataset_can_be_loaded(self):
        records = [
            Molecule(f"molecule-{index}", np.array([1, 6]), np.zeros((2, 3), dtype=np.float32), float(index))
            for index in range(10)
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.npz"
            save_dataset(records, path, target="mu", seed=7)
            dataset = MoleculeDataset(path)
            self.assertEqual(len(dataset), 10)
            self.assertEqual(dataset[0]["atomic_numbers"].tolist(), [1, 6])

    def test_empty_archive_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.tar.bz2"
            path.write_bytes(b"")
            self.assertFalse(valid_archive(path))


if __name__ == "__main__":
    unittest.main()
