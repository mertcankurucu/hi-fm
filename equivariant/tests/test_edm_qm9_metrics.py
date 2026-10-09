"""Numerical regression checks for the pinned original EDM-QM9 metric."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "hifm" / "edm_qm9_metrics.py"
SPEC = importlib.util.spec_from_file_location("edm_qm9_metrics", MODULE_PATH)
EDM = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(EDM)


class EdmQm9MetricTests(unittest.TestCase):
    def test_cn_triple_boundary_matches_official_116_pm_table(self):
        # Triple cutoff is 116 + 3 pm and comparisons are strict.
        self.assertEqual(EDM.get_bond_order("C", "N", 1.189), 3)
        self.assertEqual(EDM.get_bond_order("C", "N", 1.190), 2)

    def test_builder_leaves_implicit_hydrogens_enabled(self):
        mol, _ = EDM.build_molecule(np.zeros((1, 3)), np.array([6]))
        self.assertFalse(mol.GetAtomWithIdx(0).GetNoImplicit())
        valid, smiles = EDM.validity_and_smiles(mol)
        self.assertTrue(valid)
        self.assertEqual(smiles, "C")

    def test_explicit_methane_is_stable_and_valid(self):
        positions = np.array([
            [0.000, 0.000, 0.000],
            [0.629, 0.629, 0.629],
            [0.629, -0.629, -0.629],
            [-0.629, 0.629, -0.629],
            [-0.629, -0.629, 0.629],
        ])
        mol, valence = EDM.build_molecule(
            positions, np.array([6, 1, 1, 1, 1]))
        np.testing.assert_array_equal(valence, np.array([4, 1, 1, 1, 1]))
        valid, smiles = EDM.validity_and_smiles(mol)
        self.assertTrue(valid)
        self.assertEqual(smiles, "[H]C([H])([H])[H]")


if __name__ == "__main__":
    unittest.main()
