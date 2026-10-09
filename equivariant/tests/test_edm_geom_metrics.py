"""Numerical regression checks for EDM's split GEOM metric paths."""

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from hifm_metrics.midi_metrics import mol_from_dense_adjacency


MODULE_PATH = ROOT / "GeomDrugs_FM" / "edm_metrics.py"
SPEC = importlib.util.spec_from_file_location("edm_geom_metrics", MODULE_PATH)
EDM = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(EDM)


class EdmGeomMetricTests(unittest.TestCase):
    def test_stability_and_validity_use_different_bond_orders(self):
        positions = np.array([[0.0, 0.0, 0.0], [1.10, 0.0, 0.0]])
        atomic_numbers = np.array([6, 6])
        np.testing.assert_array_equal(
            EDM.full_order_sums(positions, atomic_numbers), [3, 3])

        mol = EDM.build_validity_molecule(positions, atomic_numbers)
        self.assertEqual(mol.GetNumBonds(), 1)
        self.assertEqual(mol.GetBondWithIdx(0).GetBondType(),
                         Chem.BondType.SINGLE)
        self.assertFalse(mol.GetAtomWithIdx(0).GetNoImplicit())
        valid, smiles = EDM.validity_and_smiles(mol)
        self.assertTrue(valid)
        self.assertEqual(smiles, "CC")

    def test_sulfur_uses_edm_valence_four_only(self):
        self.assertEqual(EDM.ALLOWED_BONDS["S"], (4,))

    def test_missing_geom_pair_is_not_a_bond(self):
        self.assertEqual(EDM.get_bond_order("I", "Br", 0.5), 0)

    def test_stored_reference_adjacency_preserves_bond_orders(self):
        positions = np.array([
            [0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [2.3, 0.0, 0.0]])
        atomic_numbers = np.array([6, 6, 7])
        adjacency = np.array([
            [0, 2, 0],
            [2, 0, 3],
            [0, 3, 0],
        ])
        mol = mol_from_dense_adjacency(
            positions, atomic_numbers, adjacency)
        self.assertEqual(
            [bond.GetBondTypeAsDouble() for bond in mol.GetBonds()],
            [2.0, 3.0])

    def test_stored_reference_adjacency_fails_closed(self):
        positions = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]])
        atomic_numbers = np.array([6, 6])
        with self.assertRaises(ValueError):
            mol_from_dense_adjacency(
                positions, atomic_numbers, np.array([[0, 1], [0, 0]]))


if __name__ == "__main__":
    unittest.main()
