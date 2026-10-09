"""Pinned original-EDM chemistry metric for GEOM-Drugs.

Ported from ``ehoogeboom/e3_diffusion_for_molecules`` commit
``fce07d701a2d2340f3522df588832c2c0f7e044a``. EDM deliberately uses two
different graphs on GEOM:

* full distance-inferred bond orders for atom/molecule stability;
* the same perceived edges forced to SINGLE for RDKit validity and SMILES.

Using one graph for both metrics gives roughly 1--2% validity even on real GEOM
conformers, so the two paths are kept separate.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from rdkit import Chem


EDM_SOURCE_COMMIT = "fce07d701a2d2340f3522df588832c2c0f7e044a"
EDM_SOURCE_REPOSITORY = "ehoogeboom/e3_diffusion_for_molecules"
EDM_SOURCE_SHA256 = {
    "qm9/bond_analyze.py": "c92df03168928ed0b7b668214b98510e0297db823c08f2fecc5304b736d26b68",
    "qm9/rdkit_functions.py": "712b0aaf9c289ff7cd83819672575cf11a841a0bd0fc9d13226f8fef5ec9a3f0",
    "configs/datasets_config.py": "1d26df77de6d49b86bc5411df5dea6fc36b89216b38606c9700332385da49b97",
    "qm9/analyze.py": "1374bb9b8aa8c85ab4562feceb2967f74cb194e7579cc84a19517ec59e72c7e1",
}

_SYMBOL = {
    1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S",
    17: "Cl", 35: "Br", 53: "I",
}
_BOND_TYPE = {
    1: Chem.rdchem.BondType.SINGLE,
    2: Chem.rdchem.BondType.DOUBLE,
    3: Chem.rdchem.BondType.TRIPLE,
}

BONDS1 = {
    "H": {"H": 74, "C": 109, "N": 101, "O": 96, "F": 92,
          "B": 119, "Si": 148, "P": 144, "As": 152, "S": 134,
          "Cl": 127, "Br": 141, "I": 161},
    "C": {"H": 109, "C": 154, "N": 147, "O": 143, "F": 135,
          "Si": 185, "P": 184, "S": 182, "Cl": 177, "Br": 194,
          "I": 214},
    "N": {"H": 101, "C": 147, "N": 145, "O": 140, "F": 136,
          "Cl": 175, "Br": 214, "S": 168, "I": 222, "P": 177},
    "O": {"H": 96, "C": 143, "N": 140, "O": 148, "F": 142,
          "Br": 172, "S": 151, "P": 163, "Si": 163, "Cl": 164,
          "I": 194},
    "F": {"H": 92, "C": 135, "N": 136, "O": 142, "F": 142,
          "S": 158, "Si": 160, "Cl": 166, "Br": 178, "P": 156,
          "I": 187},
    "B": {"H": 119, "Cl": 175},
    "Si": {"Si": 233, "H": 148, "C": 185, "O": 163, "S": 200,
           "F": 160, "Cl": 202, "Br": 215, "I": 243},
    "Cl": {"Cl": 199, "H": 127, "C": 177, "N": 175, "O": 164,
           "P": 203, "S": 207, "B": 175, "Si": 202, "F": 166,
           "Br": 214},
    "S": {"H": 134, "C": 182, "N": 168, "O": 151, "S": 204,
          "F": 158, "Cl": 207, "Br": 225, "Si": 200, "P": 210,
          "I": 234},
    "Br": {"Br": 228, "H": 141, "C": 194, "O": 172, "N": 214,
           "Si": 215, "S": 225, "F": 178, "Cl": 214, "P": 222},
    "P": {"P": 221, "H": 144, "C": 184, "O": 163, "Cl": 203,
          "S": 210, "F": 156, "N": 177, "Br": 222},
    "I": {"H": 161, "C": 214, "Si": 243, "N": 222, "O": 194,
          "S": 234, "F": 187, "I": 266},
    "As": {"H": 152},
}
BONDS2 = {
    "C": {"C": 134, "N": 129, "O": 120, "S": 160},
    "N": {"C": 129, "N": 125, "O": 121},
    "O": {"C": 120, "N": 121, "O": 121, "P": 150},
    "P": {"O": 150, "S": 186},
    "S": {"P": 186},
}
BONDS3 = {
    "C": {"C": 120, "N": 116, "O": 113},
    "N": {"C": 116, "N": 110},
    "O": {"C": 113},
}
MARGIN1, MARGIN2, MARGIN3 = 10, 5, 3

# Exact EDM table: notably sulfur is 4, not the local permissive (2, 4, 6).
ALLOWED_BONDS = {
    "H": (1,), "C": (4,), "N": (3,), "O": (2,), "F": (1,),
    "B": (3,), "Al": (3,), "Si": (4,), "P": (3, 5), "S": (4,),
    "Cl": (1,), "As": (3,), "Br": (1,), "I": (1,), "Hg": (1, 2),
    "Bi": (3, 5),
}


def get_bond_order(atom1: str, atom2: str, distance_angstrom: float) -> int:
    """EDM ``geom_predictor`` without ``limit_bonds_to_one``."""
    if atom1 not in BONDS1 or atom2 not in BONDS1[atom1]:
        return 0
    distance_pm = 100.0 * float(distance_angstrom)
    if distance_pm < BONDS1[atom1][atom2] + MARGIN1:
        if atom1 in BONDS2 and atom2 in BONDS2[atom1]:
            if distance_pm < BONDS2[atom1][atom2] + MARGIN2:
                if (atom1 in BONDS3 and atom2 in BONDS3[atom1]
                        and distance_pm < BONDS3[atom1][atom2] + MARGIN3):
                    return 3
                return 2
        return 1
    return 0


def full_order_sums(
    positions: np.ndarray,
    atomic_numbers: np.ndarray,
) -> np.ndarray:
    """Raw full bond-order sums used by EDM's stability metric."""
    positions = np.asarray(positions, dtype=float)
    atomic_numbers = np.asarray(atomic_numbers, dtype=int)
    distances = np.linalg.norm(
        positions[:, None, :] - positions[None, :, :], axis=-1)
    sums = np.zeros(len(atomic_numbers), dtype=float)
    for i in range(len(atomic_numbers)):
        for j in range(i):
            order = get_bond_order(
                _SYMBOL[int(atomic_numbers[i])],
                _SYMBOL[int(atomic_numbers[j])],
                distances[i, j],
            )
            sums[i] += order
            sums[j] += order
    return sums


def stability_counts(
    positions: np.ndarray,
    atomic_numbers: np.ndarray,
) -> tuple[int, int]:
    """Return stable-atom count and total under EDM's exact allowed bonds."""
    atomic_numbers = np.asarray(atomic_numbers, dtype=int)
    sums = full_order_sums(positions, atomic_numbers)
    stable = 0
    for z, value in zip(atomic_numbers, sums):
        allowed = ALLOWED_BONDS[_SYMBOL[int(z)]]
        stable += int(any(abs(float(value) - item) < 1e-3 for item in allowed))
    return stable, len(atomic_numbers)


def build_validity_molecule(
    positions: np.ndarray,
    atomic_numbers: np.ndarray,
) -> Chem.Mol:
    """Build EDM's GEOM validity graph: inferred edges, all forced SINGLE."""
    positions = np.asarray(positions, dtype=float)
    atomic_numbers = np.asarray(atomic_numbers, dtype=int)
    rw = Chem.RWMol()
    for z in atomic_numbers:
        # Match EDM's build_molecule: implicit valence completion remains on.
        rw.AddAtom(Chem.Atom(_SYMBOL[int(z)]))

    distances = np.linalg.norm(
        positions[:, None, :] - positions[None, :, :], axis=-1)
    for i in range(len(atomic_numbers)):
        for j in range(i):
            order = get_bond_order(
                _SYMBOL[int(atomic_numbers[i])],
                _SYMBOL[int(atomic_numbers[j])],
                distances[i, j],
            )
            if order > 0:
                rw.AddBond(i, j, _BOND_TYPE[1])

    mol = rw.GetMol()
    conformer = Chem.Conformer(len(atomic_numbers))
    conformer.Set3D(True)
    for i, point in enumerate(positions):
        conformer.SetAtomPosition(i, tuple(float(v) for v in point))
    mol.AddConformer(conformer, assignId=True)
    return mol


def _mol2smiles(mol: Chem.Mol) -> Optional[str]:
    try:
        Chem.SanitizeMol(mol)
    except ValueError:
        return None
    return Chem.MolToSmiles(mol)


def validity_and_smiles(mol: Chem.Mol) -> tuple[bool, Optional[str]]:
    """EDM full-molecule validity, then largest-fragment canonical SMILES."""
    if _mol2smiles(mol) is None:
        return False, None
    fragments = Chem.rdmolops.GetMolFrags(mol, asMols=True)
    largest = max(fragments, default=mol, key=lambda item: item.GetNumAtoms())
    return True, _mol2smiles(largest)


def protocol_metadata() -> dict[str, object]:
    from rdkit import rdBase

    return {
        "name": "edm_geom_original",
        "repository": EDM_SOURCE_REPOSITORY,
        "source_commit": EDM_SOURCE_COMMIT,
        "source_file_sha256": EDM_SOURCE_SHA256,
        "rdkit_version": rdBase.rdkitVersion,
        "stability_bond_orders": "full",
        "validity_bond_orders": "single_only",
        "implicit_hydrogens_for_validity": True,
        "sulfur_allowed_bonds": [4],
        "largest_fragment_after_full_sanitize": True,
        "bond_margins_pm": [MARGIN1, MARGIN2, MARGIN3],
    }
