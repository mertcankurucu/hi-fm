"""Pinned QM9 chemistry reconstruction used by the original EDM evaluator.

This module is intentionally independent of the JAX training stack so that the
metric can be regression-tested without JAX. The implementation is ported
from ``ehoogeboom/e3_diffusion_for_molecules`` at commit
``fce07d701a2d2340f3522df588832c2c0f7e044a``:

* ``qm9/bond_analyze.py:get_bond_order``
* ``qm9/rdkit_functions.py:build_molecule`` and ``compute_validity``

EDM does *not* call ``Atom.SetNoImplicit(True)`` for QM9. That detail is
scientifically material: RDKit may complete a generated heavy atom's valence
with implicit hydrogens even though the model also generates explicit H atoms.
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
}

_SYMBOL = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F"}
_BOND_TYPE = {
    1: Chem.rdchem.BondType.SINGLE,
    2: Chem.rdchem.BondType.DOUBLE,
    3: Chem.rdchem.BondType.TRIPLE,
}

# Exact H/C/N/O/F entries of EDM's bond-length tables, in pm.
BONDS1 = {
    "H": {"H": 74, "C": 109, "N": 101, "O": 96, "F": 92},
    "C": {"H": 109, "C": 154, "N": 147, "O": 143, "F": 135},
    "N": {"H": 101, "C": 147, "N": 145, "O": 140, "F": 136},
    "O": {"H": 96, "C": 143, "N": 140, "O": 148, "F": 142},
    "F": {"H": 92, "C": 135, "N": 136, "O": 142, "F": 142},
}
BONDS2 = {
    "C": {"C": 134, "N": 129, "O": 120},
    "N": {"C": 129, "N": 125, "O": 121},
    "O": {"C": 120, "N": 121, "O": 121},
}
BONDS3 = {
    "C": {"C": 120, "N": 116, "O": 113},
    "N": {"C": 116, "N": 110},
    "O": {"C": 113},
}
MARGIN1, MARGIN2, MARGIN3 = 10, 5, 3


def get_bond_order(atom1: str, atom2: str, distance_angstrom: float) -> int:
    """Return EDM's QM9 bond order for an atom pair and distance."""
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


def build_molecule(
    positions: np.ndarray,
    atomic_numbers: np.ndarray,
) -> tuple[Chem.Mol, np.ndarray]:
    """Build an EDM-QM9 molecule and return its integer valence sums.

    A conformer is attached for this project's optional MMFF diagnostics. EDM's
    validity result depends only on atoms and inferred bonds, so the conformer
    does not alter the published metric.
    """
    positions = np.asarray(positions, dtype=float)
    atomic_numbers = np.asarray(atomic_numbers, dtype=int)
    if positions.shape != (len(atomic_numbers), 3):
        raise ValueError("positions must have shape (n_atoms, 3)")

    rw = Chem.RWMol()
    for z in atomic_numbers:
        # Match EDM: normal atoms with implicit-H behaviour left enabled.
        rw.AddAtom(Chem.Atom(_SYMBOL[int(z)]))

    order_sum = np.zeros(len(atomic_numbers), dtype=float)
    distances = np.linalg.norm(
        positions[:, None, :] - positions[None, :, :], axis=-1)
    for i in range(len(atomic_numbers)):
        for j in range(i):
            atom_i = _SYMBOL[int(atomic_numbers[i])]
            atom_j = _SYMBOL[int(atomic_numbers[j])]
            order = get_bond_order(atom_i, atom_j, distances[i, j])
            if order:
                rw.AddBond(i, j, _BOND_TYPE[order])
                order_sum[i] += order
                order_sum[j] += order

    mol = rw.GetMol()
    conformer = Chem.Conformer(len(atomic_numbers))
    conformer.Set3D(True)
    for i, (x0, x1, x2) in enumerate(positions):
        conformer.SetAtomPosition(i, (float(x0), float(x1), float(x2)))
    mol.AddConformer(conformer, assignId=True)
    return mol, order_sum


def _mol2smiles(mol: Chem.Mol) -> Optional[str]:
    """EDM's strict sanitize-then-SMILES operation."""
    try:
        Chem.SanitizeMol(mol)
    except ValueError:
        return None
    return Chem.MolToSmiles(mol)


def full_molecule_smiles(mol: Chem.Mol) -> Optional[str]:
    """Training-set SMILES path used by EDM's ``retrieve_qm9_smiles``."""
    return _mol2smiles(mol)


def validity_and_smiles(mol: Chem.Mol) -> tuple[bool, Optional[str]]:
    """Apply EDM's full-molecule validity and largest-fragment SMILES logic."""
    if _mol2smiles(mol) is None:
        return False, None
    fragments = Chem.rdmolops.GetMolFrags(mol, asMols=True)
    largest = max(fragments, default=mol, key=lambda item: item.GetNumAtoms())
    # EDM counts validity from the first, full-molecule sanitization. The
    # second call supplies the largest-fragment SMILES for uniqueness/novelty.
    return True, _mol2smiles(largest)


def protocol_metadata() -> dict[str, object]:
    """Machine-readable identity for result provenance."""
    from rdkit import rdBase

    return {
        "name": "edm_qm9_original",
        "repository": EDM_SOURCE_REPOSITORY,
        "source_commit": EDM_SOURCE_COMMIT,
        "source_file_sha256": EDM_SOURCE_SHA256,
        "rdkit_version": rdBase.rdkitVersion,
        "implicit_hydrogens": True,
        "largest_fragment_after_full_sanitize": True,
        "bond_margins_pm": [MARGIN1, MARGIN2, MARGIN3],
        "cn_triple_length_pm": BONDS3["C"]["N"],
    }
