"""MiDi geometric metrics: BondLengthsW1, BondAnglesW1, ValencyW1.

Follows the definitions in MiDi (Vignac et al. 2023),
`midi/metrics/molecular_metrics.py`, rather than approximating them:

* **Bond lengths** are grouped by BOND TYPE (single / double / triple /
  aromatic), not by (atom pair, bond order). Distances are binned at 0.01 A,
  each class normalised to a distribution, and W1 taken as the L1 distance
  between cumulative distributions divided by the bins-per-unit (100).
  Classes are weighted by the reference bond-type marginals, computed over the
  DENSE adjacency -- i.e. including the "no bond" class -- as MiDi does, so the
  absolute scale is comparable to published numbers.

* **Bond angles** are grouped by CENTRAL ATOM TYPE, binned at 0.1 degrees over
  [0, 180]. Per-type W1 is weighted by
  `atom_type_probability * valency_weight`, where
  `valency_weight = 1 - P(valency 0) - P(valency 1)` estimates the fraction of
  atoms of that type able to subtend an angle, then normalised by the sum of
  those weights. (Valency here is the bond-order sum, as in MiDi; an atom with
  one double bond therefore counts toward the weight despite having a single
  neighbour. That is MiDi's approximation and is reproduced deliberately.)

* **Valency** W1 per atom type, weighted by the atom-type marginals.

A category present in the reference but ABSENT from the generated molecules is
*not* skipped: its generated histogram stays all-zero, so the cumulative
distance is large. This is the behaviour that matters most in practice -- a
model that never produces triple bonds must be penalised for it, not quietly
excused. Dihedral angles are deliberately absent: MiDi does not compute them.

Operates on RDKit Mol objects that already carry a 3D conformer and perceived
bonds, so QM9 and GEOM-Drugs share one implementation.
"""

from collections import Counter

import numpy as np

# RDKit bond order (as a double) -> MiDi bond class.
_ORDER_TO_CLASS = {1.0: 1, 2.0: 2, 3.0: 3, 1.5: 4}

_BOND_CLASS_NAME = {1: "single", 2: "double", 3: "triple", 4: "aromatic"}

_DEFAULT_SYMBOLS = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F",
                    15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"}

# Binning resolution. `scale` is bins per physical unit, and is also the
# divisor that converts the summed cumulative difference back into that unit.
_LENGTH_SCALE = 100.0     # 0.01 A bins
_ANGLE_SCALE = 10.0       # 0.1 degree bins
_ANGLE_MAX_BIN = 1801     # 180.0 * 10 + 1


def mol_from_dense_adjacency(positions, atomic_nums, adjacency):
    """Build a 3D RDKit molecule from a stored dense bond-order matrix.

    This is the GEOM reference-side graph adapter. It deliberately fails closed
    rather than repairing or re-perceiving dataset bonds from coordinates.
    """
    from rdkit import Chem

    adj = np.asarray(adjacency)
    n = len(atomic_nums)
    if adj.shape != (n, n):
        raise ValueError(
            f"stored adjacency shape {adj.shape} does not match {n} atoms")
    if not np.allclose(adj, adj.T) or not np.allclose(np.diag(adj), 0):
        raise ValueError("stored adjacency must be symmetric with zero diagonal")
    order_to_type = {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
        4: Chem.BondType.AROMATIC,
    }
    mol = Chem.RWMol()
    conf = Chem.Conformer(n)
    for i, z in enumerate(atomic_nums):
        atom = Chem.Atom(int(z))
        atom.SetNoImplicit(True)
        mol.AddAtom(atom)
        conf.SetAtomPosition(i, np.asarray(positions[i], dtype=float).tolist())
    mol.AddConformer(conf, assignId=True)
    for i in range(n):
        for j in range(i + 1, n):
            raw = float(adj[i, j])
            order = int(round(raw))
            if not np.isclose(raw, order) or order not in (0, 1, 2, 3, 4):
                raise ValueError(
                    f"unsupported stored bond order A[{i},{j}]={raw}")
            if order:
                mol.AddBond(i, j, order_to_type[order])
    return mol


def empty_stats():
    """Accumulator for one molecule set."""
    return {
        "lengths": {c: Counter() for c in (1, 2, 3, 4)},  # class -> bin counts
        "angles": {},          # atomic number -> Counter of angle bins
        "valencies": {},       # atomic number -> Counter of valency
        "atom_counts": Counter(),   # atomic number -> n atoms
        "bond_counts": Counter(),   # bond class -> n bonds
        "n_pairs": 0,          # total atom pairs, for the "no bond" marginal
        "n_mols": 0,
    }


def accumulate(mol, stats):
    """Fold one RDKit molecule (3D conformer, perceived bonds) into `stats`."""
    try:
        conf = mol.GetConformer()
    except Exception:
        return
    pos = conf.GetPositions()
    n_atoms = mol.GetNumAtoms()
    if n_atoms == 0:
        return
    stats["n_mols"] += 1
    # Dense-adjacency denominator, so the bond-type marginals below include the
    # "no bond" class exactly as MiDi's dense graph representation does.
    stats["n_pairs"] += n_atoms * (n_atoms - 1) // 2

    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        cls = _ORDER_TO_CLASS.get(float(b.GetBondTypeAsDouble()))
        if cls is None:
            continue
        d = float(np.linalg.norm(pos[i] - pos[j]))
        stats["lengths"][cls][int(round(d * _LENGTH_SCALE))] += 1
        stats["bond_counts"][cls] += 1

    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        stats["atom_counts"][z] += 1

        # Valency = bond-order sum, as in MiDi. Rounded to an integer bin;
        # aromatic systems can give halves, which round to the nearest integer.
        val = sum(bd.GetBondTypeAsDouble() for bd in atom.GetBonds())
        stats["valencies"].setdefault(z, Counter())[int(round(val))] += 1

        nbrs = [nb.GetIdx() for nb in atom.GetNeighbors()]
        if len(nbrs) < 2:
            continue
        c = atom.GetIdx()
        ang = stats["angles"].setdefault(z, Counter())
        for a in range(len(nbrs)):
            for b_ in range(a + 1, len(nbrs)):
                v1 = pos[nbrs[a]] - pos[c]
                v2 = pos[nbrs[b_]] - pos[c]
                nv = np.linalg.norm(v1) * np.linalg.norm(v2)
                if nv < 1e-8:
                    continue
                cos = float(np.clip(np.dot(v1, v2) / nv, -1.0, 1.0))
                deg = float(np.degrees(np.arccos(cos)))
                bin_ = int(round(deg, 1) * _ANGLE_SCALE)
                ang[min(max(bin_, 0), _ANGLE_MAX_BIN - 1)] += 1


def _w1_from_counters(gen, ref, scale, lo=None, hi=None):
    """W1 between two binned distributions, MiDi style.

    The axis is DENSE -- every bin between `lo` and `hi`, not just the occupied
    ones. That matters: the cumulative difference persists across empty bins, so
    a sparse axis would silently understate the distance between distributions
    that are spread out or disjoint.

    Both histograms are normalised to distributions, then W1 is the L1 distance
    between their cumulative distributions divided by the bins-per-unit. An
    EMPTY generated histogram stays all-zero (MiDi's `s[s == 0] = 1`), giving a
    large finite penalty rather than being skipped.
    """
    if not ref:
        return float("nan")
    keys = set(ref) | set(gen)
    b_lo = int(min(keys)) if lo is None else int(lo)
    b_hi = int(max(keys)) if hi is None else int(hi)
    b_lo = min(b_lo, int(min(keys)))
    b_hi = max(b_hi, int(max(keys)))
    n_bins = b_hi - b_lo + 1

    r = np.zeros(n_bins, dtype=np.float64)
    g = np.zeros(n_bins, dtype=np.float64)
    for b, c in ref.items():
        r[int(b) - b_lo] = c
    for b, c in gen.items():
        g[int(b) - b_lo] = c
    rs, gs = r.sum(), g.sum()
    r /= (rs if rs else 1.0)
    g /= (gs if gs else 1.0)
    return float(np.sum(np.abs(np.cumsum(g - r))) / scale)


def compute_midi_w1(gen, ref, atom_symbol=None):
    """Aggregate + per-class MiDi W1 metrics between two `accumulate` results."""
    sym = atom_symbol or _DEFAULT_SYMBOLS

    # ── Bond lengths, grouped by bond type ──
    # MiDi weights each class by its marginal over the DENSE adjacency, so the
    # "no bond" class absorbs most of the mass and the weights do not sum to 1.
    total_pairs = max(1, ref["n_pairs"])
    per_bond, bond_w1 = {}, 0.0
    for cls in (1, 2, 3, 4):
        w1 = _w1_from_counters(gen["lengths"].get(cls, Counter()),
                               ref["lengths"].get(cls, Counter()),
                               _LENGTH_SCALE)
        name = _BOND_CLASS_NAME[cls]
        if w1 == w1:
            p_cls = ref["bond_counts"].get(cls, 0) / total_pairs
            per_bond[name] = round(w1, 5)
            bond_w1 += w1 * p_cls

    # ── Bond angles, grouped by central atom type ──
    atom_total = max(1, sum(ref["atom_counts"].values()))
    per_angle, num, den = {}, 0.0, 0.0
    for z, ref_ang in ref["angles"].items():
        # Fixed [0, 180] axis, as MiDi's 1801-bin angle histogram.
        w1 = _w1_from_counters(gen["angles"].get(z, Counter()), ref_ang,
                               _ANGLE_SCALE, lo=0, hi=_ANGLE_MAX_BIN - 1)
        if w1 != w1:
            continue
        p_atom = ref["atom_counts"].get(z, 0) / atom_total
        # valency_weight = P(valency >= 2), estimating how often an atom of
        # this type can subtend an angle at all.
        vc = ref["valencies"].get(z, Counter())
        v_tot = max(1, sum(vc.values()))
        v_weight = 1.0 - (vc.get(0, 0) + vc.get(1, 0)) / v_tot
        per_angle[sym.get(z, z)] = round(w1, 5)
        num += w1 * p_atom * v_weight
        den += p_atom * v_weight
    angle_w1 = num / (den + 1e-5)

    # ── Valency, per atom type ──
    per_val, vnum, vden = {}, 0.0, 0.0
    for z, ref_v in ref["valencies"].items():
        w1 = _w1_from_counters(gen["valencies"].get(z, Counter()), ref_v, 1.0)
        if w1 != w1:
            continue
        p_atom = ref["atom_counts"].get(z, 0) / atom_total
        per_val[sym.get(z, z)] = round(w1, 5)
        vnum += w1 * p_atom
        vden += p_atom
    val_w1 = vnum / (vden + 1e-5)

    return {
        "BondLengthsW1": round(bond_w1, 5),
        "BondAnglesW1": round(angle_w1, 5),
        "ValencyW1": round(val_w1, 5),
        "BondLengthsW1_per_type": per_bond,
        "BondAnglesW1_per_atom": per_angle,
        "ValencyW1_per_atom": per_val,
    }
