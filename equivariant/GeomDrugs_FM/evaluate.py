#!/usr/bin/env python
"""
GeomDrugs_FM/evaluate.py — Evaluate & compare OT-FM vs HI-FM (flow_homo).

Generates molecules from both checkpoints, then computes:
  1. Atom stability, molecule stability
  2. Validity (RDKit sanitization)
  3. Uniqueness, novelty
  4. MMFF94 energy & strain per atom
  5. JS divergence & W1 of interatomic distance distributions

Usage (single-GPU, no DDP):
  python -m GeomDrugs_FM.evaluate \
      --ot-checkpoint  models/geomdrugs/ot_baseline_s42/checkpoint_19.pt \
      --hifm-checkpoint models/geomdrugs/flow_homo_w5_s42/checkpoint_19.pt \
      --n-samples 1000 --n-times 100 --output-dir results/geomdrugs

Requires: rdkit, scipy
"""

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

from .generate import generate_batch
from .model import FlowModel
from .weights import load_selected_weights
from .vocab import AtomVocab
from .utils import seed_everything

# ── RDKit imports ──
try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, rdDetermineBonds, rdmolops
    from .edm_metrics import (
        build_validity_molecule as _edm_build_validity_molecule,
        protocol_metadata as _edm_protocol_metadata,
        stability_counts as _edm_stability_counts,
        validity_and_smiles as _edm_validity_and_smiles,
    )
    RDLogger.logger().setLevel(RDLogger.ERROR)
    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False
    print("WARNING: rdkit not found - validity/stability metrics unavailable")

try:
    from scipy.stats import wasserstein_distance
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ========================== Bond perception =============================

ALLOWED_VALENCE = {
    1: (1,),           # H
    6: (4,),           # C
    7: (3,),           # N
    8: (2,),           # O
    9: (1,),           # F
    15: (3, 5),        # P
    16: (2, 4, 6),     # S
    17: (1,),          # Cl
    35: (1,),          # Br
    53: (1,),          # I
}

COVALENT_RADII_PM = {
    1: 31, 6: 76, 7: 71, 8: 66, 9: 57,
    15: 107, 16: 105, 17: 102, 35: 120, 53: 139,
}


def _build_base_mol(positions, atomic_nums):
    """Build an RDKit RWMol with atoms + 3D conformer, no bonds."""
    mol = Chem.RWMol()
    conf = Chem.Conformer(len(atomic_nums))
    for i, z in enumerate(atomic_nums):
        atom = Chem.Atom(int(z))
        atom.SetNoImplicit(True)
        mol.AddAtom(atom)
        conf.SetAtomPosition(i, positions[i].tolist())
    mol.AddConformer(conf, assignId=True)
    return mol


def _infer_bonds_hueckel(mol):
    """Bond perception via RDKit Hueckel method.

    Sets `_perception_ok` on the molecule. A DetermineBonds failure leaves a
    bond-free graph that still SANITISES cleanly (two carbons become
    [C-4].[C-4]), so without this flag a failed reconstruction counts as a valid
    molecule. EDM has no equivalent case because it assigns bonds from a
    geometric lookup table that cannot fail.
    """
    ok = True
    try:
        rdDetermineBonds.DetermineBonds(
            mol, useHueckel=True, allowChargedFragments=True)
    except Exception:
        ok = False
    mol.SetBoolProp("_perception_ok", ok)
    return mol


def _infer_bonds_connectivity(mol):
    """Bond perception via connectivity + optional bond orders.

    Connectivity is the step that must succeed; bond-order assignment failing
    afterwards leaves a connected single-bond graph, which is a degraded but
    real perception, so it does not clear the flag.
    """
    connectivity_ok = True
    try:
        rdDetermineBonds.DetermineConnectivity(
            mol, useHueckel=False, covFactor=1.25, useVdw=True)
    except Exception:
        connectivity_ok = False
    bond_orders_ok = connectivity_ok
    if connectivity_ok:
        try:
            rdDetermineBonds.DetermineBondOrders(mol)
        except Exception:
            bond_orders_ok = False
    # Connectivity validity accepts the connected single-bond
    # fallback when only bond-order assignment fails. Full-order MiDi/MMFF
    # below checks both flags and never mislabels that fallback as full-order.
    mol.SetBoolProp("_perception_ok", connectivity_ok)
    mol.SetBoolProp("_connectivity_ok", connectivity_ok)
    mol.SetBoolProp("_bond_orders_ok", bond_orders_ok)
    return mol


def _infer_bonds_geom_table(mol, positions, atomic_nums):
    """Geometry-based bond assignment (covalent radii thresholds)."""
    n = len(atomic_nums)
    for i in range(n):
        for j in range(i + 1, n):
            d_pm = np.linalg.norm(positions[i] - positions[j]) * 100  # A->pm
            r_sum = COVALENT_RADII_PM.get(atomic_nums[i], 100) + \
                    COVALENT_RADII_PM.get(atomic_nums[j], 100)
            if d_pm < r_sum * 1.25:
                mol.AddBond(i, j, Chem.BondType.SINGLE)
    return mol


def _sanitize(mol):
    """Try strict sanitization; return (sanitized_mol, strict_ok, relaxed_ok)."""
    # A molecule whose bond perception FAILED cannot be strictly valid: the
    # bond-free graph left behind sanitises cleanly, so sanitisation alone
    # would score a failed reconstruction as a valid molecule.
    perceived = True
    try:
        if mol.HasProp("_perception_ok"):
            perceived = bool(mol.GetBoolProp("_perception_ok"))
    except Exception:
        perceived = True
    if not perceived:
        return mol, False, False
    # Strict: full sanitization including kekulize, aromaticity, etc.
    strict_ok = False
    try:
        mol_s = Chem.RWMol(mol)
        err = Chem.SanitizeMol(mol_s, catchErrors=True)
        if err == Chem.SanitizeFlags.SANITIZE_NONE:
            strict_ok = True
            return mol_s, perceived, perceived
    except Exception:
        pass
    # Relaxed retry — only used for SMILES extraction, NOT counted as valid
    try:
        mol2 = Chem.RWMol(mol)
        ops = (Chem.SanitizeFlags.SANITIZE_ALL ^
               Chem.SanitizeFlags.SANITIZE_KEKULIZE ^
               Chem.SanitizeFlags.SANITIZE_SETAROMATICITY ^
               Chem.SanitizeFlags.SANITIZE_SYMMRINGS ^
               Chem.SanitizeFlags.SANITIZE_FINDRADICALS)
        err = Chem.SanitizeMol(mol2, ops, catchErrors=True)
        if err != Chem.SanitizeFlags.SANITIZE_NONE:
            return mol2, False, False
        try:
            Chem.SetAromaticity(mol2)
        except Exception:
            pass
        return mol2, False, True
    except Exception:
        return mol, False, False


def _get_smiles(mol):
    """Extract canonical SMILES from largest fragment."""
    try:
        frags = rdmolops.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        if not frags:
            return None
        largest = max(frags, key=lambda m: m.GetNumAtoms())
        return Chem.MolToSmiles(largest, isomericSmiles=True, canonical=True)
    except Exception:
        return None


def _get_mmff_energy(mol):
    """MMFF94 energy per atom and strain per atom."""
    try:
        n = mol.GetNumAtoms()
        if n == 0:
            return None, None
        props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
        if props is None:
            return None, None
        ff = AllChem.MMFFGetMoleculeForceField(mol, props)
        if ff is None:
            return None, None
        e0 = ff.CalcEnergy()

        # Optimized energy for strain.
        # MMFFOptimizeMolecule returns 0 on convergence and 1 when it hits
        # maxIters. An unconverged relaxation leaves e_opt above the true
        # minimum and therefore UNDERSTATES strain, so keep iterating instead of
        # accepting whatever the first pass produced.
        mol_opt = Chem.RWMol(mol)
        try:
            for _ in range(4):
                rc = AllChem.MMFFOptimizeMolecule(mol_opt, maxIters=500,
                                                  mmffVariant="MMFF94")
                if rc == 0:
                    break
            props_opt = AllChem.MMFFGetMoleculeProperties(mol_opt,
                                                          mmffVariant="MMFF94")
            ff_opt = AllChem.MMFFGetMoleculeForceField(mol_opt, props_opt)
            e_opt = ff_opt.CalcEnergy() if ff_opt else e0
        except Exception:
            e_opt = e0

        return e0 / n, max(0, (e0 - e_opt)) / n
    except Exception:
        return None, None


def _atom_stability(mol, scheme="hueckel"):
    """Check per-atom stability. Returns (n_stable, n_total)."""
    n_stable = 0
    n_total = mol.GetNumAtoms()
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        allowed = ALLOWED_VALENCE.get(z, ())
        if not allowed:
            continue
        val_sum = sum(b.GetBondTypeAsDouble() for b in atom.GetBonds())
        if any(abs(val_sum - v) < 1e-3 for v in allowed):
            n_stable += 1
    return n_stable, n_total


# ========================= Distributional metrics =======================

def _all_interatomic_distances(positions_list):
    """Collect all pairwise distances (A) across a list of molecules."""
    dists = []
    for pos in positions_list:
        n = len(pos)
        if n < 2:
            continue
        for i in range(n):
            for j in range(i + 1, n):
                dists.append(np.linalg.norm(pos[i] - pos[j]))
    return np.array(dists)


def js_divergence(dists_a, dists_b, n_bins=200, range_max=5.0):
    """Jensen-Shannon divergence of interatomic distance distributions."""
    bins = np.linspace(0, range_max, n_bins + 1)
    ha, _ = np.histogram(dists_a, bins=bins, density=False)
    hb, _ = np.histogram(dists_b, bins=bins, density=False)
    eps = 1e-10
    pa = ha / (ha.sum() + eps) + eps
    pb = hb / (hb.sum() + eps) + eps
    m = 0.5 * (pa + pb)
    jsd = 0.5 * np.sum(pa * np.log(pa / m)) + 0.5 * np.sum(pb * np.log(pb / m))
    return float(jsd)


def w1_distance(dists_a, dists_b):
    """Wasserstein-1 distance of interatomic distance distributions."""
    if HAS_SCIPY:
        return float(wasserstein_distance(dists_a, dists_b))
    return float("nan")


# ======================= Per-model evaluation ===========================

def evaluate_samples(samples, vocab, scheme="hueckel", ref_dists=None,
                     train_smiles=None, label="model", midi_ref=None):
    """Compute all metrics for a set of generated samples.

    Args:
        samples: dict with x (B,N,3), atom_types (B,N), n_atoms (B,),
                 mask (B,N), h_probs (B,N,K)
        vocab: AtomVocab
        scheme: bond perception scheme
        ref_dists: reference interatomic distances for JSD/W1
        train_smiles: set of training SMILES for novelty
        label: name for printing

    Returns:
        dict of metrics
    """
    if not HAS_RDKIT:
        return {"error": "rdkit not available"}

    x = samples["x"].numpy()
    atom_types = samples["atom_types"].numpy()
    n_atoms_arr = samples["n_atoms"].numpy()
    B = len(n_atoms_arr)

    total_stable_atoms = 0
    total_atoms = 0
    n_stable_mols = 0
    n_valid_strict = 0
    n_valid_relaxed = 0
    smiles_list = []
    energies = []
    strains = []
    gen_positions = []
    from hifm_metrics.midi_metrics import (
        accumulate as _midi_acc,
        empty_stats as _midi_empty,
    )
    midi_gen = _midi_empty()
    midi_graph_failures = 0
    connectivity_failures = 0
    bond_order_failures = 0
    n_connectivity_strict_valid = 0

    for i in range(B):
        na = int(n_atoms_arr[i])
        pos = x[i, :na]
        z_arr = atom_types[i, :na].astype(int)
        gen_positions.append(pos)

        # MiDi and MMFF have their own full-order connectivity protocol. They
        # must not inherit EDM's deliberately all-single validity graph (or a
        # different scheme selected only for a stability sensitivity check).
        connectivity_mol = _infer_bonds_connectivity(
            Chem.RWMol(_build_base_mol(pos, z_arr)))
        connectivity_ok = connectivity_mol.GetBoolProp("_connectivity_ok")
        bond_orders_ok = connectivity_mol.GetBoolProp("_bond_orders_ok")
        connectivity_failures += int(not connectivity_ok)
        bond_order_failures += int(connectivity_ok and not bond_orders_ok)
        full_order_mol = Chem.RWMol(connectivity_mol)
        if not (connectivity_ok and bond_orders_ok):
            midi_graph_failures += 1
            # DetermineConnectivity may have mutated the molecule before
            # raising.  Make the declared failure representation literal and
            # preserve the false flag so MMFF cannot accept it.
            full_order_mol = Chem.RWMol(_build_base_mol(pos, z_arr))
            full_order_mol.SetBoolProp("_perception_ok", False)
        # Complete-population MiDi rule: even a perception failure contributes
        # its atoms and an empty bond graph instead of disappearing.
        _midi_acc(full_order_mol, midi_gen)
        mmff_mol, connectivity_strict_ok, _ = _sanitize(
            Chem.RWMol(full_order_mol))
        if connectivity_strict_ok:
            n_connectivity_strict_valid += 1
            e, s = _get_mmff_energy(mmff_mol)
            if e is not None:
                energies.append(e)
                strains.append(s)

        edm_smi = None
        if scheme == "edm_table":
            # EDM GEOM deliberately uses DIFFERENT bond orders for its two
            # metrics: full orders for stability, but all-single bonds for
            # validity/SMILES. Never compute both from one RDKit molecule.
            ns, nt = _edm_stability_counts(pos, z_arr)
            mol = _edm_build_validity_molecule(pos, z_arr)
            strict_ok, edm_smi = _edm_validity_and_smiles(mol)
            relaxed_ok = False  # no such metric exists in the EDM protocol
        else:
            mol = _build_base_mol(pos, z_arr)
            if scheme == "hueckel":
                mol = _infer_bonds_hueckel(Chem.RWMol(mol))
            elif scheme == "connectivity":
                mol = Chem.RWMol(connectivity_mol)
            elif scheme == "geom_table":
                mol = _infer_bonds_geom_table(Chem.RWMol(mol), pos, z_arr)
            else:
                raise ValueError(f"unknown bond-perception scheme: {scheme}")
            ns, nt = _atom_stability(mol, scheme)
            mol, strict_ok, relaxed_ok = _sanitize(mol)

        total_stable_atoms += ns
        total_atoms += nt
        if ns == nt and nt > 0:
            n_stable_mols += 1

        if strict_ok:
            n_valid_strict += 1
        if relaxed_ok:
            n_valid_relaxed += 1
        accepted_for_smiles = strict_ok if scheme == "edm_table" else relaxed_ok
        if accepted_for_smiles:
            smi = edm_smi if scheme == "edm_table" else _get_smiles(mol)
            if smi:
                smiles_list.append(smi)

    # Aggregate
    atom_stab = total_stable_atoms / max(total_atoms, 1)
    mol_stab = n_stable_mols / max(B, 1)
    validity_strict = n_valid_strict / max(B, 1)
    validity_relaxed = (None if scheme == "edm_table"
                        else n_valid_relaxed / max(B, 1))
    unique_smiles = set(smiles_list)
    uniqueness = len(unique_smiles) / max(len(smiles_list), 1)
    finite_energies = [e for e in energies if np.isfinite(e) and abs(e) < 1e6]
    finite_strains = [s for s in strains if np.isfinite(s) and abs(s) < 1e6]

    if train_smiles is not None:
        novel = {s for s in unique_smiles if s not in train_smiles}
        novelty = len(novel) / max(len(unique_smiles), 1)
    else:
        novelty = float("nan")

    metrics = {
        "label": label,
        "scheme": scheme,          # bond perception actually used, for the record
        "n_samples": B,
        "atom_stability": round(atom_stab, 4),
        "mol_stability": round(mol_stab, 4),
        "validity_strict": round(validity_strict, 4),
        "validity_relaxed": (None if validity_relaxed is None
                             else round(validity_relaxed, 4)),
        "uniqueness": round(uniqueness, 4),
        "valid_and_unique": round(len(unique_smiles) / max(B, 1), 4),
        "novelty": round(novelty, 4),
        "n_valid_strict": n_valid_strict,
        "n_valid_relaxed": n_valid_relaxed,
        "n_unique_smiles": len(unique_smiles),
        # MMFF is always evaluated on the named full-bond-order connectivity
        # graph, independently of the graph used by the requested validity
        # scheme.  This is especially important for edm_table, whose validity
        # graph deliberately forces every inferred edge to a single bond.
        "energy_strain_conditioning": "connectivity_strict_valid_only",
        "n_connectivity_strict_valid": n_connectivity_strict_valid,
        "n_energy_evaluated": len(energies),
        "n_strain_evaluated": len(strains),
        "energy_coverage_all": round(len(energies) / max(B, 1), 4),
        "strain_coverage_all": round(len(strains) / max(B, 1), 4),
        "energy_coverage_connectivity_valid": round(
            len(energies) / max(n_connectivity_strict_valid, 1), 4),
        "strain_coverage_connectivity_valid": round(
            len(strains) / max(n_connectivity_strict_valid, 1), 4),
        "energy_per_atom_mean": round(float(np.mean(finite_energies)), 3) if finite_energies else None,
        "energy_per_atom_median": round(float(np.median(finite_energies)), 3) if finite_energies else None,
        "energy_per_atom_outliers": int(len(energies) - len(finite_energies)),
        "strain_per_atom_mean": round(float(np.mean(finite_strains)), 3) if finite_strains else None,
        "strain_per_atom_median": round(float(np.median(finite_strains)), 3) if finite_strains else None,
        "strain_per_atom_outliers": int(len(strains) - len(finite_strains)),
    }

    # Distributional metrics
    gen_dists = _all_interatomic_distances(gen_positions)
    if ref_dists is not None and len(gen_dists) > 0:
        # jsd_interatomic uses a 5 A window (a local-geometry
        # metric). For ~40-atom molecules that discards most pairs, and W1 below
        # is computed on the FULL range -- so the two are not describing the same
        # support. Record the wide-window JSD and the discarded fraction too, so
        # the choice is visible in the results rather than implicit.
        metrics["jsd_interatomic"] = round(js_divergence(gen_dists, ref_dists), 6)
        metrics["jsd_interatomic_range_max"] = 5.0
        wide = max(float(np.max(gen_dists)), float(np.max(ref_dists)))
        metrics["jsd_interatomic_full"] = round(
            js_divergence(gen_dists, ref_dists, n_bins=200, range_max=wide), 6)
        metrics["jsd_full_range_max"] = round(wide, 3)
        metrics["frac_pairs_beyond_5A_gen"] = round(
            float(np.mean(gen_dists > 5.0)), 4)
        metrics["frac_pairs_beyond_5A_ref"] = round(
            float(np.mean(ref_dists > 5.0)), 4)
        metrics["w1_interatomic"] = round(w1_distance(gen_dists, ref_dists), 4)

    # MiDi-style geometry metrics
    if midi_ref is not None:
        from hifm_metrics.midi_metrics import compute_midi_w1
        metrics.update(compute_midi_w1(midi_gen, midi_ref))
        n_reference_input = int(midi_ref.get(
            "n_input_mols", midi_ref["n_mols"]))
        complete_population = (
            int(midi_gen["n_mols"]) == B
            and int(midi_ref["n_mols"]) == n_reference_input)
        metrics["midi_protocol"] = {
            "name": "geom_connectivity_vs_stored_A_all_molecules_v1",
            "reporting_status": (
                "validated_for_primary_table" if complete_population else
                "incomplete_population_not_primary"),
            "generated_conditioning": "all_generated_molecules",
            "generated_graph_source": (
                "coordinate_inferred_connectivity_full_order"),
            "generated_graph_failures": midi_graph_failures,
            "generated_connectivity_failures": connectivity_failures,
            "generated_bond_order_failures": bond_order_failures,
            "graph_failure_policy": "include_as_empty_bond_graph",
            "reference_conditioning": "all_reference_molecules",
            "reference_adjacency_source": "stored_dataset_A",
            "n_generated_input": B,
            "n_generated_included": int(midi_gen["n_mols"]),
            "generated_coverage": float(midi_gen["n_mols"]) / max(B, 1),
            "n_reference_included": int(midi_ref["n_mols"]),
            "n_reference_input": n_reference_input,
            "reference_coverage": float(midi_ref["n_mols"]) / max(
                1, n_reference_input),
        }

    return metrics


# ========================== Model loading ================================

def load_model(checkpoint_path, device, weights="auto"):
    """Load a trained FlowModel from a checkpoint.

    Prefers EMA weights (ema_state_dict) when available.
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt["config"]
    scaling_factor = ckpt.get("scaling_factor", 1.0)

    model = FlowModel.from_config(config).to(device)
    model.report_model_protocol()

    selected = load_selected_weights(model, ckpt, weights)
    print(f"  (loaded {selected['selected'].upper()} weights)")
    model.eval()
    return model, config, scaling_factor, ckpt.get("epoch", -1)


def generate_samples(model, n_samples, n_times, scaling_factor, device,
                     vocab, solver="euler", batch_size=100, seed=42,
                     n_atoms_min=38, n_atoms_max=48, n_atoms_pool=None):
    """Generate molecules from a model.

    `n_atoms_pool` (array of reference molecule sizes) makes generated sizes
    follow the REFERENCE size distribution. Without it the sizes are uniform on
    [n_atoms_min, n_atoms_max], which makes the distributional metrics compare
    two differently-sized populations and is only kept for backwards
    compatibility.

    Sizes are drawn from the torch RNG, which `torch.manual_seed(seed)` resets
    here, so two models evaluated with the same seed see identical size lists
    and identical initial noise -- the comparison stays exactly paired.
    """
    torch.manual_seed(seed)
    pool = None
    if n_atoms_pool is not None and len(n_atoms_pool) > 0:
        pool = torch.as_tensor(np.asarray(n_atoms_pool), dtype=torch.long)
    all_results = {"x": [], "atom_types": [], "n_atoms": [], "mask": [],
                   "h_probs": []}
    n_remaining = n_samples
    while n_remaining > 0:
        bs = min(batch_size, n_remaining)
        if pool is not None:
            sel = torch.randint(0, len(pool), (bs,))
            n_atoms_list = pool[sel].tolist()
        else:
            n_atoms_list = torch.randint(n_atoms_min, n_atoms_max + 1, (bs,)).tolist()
        result = generate_batch(
            model, n_atoms_list, n_times, scaling_factor, device,
            solver=solver, vocab=vocab)
        for k in all_results:
            all_results[k].append(result[k])
        n_remaining -= bs

    # Pad & concatenate
    max_N = max(r.shape[1] for r in all_results["x"])
    for i in range(len(all_results["x"])):
        x = all_results["x"][i]
        if x.shape[1] < max_N:
            pad = max_N - x.shape[1]
            all_results["x"][i] = torch.nn.functional.pad(x, (0, 0, 0, pad))
            all_results["atom_types"][i] = torch.nn.functional.pad(
                all_results["atom_types"][i], (0, pad))
            all_results["mask"][i] = torch.nn.functional.pad(
                all_results["mask"][i], (0, pad), value=True)
            all_results["h_probs"][i] = torch.nn.functional.pad(
                all_results["h_probs"][i], (0, 0, 0, pad))

    return {k: torch.cat(v, dim=0) for k, v in all_results.items()}


# ========================= Reference distances ===========================

def _c_col0(c_raw, n_atoms):
    """Atom-type column of one molecule's raw `c` array.

    `c` is stored as (n_atoms, F) with the ATOM TYPE IN COLUMN 0; when F > 1 the
    remaining columns are other per-atom features. Same convention as
    flow_matching.py (`c[:, :, 0]`).

    An argmax over the feature axis is NOT the atom type: column 0 holds the
    largest value for every atom, so argmax returns 0 everywhere and decodes to
    carbon, silently turning the whole reference set into carbon skeletons.
    """
    c = np.asarray(c_raw)
    col = c.reshape(n_atoms, -1)[:, 0] if c.ndim >= 2 else c.reshape(-1)[:n_atoms]
    return np.ascontiguousarray(col).astype(np.int64)


def _decide_c_convention(cols, vocab):
    """Does column 0 store atomic numbers or contiguous type indices?

    Decided ONCE over the whole reference sample, never per molecule.
    AtomVocab.encode() auto-detects with `c.max() < num_types`, which is unsafe
    on a single molecule: N=7, O=8 and F=9 all sit below num_types=10, so an
    ordinary H/C/N/O/F drug molecule looks like indices and would decode to
    S/Cl/Br/I. Pooling every molecule first removes the ambiguity, because a
    2000-molecule GEOM sample reliably contains at least one P/S/Cl/Br/I.
    """
    vals = set(np.unique(np.concatenate(cols)).tolist())
    znums = set(vocab.atomic_numbers)
    if max(vals) >= vocab.num_types:
        return "atomic"        # out of index range, must be atomic numbers
    if 0 in vals:
        return "index"         # 0 is not a valid atomic number
    if not vals.issubset(znums):
        return "index"         # contains a value no atom in the vocab has
    # Every value is a valid atomic number AND a valid index, with no 0 present.
    # Index 0 is carbon, so a genuine index encoding would essentially always
    # contain 0; its absence means these are atomic numbers.
    return "atomic"


def _decode_col0(col0, convention, vocab):
    """Column-0 values -> atomic numbers, under a pre-decided convention.

    Deliberately does NOT route through vocab.encode(): that re-applies the same
    per-tensor `max() < num_types` heuristic this function exists to avoid.
    """
    if convention == "atomic":
        return np.asarray(col0).astype(int)      # already atomic numbers
    return vocab.decode(torch.as_tensor(col0)).numpy().astype(int)


def compute_reference_distances(data_path, max_mols=2000, scheme="connectivity",
                                data_fraction=1.0, subset_seed=0,
                                held_out=False, seed=0,
                                split_file=None, split_name=None):
    """Reference interatomic distances, size distribution, SMILES + MiDi stats.

    With `split_file`, the reference is drawn from a named MOLECULE-level split
    (`test` for held-out references, `train` for novelty), so no conformer of a
    training molecule can appear in the held-out reference.

    The legacy path (`held_out=True` with data_fraction < 1) inverts the
    conformer-level row subset instead, which holds out CONFORMERS, not
    molecules -- weaker, and kept only for reading old runs.

    Returns a dict so callers can pick what they need without positional churn.
    """
    from .dataset import Molecule
    from hifm_metrics.midi_metrics import (
        accumulate as _midi_acc,
        empty_stats as _midi_empty,
        mol_from_dense_adjacency as _build_mol_from_adjacency,
    )
    vocab = AtomVocab()
    invert = bool(held_out and data_fraction < 1.0 and split_file is None)
    ds = Molecule(data_path, load_hessian=False,
                  data_fraction=1.0 if split_file else data_fraction,
                  subset_seed=subset_seed, invert_subset=invert,
                  allowed_atomic_numbers=vocab.atomic_numbers,
                  split_file=split_file, split_name=split_name)
    n = min(len(ds), max_mols)
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(ds), n, replace=False)
    # Pass 1: read coordinates and the atom-type column, so the storage
    # convention can be decided over the WHOLE sample rather than per molecule.
    positions_list, n_atoms_list, cols, adjacency_list = [], [], [], []
    for idx in indices:
        rec = ds[int(idx)]
        x = rec[0].numpy()
        positions_list.append(x)
        n_atoms_list.append(x.shape[0])
        cols.append(_c_col0(rec[1].numpy(), x.shape[0]))
        adjacency_list.append(rec[2].numpy())
    convention = _decide_c_convention(cols, vocab)
    print(f"  atom-type column 0 interpreted as: {convention}")

    # Pass 2: build molecules with the settled convention.
    smiles = set()
    midi_ref = _midi_empty()
    n_sanitize_fail = 0
    ref_stable_atoms = 0
    ref_total_atoms = 0
    ref_stable_molecules = 0
    for x, col0, adjacency in zip(positions_list, cols, adjacency_list):
        z = _decode_col0(col0, convention, vocab)
        # MiDi's reference graph is part of the dataset.  Accumulate it for
        # every reference molecule before any scheme-specific sanitization;
        # re-perceiving reference bonds from coordinates changes the target.
        midi_mol = _build_mol_from_adjacency(x, z, adjacency)
        _midi_acc(midi_mol, midi_ref)
        edm_smi = None
        if scheme == "edm_table":
            ns, nt = _edm_stability_counts(x, z)
            ref_stable_atoms += ns
            ref_total_atoms += nt
            ref_stable_molecules += int(ns == nt and nt > 0)
            mol = _edm_build_validity_molecule(x, z)
            accepted, edm_smi = _edm_validity_and_smiles(mol)
        else:
            mol = _build_base_mol(x, z)
            if scheme == "hueckel":
                mol = _infer_bonds_hueckel(Chem.RWMol(mol))
            elif scheme == "connectivity":
                mol = _infer_bonds_connectivity(Chem.RWMol(mol))
            elif scheme == "geom_table":
                mol = _infer_bonds_geom_table(Chem.RWMol(mol), x, z)
            else:
                raise ValueError(f"unknown bond-perception scheme: {scheme}")
            mol, _strict_ok, accepted = _sanitize(mol)
        if accepted:
            smi = edm_smi if scheme == "edm_table" else _get_smiles(mol)
            if smi:
                smiles.add(smi)
        else:
            n_sanitize_fail += 1
    for v in ds.h5files.values():
        try:
            v.close()
        except Exception:
            pass
    midi_ref["n_input_mols"] = len(positions_list)
    return {
        "dists": _all_interatomic_distances(positions_list),
        "midi": midi_ref,
        "n_atoms": np.asarray(n_atoms_list, dtype=int),
        "smiles": smiles,
        "n_mols": len(positions_list),
        "n_sanitize_fail": n_sanitize_fail,
        "atom_stability": (ref_stable_atoms / max(ref_total_atoms, 1)
                           if scheme == "edm_table" else None),
        "molecule_stability": (
            ref_stable_molecules / max(len(positions_list), 1)
            if scheme == "edm_table" else None),
        "validity": ((len(positions_list) - n_sanitize_fail)
                     / max(len(positions_list), 1)),
        # True whenever the reference shares nothing with training: either the
        # legacy inverted row subset, or a molecule-level split that is not the
        # training split itself.
        "held_out": bool(invert or (split_file is not None
                                    and split_name is not None
                                    and not split_name.startswith("train"))),
        "split_name": split_name,
        "c_convention": convention,
    }


# ============================= Main ======================================

def _bool(s):
    """Accept true/false strings so shell scripts can pass --flag "${VAR}"."""
    if isinstance(s, bool):
        return s
    return str(s).strip().lower() in ("1", "true", "yes", "y", "t")


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate OT-FM vs HI-FM")
    p.add_argument("--weights", choices=["auto", "raw", "ema"], default="auto",
                   help="Explicit checkpoint weights; auto uses EMA weights when present, else raw")
    p.add_argument("--ot-checkpoint", type=str, default=None, dest="ot_ckpt",
                   help="OT baseline checkpoint")
    p.add_argument("--hifm-checkpoint", type=str, default=None, dest="hifm_ckpt",
                   help="HI-FM (flow_homo) checkpoint")
    p.add_argument("--ot-samples", type=str, default=None, dest="ot_samples",
                   help="Score an existing samples_ot.pt without regeneration")
    p.add_argument("--hifm-samples", type=str, default=None,
                   dest="hifm_samples",
                   help="Score an existing samples_hifm.pt without regeneration")
    p.add_argument("--n-samples", type=int, default=1000, dest="n_samples")
    p.add_argument("--n-times", type=int, default=100, dest="n_times",
                   help="Integration grid points; Euler/Heun use n_times-1 "
                        "intervals")
    p.add_argument("--batch-size", type=int, default=100, dest="batch_size")
    p.add_argument("--solver", type=str, default="euler",
                   choices=["euler", "heun", "dopri5", "rk4", "midpoint"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scheme", type=str, default="edm_table",
                   choices=["edm_table", "hueckel", "connectivity", "geom_table"],
                   help="Bond perception scheme; edm_table is the pinned "
                        "original EDM GEOM protocol")
    p.add_argument("--data-path", type=str, dest="data_path",
                   required=True,
                   help="Directory of GEOM HDF5 shards (reference distributions)")
    p.add_argument("--output-dir", type=str, default="results/geomdrugs",
                   dest="output_dir")
    p.add_argument("--overwrite-output", action="store_true",
                   dest="overwrite_output",
                   help="Allow replacing metrics.json in a non-fresh output dir")
    p.add_argument(
        "--artifact-purpose", default="diagnostic",
        choices=["diagnostic", "smoke", "publication"],
        dest="artifact_purpose",
        help="Declare how this result may be used. Primary report builders "
             "accept only 'publication'.")
    p.add_argument("--n-atoms-min", type=int, default=38, dest="n_atoms_min")
    p.add_argument("--n-atoms-max", type=int, default=48, dest="n_atoms_max")
    p.add_argument("--ref-mols", type=int, default=2000, dest="ref_mols",
                   help="Reference molecules for JSD/W1/MiDi")
    p.add_argument("--novelty-mols", type=int, default=10000,
                   dest="novelty_mols",
                   help="Training molecules to hash into SMILES for novelty")
    p.add_argument("--split-file", type=str, default=None, dest="split_file",
                   help="Molecule-level split from tools/make_geom_split.py. "
                        "The reference is drawn from --ref-split-name and "
                        "novelty from --split-name, so a held-out reference "
                        "shares no MOLECULE with training. Preferred over "
                        "--data-fraction/--ref-held-out.")
    p.add_argument("--split-name", type=str, default="train", dest="split_name",
                   help="Split the evaluated models were TRAINED on "
                        "(train | train_frac10 | ...); used for novelty")
    p.add_argument("--ref-split-name", type=str, default="test",
                   dest="ref_split_name",
                   help="Split the reference distribution is drawn from")
    p.add_argument("--data-fraction", type=float, default=1.0,
                   dest="data_fraction",
                   help="LEGACY conformer-level path. Data fraction the "
                        "evaluated models were TRAINED on; with "
                        "--ref-held-out true this selects the complement, "
                        "which holds out CONFORMERS, not molecules.")
    p.add_argument("--subset-seed", type=int, default=0, dest="subset_seed",
                   help="Must match the training run's --subset-seed")
    p.add_argument("--ref-held-out", type=_bool, default=True,
                   dest="ref_held_out",
                   help="Draw the reference from rows training did NOT see")
    p.add_argument("--match-ref-sizes", type=_bool, default=True,
                   dest="match_ref_sizes",
                   help="Sample generated n_atoms from the reference size "
                        "distribution instead of uniform [min,max]")
    return p.parse_args()


def _print_comparison(ot_m, hifm_m):
    """Print side-by-side comparison table."""
    keys = ["atom_stability", "mol_stability", "validity_strict", "validity_relaxed",
            "uniqueness", "novelty", "energy_per_atom_mean", "strain_per_atom_mean",
            "jsd_interatomic", "w1_interatomic",
            "BondLengthsW1", "BondAnglesW1", "ValencyW1"]
    header = f"{'Metric':<28} {'OT-FM':>12} {'HI-FM':>12} {'Delta':>10}"
    print("\n" + "=" * 65)
    print(header)
    print("-" * 65)
    for k in keys:
        ov = ot_m.get(k)
        hv = hifm_m.get(k)
        if ov is None and hv is None:
            continue
        ov_s = f"{ov:.4f}" if isinstance(ov, (int, float)) and ov == ov else "N/A"
        hv_s = f"{hv:.4f}" if isinstance(hv, (int, float)) and hv == hv else "N/A"
        if isinstance(ov, (int, float)) and isinstance(hv, (int, float)) \
                and ov == ov and hv == hv:
            delta = hv - ov
            d_s = f"{'+' if delta >= 0 else ''}{delta:.4f}"
        else:
            d_s = ""
        print(f"  {k:<26} {ov_s:>12} {hv_s:>12} {d_s:>10}")
    print("=" * 65)
    print(f"  {'n_valid_strict':<26} {ot_m.get('n_valid_strict',''):>12} "
          f"{hifm_m.get('n_valid_strict',''):>12}")
    print(f"  {'n_unique_smiles':<26} {ot_m.get('n_unique_smiles',''):>12} "
          f"{hifm_m.get('n_unique_smiles',''):>12}")
    print()


def main():
    args = parse_args()
    for label, checkpoint, samples_path in (
        ("ot", args.ot_ckpt, args.ot_samples),
        ("hifm", args.hifm_ckpt, args.hifm_samples),
    ):
        if checkpoint and samples_path:
            raise ValueError(
                f"{label}: pass a checkpoint or saved samples, not both")
    if not any((args.ot_ckpt, args.hifm_ckpt,
                args.ot_samples, args.hifm_samples)):
        raise ValueError("provide at least one checkpoint or saved-samples path")
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = AtomVocab()
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "metrics.json")
    if os.path.exists(out_path) and not args.overwrite_output:
        raise FileExistsError(
            f"refusing to overwrite existing result: {out_path}; use a fresh "
            "--output-dir or pass --overwrite-output explicitly")

    print(f"Device: {device}")
    print(f"Bond perception: {args.scheme}")
    print(f"Samples per model: {args.n_samples}")
    print(f"ODE solver: {args.solver}, grid points: {args.n_times}, "
          f"intervals: {args.n_times - 1}")

    # ── Reference distances ──
    print("\nComputing reference interatomic distances ...")
    ref = compute_reference_distances(
        args.data_path, max_mols=args.ref_mols, scheme=args.scheme,
        data_fraction=args.data_fraction, subset_seed=args.subset_seed,
        held_out=args.ref_held_out, seed=args.seed,
        split_file=args.split_file,
        split_name=args.ref_split_name if args.split_file else None)
    ref_dists, midi_ref = ref["dists"], ref["midi"]
    split_name = ("HELD-OUT molecules (%s)" % ref["split_name"]
                  if (ref["held_out"] and ref["split_name"])
                  else "HELD-OUT (rows training never saw)") if ref["held_out"] \
        else "training split"
    print(f"  {ref['n_mols']} molecules from the {split_name}")
    print(f"  {len(ref_dists)} pairwise distances")
    print(f"  {len(ref['smiles'])} unique reference SMILES (for novelty)")
    print(f"  {ref['n_sanitize_fail']} reference molecules failed sanitisation")
    if args.scheme == "edm_table":
        print(f"  EDM reference atom stability:     "
              f"{ref['atom_stability']:.4f}")
        print(f"  EDM reference molecule stability: "
              f"{ref['molecule_stability']:.4f}")
        print(f"  EDM single-only validity:          {ref['validity']:.4f}")
    if not ref["held_out"] and args.ref_held_out:
        print("  WARNING: --ref-held-out requested but data_fraction >= 1.0, "
              "so nothing is held out; reference IS the training set.")
    # Novelty is "not seen during TRAINING", so it must be scored against the
    # training rows -- not against the held-out reference we just built.
    if ref["held_out"]:
        print(f"\nCollecting training SMILES for novelty "
              f"({args.novelty_mols} molecules) ...")
        train_ref = compute_reference_distances(
            args.data_path, max_mols=args.novelty_mols, scheme=args.scheme,
            data_fraction=args.data_fraction, subset_seed=args.subset_seed,
            held_out=False, seed=args.seed,
            split_file=args.split_file,
            split_name=args.split_name if args.split_file else None)
        train_smiles = train_ref["smiles"]
        print(f"  {len(train_smiles)} unique training SMILES from "
              f"{train_ref['n_mols']} molecules")
        print("  NOTE: this is a sample of the training set, so novelty is an "
              "upper bound.")
    else:
        # Reference IS the training split; reuse it rather than reading twice.
        train_smiles = ref["smiles"]

    n_atoms_pool = ref["n_atoms"] if args.match_ref_sizes else None
    if n_atoms_pool is not None:
        print(f"  generated sizes will follow the reference distribution "
              f"(min {n_atoms_pool.min()}, median "
              f"{int(np.median(n_atoms_pool))}, max {n_atoms_pool.max()})")
    else:
        print(f"  generated sizes uniform on "
              f"[{args.n_atoms_min}, {args.n_atoms_max}]")

    all_metrics = {"_config": {
        "artifact_status": "complete",
        "artifact_purpose": args.artifact_purpose,
        "evaluator_sha256": _sha256(__file__),
        "scheme": args.scheme,
        "solver": args.solver,
        "n_times": args.n_times,
        "integration_intervals": args.n_times - 1,
        "nfe_per_generated_batch": (
            args.n_times - 1 if args.solver == "euler"
            else 2 * (args.n_times - 1) if args.solver == "heun"
            else None),
        "n_samples": args.n_samples,
        "eval_seed": args.seed,
        "data_path": args.data_path,
        "data_path_resolved": os.path.abspath(args.data_path),
        "data_fraction": args.data_fraction,
        "subset_seed": args.subset_seed,
        "ref_held_out": bool(ref["held_out"]),
        "ref_mols": int(ref["n_mols"]),
        "ref_atom_stability": ref["atom_stability"],
        "ref_molecule_stability": ref["molecule_stability"],
        "ref_validity": ref["validity"],
        # Which partition this was measured against. Without these three the
        # JSON cannot be told apart from a conformer-level or no-split run,
        # and the whole point of the molecule-level split is that the
        # reference is genuinely unseen.
        "split_file": args.split_file,
        "split_file_sha256": (_sha256(args.split_file)
                              if args.split_file else None),
        "train_split_name": args.split_name if args.split_file else None,
        "ref_split_name": args.ref_split_name if args.split_file else None,
        "c_convention": ref["c_convention"],
        "match_ref_sizes": bool(args.match_ref_sizes),
        "n_atoms_min": args.n_atoms_min,
        "n_atoms_max": args.n_atoms_max,
        "ot_checkpoint": args.ot_ckpt,
        "hifm_checkpoint": args.hifm_ckpt,
        "ot_samples": args.ot_samples,
        "hifm_samples": args.hifm_samples,
        "weights_requested": args.weights,
        "metric_protocol": (_edm_protocol_metadata()
                            if args.scheme == "edm_table" else None),
    }}

    sources = [
        ("ot", args.ot_ckpt, args.ot_samples),
        ("hifm", args.hifm_ckpt, args.hifm_samples),
    ]
    for label, ckpt_path, samples_path in sources:
        if ckpt_path is None and samples_path is None:
            continue
        tag = "OT-FM" if label == "ot" else "HI-FM"
        print(f"\n{'='*40}")
        print(f"  {tag}")
        print(f"{'='*40}")
        model = None
        if samples_path is not None:
            print(f"  Loading saved samples: {samples_path}")
            samples = torch.load(samples_path, map_location="cpu",
                                 weights_only=False)
            saved_weights = samples.get("weights_protocol")
            if args.weights != "auto" and (not saved_weights or saved_weights.get("selected") != args.weights):
                raise ValueError("Saved samples do not prove the requested raw/EMA selection; regenerate or use auto/unknown provenance")
            gen_time = 0.0
            epoch = None
            source_hash = _sha256(samples_path)
            source_kind = "saved_samples"
        else:
            print(f"  Loading checkpoint: {ckpt_path}")
            all_metrics["_config"][f"{label}_checkpoint_sha256"] = \
                _sha256(ckpt_path)
            model, config, sf, epoch = load_model(ckpt_path, device, weights=args.weights)
            all_metrics["_config"][f"{label}_model_protocol"] = model.model_protocol()
            all_metrics["_config"]["model_source_sha256"] = _sha256(
                os.path.join(os.path.dirname(__file__), "model.py"))
            print(f"  Epoch {epoch}, scaling_factor={sf:.4f}")
            t0 = time.time()
            print(f"  Generating {args.n_samples} molecules ...")
            samples = generate_samples(
                model, args.n_samples, args.n_times, sf, device, vocab,
                solver=args.solver, batch_size=args.batch_size, seed=args.seed,
                n_atoms_min=args.n_atoms_min, n_atoms_max=args.n_atoms_max,
                n_atoms_pool=n_atoms_pool)
            gen_time = time.time() - t0
            samples["weights_protocol"] = model.weights_protocol
            print(f"  Generation: {gen_time:.1f}s")
            saved_path = os.path.join(
                args.output_dir, f"samples_{label}.pt")
            torch.save(samples, saved_path)
            source_hash = _sha256(saved_path)
            source_kind = "generated_from_checkpoint"
        all_metrics["_config"][f"{label}_sample_sha256"] = source_hash
        all_metrics["_config"][f"{label}_sample_source"] = source_kind
        weight_info = samples.get("weights_protocol")
        all_metrics["_config"][f"{label}_weights"] = weight_info

        print(f"  Evaluating ({args.scheme}) ...")
        m = evaluate_samples(
            samples, vocab, scheme=args.scheme, ref_dists=ref_dists, label=tag,
            midi_ref=midi_ref, train_smiles=train_smiles or None)
        m["generation_time_s"] = round(gen_time, 1)
        m["epoch"] = epoch
        m["sample_sha256"] = source_hash
        m["weights_protocol"] = weight_info
        # Saved samples without checkpoint provenance remain explicitly unknown.
        m["model_protocol"] = model.model_protocol() if model is not None else None
        all_metrics[label] = m
        relaxed_text = ("not defined" if m["validity_relaxed"] is None
                        else f"{m['validity_relaxed']:.4f}")
        print(f"  Validity:    {m['validity_strict']:.4f}  "
              f"(relaxed: {relaxed_text})")
        print(f"  Atom stab:   {m['atom_stability']:.4f}")
        print(f"  Mol stab:    {m['mol_stability']:.4f}")
        print(f"  Uniqueness:  {m['uniqueness']:.4f}")
        if model is not None:
            del model
        torch.cuda.empty_cache()

    # ── Comparison ──
    if "ot" in all_metrics and "hifm" in all_metrics:
        _print_comparison(all_metrics["ot"], all_metrics["hifm"])

    # ── Save ──
    with open(out_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"Metrics saved to {out_path}")


if __name__ == "__main__":
    main()
