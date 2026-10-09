"""Versioned, explicitly approved QC for the existing 10% Hessian-QM9 split.

No resampling, graph inference, source-coordinate substitution, or model changes.
The original parent split is provenance, not a certified 100% training cohort.
"""
import gzip
import json
from pathlib import Path

import numpy as np
from rdkit import Chem

from semlaflow.data.hessian_qm9 import existing_splits, json_digest, sha256_file
from semlaflow.util.rdkit import IDX_BOND_MAP, CHARGE_IDX_MAP

QC_SCHEMA = "hessian-qm9-semla-qc-v2"
BUNDLE_SCHEMA = "hessian-qm9-approved-labels-v1"
ACTIVE_SPLITS = ("train", "val", "test")
EXPECTED_COUNTS = {"train": 3100, "val": 6356, "test": 4151}


def approved_splits(original, exclusions, ids):
    removed = set()
    for entry in exclusions:
        row = entry["row"]
        if (type(row) is not int or not 0 <= row < len(ids) or row in removed or
                entry["qm9_id"] != ids[row] or not entry.get("reason")):
            raise ValueError("Invalid/duplicate QC exclusion or mismatched named QM9 ID")
        removed.add(row)
    active = set().union(*(set(original[key]) for key in ACTIVE_SPLITS))
    if not removed <= active:
        raise ValueError("QC approval applies only to the selected training/validation/test cohort")
    return {key: [int(row) for row in original[key] if row not in removed] for key in ACTIVE_SPLITS}


def validate_qc_metadata(payload):
    if (payload.get("train_fraction"), payload.get("split_seed"), payload.get("subset_seed")) != (0.1, 42, 0):
        raise ValueError("This approved QC is only for the original 10%, seed-42/subset-0 split")
    original = {k: v.tolist() for k, v in existing_splits().items()}
    if payload.get("original_splits") != original:
        raise ValueError("Original split provenance was changed")
    ids = payload["qm9_ids"]
    if len(ids) != 41645 or len(set(ids)) != 41645:
        raise ValueError("Incomplete/repeated source QM9 IDs")
    qc = payload["qc"]
    if qc.get("approved") is not True or not qc.get("approval_note"):
        raise ValueError("QC exclusions require explicit recorded approval")
    effective = approved_splits(original, qc["exclusions"], ids)
    if payload.get("splits") != effective:
        raise ValueError("Effective split changed: exclusions only, no moves or redraws")
    if payload.get("counts") != {k: len(v) for k, v in effective.items()} or payload["counts"] != EXPECTED_COUNTS:
        raise ValueError("Effective counts differ from the approved 3100/6356/4151 cohort")
    return effective


def chemical_overlaps(splits, smiles):
    owners, overlaps = {}, []
    for split in ACTIVE_SPLITS:
        for row in splits[split]:
            smi = smiles[row]
            if not smi:
                raise ValueError(f"Missing chemical identity at active row {row}")
            if smi in owners and owners[smi][0] != split:
                overlaps.append({"smiles": smi, "previous": owners[smi], "current": [split, row]})
            else:
                owners.setdefault(smi, [split, row])
    return overlaps


def labels_from_entry(record, entry):
    """Validate frozen source labels on raw positions; never infer bonds/charges."""
    z = np.asarray(record["atomic_numbers"], dtype=np.int64)
    xyz = np.asarray(record["positions"], dtype=np.float64)
    if not np.array_equal(z, entry["atomics"]) or xyz.shape != (len(z), 3) or not np.isfinite(xyz).all():
        raise ValueError("Source label atom order/coordinate shape mismatch")
    if not set(z) <= {1, 6, 7, 8, 9}:
        raise ValueError("Unsupported QM9 element")
    charges = np.asarray(entry["charges"], dtype=np.int64)
    bonds = np.asarray(entry["bond_indices"], dtype=np.int64).reshape(-1, 2)
    types = np.asarray(entry["bond_types"], dtype=np.int64)
    if (charges.shape != z.shape or not set(charges) <= set(CHARGE_IDX_MAP) or charges.sum() != 0 or
            types.shape != (len(bonds),) or not set(types) <= set(IDX_BOND_MAP)):
        raise ValueError("Invalid source charge/bond labels")
    rw = Chem.RWMol()
    for atomic, charge in zip(z, charges):
        atom = Chem.Atom(int(atomic))
        atom.SetFormalCharge(int(charge))
        atom.SetNoImplicit(True)
        rw.AddAtom(atom)
    seen = set()
    for (a, b), kind in zip(bonds, types):
        edge = tuple(sorted((int(a), int(b))))
        if not 0 <= edge[0] < edge[1] < len(z) or edge in seen:
            raise ValueError("Invalid/duplicate atom-indexed bond")
        seen.add(edge)
        rw.AddBond(int(a), int(b), IDX_BOND_MAP[int(kind)])
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    if len(Chem.GetMolFrags(mol)) != 1 or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        raise ValueError("Disconnected/radical source graph")
    # The original explicit-H graph is authoritative; no added/removed hydrogens.
    if any(a.GetNumImplicitHs() for a in mol.GetAtoms()):
        raise ValueError("Incomplete explicit-H graph")
    conf = Chem.Conformer(len(z))
    for i, point in enumerate(xyz):
        conf.SetAtomPosition(i, point.tolist())
    mol.AddConformer(conf)
    Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
    smiles = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)
    if smiles != entry["smiles"]:
        raise ValueError("Frozen source graph/stereochemistry mismatch (check RDKit version)")
    return {"atomics": z, "coords": xyz, "charges": charges, "bond_indices": bonds,
            "bond_types": types, "smiles": smiles}


def load_label_bundle(directory):
    directory = Path(directory)
    payload = json.loads((directory / "labels_manifest.json").read_text())
    checksum = payload.get("manifest_sha256")
    if payload.get("schema") != BUNDLE_SCHEMA or checksum != json_digest({k: v for k, v in payload.items() if k != "manifest_sha256"}):
        raise ValueError("Altered/incompatible QM9 label bundle")
    validate_qc_metadata(payload)
    for name, checksum in payload["files_sha256"].items():
        if Path(name).name != name or sha256_file(directory / name) != checksum:
            raise ValueError(f"QM9 label bundle hash mismatch: {name}")
    with gzip.open(directory / "source_labels.json.gz", "rt", encoding="utf-8") as handle:
        entries = json.load(handle)
    active = set().union(*(set(payload["splits"][k]) for k in ACTIVE_SPLITS))
    if set(entries) != {str(row) for row in active}:
        raise ValueError("Label bundle must contain exactly the retained active cohort")
    for row in active:
        entry = entries[str(row)]
        if entry["row"] != row or entry["qm9_id"] != payload["qm9_ids"][row]:
            raise ValueError("Frozen label row/ID mismatch")
    return payload, entries
