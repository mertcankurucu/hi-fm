"""QM9-only, identity-preserving adapter. Does not modify the GEOM workflow."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import h5py
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

from semlaflow.data.az_geom import AZGeomHessianDataset, HessianSample
from semlaflow.data.datamodules import GeometricInterpolantDM
from semlaflow.util.molrepr import GeometricMol
from semlaflow.util.rdkit import BOND_IDX_MAP, CHARGE_IDX_MAP

SCHEMA = "hessian-qm9-semla-v1"
UPSTREAM = "3f43103d3af138b86dbe9f29fe8085e83f9a6283"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def qm9_id(label):
    """No row-number fallback or implicit zero/one-based conversion."""
    match = re.fullmatch(r"(?:gdb[_-]?|dsgdb9nsd_)?0*(\d+)(?:\.xyz)?", str(label).strip())
    if match is None or int(match[1]) < 1:
        raise ValueError(f"Unrecognised QM9 identifier: {label!r}; provide an audited ID map")
    return int(match[1])


def sdf_qm9_id(title):
    """Accept named QM9 records, including DeepChem's corrected XYZ-derived SDF.

    That SDF retains the XYZ comment: ``gdb 123<TAB>numeric properties``.
    Never use the supplier row number as a molecule ID.
    """
    name, *properties = str(title).strip().split("\t")
    if name.startswith("gdb "):
        if re.fullmatch(r"gdb [0-9]+", name) is None:
            raise ValueError(f"Unrecognised QM9 SDF title: {title!r}")
        for value in properties:
            if not np.isfinite(float(value)):
                raise ValueError(f"Invalid QM9 property in SDF title: {title!r}")
        return qm9_id(name.replace("gdb ", "gdb_", 1))
    if properties:
        raise ValueError(f"Unexpected metadata in QM9 SDF title: {title!r}")
    return qm9_id(name)


def existing_splits(n=41645, fraction=0.1, split_seed=42, subset_seed=0):
    """Exact algorithms from this project's hifm/splits.py, without JAX imports."""
    if n != 41645:
        raise ValueError(f"Expected the existing 41,645-row vacuum dataset, got {n}; no silent substitution")
    if not 0 < fraction <= 1:
        raise ValueError("Training fraction must lie in (0, 1]")
    n_train, n_test = round(n * 100000 / 133885), int(n * 0.1)
    perm = np.random.default_rng(split_seed).permutation(n)
    train, val, test = [np.sort(a) for a in np.split(perm, [n_train, n - n_test])]
    selected = train
    if fraction < 1:
        order = np.random.default_rng(subset_seed).permutation(len(train))
        selected = np.sort(train[order[:max(1, round(fraction * len(train)))]])
    return {"train_full": train, "train": selected, "val": val, "test": test}


def aligned_labels(record, sdf_mol, raw_to_sdf=None, max_rmsd=0.35, max_displacement=0.75):
    """Transfer authoritative labels, keeping raw X/H untouched.

    Connectivity inferred from geometry is ONLY an alignment check, never a
    source of training bond orders or charges. Conservative failures require
    review; they do not trigger filtering or a best-guess atom permutation.
    """
    z = np.asarray(record["atomic_numbers"], dtype=np.int64)
    xyz = np.asarray(record["positions"], dtype=np.float64)
    n = len(z)
    if xyz.shape != (n, 3) or not np.isfinite(xyz).all():
        raise ValueError(f"Invalid raw coordinates: shape={xyz.shape}; expected {(n, 3)}, all finite")
    if not set(z) <= {1, 6, 7, 8, 9}:
        raise ValueError(f"Unsupported QM9 atomic numbers: {sorted(set(z) - {1, 6, 7, 8, 9})}")
    if sdf_mol is None or sdf_mol.GetNumAtoms() != n:
        raise ValueError("Missing SDF molecule or explicit-H atom-count mismatch")
    mol = Chem.Mol(sdf_mol)
    Chem.SanitizeMol(mol)
    permutation = np.arange(n) if raw_to_sdf is None else np.asarray(raw_to_sdf, dtype=int)
    if permutation.shape != (n,) or sorted(permutation.tolist()) != list(range(n)):
        raise ValueError("raw_to_sdf must be a complete zero-based atom bijection")
    if not np.array_equal(z, np.array([a.GetAtomicNum() for a in mol.GetAtoms()])[permutation]):
        raise ValueError("Element ordering differs; an audited raw_to_sdf atom map is required")
    mol = Chem.RenumberAtoms(mol, permutation.tolist())
    reference = np.asarray(mol.GetConformer().GetPositions())
    x, y = xyz - xyz.mean(0), reference - reference.mean(0)
    u, _, vt = np.linalg.svd(x.T @ y)
    sign = np.eye(3)
    sign[-1, -1] = np.linalg.det(u @ vt)
    residual = np.linalg.norm(x @ (u @ sign @ vt) - y, axis=1)
    rmsd = float(np.sqrt(np.mean(residual ** 2)))
    if rmsd > max_rmsd or float(residual.max()) > max_displacement:
        raise ValueError(f"Atom correspondence/geometry needs review: RMSD={rmsd:.4f}, max={residual.max():.4f} A")
    rw = Chem.RWMol()
    for atomic in z:
        rw.AddAtom(Chem.Atom(int(atomic)))
    geometry = rw.GetMol()
    conf = Chem.Conformer(n)
    for i, pos in enumerate(xyz):
        conf.SetAtomPosition(i, pos.tolist())
    geometry.AddConformer(conf)
    rdDetermineBonds.DetermineConnectivity(geometry, useVdw=True, covFactor=1.3)
    if not np.array_equal(Chem.GetAdjacencyMatrix(geometry), Chem.GetAdjacencyMatrix(mol)):
        raise ValueError("Raw geometry connectivity disagrees with mapped SDF; review is required")
    charges = np.array([a.GetFormalCharge() for a in mol.GetAtoms()], dtype=np.int64)
    if not set(charges) <= set(CHARGE_IDX_MAP):
        raise ValueError(f"Unsupported formal charges: {charges.tolist()}")
    if charges.sum() != 0:
        raise ValueError(f"Non-neutral SDF molecule: total formal charge={int(charges.sum())}, "
                         f"atom charges={charges.tolist()}; verify the SDF source, do not zero charges")
    bonds = np.array([[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in mol.GetBonds()], dtype=np.int64).reshape(-1, 2)
    types = np.array([BOND_IDX_MAP[b.GetBondType()] for b in mol.GetBonds()], dtype=np.int64)
    # Canonical chemistry identity, independent of explicit-H numbering.
    smiles = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)
    raw_stereo = Chem.Mol(mol)
    raw_stereo.RemoveAllConformers()
    raw_stereo.AddConformer(Chem.Conformer(conf))
    Chem.AssignStereochemistryFrom3D(raw_stereo, replaceExistingTags=True)
    if Chem.MolToSmiles(Chem.RemoveHs(raw_stereo), isomericSmiles=True) != smiles:
        raise ValueError("SDF stereochemistry and raw Hessian geometry disagree")
    return {"atomics": z, "coords": xyz, "charges": charges, "bond_indices": bonds,
            "bond_types": types, "raw_to_sdf": permutation, "smiles": smiles,
            "alignment_rmsd": rmsd, "alignment_max_displacement": float(residual.max())}


def hessian_eigensystem(record):
    n = len(record["atomic_numbers"])
    raw = np.asarray(record["hessian"], dtype=np.float64)
    if raw.shape != (n, 3, n, 3) or not np.isfinite(raw).all():
        raise ValueError(f"Invalid raw Hessian: {raw.shape}, expected {(n, 3, n, 3)}")
    matrix = raw.reshape(3 * n, 3 * n)  # atom, xyz, atom, xyz; NEVER transpose or mass-weight.
    asymmetry = np.linalg.norm(matrix - matrix.T) / max(np.linalg.norm(matrix), 1e-30)
    if asymmetry > 1e-3:
        raise ValueError(f"Unexpected Hessian asymmetry: {asymmetry}")
    matrix = 0.5 * (matrix + matrix.T)
    values, vectors = np.linalg.eigh(matrix)  # real atoms only, before any batch padding
    if not (values > 1e-4).any():
        raise ValueError("No positive Hessian modes above the existing 1e-4 eV/A^2 threshold")
    values, vectors = values.astype(np.float32), vectors.astype(np.float32)
    error = np.linalg.norm((vectors * values) @ vectors.T - matrix) / max(np.linalg.norm(matrix), 1e-30)
    if not np.isfinite(error) or error > 2e-5:
        raise ValueError(f"Float32 Hessian reconstruction failed: {error}")
    return values, vectors, float(error)


def read_manifest(path, verify_pack=True):
    from semlaflow.data.qm9_qc import QC_SCHEMA, chemical_overlaps, validate_qc_metadata
    path = Path(path)
    payload = json.loads(path.read_text())
    if payload.get("schema") == "hessian-qm9-semla-campaign-v1":
        from semlaflow.data.qm9_campaign import read_campaign_manifest
        return read_campaign_manifest(path, verify_pack=verify_pack)
    expected = payload.get("manifest_sha256")
    actual = json_digest({k: v for k, v in payload.items() if k != "manifest_sha256"})
    if expected != actual or payload.get("schema") not in (SCHEMA, QC_SCHEMA) or not payload.get("complete"):
        raise ValueError("Incomplete/altered Hessian-QM9 manifest")
    if payload["schema"] == QC_SCHEMA:
        splits = validate_qc_metadata(payload)
        if payload.get("hessians_checked") != sum(len(v) for v in splits.values()):
            raise ValueError("Retained cohort Hessians have not all been verified")
        if chemical_overlaps(splits, payload["smiles"]):
            raise ValueError("Chemical identity overlap across active splits")
    else:
        if payload["counts"]["train_full"] != 31105:
            raise ValueError("Not the existing 31,105-molecule parent training split")
        splits = existing_splits(41645, payload["train_fraction"], payload["split_seed"], payload["subset_seed"])
        for split, rows in splits.items():
            if payload["splits"].get(split) != rows.tolist() or payload["counts"].get(split) != len(rows):
                raise ValueError(f"{split} membership does not match the recorded existing split algorithm")
    if any(len(payload[k]) != 41645 for k in ("lengths", "smiles", "qm9_ids")):
        raise ValueError("Incomplete row metadata")
    if len(set(payload["qm9_ids"])) != 41645:
        raise ValueError("Repeated molecule IDs")
    if verify_pack and sha256_file(path.parent / payload["pack"]) != payload["pack_sha256"]:
        raise ValueError("Hessian-QM9 pack hash mismatch")
    return payload


class HessianQM9Dataset(torch.utils.data.Dataset):
    def __init__(self, manifest_path, split, *, vocab, n_bonds=5, coord_std=1.723299503326416,
                 load_hessian=True, augment_rotation=True, indices=None, verify_pack=True):
        self.manifest_path = Path(manifest_path)
        self.manifest = read_manifest(manifest_path, verify_pack=verify_pack)
        self.split = split
        if split not in self.manifest["splits"]:
            raise ValueError(f"Split {split!r} was not prepared; the original parent is provenance only")
        rows = self.manifest["splits"][split]
        self.rows = np.array(rows if indices is None else np.array(rows)[indices], dtype=np.int64)
        self._lengths = np.array(self.manifest["lengths"], dtype=np.int64)[self.rows]
        self.vocab, self.n_bonds, self.coord_std = vocab, n_bonds, coord_std
        self.load_hessian, self.augment_rotation = load_hessian, augment_rotation
        self._handle = None

    @property
    def lengths(self):
        return self._lengths

    @property
    def smiles(self):
        return [self.manifest["smiles"][int(i)] for i in self.rows]

    @property
    def hparams(self):
        return {"source": self.manifest["schema"], "split": self.split, "manifest-sha256": self.manifest["manifest_sha256"],
                "n-molecules": len(self), "load-hessian": self.load_hessian}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self._handle is None:
            self._handle = h5py.File(self.manifest_path.parent / self.manifest["pack"], "r")
        row = int(self.rows[index])
        group = self._handle[str(row)]
        molecule = GeometricMol(torch.tensor(group["coords"][:], dtype=torch.float32),
                                torch.tensor(group["atomics"][:], dtype=torch.long),
                                bond_indices=torch.tensor(group["bond_indices"][:], dtype=torch.long),
                                bond_types=torch.tensor(group["bond_types"][:], dtype=torch.long),
                                charges=torch.tensor(group["charges"][:], dtype=torch.long),
                                str_id=self.manifest["smiles"][row])
        eigvals = torch.tensor(group["eigvals"][:]) if self.load_hessian else None
        eigvecs = torch.tensor(group["eigvecs"][:]) if self.load_hessian else None
        sample = HessianSample(molecule, eigvals, eigvecs, str(self.manifest["qm9_ids"][row]))
        return AZGeomHessianDataset._transform(self, sample)

    def sample(self, count, replacement=False):
        indices = np.random.choice(len(self), count, replace=replacement)
        import copy
        result = copy.copy(self)
        result._handle = None
        result.rows, result._lengths = self.rows[indices], self._lengths[indices]
        return result

    def close(self):
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __getstate__(self):
        return {**self.__dict__, "_handle": None}


class HessianQM9DM(GeometricInterpolantDM):
    """The native single-device bucket sampler, including its drop-last policy."""
    def __init__(self, *args, num_workers=4, **kwargs):
        super().__init__(*args, **kwargs)
        self._num_workers = num_workers

    def set_training_progress(self, completed, total):
        self.train_interpolant.set_training_progress(completed, total)

    def _collate(self, batch, dataset):
        # All interpolants here accept HessianSample, including the linear eval interpolant.
        return super()._collate(batch, dataset)
