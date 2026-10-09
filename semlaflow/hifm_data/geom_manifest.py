#!/usr/bin/env python
"""Convert the canonical molecule-level GEOM split to an AZ manifest.

The canonical ``geom_split.npz`` stores raw HDF5 row numbers under keys such
as ``train_frac10__24``.  SemlaFlow's lazy AZ loader consumes per-shard NPY
files, so this script performs a lossless, audited conversion without drawing
another split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

import h5py
import numpy as np


SCHEMA_VERSION = 1
EXPECTED_COUNTS = {
    "train": (191_658, 4_522_304),
    "val": (23_957, 563_401),
    "test": (23_957, 565_497),
    "train_frac10": (19_166, 452_200),
    "train_frac25": (47_914, 1_130_188),
    "train_frac50": (95_829, 2_262_898),
}


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_digest(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _checked_rows(values: np.ndarray, n_rows: int, key: str) -> np.ndarray:
    rows = np.asarray(values, dtype=np.int64)
    if rows.ndim != 1:
        raise ValueError(f"{key} must be one-dimensional")
    rows = np.sort(rows)
    if len(rows) and (rows[0] < 0 or rows[-1] >= n_rows):
        raise ValueError(f"{key} contains rows outside [0, {n_rows})")
    if len(rows) and np.any(rows[1:] == rows[:-1]):
        raise ValueError(f"{key} contains duplicate rows")
    return rows


def _save_array(path: Path, values: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(values, dtype=np.int64))
    return sha256_file(path)


def _train_fraction(name: str) -> float:
    if name == "train":
        return 1.0
    match = re.fullmatch(r"train_frac(\d+)", name)
    if match is None:
        raise ValueError(f"Unsupported canonical training split '{name}'")
    fraction = int(match.group(1)) / 100.0
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"Invalid fraction encoded by '{name}'")
    return fraction


def _canonical_memberships(
    split_npz,
    identity_npz,
    shard_sizes: dict[int, int],
    *,
    require_expected_counts: bool,
) -> dict[str, set[int]]:
    memberships: dict[str, set[int]] = {}
    split_names = sorted({key.split("__", 1)[0] for key in split_npz.files})
    for split_name in split_names:
        members: set[int] = set()
        conformers = 0
        for n_atoms, n_rows in shard_sizes.items():
            row_key = f"{split_name}__{n_atoms}"
            id_key = f"ids__{n_atoms}"
            if row_key not in split_npz.files:
                raise ValueError(f"Canonical split is missing {row_key}")
            if id_key not in identity_npz.files:
                raise ValueError(f"Identity index is missing {id_key}")
            identities = np.asarray(identity_npz[id_key])
            if identities.shape != (n_rows,):
                raise ValueError(f"{id_key} has shape {identities.shape}, expected {(n_rows,)}")
            rows = _checked_rows(split_npz[row_key], n_rows, row_key)
            members.update(np.unique(identities[rows]).astype(np.int64).tolist())
            conformers += len(rows)
        memberships[split_name] = members
        expected = EXPECTED_COUNTS.get(split_name) if require_expected_counts else None
        if expected is not None and (len(members), conformers) != expected:
            raise ValueError(
                f"Canonical count mismatch for {split_name}: got {(len(members), conformers)}, expected {expected}"
            )

    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = memberships[left] & memberships[right]
        if overlap:
            raise ValueError(f"Canonical molecule leakage: {len(overlap)} IDs overlap {left}/{right}")
    nested = ("train_frac10", "train_frac25", "train_frac50", "train")
    present = [name for name in nested if name in memberships]
    for smaller, larger in zip(present, present[1:]):
        missing = memberships[smaller] - memberships[larger]
        if missing:
            raise ValueError(f"Canonical fractions are not nested: {len(missing)} IDs in {smaller} not in {larger}")
    return memberships


def build_manifest(args):
    data_path = Path(args.data_path).resolve()
    split_path = Path(args.split_file).resolve()
    identity_path = Path(args.identity_index).resolve()
    output_path = Path(args.output).resolve()
    target_dir = output_path.parent
    train_split = args.train_split
    selected = {"train": train_split, "val": "val", "test": "test"}

    if target_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {target_dir}")
    if not split_path.is_file() or not identity_path.is_file():
        raise FileNotFoundError("Both --split-file and --identity-index must exist")

    hdf5_paths = sorted(data_path.glob("*.h5"), key=lambda path: (int(path.stem), path.name))
    if not hdf5_paths:
        raise FileNotFoundError(f"No .h5 shards found in {data_path}")

    shard_sizes = {}
    for path in hdf5_paths:
        with h5py.File(path, "r") as handle:
            missing = sorted({"X", "C", "A", "hessian"} - set(handle.keys()))
            if missing:
                raise ValueError(f"{path.name} is missing datasets {missing}")
            n_rows = len(handle["X"])
            if any(len(handle[key]) != n_rows for key in ("C", "A", "hessian")):
                raise ValueError(f"{path.name} fields do not have the same row count")
        shard_sizes[int(path.stem)] = n_rows

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(tempfile.mkdtemp(prefix=f'.{target_dir.name}.preparing-', dir=target_dir.parent))

    try:
        with np.load(split_path) as split_npz, np.load(identity_path) as identity_npz:
            memberships = _canonical_memberships(
                split_npz,
                identity_npz,
                shard_sizes,
                require_expected_counts=getattr(args, "require_expected_counts", True),
            )

            shards = []
            conformer_counts = {split: 0 for split in selected}
            molecule_sets = {split: set() for split in selected}
            for hdf5_path in hdf5_paths:
                n_atoms = int(hdf5_path.stem)
                n_rows = shard_sizes[n_atoms]
                identities = np.asarray(identity_npz[f"ids__{n_atoms}"], dtype=np.int64)
                if identities.shape != (n_rows,):
                    raise ValueError(
                        f"ids__{n_atoms} has shape {identities.shape}, expected {(n_rows,)}"
                    )

                split_paths = {}
                molecule_paths = {}
                split_hashes = {}
                molecule_hashes = {}
                split_counts = {}
                for manifest_split, canonical_name in selected.items():
                    key = f"{canonical_name}__{n_atoms}"
                    if key not in split_npz.files:
                        raise ValueError(f"Canonical split is missing {key}")
                    rows = _checked_rows(split_npz[key], n_rows, key)
                    molecule_ids = identities[rows]

                    row_relative = Path("indices") / manifest_split / f"{n_atoms:03d}.npy"
                    mol_relative = Path("molecule_ids") / manifest_split / f"{n_atoms:03d}.npy"
                    split_hashes[manifest_split] = _save_array(temporary_dir / row_relative, rows)
                    molecule_hashes[manifest_split] = _save_array(
                        temporary_dir / mol_relative, molecule_ids
                    )
                    split_paths[manifest_split] = row_relative.as_posix()
                    molecule_paths[manifest_split] = mol_relative.as_posix()
                    split_counts[manifest_split] = int(len(rows))
                    conformer_counts[manifest_split] += len(rows)
                    molecule_sets[manifest_split].update(np.unique(molecule_ids).tolist())

                shards.append(
                    {
                        "name": hdf5_path.name,
                        "n_atoms": n_atoms,
                        "n_rows": n_rows,
                        "size_bytes": hdf5_path.stat().st_size,
                        "sha256": None if args.skip_hdf5_hash else sha256_file(hdf5_path),
                        "splits": split_paths,
                        "split_sha256": split_hashes,
                        "molecule_ids": molecule_paths,
                        "molecule_id_sha256": molecule_hashes,
                        "split_counts": split_counts,
                        "unused_count": int(n_rows - sum(split_counts.values())),
                    }
                )

        molecule_counts = {split: len(values) for split, values in molecule_sets.items()}
        for manifest_split, canonical_name in selected.items():
            if molecule_sets[manifest_split] != memberships[canonical_name]:
                raise ValueError(f"Converted molecule membership differs for {canonical_name}")

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "manifest_kind": "canonical-molecule-split",
            "source_root_at_creation": str(data_path),
            "canonical_split": {
                "path": str(split_path),
                "sha256": sha256_file(split_path),
                "train_split": train_split,
            },
            "identity_index": {
                "path": str(identity_path),
                "sha256": sha256_file(identity_path),
            },
            "train_fraction": _train_fraction(train_split),
            "conformer_counts": {key: int(value) for key, value in conformer_counts.items()},
            "molecule_counts": {key: int(value) for key, value in molecule_counts.items()},
            "shards": shards,
        }
        manifest["manifest_sha256"] = canonical_digest(manifest)
        (temporary_dir / output_path.name).write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(temporary_dir, target_dir)
    except BaseException:
        # Keep this uniquely created partial for diagnosis; never delete an existing directory.
        print(f'Incomplete manifest retained at {temporary_dir}', flush=True)
        raise

    print(f"Wrote {output_path}")
    print(f"  canonical train split: {train_split}")
    for split in ("train", "val", "test"):
        print(
            f"  {split:<5}: {manifest['molecule_counts'][split]:,} molecules / "
            f"{manifest['conformer_counts'][split]:,} conformers"
        )
    print(f"  digest: {manifest['manifest_sha256']}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--split-file", required=True)
    parser.add_argument("--identity-index", required=True)
    parser.add_argument(
        "--train-split",
        choices=["train", "train_frac10", "train_frac25", "train_frac50"],
        required=True,
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--skip-hdf5-hash",
        action="store_true",
        help="Faster, but not acceptable for final paper manifests",
    )
    parser.set_defaults(require_expected_counts=True)
    return parser.parse_args()


if __name__ == "__main__":
    build_manifest(parse_args())
