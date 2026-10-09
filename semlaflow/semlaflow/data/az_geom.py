"""Lazy adapter for the AstraZeneca GEOM-Hessian HDF5 shards."""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation

import semlaflow.util.functional as smolF
import semlaflow.util.rdkit as smolRD
from semlaflow.data.datamodules import GeometricInterpolantDM
from semlaflow.data.hifm_paths import equivalent_endpoint, mixed_coordinate_path, rotate_eigenvectors
from semlaflow.data.interpolate import GeometricInterpolant
from semlaflow.util.molrepr import GeometricMol


MANIFEST_VERSION = 1


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class HessianSample:
    molecule: GeometricMol
    eigvals: Optional[torch.Tensor]
    eigvecs: Optional[torch.Tensor]
    source_id: str


class AZGeomHessianDataset(torch.utils.data.Dataset):
    """A manifest-indexed, worker-safe view of the AZ HDF5 dataset."""

    def __init__(
        self,
        data_path: str | Path,
        manifest_path: str | Path,
        split: str,
        *,
        vocab,
        n_bonds: int,
        coord_std: float,
        load_hessian: bool,
        charge_column: Optional[int] = None,
        assume_neutral_charges: bool = False,
        augment_rotation: bool = True,
    ):
        if charge_column is None and not assume_neutral_charges:
            raise ValueError(
                "AZ formal charges are unresolved. Pass --az_charge_column after the schema audit, "
                "or explicitly pass --az_assume_neutral_charges."
            )
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")

        self.data_path = Path(data_path)
        self.manifest_path = Path(manifest_path)
        self.split = split
        self.vocab = vocab
        self.n_bonds = n_bonds
        self.coord_std = float(coord_std)
        self.load_hessian = load_hessian
        self.charge_column = charge_column
        self.assume_neutral_charges = assume_neutral_charges
        self.augment_rotation = augment_rotation
        self._files: dict[str, h5py.File] = {}

        manifest = json.loads(self.manifest_path.read_text())
        if manifest.get("schema_version") != MANIFEST_VERSION:
            raise ValueError(f"Unsupported AZ split manifest version: {manifest.get('schema_version')}")

        claimed_digest = manifest.get("manifest_sha256")
        digest_payload = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
        canonical = json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode()
        actual_digest = hashlib.sha256(canonical).hexdigest()
        if claimed_digest != actual_digest:
            raise ValueError(
                f"Split manifest digest mismatch: recorded {claimed_digest}, computed {actual_digest}"
            )

        self.manifest_sha256 = manifest.get("manifest_sha256")
        self._shards = []
        self._ends = []
        lengths = []
        molecule_ids = []
        total = 0
        for shard in manifest["shards"]:
            rel_index = shard.get("splits", {}).get(split)
            if rel_index is None:
                continue
            index_path = self.manifest_path.parent / rel_index
            expected_index_digest = shard.get("split_sha256", {}).get(split)
            if expected_index_digest is not None and _sha256_file(index_path) != expected_index_digest:
                raise ValueError(f"Split-index digest mismatch: {index_path}")
            rows = np.load(index_path, mmap_mode="r")
            if rows.ndim != 1:
                raise ValueError(f"Split indices must be one-dimensional: {index_path}")
            if len(rows) and (int(rows.min()) < 0 or int(rows.max()) >= int(shard["n_rows"])):
                raise ValueError(f"Split indices are outside {shard['name']} row bounds")
            n_atoms = int(shard["n_atoms"])
            molecule_id_path = shard.get("molecule_ids", {}).get(split)
            shard_molecule_ids = None
            if molecule_id_path is not None:
                full_molecule_id_path = self.manifest_path.parent / molecule_id_path
                expected_molecule_digest = shard.get("molecule_id_sha256", {}).get(split)
                if expected_molecule_digest is not None and _sha256_file(full_molecule_id_path) != expected_molecule_digest:
                    raise ValueError(f"Molecule-ID digest mismatch: {full_molecule_id_path}")
                shard_molecule_ids = np.load(full_molecule_id_path, mmap_mode="r")
                if shard_molecule_ids.shape != rows.shape:
                    raise ValueError(
                        f"Molecule IDs for {shard['name']}:{split} have shape {shard_molecule_ids.shape}, "
                        f"expected {rows.shape}"
                    )
            self._shards.append(
                {
                    "name": shard["name"],
                    "path": self.data_path / shard["name"],
                    "rows": rows,
                    "n_atoms": n_atoms,
                    "sha256": shard.get("sha256"),
                    "molecule_ids": shard_molecule_ids,
                }
            )
            total += len(rows)
            self._ends.append(total)
            lengths.append(np.full(len(rows), n_atoms, dtype=np.int16))
            if shard_molecule_ids is not None:
                molecule_ids.append(np.asarray(shard_molecule_ids, dtype=np.int64))

        if not self._shards:
            raise ValueError(f"Manifest contains no rows for split '{split}'")
        self._lengths = np.concatenate(lengths)
        if molecule_ids and len(molecule_ids) != len(self._shards):
            raise ValueError(f"Manifest records molecule IDs for only some {split} shards")
        self._molecule_ids = np.concatenate(molecule_ids) if molecule_ids else None

    @property
    def hparams(self):
        return {
            "source": "az-geom-hessian-hdf5",
            "split": self.split,
            "manifest": str(self.manifest_path.resolve()),
            "manifest-sha256": self.manifest_sha256,
            "load-hessian": self.load_hessian,
            "charge-column": self.charge_column,
            "assume-neutral-charges": self.assume_neutral_charges,
        }

    @property
    def lengths(self):
        return self._lengths

    def __len__(self):
        return int(self._ends[-1])

    def sample(self, n_items: int, replacement: bool = False):
        if not replacement and n_items > len(self):
            raise ValueError(f"Cannot sample {n_items} unique rows from a split of size {len(self)}")
        indices = np.random.choice(len(self), n_items, replace=replacement)
        return AZGeomHessianSubset(self, indices, sampling_unit="conformer-row")

    @property
    def molecule_ids(self):
        """Molecule identity aligned with dataset rows, if recorded by the manifest."""
        return self._molecule_ids

    def sample_molecules(self, n_items: int, replacement: bool = False):
        """Sample molecule identities uniformly, then one conformer per identity.

        This is the paper-safe way to obtain the generation size distribution.
        Sampling dataset rows directly weights molecules by their conformer count.
        """
        if self._molecule_ids is None:
            raise ValueError(
                "Manifest has no molecule identities. Use a canonical molecule-level manifest, "
                "or explicitly request conformer-weighted evaluation."
            )

        order = np.argsort(self._molecule_ids, kind="stable")
        sorted_ids = self._molecule_ids[order]
        unique_ids, starts, counts = np.unique(sorted_ids, return_index=True, return_counts=True)
        if not replacement and n_items > len(unique_ids):
            raise ValueError(f"Cannot sample {n_items} unique molecules from a split of size {len(unique_ids)}")

        chosen = np.random.choice(len(unique_ids), n_items, replace=replacement)
        offsets = np.asarray([np.random.randint(int(counts[idx])) for idx in chosen], dtype=np.int64)
        indices = order[starts[chosen] + offsets]
        return AZGeomHessianSubset(self, indices, sampling_unit="molecule")

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_files"] = {}
        return state

    def close(self):
        for handle in self._files.values():
            try:
                handle.close()
            except Exception:
                pass
        self._files = {}
        for shard in getattr(self, "_shards", []):
            for key in ("rows", "molecule_ids"):
                mmap = getattr(shard.get(key), "_mmap", None)
                if mmap is not None:
                    mmap.close()

    def __del__(self):
        self.close()

    def __getitem__(self, item):
        item = int(item) % len(self)
        shard_idx = bisect.bisect_right(self._ends, item)
        start = 0 if shard_idx == 0 else self._ends[shard_idx - 1]
        shard = self._shards[shard_idx]
        row = int(shard["rows"][item - start])
        handle = self._get_file(shard["path"])

        coords = torch.as_tensor(np.asarray(handle["X"][row]), dtype=torch.float32)
        features = np.asarray(handle["C"][row])
        adjacency = np.asarray(handle["A"][row])
        atomics = self._atomic_numbers(features)
        charges = self._formal_charges(features, len(atomics))
        bond_indices, bond_types = self._bonds(adjacency)

        molecule = GeometricMol(
            coords,
            atomics,
            bond_indices=bond_indices,
            bond_types=bond_types,
            charges=charges,
            str_id=f"{shard['name']}:{row}",
        )

        eigvals = None
        eigvecs = None
        if self.load_hessian:
            raw = np.asarray(handle["hessian"][row])
            expected = (len(atomics), 3, len(atomics), 3)
            if raw.shape != expected:
                raise ValueError(f"{shard['name']}:{row} Hessian shape {raw.shape}, expected {expected}")
            hessian = torch.as_tensor(raw.reshape(3 * len(atomics), 3 * len(atomics)), dtype=torch.float64)
            hessian = 0.5 * (hessian + hessian.T)
            eigvals, eigvecs = torch.linalg.eigh(hessian)
            eigvals = eigvals.float()
            eigvecs = eigvecs.float()

        sample = HessianSample(molecule, eigvals, eigvecs, molecule.str_id)
        return self._transform(sample)

    def _get_file(self, path: Path):
        key = str(path)
        if key not in self._files:
            self._files[key] = h5py.File(path, "r")
        return self._files[key]

    def _atomic_numbers(self, features: np.ndarray) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] < 1:
            raise ValueError(f"Expected C to have shape (n_atoms, n_features), got {features.shape}")
        values = features[:, 0]
        if not np.allclose(values, np.rint(values)):
            raise ValueError("C[:, 0] contains non-integral atomic numbers")
        atomics = torch.as_tensor(np.rint(values), dtype=torch.long)
        tokens = [smolRD.PT.symbol_from_atomic(int(value)) for value in atomics]
        unknown = [token for token in tokens if not self.vocab.contains(token)]
        if unknown:
            raise ValueError(f"Atoms absent from the official SemlaFlow vocabulary: {sorted(set(unknown))}")
        return atomics

    def _formal_charges(self, features: np.ndarray, n_atoms: int) -> torch.Tensor:
        if self.charge_column is None:
            return torch.zeros(n_atoms, dtype=torch.long)
        if self.charge_column < 0 or self.charge_column >= features.shape[1]:
            raise ValueError(f"charge column {self.charge_column} is outside C with {features.shape[1]} columns")
        values = features[:, self.charge_column]
        if not np.allclose(values, np.rint(values)):
            raise ValueError("Configured formal-charge column contains non-integral values")
        charges = np.rint(values).astype(np.int64)
        unknown = sorted(set(charges.tolist()) - set(smolRD.CHARGE_IDX_MAP))
        if unknown:
            raise ValueError(f"Formal charges not supported by SemlaFlow: {unknown}")
        return torch.as_tensor(charges, dtype=torch.long)

    @staticmethod
    def _bonds(adjacency: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
            raise ValueError(f"A must be a square bond-order matrix, got {adjacency.shape}")
        if not np.allclose(adjacency, adjacency.T, atol=1e-6):
            raise ValueError("A is not symmetric")

        upper_i, upper_j = np.triu_indices(adjacency.shape[0], k=1)
        orders = adjacency[upper_i, upper_j]
        present = np.abs(orders) > 1e-8
        upper_i, upper_j, orders = upper_i[present], upper_j[present], orders[present]
        mapped = np.empty(len(orders), dtype=np.int64)
        for idx, order in enumerate(orders):
            if np.isclose(order, 1.5):
                mapped[idx] = 4
            elif np.isclose(order, round(float(order))) and int(round(float(order))) in {1, 2, 3, 4}:
                mapped[idx] = int(round(float(order)))
            else:
                raise ValueError(f"Unsupported AZ bond order {order}")
        indices = torch.as_tensor(np.stack((upper_i, upper_j), axis=1), dtype=torch.long)
        types = torch.as_tensor(mapped, dtype=torch.long)
        return indices, types

    def _transform(self, sample: HessianSample) -> HessianSample:
        molecule = sample.molecule.scale(1.0 / self.coord_std)
        eigvecs = sample.eigvecs

        if self.augment_rotation:
            rotation = Rotation.from_euler("xyz", np.random.rand(3) * np.pi * 2)
            molecule = molecule.rotate(rotation)
            if eigvecs is not None:
                matrix = torch.as_tensor(rotation.as_matrix(), dtype=eigvecs.dtype)
                eigvecs = rotate_eigenvectors(eigvecs, matrix)

        molecule = molecule.zero_com()
        atomic_nums = [int(value) for value in molecule.atomics.tolist()]
        tokens = [smolRD.PT.symbol_from_atomic(value) for value in atomic_nums]
        atomics = torch.tensor(self.vocab.indices_from_tokens(tokens, one_hot=True))
        bond_types = smolF.one_hot_encode_tensor(molecule.bond_types, self.n_bonds)
        charge_indices = torch.tensor([smolRD.CHARGE_IDX_MAP[int(q)] for q in molecule.charges.tolist()])
        molecule = molecule._copy_with(atomics=atomics, bond_types=bond_types, charges=charge_indices)
        return HessianSample(molecule, sample.eigvals, eigvecs, sample.source_id)


class AZGeomHessianSubset(torch.utils.data.Dataset):
    def __init__(self, dataset: AZGeomHessianDataset, indices, sampling_unit: str):
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.sampling_unit = sampling_unit

    @property
    def hparams(self):
        return {
            **self.dataset.hparams,
            "sampled-items": len(self.indices),
            "sampling-unit": self.sampling_unit,
        }

    @property
    def lengths(self):
        return self.dataset.lengths[self.indices]

    @property
    def molecule_ids(self):
        if self.dataset.molecule_ids is None:
            return None
        return self.dataset.molecule_ids[self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        return self.dataset[int(self.indices[int(item)])]


class HessianGeometricInterpolant(GeometricInterpolant):
    """SemlaFlow categorical interpolation plus an optional HI coordinate path."""

    def __init__(
        self,
        *args,
        coordinate_path: str = "linear",
        cond_number: float = 2.0,
        kappa: float = 1.0,
        hyperbolize: bool = True,
        homotopy_budget_fraction: float = 0.10,
        homotopy_phases: int = 20,
        **kwargs,
    ):
        super().__init__(*args, coord_interpolation="linear", **kwargs)
        if coordinate_path not in {"linear", "hifm", "hifm-time", "hifm-epoch"}:
            raise ValueError(f"Unknown coordinate path '{coordinate_path}'")
        self.coordinate_path = coordinate_path
        self.cond_number = cond_number
        self.kappa = kappa
        self.hyperbolize = hyperbolize
        if not 0.0 < homotopy_budget_fraction <= 1.0:
            raise ValueError("homotopy_budget_fraction must lie in (0, 1]")
        if homotopy_phases < 1:
            raise ValueError("homotopy_phases must be positive")
        self.homotopy_budget_fraction = float(homotopy_budget_fraction)
        self.homotopy_phases = homotopy_phases
        self._homotopy_fraction = mp.Value("d", 0.0)

    @property
    def hparams(self):
        return {
            **super().hparams,
            "coordinate-path": self.coordinate_path,
            "hifm-condition-number": self.cond_number,
            "hifm-kappa": self.kappa,
            "hifm-hyperbolize": self.hyperbolize,
            "hifm-homotopy-budget-fraction": self.homotopy_budget_fraction,
            "hifm-homotopy-phases": self.homotopy_phases,
        }

    @property
    def homotopy_fraction(self) -> float:
        return float(self._homotopy_fraction.value)

    def set_training_progress(self, completed_updates: int, total_updates: int):
        """Set the phased epoch-homotopy coefficient from optimizer progress.

        Called at epoch boundaries with the number of completed updates; the
        shared value is read by the DataLoader workers of that epoch. The ramp
        spans ``homotopy_budget_fraction * total_updates`` updates (the paper
        entry points use 1.0) in ``homotopy_phases`` equal steps.
        """
        if self.coordinate_path != "hifm-epoch":
            return
        if total_updates <= 0 or completed_updates < 0:
            raise ValueError("Training update counts must be non-negative with a positive total")
        ramp_updates = max(1.0, self.homotopy_budget_fraction * total_updates)
        progress = min(float(completed_updates) / ramp_updates, 1.0)
        phase = min(int(progress * self.homotopy_phases), self.homotopy_phases)
        self._homotopy_fraction.value = phase / self.homotopy_phases

    def interpolate(self, to_samples: list[HessianSample], source_n_atoms=None):
        to_mols = [sample.molecule for sample in to_samples]
        batch_size = len(to_mols)
        num_atoms = max(mol.seq_length for mol in to_mols)
        if source_n_atoms is not None:
            if int(source_n_atoms) < num_atoms:
                raise ValueError("Global prior size is smaller than a local molecule")
            num_atoms = int(source_n_atoms)
        from_mols = [self.prior_sampler.sample_molecule(num_atoms) for _ in to_mols]

        if self.batch_ot:
            from_mols = [mol.zero_com() for mol in from_mols]
            to_mols = [mol.zero_com() for mol in to_mols]
            from_mols = self._ot_map(from_mols, to_mols)
        else:
            from_mols = [self._match_mols(source, target) for source, target in zip(from_mols, to_mols)]

        if self.fixed_time is not None:
            times = torch.tensor([self.fixed_time] * batch_size)
        else:
            times = self.time_dist.sample((batch_size,))

        labels = []
        interpolated = []
        for source, target, sample, time in zip(from_mols, to_mols, to_samples, times.tolist()):
            base_interp = self._interpolate_mol(source, target, time)
            if self.coordinate_path == "linear":
                labels.append(target)
                interpolated.append(base_interp)
                continue
            if sample.eigvals is None or sample.eigvecs is None:
                raise ValueError(f"Hessian path requested without Hessian for {sample.source_id}")

            linear_mean = (1.0 - time) * source.coords + time * target.coords
            coordinate_noise = base_interp.coords - linear_mean
            path_coords, path_velocity = mixed_coordinate_path(
                source.coords,
                target.coords,
                sample.eigvals,
                sample.eigvecs,
                time,
                mode=self.coordinate_path,
                epoch_fraction=self._homotopy_fraction.value,
                cond_number=self.cond_number,
                kappa=self.kappa,
                hyperbolize=self.hyperbolize,
            )
            # Preserve SemlaFlow's original noise convention.  The label uses
            # the noiseless path, so the linear case remains exactly x_1.
            interpolated.append(base_interp._copy_with(coords=path_coords + coordinate_noise))
            labels.append(target._copy_with(coords=equivalent_endpoint(path_coords, path_velocity, time)))

        return from_mols, labels, interpolated, list(times)


class DistributedAZBucketBatchSampler(torch.utils.data.Sampler):
    """Cost-based batches with disjoint samples across externally launched ranks.

    ``batch_cost`` is treated as a global cost, so an eight-GPU run retains
    approximately the official SemlaFlow effective batch size rather than
    silently multiplying it by eight.
    """

    def __init__(self, bucket_limits, lengths, batch_cost, bucket_costs, seed=12345):
        self.bucket_limits = np.asarray(sorted(bucket_limits))
        self.lengths = np.asarray(lengths)
        self.batch_cost = batch_cost
        self.bucket_costs = bucket_costs
        self.seed = seed
        self.epoch = 0
        self.rank = int(os.environ.get("RANK", 0))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        if not 0 <= self.rank < self.world_size:
            raise ValueError(f"Invalid distributed rank/world size: {self.rank}/{self.world_size}")

        assignments = np.searchsorted(self.bucket_limits, self.lengths, side="left")
        if np.any(assignments >= len(self.bucket_limits)):
            raise ValueError("At least one molecule exceeds the largest SemlaFlow bucket")
        self.buckets = [np.flatnonzero(assignments == idx) for idx in range(len(self.bucket_limits))]
        # Reproduce upstream's single-GPU global batch exactly, then shard it.
        self.global_batch_sizes = [max(1, 8 * round((batch_cost / cost) / 8)) for cost in bucket_costs]
        if any(size % self.world_size for size in self.global_batch_sizes):
            raise ValueError(
                f"Official global bucket batch sizes {self.global_batch_sizes} are not divisible by world size "
                f"{self.world_size}; choose a compatible GPU count."
            )
        self.local_batch_sizes = [size // self.world_size for size in self.global_batch_sizes]
        self.batches_per_bucket = [
            len(bucket) // global_size for bucket, global_size in zip(self.buckets, self.global_batch_sizes)
        ]

        print("AZ items per bucket", [len(bucket) for bucket in self.buckets])
        print("AZ per-rank batch sizes", self.local_batch_sizes)
        print("AZ global batches per bucket", self.batches_per_bucket)

    def __len__(self):
        return sum(self.batches_per_bucket)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __iter__(self):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch]))
        rank_batches = []
        for bucket, local_size, global_size, n_batches in zip(
            self.buckets, self.local_batch_sizes, self.global_batch_sizes, self.batches_per_bucket
        ):
            if n_batches == 0:
                continue
            shuffled = rng.permutation(bucket)[: n_batches * global_size].reshape(n_batches, global_size)
            left = self.rank * local_size
            right = left + local_size
            rank_batches.extend(batch[left:right].tolist() for batch in shuffled)
        random.Random((self.seed << 32) + self.epoch).shuffle(rank_batches)
        yield from rank_batches


class AZGeomHessianDM(GeometricInterpolantDM):
    def __init__(self, *args, num_workers: Optional[int] = None, seed: int = 12345, **kwargs):
        super().__init__(*args, **kwargs)
        self.seed = seed
        self._train_sampler = None
        if num_workers is not None:
            if num_workers < 0:
                raise ValueError("num_workers cannot be negative")
            self._num_workers = num_workers

    def set_epoch(self, epoch: int):
        if self._train_sampler is not None:
            self._train_sampler.set_epoch(epoch)

    def set_training_progress(self, completed_updates: int, total_updates: int):
        if hasattr(self.train_interpolant, "set_training_progress"):
            self.train_interpolant.set_training_progress(completed_updates, total_updates)

    def _sampler(self, dataset, drop_last=False):
        if not drop_last:
            return super()._sampler(dataset, drop_last=drop_last)
        sampler = DistributedAZBucketBatchSampler(
            self.bucket_limits,
            dataset.lengths,
            self.batch_cost,
            self._get_bucket_costs(),
            seed=self.seed,
        )
        self._train_sampler = sampler
        return sampler
