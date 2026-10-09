"""
GEOM-Drugs HDF5 dataloader (from Alessandro).

Mask convention:  0 = valid atom,  1 = padded atom.

Adapted from the provided implementation: sorted shard order, split-file
selection, element exclusion, eigen-decomposition caching and a helper for
estimating the coordinate-scaling factor were added.
"""

from pathlib import Path

import h5py
import numpy as np
import torch


# ─── Dataset ───────────────────────────────────────────────────────────

class Molecule(torch.utils.data.Dataset):
    def __init__(self, prefix, buckets=None, bad_idx=None, load_hessian=True,
                 data_fraction=1.0, subset_seed=0, invert_subset=False,
                 allowed_atomic_numbers=None,
                 split_file=None, split_name=None):
        self.load_hessian = load_hessian
        try:
            bad_idx = np.load(bad_idx).tolist()
        except BaseException:
            bad_idx = []
        self.h5paths = {}
        self.lengths = {}
        self.h5files = {}
        self.n = 0
        if buckets is None:
            buckets = [0, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 96, 192]
        self.buckets = np.array(buckets)
        # sorted(): Path.glob() returns filesystem order, which differs
        # between copies of the same dataset. The fractional subset below
        # consumes ONE rng across these keys, so an unsorted order silently
        # changes which molecules a given subset_seed selects.
        for fname in sorted(Path(prefix).glob("*.h5"),
                            key=lambda f: int(f.with_suffix("").name)):
            n_atoms = int(fname.with_suffix("").name)
            self.h5paths[n_atoms] = str(fname)
            with h5py.File(fname, "r") as fobj:
                self.lengths[n_atoms] = len(fobj["X"])
            self.n += self.lengths[n_atoms]

        # ── Optional fractional subset (e.g. 10% data) ──
        # Keeps a fixed random subset of rows per bucket so the bucket sampler
        # (which relies on contiguous idx_bounds ranges) works unchanged. Row
        # indices are remapped through `self.row_map` in __getitem__.
        #
        # `invert_subset=True` keeps the COMPLEMENT instead: the rows a training
        # run with the same (data_fraction, subset_seed) did NOT see. That makes
        # a genuine held-out split available for reference distributions without
        # needing a separate test directory. Only meaningful when
        # data_fraction < 1.0; at full data there is nothing held out.
        # ── Rows carrying an element the model cannot represent ──
        # The atom-type head is fixed at `vocab.num_types`, so a molecule with
        # an atomic number outside `allowed_atomic_numbers` has no valid label
        # and is excluded (on the AZ GEOM shards: 57 of 5,651,202 rows, all
        # silicon). Pass None to disable the scan.
        excluded = {}
        self.n_excluded = 0
        if allowed_atomic_numbers is not None:
            excluded = self._scan_excluded_rows(allowed_atomic_numbers)

        # ── Molecule-level split (the literature-standard path) ──
        # `split_file` comes from tools/make_geom_split.py: conformers grouped
        # by canonical SMILES, molecules shuffled under a fixed seed, cut
        # 80/10/10 as in MiDi/EDM. It names the rows directly, so it REPLACES
        # the conformer-level `data_fraction` sampling below -- those two ways
        # of choosing rows are mutually exclusive.
        if split_file is not None:
            if split_name is None:
                raise ValueError("split_file given without split_name")
            if data_fraction < 1.0:
                raise ValueError(
                    "split_file and data_fraction<1 both select rows. Use a "
                    "molecule-level reduced split instead (make_geom_split.py "
                    "--train-fractions 0.10 emits 'train_frac10').")
            with np.load(split_file) as z:
                keys = [k for k in z.files if k.startswith(split_name + "__")]
                if not keys:
                    avail = sorted({k.split("__")[0] for k in z.files})
                    raise ValueError("split %r not in %s (have: %s)"
                                     % (split_name, split_file, avail))
                chosen = {int(k.split("__")[1]): z[k] for k in keys}
            self.row_map = {}
            for k in sorted(self.lengths.keys()):
                sel = chosen.get(k, np.empty(0, dtype=np.int64))
                drop = excluded.get(k)
                if drop is not None and len(drop):
                    before = len(sel)
                    sel = sel[~np.isin(sel, drop)]
                    self.n_excluded += before - len(sel)
                self.row_map[k] = np.sort(sel).astype(np.int64)
                self.lengths[k] = len(sel)
            self.n = int(sum(self.lengths.values()))
            self.split_name = split_name
            self._finalise_index(bad_idx)
            return

        self.row_map = None
        if data_fraction < 1.0 or any(len(v) for v in excluded.values()):
            self.row_map = {}
            rng = np.random.default_rng(subset_seed)
            for k in sorted(self.lengths.keys()):
                full_len = self.lengths[k]
                if data_fraction < 1.0:
                    keep = max(1, int(round(data_fraction * full_len)))
                    perm = rng.permutation(full_len)
                    # draw the training rows first so the RNG stream is identical
                    # whether or not we then invert, keeping the two splits exact
                    # complements of one another
                    sel = perm[keep:] if invert_subset else perm[:keep]
                    if len(sel) == 0:                 # degenerate: keep 1 row
                        sel = perm[:1]
                else:
                    sel = np.arange(full_len)
                # Drop excluded rows AFTER the draw. Filtering first would shrink
                # the permutation and silently change WHICH molecules a given
                # subset_seed selects.
                drop = excluded.get(k)
                if drop is not None and len(drop):
                    before = len(sel)
                    sel = sel[~np.isin(sel, drop)]
                    self.n_excluded += before - len(sel)
                sel = np.sort(sel)  # sequential-ish reads are faster on HDF5
                self.row_map[k] = sel.astype(np.int64)
                self.lengths[k] = len(sel)
            self.n = int(sum(self.lengths.values()))
            if data_fraction < 1.0:
                bad_idx = []  # fractional subset supersedes bad_idx bookkeeping

        self.split_name = None
        self._finalise_index(bad_idx)

    def _finalise_index(self, bad_idx):
        """Build `remapping` and the contiguous per-bucket `idx_bounds`.

        Shared by both row-selection paths (fractional subset and split file);
        the bucket sampler depends on these ranges being contiguous.
        """
        self.idx_bounds = np.zeros((len(self.lengths), 3), np.uint32)

        self.remapping = (
            np.array(list(set(range(self.n)) - set(bad_idx)))
            .astype(np.int32)
            .tolist()
        )
        self.n = self.n - len(bad_idx)

        n = 0
        for i, k in enumerate(sorted(self.lengths.keys())):
            self.idx_bounds[i] = [n, n + self.lengths[k], k]
            n = n + self.lengths[k]

    def _scan_excluded_rows(self, allowed, chunk=8192):
        """{n_atoms: row indices} for rows containing a disallowed element.

        Reads only column 0 of `C` (the atomic number), so this is one cheap
        pass over the shards rather than a full read. Zeros are treated as
        padding and ignored.
        """
        keep = np.asarray(sorted({int(z) for z in allowed}), dtype=np.int64)
        out = {}
        for n_atoms, path in self.h5paths.items():
            hits = []
            with h5py.File(path, "r") as fobj:
                C = fobj["C"]
                for start in range(0, len(C), chunk):
                    stop = start + chunk
                    blk = C[start:stop, :, 0] if C.ndim == 3 else C[start:stop]
                    z = np.asarray(blk).astype(np.int64)
                    bad = ~(np.isin(z, keep) | (z == 0))
                    rows = np.nonzero(bad.any(axis=1))[0]
                    if rows.size:
                        hits.append(rows + start)
            out[n_atoms] = (np.concatenate(hits) if hits
                            else np.empty(0, dtype=np.int64))
        return out

    def _get_file(self, n_atoms):
        if n_atoms not in self.h5files:
            self.h5files[n_atoms] = h5py.File(self.h5paths[n_atoms], "r")
        return self.h5files[n_atoms]

    def __getitem__(self, i):
        i = i % len(self)
        i = self.remapping[i]
        idx = (self.idx_bounds[..., 0] > i).argmax() - 1
        if idx < 0:
            idx = len(self.idx_bounds) - 1
        bucket_idx = i - self.idx_bounds[idx][0]
        n_atoms = int(self.idx_bounds[idx][2])
        if self.row_map is not None:
            bucket_idx = int(self.row_map[n_atoms][bucket_idx])
        f = self._get_file(n_atoms)
        x = torch.tensor(f["X"][bucket_idx])
        c = torch.tensor(f["C"][bucket_idx])
        a = torch.tensor(f["A"][bucket_idx])
        if self.load_hessian:
            h = torch.tensor(f["hessian"][bucket_idx])  # (n, 3, n, 3)
            # Pre-compute eigendecomposition on CPU (LAPACK) so GPUs
            # never wait for eigh.  DataLoader workers run this in
            # parallel with GPU training.
            D = 3 * n_atoms
            H = h.reshape(D, D).double()
            H = 0.5 * (H + H.T)                        # symmetrise
            try:
                eigvals, eigvecs = torch.linalg.eigh(H)  # LAPACK
            except RuntimeError:
                # Fallback: zero eigenvalues → OT fallback downstream
                eigvals = torch.zeros(D, dtype=torch.float)
                eigvecs = torch.eye(D, dtype=torch.float)
            else:
                eigvals = eigvals.float()
                eigvecs = eigvecs.float()
        else:
            eigvals = torch.zeros(1)   # dummy
            eigvecs = torch.zeros(1)   # dummy
        return x, c, a, eigvals, eigvecs

    def __len__(self):
        return self.n

    def __del__(self):
        try:
            for k, v in self.h5files.items():
                if isinstance(v, h5py.File):
                    v.close()
        except BaseException:
            pass

    @staticmethod
    def collate_fn(batch):
        x, c, a, eigvals_list, eigvecs_list = zip(*batch)
        xb = torch.nn.utils.rnn.pad_sequence(
            x, batch_first=True, padding_value=0.0
        ).float()
        cb = torch.nn.utils.rnn.pad_sequence(
            c, batch_first=True, padding_value=0
        ).long()
        B, N, _ = xb.shape
        D = 3 * N
        ab = torch.zeros(
            (B, N, N),
            device=xb.device,
            dtype=torch.long,
        )
        mask = torch.zeros(
            (B, N), dtype=torch.bool, device=xb.device
        )
        # Check if eigvals/eigvecs are real or dummy (load_hessian=False)
        has_eigen = eigvals_list[0].dim() > 0 and eigvals_list[0].shape[0] > 1
        if has_eigen:
            evb = torch.zeros(B, D, dtype=torch.float)
            evcb = torch.zeros(B, D, D, dtype=torch.float)
        else:
            evb = torch.zeros(1)   # dummy
            evcb = torch.zeros(1)  # dummy
        for i, (_a, _ev, _evc) in enumerate(
                zip(a, eigvals_list, eigvecs_list)):
            ab[i, : _a.shape[0], : _a.shape[0]] = _a
            if has_eigen:
                d = _ev.shape[0]   # 3 * n_atoms for this molecule
                evb[i, :d] = _ev
                evcb[i, :d, :d] = _evc
            mask[i, _a.shape[0] :] = True
        return {"x": xb, "c": cb, "a": ab,
                "eigvals": evb, "eigvecs": evcb, "mask": mask}

    @property
    def scaling_ot_factor(self):
        stats = {}
        for i in range(len(self)):
            x = self[i][0]
            natoms = len(x)
            if natoms not in stats:
                stats[natoms] = [0.0, 0.0, 0.0]
            mean, var, n = self.update_stats(*stats[natoms], x.numpy().ravel())
            stats[natoms] = [mean, var, n]
        x, y = [], []
        for k, v in stats.items():
            x.append(k)
            y.append(v[1])
        x = np.array(x)
        y = np.array(y) ** 0.5
        k_best = np.mean(y / np.log(x + 1))
        return k_best

    @staticmethod
    def update_stats(mean_prev, var_prev, n, x):
        offset = len(x)
        mean_new = (n * mean_prev + np.sum(x)) / (n + offset)
        if n > 0:
            var_new = (
                n * var_prev
                + ((x - mean_new) ** 2).sum()
                + n * (mean_new - mean_prev) ** 2
            ) / (n + offset)
        else:
            if len(x) > 1:
                var_new = np.var(x)
            else:
                var_new = 0
        n += offset
        return mean_new, var_new, n


# ─── Bucket sampler ────────────────────────────────────────────────────

class MolecularBucketSampler(torch.utils.data.Sampler):
    def __init__(
        self,
        dataset,
        batch_size,
        seed,
        start_epoch=0,
        start_batch=0,
        rank=0,
        world_size=1,
    ):
        self.idx_bounds = dataset.idx_bounds
        self.batch_size = batch_size
        self.buckets = dataset.buckets
        self.rank = rank
        self.world_size = world_size

        backup_state = np.random.get_state()

        start_index = start_batch * batch_size
        np.random.seed((seed + start_epoch) % (2**32 - 1))
        indices = self._get_indices()
        li = len(indices) // self.world_size * self.rank
        ri = li + len(indices) // self.world_size
        indices = indices[li:ri]
        self.indices = indices[:, start_index:].ravel()

        np.random.set_state(backup_state)

    def _get_indices(self):
        buckets = self.buckets
        batch_size = self.batch_size
        idx = self.idx_bounds
        all_idx = []
        for lb, rb in zip(buckets[:-1], buckets[1:]):
            cluster = (idx[..., -1] < rb) & (idx[..., -1] >= lb)
            if cluster.sum() == 0:
                continue
            li, ri = idx[cluster][:, :2].min(), idx[cluster][:, :2].max()
            local_idx = np.arange(li, ri)
            np.random.shuffle(local_idx)
            n_batches = (
                len(local_idx) // batch_size // self.world_size * self.world_size
            )
            all_idx += [
                local_idx[: n_batches * batch_size].reshape(-1, batch_size)
            ]
        all_idx = np.concatenate(all_idx, 0)
        all_idx_idx = np.arange(len(all_idx))
        np.random.shuffle(all_idx_idx)
        all_idx = all_idx[all_idx_idx]
        return all_idx

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


# ─── Dataloader factory ─────────────────────────────────────────────────

def get_dataloader(
    dataset,
    batch_size,
    start_epoch,
    start_batch,
    seed=None,
    rank=0,
    world_size=1,
    num_workers=0,
    pin_memory=False,
):
    sampler = MolecularBucketSampler(
        dataset,
        batch_size,
        seed,
        start_epoch,
        start_batch,
        rank=rank,
        world_size=world_size,
    )
    collate_fn = None
    if hasattr(dataset.__class__, "collate_fn"):
        collate_fn = dataset.__class__.collate_fn
    def _worker_init_fn(worker_id):
        """Re-open HDF5 handles in forked workers to avoid corruption."""
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            ds = worker_info.dataset
            for v in ds.h5files.values():
                try:
                    v.close()
                except Exception:
                    pass
            ds.h5files = {}

    extra_kwargs = {}
    if num_workers > 0:
        extra_kwargs["prefetch_factor"] = 4
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_worker_init_fn,
        **extra_kwargs,
    )


# ─── Scaling factor helper ────────────────────────────────────────────

def compute_scaling_factor(dataset, max_samples=2000):
    """Estimate OT scaling factor from a random subset (fast)."""
    n = min(len(dataset), max_samples)
    indices = np.random.choice(len(dataset), n, replace=False)
    stats = {}
    for i in indices:
        x = dataset[int(i)][0]
        natoms = len(x)
        if natoms not in stats:
            stats[natoms] = []
        stats[natoms].append(x.numpy().ravel().std())
    xs, ys = [], []
    for k, v in stats.items():
        xs.append(k)
        ys.append(np.mean(v))
    xs = np.array(xs)
    ys = np.array(ys)
    return float(np.mean(ys / np.log(xs + 1)))
