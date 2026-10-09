#!/usr/bin/env python3
"""Draw a MOLECULE-level train/val/test split over the GEOM shards.

Consumes the identity index from build_geom_smiles_index.py, groups conformers
by molecule, shuffles the MOLECULES under a fixed seed, and cuts 80/10/10 --
the split MiDi and EDM use for GEOM-Drugs. Every conformer of a molecule lands
in exactly one split, so nothing leaks.

    python tools/make_geom_split.py --index data/geom_smiles_index.npz \\
        --out data/geom_split.npz --train-fractions 0.10

`--train-fractions` additionally emits reduced TRAINING sets drawn over
molecules (`train_frac10`, ...), for the low-data experiments. Drawing those
over molecules rather than rows matters: a row-level 10% keeps a couple of
conformers from nearly every molecule, which is a much easier problem than
seeing 10% of the molecules.

The output is consumed by GeomDrugs_FM/dataset.py via
`--split-file`/`--split-name`; nothing downstream needs to know how it was made.
"""

import argparse
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="data/geom_smiles_index.npz",
                   help="Output of build_geom_smiles_index.py")
    p.add_argument("--out", default="data/geom_split.npz")
    p.add_argument("--seed", type=int, default=42,
                   help="Molecule shuffle seed (fixed across all arms/seeds)")
    p.add_argument("--val-frac", type=float, default=0.10, dest="val_frac")
    p.add_argument("--test-frac", type=float, default=0.10, dest="test_frac")
    p.add_argument("--train-fractions", type=float, nargs="*", default=[],
                   dest="train_fractions",
                   help="Extra molecule-level training subsets, e.g. 0.10")
    p.add_argument("--subset-seed", type=int, default=0, dest="subset_seed",
                   help="Seed for the --train-fractions draws")
    return p.parse_args()


def main():
    args = parse_args()
    import numpy as np

    if Path(args.out).exists():
        raise FileExistsError('Existing canonical split is preserved; use a new output path')

    idx = np.load(args.index)
    shard_keys = sorted((int(k.split("__")[1]), k) for k in idx.files
                        if k.startswith("ids__"))
    if not shard_keys:
        raise SystemExit("no ids__* arrays in %s" % args.index)

    # Molecule id -> the (shard, row) pairs that are its conformers.
    per_shard = {n_atoms: idx[k] for n_atoms, k in shard_keys}
    n_rows = int(sum(len(v) for v in per_shard.values()))
    all_ids = np.concatenate([per_shard[n] for n, _ in shard_keys])
    mol_ids = np.unique(all_ids)
    n_mol = len(mol_ids)
    print("conformers: %d   molecules: %d   (%.2f conformers/molecule)"
          % (n_rows, n_mol, n_rows / max(1, n_mol)))

    # Shuffle MOLECULES, then cut. Same construction as hifm/splits.py.
    perm = np.random.default_rng(args.seed).permutation(n_mol)
    n_test = int(args.test_frac * n_mol)
    n_val = int(args.val_frac * n_mol)
    n_train = n_mol - n_val - n_test
    if min(n_train, n_val, n_test) <= 0:
        raise SystemExit("degenerate split: train=%d val=%d test=%d"
                         % (n_train, n_val, n_test))
    shuffled = mol_ids[perm]
    splits = {
        "train": shuffled[:n_train],
        "val": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }

    # Reduced training sets, drawn over molecules.
    #
    # ONE permutation, prefixes of it -- so the fractions are NESTED:
    #   train_frac10 subset train_frac25 subset train_frac50 subset train.
    # Drawing a fresh permutation per fraction (rng advances inside the loop)
    # gives unrelated subsets, and a data-scaling curve built on those confounds
    # "more data" with "different data" -- a 25% run could be missing molecules
    # the 10% run had.
    tr = splits["train"]
    order = np.random.default_rng(args.subset_seed).permutation(len(tr))
    for frac in sorted(args.train_fractions):
        if not 0.0 < frac < 1.0:
            raise SystemExit("--train-fractions must be in (0,1), got %r" % frac)
        keep = max(1, int(round(frac * len(tr))))
        name = "train_frac%d" % int(round(frac * 100))
        splits[name] = tr[order[:keep]]

    # Molecule ids -> row indices per shard.
    out = {}
    print("\n%-16s %12s %14s" % ("split", "molecules", "conformers"))
    for name, ids in splits.items():
        member = np.zeros(int(all_ids.max()) + 1, dtype=bool)
        member[ids] = True
        n_conf = 0
        for n_atoms, _ in shard_keys:
            rows = np.nonzero(member[per_shard[n_atoms]])[0].astype(np.int64)
            out["%s__%d" % (name, n_atoms)] = rows
            n_conf += len(rows)
        print("%-16s %12d %14d" % (name, len(ids), n_conf))

    # Leakage check: train and test must share no molecule AND no row.
    tr = set(splits["train"].tolist())
    for other in ("val", "test"):
        overlap = tr.intersection(splits[other].tolist())
        if overlap:
            raise SystemExit("BUG: %d molecules in both train and %s"
                             % (len(overlap), other))
    print("\nleakage check: train/val/test share no molecule  [ok]")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **out)
    print("wrote %s" % out_path)
    print("\nuse with:  --split-file %s --split-name train" % out_path)


if __name__ == "__main__":
    main()
