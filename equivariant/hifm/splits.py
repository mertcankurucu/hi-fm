"""Dataset partitioning, following the EDM / FlowMol recipe.

Every split in this project is at the MOLECULE level and comes from a single
shuffle under a fixed seed, so train / val / test are disjoint by construction
and independent of storage order.

The PROPORTIONS come from FlowMol's `process_qm9.py`, which follows EDM:

    n_train = 100000
    n_test  = int(0.1 * n_samples)
    n_val   = n_samples - (n_train + n_test)
    train, val, test = np.split(df.sample(frac=1, random_state=42),
                                [n_train, n_val + n_train])

evaluated on the full gdb9 table of 133,885 molecules.

WHAT THIS IS NOT: it is *not* FlowMol's split membership. Two reasons.
(1) HI-FM needs DFT Hessians, and HessianQM9 carries 41,645 of QM9's molecules,
    so FlowMol's absolute sizes are unreachable.
(2) `np.random.default_rng(seed).permutation` is a DIFFERENT generator from
    pandas' `DataFrame.sample(random_state=seed)`. Same seed, unrelated
    permutation -- measured train-membership overlap between the two is 74.7%,
    i.e. chance. Do not describe this as "reproducing FlowMol's split".

So: a fresh proportional random split at the molecule level, using the
literature's ratios and a fixed seed. Reproducible within this project;
not identical to any published split. Recovering canonical membership would
require the original GDB9 identifiers and intersecting the published split with
the Hessian-available subset -- worth doing if exact comparability is ever
needed.

QM9 stores one conformer per molecule, so a row-level split IS a molecule-level
split. GEOM-Drugs does not -- see tools/make_geom_split.py, where conformers are
grouped by canonical SMILES before the split is drawn.
"""

import numpy as np

# FlowMol / EDM constants, kept explicit so the derived fractions are auditable.
QM9_FULL_N = 133885
QM9_FULL_N_TRAIN = 100000
QM9_TEST_FRAC = 0.10
QM9_TRAIN_FRAC = QM9_FULL_N_TRAIN / QM9_FULL_N      # 0.74690...
QM9_SPLIT_SEED = 42        # same NUMBER as FlowMol; different RNG, see above


def qm9_splits(n_molecules, seed=QM9_SPLIT_SEED,
               train_frac=QM9_TRAIN_FRAC, test_frac=QM9_TEST_FRAC):
    """Molecule-level (train, val, test) index arrays.

    One permutation under `seed`, then cut in FlowMol's order: train, val, test.
    Returned indices are sorted -- membership is what defines the split, and
    ascending order makes dataset reads sequential.

    Args:
        n_molecules: size of the dataset being split
        seed: shuffle seed (42 reproduces FlowMol's `random_state`)
        train_frac: fraction assigned to train (default: EDM's 100000/133885)
        test_frac: fraction assigned to test (default: EDM's 0.1)

    Returns:
        (train_idx, val_idx, test_idx), each a sorted int64 array
    """
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must be in (0, 1), got %r" % (train_frac,))
    if not 0.0 < test_frac < 1.0:
        raise ValueError("test_frac must be in (0, 1), got %r" % (test_frac,))
    if train_frac + test_frac >= 1.0:
        raise ValueError(
            "train_frac + test_frac must leave room for validation "
            "(got %.4f + %.4f)" % (train_frac, test_frac))

    n_train = int(round(train_frac * n_molecules))
    n_test = int(test_frac * n_molecules)
    n_val = n_molecules - (n_train + n_test)
    if min(n_train, n_val, n_test) <= 0:
        raise ValueError(
            "degenerate split for n=%d: train=%d val=%d test=%d"
            % (n_molecules, n_train, n_val, n_test))

    perm = np.random.default_rng(seed).permutation(n_molecules)
    train, val, test = np.split(perm, [n_train, n_train + n_val])
    return np.sort(train), np.sort(val), np.sort(test)


def subsample_molecules(idx, fraction, seed=0):
    """A random molecule-level subset of `idx` -- the low-data setting.

    Deliberately NOT a contiguous prefix. HessianQM9 is stored in molecule-index
    order, which correlates with molecule size, so a prefix is a size-biased
    sample rather than a smaller version of the dataset.

    Args:
        idx: index array to draw from (typically the train split)
        fraction: fraction to keep, in (0, 1]
        seed: draw seed; different seeds give different subsets

    Returns:
        a sorted int64 array, a subset of `idx`
    """
    idx = np.asarray(idx)
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1], got %r" % (fraction,))
    if fraction == 1.0:
        return np.sort(idx)
    n_keep = max(1, int(round(fraction * len(idx))))
    rng = np.random.default_rng(seed)
    return np.sort(idx[rng.permutation(len(idx))[:n_keep]])
