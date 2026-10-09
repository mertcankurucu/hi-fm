#!/usr/bin/env python3
"""Assign every GEOM conformer a molecule identity: canonical SMILES.

GEOM-Drugs stores multiple conformers per molecule. Splitting HDF5 rows can put
conformers of the same molecule on both sides. This tool builds a connectivity
identity index from the stored AZ molecular graphs for molecule-level splitting.

Identity is recovered from stored labels rather than geometric bond perception: the
shards carry `A`, the (n, n) bond-order matrix, alongside `C` (atom features,
atomic number in column 0). Molecular graph -> RDKit -> canonical SMILES.

    python tools/build_geom_smiles_index.py \
        --data-path /path/to/subset-train --out data/geom_smiles_index.npz

Run --inspect first to confirm the column layout of `C` on your copy of the
dataset before trusting the index.

A conformer whose graph will not sanitise is given its OWN identity rather than
being dropped. Merging two molecules cannot leak (their conformers are forced
into the same split); over-splitting can, because two conformers of one
unparsed molecule get different ids and may land on opposite sides. The
unique-id fallback trades that small, bounded leak for never merging distinct
chemistry. On the AZ GEOM shards it applies to 109 of 5,651,202 rows; the count
is reported. Existing indices are not overwritten.

Identity here is the CONNECTIVITY GRAPH (elements, bonds, bond orders, formal
charge) -- not full stereochemical identity. Stereoisomers are not distinguished
from 3D coordinates, so enantiomers share an id. That makes the split
conservative (it groups more than strictly necessary), which is the safe
direction, but it is not "exact molecular identity".
"""

import argparse
import gzip
import os
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-path", required=True, dest="data_path")
    p.add_argument("--out", default="data/geom_smiles_index.npz",
                   help="Output .npz of per-shard group ids")
    p.add_argument("--charge-col", type=int, default=1, dest="charge_col",
                   help="Column of C holding the formal charge (-1 to "
                        "disable). Molecules with charged atoms will not "
                        "sanitise unless this is right.")
    p.add_argument("--n-workers", type=int, default=0, dest="n_workers",
                   help="Parallel shard workers (0 = cpu_count, capped at 16)")
    p.add_argument("--inspect", action="store_true",
                   help="Print the layout of C/A on the first shard and exit")
    p.add_argument("--chunk", type=int, default=4096)
    return p.parse_args()


# Bond-order code -> RDKit bond type. Order 4 is treated as aromatic, which is
# the usual encoding; --inspect reports the codes actually present so this can
# be checked rather than assumed.
def _bond_types():
    from rdkit import Chem
    return {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
        4: Chem.BondType.AROMATIC,
    }


def inspect(path):
    import h5py
    import numpy as np
    with h5py.File(path, "r") as f:
        print("shard: %s" % path)
        for k in f.keys():
            print("  %-10s shape=%-22s dtype=%s"
                  % (k, str(f[k].shape), f[k].dtype))
        C = np.asarray(f["C"][:256])
        A = np.asarray(f["A"][:256])
        print("\n  C column summary (first 256 rows):")
        if C.ndim == 3:
            for c in range(C.shape[2]):
                col = C[..., c]
                print("    col %-2d  min=%-6d max=%-6d  distinct=%-5d  %s"
                      % (c, col.min(), col.max(), len(np.unique(col)),
                         sorted(np.unique(col))[:12]))
        else:
            print("    C is 2-D; atomic numbers taken directly")
        print("\n  A bond-order codes present: %s"
              % sorted(float(v) for v in np.unique(A)))


def _shard_worker(job):
    """Canonical SMILES for every row of one shard. Runs in a subprocess."""
    path, n_atoms, charge_col, chunk = job
    import h5py
    import numpy as np
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    BT = _bond_types()
    local = {}                      # smiles -> local id
    ids = []
    n_fail = 0

    with h5py.File(path, "r") as f:
        C, A = f["C"], f["A"]
        n_rows = len(C)
        for start in range(0, n_rows, chunk):
            stop = start + chunk
            cb = np.asarray(C[start:stop])
            ab = np.asarray(A[start:stop])
            z_all = cb[..., 0] if cb.ndim == 3 else cb
            q_all = (cb[..., charge_col]
                     if (cb.ndim == 3 and 0 <= charge_col < cb.shape[2])
                     else None)
            for r in range(z_all.shape[0]):
                z = z_all[r].astype(int)
                keep = z > 0                       # 0 = padding, if any
                zi = z[keep]
                adj = ab[r][np.ix_(keep, keep)]
                if not np.allclose(adj, np.rint(adj)):
                    raise ValueError('Non-integral bond orders in A; aromatic bonds must be code 4')
                adj = adj.astype(int)
                q = q_all[r][keep].astype(int) if q_all is not None else None

                rw = Chem.RWMol()
                for k, zz in enumerate(zi):
                    at = Chem.Atom(int(zz))
                    at.SetNoImplicit(True)         # hydrogens are explicit
                    if q is not None and q[k] != 0:
                        at.SetFormalCharge(int(q[k]))
                    rw.AddAtom(at)
                nz = len(zi)
                iu = np.triu_indices(nz, 1)
                for a_i, a_j in zip(*iu):
                    o = int(adj[a_i, a_j])
                    if o <= 0:
                        continue
                    bt = BT.get(o)
                    if bt is None:
                        # Never guess a bond order. Defaulting an unknown code
                        # to SINGLE would silently alter the molecular graph and
                        # merge molecules that differ. Verified on the AZ subset:
                        # codes are {0,1,2,3,4}, so this cannot fire there.
                        raise ValueError(
                            "unknown bond-order code %d in shard %d row %d; "
                            "extend _bond_types() before indexing"
                            % (o, n_atoms, start + r))
                    rw.AddBond(int(a_i), int(a_j), bt)
                mol = rw.GetMol()

                smi = None
                try:
                    Chem.SanitizeMol(mol)
                    smi = Chem.MolToSmiles(mol, canonical=True)
                except Exception:
                    try:
                        bad = (Chem.SanitizeFlags.SANITIZE_KEKULIZE |
                               Chem.SanitizeFlags.SANITIZE_SETAROMATICITY)
                        Chem.SanitizeMol(
                            mol,
                            sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ bad)
                        smi = Chem.MolToSmiles(mol, canonical=True)
                    except Exception:
                        smi = None

                if not smi:
                    # Own identity: never merge what we could not canonicalise.
                    n_fail += 1
                    smi = "\x00unparsed:%d:%d" % (n_atoms, start + r)
                if smi not in local:
                    local[smi] = len(local)
                ids.append(local[smi])

    order = sorted(local, key=local.get)
    return n_atoms, order, np.asarray(ids, dtype=np.int32), n_fail


def main():
    args = parse_args()
    import numpy as np

    shards = sorted(Path(args.data_path).glob("*.h5"),
                    key=lambda f: int(f.with_suffix("").name))
    if not shards:
        raise SystemExit("no *.h5 shards under %s" % args.data_path)

    if args.inspect:
        inspect(str(shards[0]))
        return

    out_path = Path(args.out)
    if out_path.suffix != ".npz":
        raise ValueError("Output filename must end in .npz")
    smiles_path = str(out_path) + ".smiles.gz"
    if out_path.exists() or Path(smiles_path).exists():
        raise FileExistsError("Existing index is preserved; use a new output path")

    n_workers = args.n_workers or min(os.cpu_count() or 1, 16)
    jobs = [(str(f), int(f.with_suffix("").name), args.charge_col, args.chunk)
            for f in shards]
    print("indexing %d shards with %d workers ..." % (len(jobs), n_workers))

    results = []
    if n_workers > 1:
        import multiprocessing as mp
        with mp.Pool(n_workers) as pool:
            for res in pool.imap_unordered(_shard_worker, jobs):
                results.append(res)
                print("  shard %3d done: %d rows, %d local molecules, %d unparsed"
                      % (res[0], len(res[2]), len(res[1]), res[3]), flush=True)
    else:
        for job in jobs:
            res = _shard_worker(job)
            results.append(res)
            print("  shard %3d done: %d rows, %d local molecules, %d unparsed"
                  % (res[0], len(res[2]), len(res[1]), res[3]), flush=True)

    # Merge local vocabularies into one global molecule id space.
    global_id = {}
    out = {}
    n_rows_total = 0
    n_fail_total = 0
    for n_atoms, order, ids, n_fail in sorted(results):
        remap = np.empty(len(order), dtype=np.int64)
        for i, smi in enumerate(order):
            gid = global_id.get(smi)
            if gid is None:
                gid = len(global_id)
                global_id[smi] = gid
            remap[i] = gid
        out["ids__%d" % n_atoms] = remap[ids]
        n_rows_total += len(ids)
        n_fail_total += n_fail

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **out)

    with gzip.open(smiles_path, "wt") as fh:
        for smi in sorted(global_id, key=global_id.get):
            fh.write(smi + "\n")

    n_mol = len(global_id)
    print("\nconformers indexed : %d" % n_rows_total)
    print("distinct molecules : %d" % n_mol)
    print("conformers/molecule: %.2f" % (n_rows_total / max(1, n_mol)))
    print("unparsed (own id)  : %d (%.4f%%)"
          % (n_fail_total, 100.0 * n_fail_total / max(1, n_rows_total)))
    print("\nwrote %s" % out_path)
    print("wrote %s" % smiles_path)
    print("\nnext: python tools/make_geom_split.py --index %s" % out_path)


if __name__ == "__main__":
    main()
