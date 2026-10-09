"""Scoring, reference and population kernels of the final evaluation.

The function bodies are unchanged copies of the evaluated implementation; only
import locations and error messages differ. tests/test_source_parity.py pins them.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch


def geometry_no_rmsd(mols, progress=print):
    """Original geometry estimator, with ONLY RMSD and its coverage removed."""
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem
    counts = dict(generated=len(mols), constructed_and_sanitised=0, mmff_parameters=0,
                  finite_initial_energy=0, finite_relaxed_energy=0, optimization_converged=0)
    energies, strain = [], []
    started = time.monotonic()
    for index, original in enumerate(mols):
        if index % 250 == 0:
            progress('geometry {}/{}; {:.1f}s'.format(index, len(mols), time.monotonic() - started))
        if original is None:
            continue
        try:
            mol = Chem.Mol(original)
            Chem.SanitizeMol(mol)
            counts['constructed_and_sanitised'] += 1
            if not AllChem.MMFFHasAllMoleculeParams(mol):
                continue
            props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant='MMFF94')
            field = AllChem.MMFFGetMoleculeForceField(mol, props)
            if field is None:
                continue
            counts['mmff_parameters'] += 1
            energy = field.CalcEnergy()
            if not np.isfinite(energy):
                continue
            counts['finite_initial_energy'] += 1
            energies.append(float(energy / mol.GetNumAtoms()))
            status = AllChem.MMFFOptimizeMolecule(mol, mmffVariant='MMFF94', maxIters=1000)
            relaxed = AllChem.MMFFGetMoleculeForceField(mol, props).CalcEnergy()
            if not np.isfinite(relaxed):
                continue
            counts['finite_relaxed_energy'] += 1
            if status != 0:
                continue
            counts['optimization_converged'] += 1
            strain.append(float((energy - relaxed) / mol.GetNumAtoms()))
        except (ValueError, RuntimeError, OverflowError):
            continue
    mean = lambda values: float(np.mean(values)) if values else None
    return {'energy-per-atom': mean(energies), 'converged-strain-per-atom': mean(strain),
            'coverage': counts,
            'coverage_fractions': {k: v / len(mols) for k, v in counts.items() if k != 'generated'}}


def restore_stats(value):
    from hifm_eval.midi import empty_stats
    result = empty_stats()
    for key in ('lengths', 'angles', 'valencies'):
        result[key] = {int(z): Counter({int(b): n for b, n in counts.items()})
                       for z, counts in value[key].items()}
    for key in ('atom_counts', 'bond_counts'):
        result[key] = Counter({int(k): n for k, n in value[key].items()})
    result.update(n_mols=value['n_mols'], n_pairs=value['n_pairs'])
    return result


def reference_records(pack_path, rows, lengths):
    """Read held-out reference geometry and stored labels in original atom order (Angstrom)."""
    import h5py
    import numpy as np
    with h5py.File(pack_path, 'r') as pack:
        for row in rows:
            group = pack[str(row)]
            xyz, z = group['coords'][:], group['atomics'][:]
            edges, types = group['bond_indices'][:], group['bond_types'][:]
            n = lengths[row]
            if (xyz.shape != (n, 3) or z.shape != (n,) or not np.isfinite(xyz).all()
                    or edges.shape != (len(types), 2) or not np.isin(z, [1, 6, 7, 8, 9]).all()):
                raise ValueError('Malformed reference record ' + str(row))
            adj = np.zeros((n, n), dtype=np.int64)
            for (i, j), order in zip(edges, types):
                if not (0 <= i < n and 0 <= j < n and i != j and order in (1, 2, 3, 4)):
                    raise ValueError('Unsupported stored reference bond')
                if adj[i, j] != 0:
                    raise ValueError('Repeated stored reference bond')
                adj[i, j] = adj[j, i] = order
            yield row, xyz, z, adj


def reference_digest(records, accumulate_stats=False):
    """Content hash of the reference records; equal hashes mean identical references."""
    import numpy as np
    from hifm_eval.midi import accumulate, empty_stats, mol_from_dense_adjacency
    h, stats = hashlib.sha256(), empty_stats()
    for row, xyz, z, adj in records:
        for value, dtype in (([row, len(z)], '<i8'), (xyz, '<f8'), (z, '<i8'), (adj, '<i8')):
            h.update(np.asarray(value, dtype=dtype).tobytes())
        if accumulate_stats:
            accumulate(mol_from_dense_adjacency(xyz, z, adj), stats)
    return h.hexdigest(), stats


def decoded(chunks, numbers):
    import numpy as np
    for chunk in chunks:
        for i in range(len(chunk['coords'])):
            mask = chunk['mask'][i].bool()
            xyz = chunk['coords'][i][mask].numpy()
            atomics = chunk['atomics'][i][mask]
            bonds = chunk['bonds'][i][mask][:, mask]
            finite = (np.isfinite(xyz).all() and np.isfinite(atomics.numpy()).all()
                      and np.isfinite(bonds.numpy()).all())
            z = np.asarray(numbers)[atomics.argmax(-1).numpy()]
            adj = np.tril(bonds.argmax(-1).numpy(), k=-1)
            yield xyz, z, adj + adj.T, finite


def accumulate_predictions(chunks, numbers, progress=None):
    import numpy as np
    from hifm_eval.midi import accumulate, empty_stats, mol_from_dense_adjacency
    stats, failures = empty_stats(), Counter()
    attempted = angles_possible = 0
    for xyz, z, adj, finite in decoded(chunks, numbers):
        attempted += 1
        if not finite:
            failures['nonfinite_prediction'] += 1
        elif np.any(z == 0):
            failures['predicted_special_atom_token'] += 1
        else:
            mol = mol_from_dense_adjacency(xyz, z, adj)
            accumulate(mol, stats)  # Includes graph-invalid molecules. Never sanitise.
            degrees = (adj != 0).sum(1)
            angles_possible += int(sum(int(d) * (int(d) - 1) // 2 for d in degrees))
        if progress and attempted % 500 == 0:
            progress(attempted)
    measured_angles = sum(sum(x.values()) for x in stats['angles'].values())
    coverage = dict(attempted=attempted, included=stats['n_mols'], failures=dict(failures),
                    graph_sanitization_filter=False, bonds=sum(stats['bond_counts'].values()),
                    angles_possible=angles_possible, angles_measured=measured_angles,
                    undefined_degenerate_angles=angles_possible - measured_angles)
    return stats, coverage


def canonical_digest(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def select_reference_rows(manifest_path: Path, split: str, n_molecules: int, seed: int):
    manifest = json.loads(manifest_path.read_text())
    claimed = manifest.get("manifest_sha256")
    unsigned = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if claimed != canonical_digest(unsigned):
        raise ValueError("Manifest digest mismatch")
    if manifest.get("manifest_kind") != "canonical-molecule-split":
        raise ValueError("Shared paper evaluation requires a canonical molecule-level manifest")

    molecule_ids = []
    shard_indices = []
    rows = []
    for shard_idx, shard in enumerate(manifest["shards"]):
        mol_relative = shard.get("molecule_ids", {}).get(split)
        row_relative = shard.get("splits", {}).get(split)
        if mol_relative is None or row_relative is None:
            continue
        shard_rows = np.load(manifest_path.parent / row_relative)
        shard_molecule_ids = np.load(manifest_path.parent / mol_relative)
        if shard_rows.shape != shard_molecule_ids.shape:
            raise ValueError(f"Row/molecule-ID shape mismatch for {shard['name']}:{split}")
        molecule_ids.append(shard_molecule_ids.astype(np.int64, copy=False))
        rows.append(shard_rows.astype(np.int64, copy=False))
        shard_indices.append(np.full(len(shard_rows), shard_idx, dtype=np.int16))

    molecule_ids = np.concatenate(molecule_ids)
    rows = np.concatenate(rows)
    shard_indices = np.concatenate(shard_indices)
    order = np.argsort(molecule_ids, kind="stable")
    sorted_ids = molecule_ids[order]
    unique_ids, starts, counts = np.unique(sorted_ids, return_index=True, return_counts=True)
    if n_molecules > len(unique_ids):
        raise ValueError(f"Requested {n_molecules} references but split contains {len(unique_ids)} molecules")

    rng = np.random.default_rng(seed)
    chosen_groups = rng.choice(len(unique_ids), n_molecules, replace=False)
    offsets = np.asarray([rng.integers(int(counts[group])) for group in chosen_groups], dtype=np.int64)
    selected = order[starts[chosen_groups] + offsets]
    records = [
        {
            "molecule_id": int(molecule_ids[index]),
            "shard_index": int(shard_indices[index]),
            "row": int(rows[index]),
        }
        for index in selected
    ]
    return manifest, records


def geom_reference_records(manifest, records, data_path):
    import h5py
    grouped, values = {}, [None]*len(records)
    for i, r in enumerate(records):
        grouped.setdefault(r['shard_index'], []).append((i, r['row']))
    for s, items in grouped.items():
        shard = manifest['shards'][s]
        items = sorted(items, key=lambda x: x[1])
        rows = np.asarray([row for _, row in items])
        with h5py.File(Path(data_path)/shard['name'], 'r') as h:
            xyz, features, adj = np.asarray(h['X'][rows]), np.asarray(h['C'][rows]), np.asarray(h['A'][rows])
        for k, (i, _) in enumerate(items):
            z = features[k, :, 0]
            if not np.allclose(z, np.rint(z)) or not np.isfinite(xyz[k]).all():
                raise ValueError('Invalid reference atoms/coordinates')
            a = adj[k].copy(); a[np.isclose(a, 1.5)] = 4
            values[i] = (xyz[k], z.astype(int), a)
    return values


def validate_chunks(chunks, expected_lengths, vocab_size, count):
    sizes = []
    for c in chunks:
        if set(c) != {'coords', 'atomics', 'bonds', 'charges', 'mask'}:
            raise ValueError('Unexpected generated tensor fields')
        b, n = c['mask'].shape
        if (c['coords'].shape != (b,n,3) or c['atomics'].shape != (b,n,vocab_size)
                or c['bonds'].shape != (b,n,n,5) or c['charges'].shape != (b,n,7)
                or not bool(torch.all((c['mask'] == 0) | (c['mask'] == 1)))
                or not bool(torch.all(c['mask'].sum(-1) > 0))):
            raise ValueError('Malformed generated population')
        sizes.extend(c['mask'].sum(-1).to(torch.int64).tolist())
    if len(sizes) != count or Counter(sizes) != Counter(expected_lengths):
        raise ValueError('Generated count/size distribution differs from the prepared size draw')
