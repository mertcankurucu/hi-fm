"""Replay the paper's canonical molecule splits and training-only Hessian QC."""
import argparse
import copy
import gzip
import json
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np

from .common import file_digest, fresh_stage, publish, write_json
from .geom_filter import filter_training_rows
from .geom_manifest import build_manifest, canonical_digest

FRACTIONS = dict(zip(('10pct', '25pct', '50pct', '100pct'),
                     ('train_frac10', 'train_frac25', 'train_frac50', 'train')))
POST_QC_COUNTS = dict(zip(FRACTIONS, (452196, 1130170, 2262854, 4522204)))


def derive(raw_path, allowed, full_hashes, output, report_sha256):
    """Same intersection/identity mapping as the saved campaign's derive()."""
    raw_path, output = Path(raw_path), Path(output)
    child = copy.deepcopy(json.loads(raw_path.read_text()))
    output.mkdir()
    counts = dict.fromkeys(('train', 'val', 'test'), 0)
    identities = {s: set() for s in counts}
    for shard in child['shards']:
        shard['sha256'] = full_hashes[shard['name']]
        for split in counts:
            rows = np.load(raw_path.parent / shard['splits'][split], allow_pickle=False)
            ids = np.load(raw_path.parent / shard['molecule_ids'][split], allow_pickle=False)
            if split == 'train':
                if shard['n_atoms'] > 72 and len(rows):
                    raise ValueError('Training exceeds the paper 72-atom cap; no silent extra filtering')
                mask = np.isin(rows, allowed[shard['name']])
                rows, ids = rows[mask], ids[mask]
            for field, hashes, values in (('splits', 'split_sha256', rows),
                                           ('molecule_ids', 'molecule_id_sha256', ids)):
                relative = Path(field) / split / (shard['name'] + '.npy')
                (output / relative).parent.mkdir(parents=True, exist_ok=True)
                np.save(output / relative, values)
                shard[field][split] = relative.as_posix()
                shard[hashes][split] = file_digest(output / relative)
            shard['split_counts'][split] = len(rows)
            counts[split] += len(rows)
            identities[split].update(ids.tolist())
        shard['unused_count'] = shard['n_rows'] - sum(shard['split_counts'].values())
    child['conformer_counts'] = counts
    child['molecule_counts'] = {s: len(ids) for s, ids in identities.items()}
    child['campaign_training_max_atoms'] = 72
    child['hessian_filter'] = dict(threshold=1e-4, policy='intersection with once-filtered full training cohort',
                                    report_sha256=report_sha256)
    child.pop('manifest_sha256')
    child['manifest_sha256'] = canonical_digest(child)
    write_json(output / 'manifest.json', child)
    return child


def prepare(args):
    from rdkit import rdBase
    if rdBase.rdkitVersion != '2024.03.6':
        raise RuntimeError('Use the pinned training/data environment with RDKit 2024.03.6')
    data, output = Path(args.data_path).resolve(), Path(args.output).resolve()
    shards = sorted(data.glob('*.h5'))
    if not shards:
        raise FileNotFoundError('No GEOM Hessian shards. The download link is pending; ordinary GEOM lacks these tensors.')
    if bool(args.split_file) != bool(args.identity_index):
        raise ValueError('Supply both --split-file and --identity-index, or neither')
    if args.rebuild_splits and args.split_file:
        raise ValueError('Choose supplied canonical files OR --rebuild-splits, not both')
    if not args.split_file and not args.rebuild_splits:
        raise ValueError('Paper reproduction requires --split-file and --identity-index from the data release. '
                         'Use --rebuild-splits only for a separately labelled reconstruction.')
    if len({int(p.stem) for p in shards}) != len(shards):
        raise ValueError('Repeated atom-count shard names')
    # Validate shapes before spending time indexing every graph.
    for path in shards:
        with h5py.File(path, 'r') as handle:
            n = int(path.stem)
            count = len(handle['X'])
            expected = {'X': (count, n, 3), 'A': (count, n, n), 'hessian': (count, n, 3, n, 3)}
            if any(handle[key].shape != shape for key, shape in expected.items()):
                raise ValueError('Unexpected X/A/Hessian layout: ' + path.name)
            if handle['C'].ndim != 3 or handle['C'].shape[:2] != (count, n) or handle['C'].shape[2] < 2:
                raise ValueError('GEOM requires C[...,0] atomic number and C[...,1] formal charge')
    stage = fresh_stage(output)
    if args.split_file:
        split, index = Path(args.split_file).resolve(), Path(args.identity_index).resolve()
        membership_origin = 'supplied canonical files; content checksums recorded'
    else:
        split, index = stage / 'geom_split.npz', stage / 'geom_smiles_index.npz'
        subprocess.run([sys.executable, '-B', '-m', 'hifm_data.geom_index', '--data-path', str(data),
                        '--out', str(index), '--charge-col', '1', '--n-workers', str(args.workers)], check=True)
        with gzip.open(str(index) + '.smiles.gz', 'rt') as handle:
            unresolved = [i for i, line in enumerate(handle) if line.startswith('\x00unparsed:')]
        if len(unresolved) != 109:
            raise ValueError('Synthetic identity count differs from the original 109; no new cohort issued')
        subprocess.run([sys.executable, '-B', '-m', 'hifm_data.geom_split', '--index', str(index),
                        '--out', str(split), '--seed', '42', '--subset-seed', '0',
                        '--train-fractions', '0.10', '0.25', '0.50'], check=True)
        membership_origin = 'rebuilt using original identity/split code; historical byte identity not certified'
        write_json(stage / 'synthetic_identities.json', dict(molecule_ids=unresolved,
            note='Original unique-row fallback retained. Actual chemical-identity disjointness is not guaranteed for these rows.'))
    raw = {}
    for fraction in ('100pct', '10pct', '25pct', '50pct'):
        raw[fraction] = stage / 'canonical' / fraction / 'manifest.json'
        build_manifest(argparse.Namespace(data_path=str(data), split_file=str(split), identity_index=str(index),
            train_split=FRACTIONS[fraction], output=str(raw[fraction]), skip_hdf5_hash=fraction != '100pct',
            require_expected_counts=True))
    full = json.loads(raw['100pct'].read_text())
    allowed, excluded = {}, []
    for shard in full['shards']:
        rows = np.load(raw['100pct'].parent / shard['splits']['train'], allow_pickle=False)
        if shard['n_atoms'] > 72 and len(rows):
            raise ValueError('Source training split exceeds 72 atoms')
        with h5py.File(data / shard['name'], 'r') as handle:
            allowed[shard['name']], rejected = filter_training_rows(handle['hessian'], rows, shard['name'], 128, 1e-4)
        excluded.extend(rejected)
    report = stage / 'excluded_hessians.json'
    write_json(report, dict(split='train', threshold=1e-4, excluded=excluded, excluded_count=len(excluded)))
    hashes = {s['name']: s['sha256'] for s in full['shards']}
    counts = {}
    for fraction in FRACTIONS:
        child = derive(raw[fraction], allowed, hashes, stage / fraction, file_digest(report))
        counts[fraction] = child['conformer_counts']
        if counts[fraction] != dict(train=POST_QC_COUNTS[fraction], val=563401, test=565497):
            raise ValueError('Post-QC counts differ from the paper: ' + fraction)
    # Check source immutability before publishing, rather than trusting filenames.
    for name, expected in hashes.items():
        if file_digest(data / name) != expected:
            raise ValueError('A source shard changed during preprocessing: ' + name)
    # Inputs are never changed. Manifests and indices remain portable; creation paths are provenance only.
    write_json(stage / 'data_ready.json', dict(complete=True, dataset='geom', counts=counts,
        manifests={f: f + '/manifest.json' for f in FRACTIONS}, membership_origin=membership_origin,
        rdkit_version=rdBase.rdkitVersion, excluded_training_hessians=len(excluded),
        identity_index_sha256=file_digest(index), canonical_split_sha256=file_digest(split),
        warning='No Hessians computed. Synthetic-identity fallback is retained, not hidden.'))
    publish(stage, output)
    print('GEOM READY:', output, json.dumps(counts), flush=True)
