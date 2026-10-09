"""Freeze the held-out W1 references and the generation size draws of one dataset split.

QM9: every record of the split is the fixed W1 reference; per generation seed,
10,000 molecule sizes are drawn with replacement. GEOM: per generation seed,
10,000 molecule identities (one conformer each) form the W1 reference and an
independent draw of 10,000 identities without replacement sets the sizes.
Both are shared by every method and training fraction.
"""
import hashlib
from pathlib import Path

import numpy as np

from hifm_eval import kernels
from hifm_eval.midi import accumulate, empty_stats, mol_from_dense_adjacency
from hifm_eval.protocol import (COUNT, DATASETS, FRACTIONS, GENERATION_SEEDS, PAPER_MANIFEST_SHA256,
                                PAPER_MEMBERSHIP_SHA256, QM9_TEST_RECORDS, SAMPLING, SPLITS, environment,
                                evaluation_source, freeze, membership_digest, read, sha)


def vocab_metadata():
    from rdkit import Chem
    from semlaflow import scriptutil as util
    vocab = util.build_vocab()
    tokens = vocab.tokens_from_indices(list(range(vocab.size)))
    numbers = [0 if s in ('<PAD>', '<MASK>') else Chem.GetPeriodicTable().GetAtomicNumber(s) for s in tokens]
    return vocab, tokens, numbers


def validate_qm9_splits(manifests, paper):
    heldout = None
    for f, m in manifests.items():
        splits = {s: set(m['splits'][s]) for s in ('train', 'val', 'test')}
        ids = {s: {m['smiles'][i] for i in rows} for s, rows in splits.items()}
        for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
            if splits[a] & splits[b] or ids[a] & ids[b]:
                raise ValueError('QM9 held-out chemical/row overlap')
        current = (m['splits']['val'], m['splits']['test'])
        if heldout is not None and current != heldout:
            raise ValueError('Held-out membership differs across fractions')
        heldout = current
        if paper and len(m['splits']['test']) != QM9_TEST_RECORDS:
            raise ValueError('Expected the 4,151-record QM9 test set')


def qm9_references(paths, split, reference_fraction, vocab):
    from semlaflow.data.hessian_qm9 import HessianQM9Dataset, read_manifest
    manifests = {f: read_manifest(paths[f], verify_pack=False) for f in paths}
    paper = all(m['manifest_sha256'] == PAPER_MANIFEST_SHA256['qm9'].get(f) for f, m in manifests.items())
    validate_qm9_splits(manifests, paper)
    packs, common_hash, reference = {}, None, None
    for f, m in manifests.items():
        path = (Path(paths[f]).parent/m['pack']).resolve()
        if str(path) not in packs:
            if sha(path) != m['pack_sha256']:
                raise ValueError('QM9 label pack hash differs')
            current, stats = kernels.reference_digest(
                kernels.reference_records(path, m['splits'][split], m['lengths']), accumulate_stats=True)
            if common_hash is not None and current != common_hash:
                raise ValueError('QM9 reference geometry/labels differ across packs')
            common_hash, reference = current, stats
            packs[str(path)] = dict(sha256=m['pack_sha256'], reference_sha256=current)
    records = len(manifests[reference_fraction]['splits'][split])
    if reference['n_mols'] != records:
        raise ValueError('Incomplete QM9 reference')
    refs = {str(s): dict(stats=reference, content_sha256=common_hash, count=records) for s in GENERATION_SEEDS}
    samples = {}
    ds = HessianQM9Dataset(paths[reference_fraction], split, vocab=vocab, load_hessian=False,
                          augment_rotation=False, verify_pack=False)
    try:
        for s in GENERATION_SEEDS:
            np.random.seed(s)
            selected = ds.sample(COUNT, replacement=True)
            samples[str(s)] = dict(rows=selected.rows.tolist(), lengths=selected.lengths.tolist())
            selected.close()
    finally:
        ds.close()
    audit = dict(records=records, paper_manifests=paper, packs=packs,
                 reference=f'all {records} {split} records; the same histogram for every model and generation seed',
                 size_draw=f'{COUNT} {split} molecule sizes drawn with replacement per generation seed',
                 overlap_policy='disjoint prepared canonical SMILES and row IDs')
    return refs, samples, audit


def assert_memberships(paths):
    """Identical raw data and held-out rows across fractions; nested, leakage-free training cohorts."""
    from geom_core.data import checked_manifest
    previous, previous_ids, source, heldout = set(), {}, None, None
    for fraction in [f for f in FRACTIONS if f in paths]:
        path = Path(paths[fraction]); value = checked_manifest(path)
        this_source = ({s["name"]: (s["sha256"], s["n_rows"], s["n_atoms"]) for s in value["shards"]},
                       value["canonical_split"]["sha256"], value["identity_index"]["sha256"])
        if source is not None and this_source != source:
            raise ValueError("Raw data or canonical identity/split sources differ across fractions")
        source = this_source
        memberships, rowsets, row_ids = {}, {}, {}
        for split in ("train", "val", "test"):
            rows, ids = {}, {}
            for shard in value["shards"]:
                rows[shard["name"]] = np.load(path.parent / shard["splits"][split])
                ids[shard["name"]] = np.load(path.parent / shard["molecule_ids"][split])
            row_ids[split] = {(name, int(row)): int(identity) for name in rows
                              for row, identity in zip(rows[name], ids[name])}
            memberships[split] = set(np.concatenate(list(ids.values())).tolist())
            rowsets[split] = {(name, int(row)) for name, indexes in rows.items() for row in indexes}
            if sum(map(len, rows.values())) != len(rowsets[split]):
                raise ValueError("Repeated row")
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            if memberships[a] & memberships[b]:
                raise ValueError("Molecule-identity leakage")
        if not previous <= rowsets["train"]:
            raise ValueError("Training fractions are not nested")
        if any(row_ids["train"].get(row) != identity for row, identity in previous_ids.items()):
            raise ValueError("Training identity assignment changed across fractions")
        previous, previous_ids = rowsets["train"], row_ids["train"]
        current = (row_ids["val"], row_ids["test"])
        if heldout is not None and current != heldout:
            raise ValueError("Held-out rows differ across fractions")
        heldout = current


def geom_references(paths, split, reference_fraction, vocab, data_path):
    from geom_core.data import checked_manifest
    from semlaflow.data.az_geom import AZGeomHessianDataset
    from semlaflow.scriptutil import GEOM_COORDS_STD_DEV
    for f in paths:
        checked_manifest(paths[f])
    assert_memberships(paths)
    manifest_path = Path(paths[reference_fraction])
    refs, samples = {}, {}
    ds = AZGeomHessianDataset(data_path, manifest_path, split, vocab=vocab, n_bonds=5,
                              coord_std=GEOM_COORDS_STD_DEV, load_hessian=False, charge_column=1,
                              assume_neutral_charges=False, augment_rotation=False)
    try:
        identities = np.unique(ds.molecule_ids)
        if len(identities) < COUNT:
            raise ValueError(f'The {split} cohort has fewer than 10,000 identities; no other split is substituted')
        for s in GENERATION_SEEDS:
            m, records = kernels.select_reference_rows(manifest_path, split, COUNT, s)
            stats = empty_stats()
            values = kernels.geom_reference_records(m, records, data_path)
            h = hashlib.sha256()
            for xyz, z, a in values:
                for v in (xyz, z, a):
                    h.update(np.asarray(v, dtype='<f8').tobytes())
                accumulate(mol_from_dense_adjacency(xyz, z, a), stats)
            if stats['n_mols'] != COUNT:
                raise ValueError('Incomplete GEOM W1 reference')
            refs[str(s)] = dict(stats=stats, content_sha256=h.hexdigest(), records=records, count=COUNT)
            np.random.seed(s)
            selected = ds.sample_molecules(COUNT, replacement=False)
            samples[str(s)] = dict(indices=selected.indices.tolist(),
                                   molecule_ids=selected.molecule_ids.tolist(), lengths=selected.lengths.tolist())
        audit = dict(records=len(ds), identities=len(identities), data_path=str(Path(data_path).resolve()),
                     paper_manifests=all(read(paths[f])['manifest_sha256'] == PAPER_MANIFEST_SHA256['geom'].get(f)
                                         for f in paths),
                     membership_audit='all given fractions' if len(paths) > 1 else 'single manifest',
                     reference=f'{COUNT} {split} identities and one conformer each, drawn per generation seed',
                     size_draw=f'{COUNT} {split} identities without replacement per generation seed',
                     overlap_policy='disjoint recorded canonical molecular identities')
    finally:
        ds.close()
    return refs, samples, audit


def prepare(dataset, split, manifests, out, data_path=None, reference_fraction='10pct'):
    if dataset not in DATASETS or split not in SPLITS:
        raise ValueError('Unknown dataset or split')
    if not manifests or set(manifests) - set(FRACTIONS) or reference_fraction not in manifests:
        raise ValueError(f'Manifests are keyed by {FRACTIONS} and must include the reference fraction')
    if (dataset == 'geom') != (data_path is not None):
        raise ValueError('--data-path is required for GEOM and not used for QM9')
    paths = {f: str(Path(manifests[f]).resolve()) for f in FRACTIONS if f in manifests}
    vocab, tokens, numbers = vocab_metadata()
    if dataset == 'qm9':
        refs, samples, audit = qm9_references(paths, split, reference_fraction, vocab)
    else:
        refs, samples, audit = geom_references(paths, split, reference_fraction, vocab, data_path)
    values = {f: read(p) for f, p in paths.items()}
    entries = {f: dict(path=p, file_sha256=sha(p), manifest_sha256=values[f]['manifest_sha256'],
                       membership_sha256=membership_digest(dataset, values[f])) for f, p in paths.items()}
    audit['paper_membership'] = all(e['membership_sha256'] == PAPER_MEMBERSHIP_SHA256[dataset].get(f)
                                    for f, e in entries.items())
    out = Path(out)
    freeze(out/'prepared.json', dict(
        _complete=True, dataset=dataset, split=split, count=COUNT, generation_seeds=list(GENERATION_SEEDS),
        sampling=SAMPLING, reference_fraction=reference_fraction, manifests=entries, references=refs,
        generation_references=samples, vocabulary=tokens, atom_numbers=numbers, split_audit=audit,
        evaluation_source=evaluation_source(), environment=environment()))
    print('PREPARED', dataset, split, 'references and size draws for', sorted(entries), flush=True)
    return out/'prepared.json'


def load_prepared(eval_dir):
    path = Path(eval_dir)/'prepared.json'
    value = read(path)
    if not value.get('_complete') or value['dataset'] not in DATASETS or value['split'] not in SPLITS:
        raise ValueError('Incomplete evaluation preparation: ' + str(path))
    return value, sha(path)
