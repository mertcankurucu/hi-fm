"""Public vacuum Hessians + frozen paper graph labels -> four trainable cohorts.

Uses the same labels_from_entry, hessian_eigensystem and split validators as
the saved-run implementation. No graph inference, data redraw, rescaling of
raw coordinates, or additional QC exclusions are allowed here.
"""
import gzip
import hashlib
import json
import os
from pathlib import Path

from .common import download_checked, extract_vacuum, file_digest, fresh_stage, publish, write_json

RAW_URL = 'https://ndownloader.figshare.com/files/49271011'
RAW_MD5 = 'f3e36130e5cc47021ab403767a19ddf7'
RAW_BYTES = 6281831499
ROW_COUNT = 41645
LABEL_SHA256 = '81831bb25f43822a001ea829f8db1b8057aa569dd0b63caf8422c88b2a78fc23'


def load_labels():
    source = Path(__file__).parent / 'assets/qm9_labels.json.gz'
    if file_digest(source) != LABEL_SHA256:
        raise ValueError('Bundled paper labels were changed')
    value = json.loads(gzip.decompress(source.read_bytes()))
    if value.get('schema') != 'hifm-paper-qm9-labels-v1':
        raise ValueError('Unknown label metadata schema')
    from semlaflow.data.qm9_campaign import validate_plan
    validate_plan(value['plan'])
    rows = set().union(*map(set, value['plan']['fraction_splits']['100pct'].values()))
    if set(value['labels']) != {str(row) for row in rows}:
        raise ValueError('Frozen labels do not cover the exact paper cohort')
    for row in rows:
        entry = value['labels'][str(row)]
        if entry['row'] != row or entry['qm9_id'] != value['plan']['qm9_ids'][row]:
            raise ValueError('Frozen row/identity mismatch')
    return value


def write_pack(data, labels, plan, path, audit_path):
    import h5py
    import numpy as np
    from semlaflow.data.hessian_qm9 import hessian_eigensystem, qm9_id
    from semlaflow.data.qm9_qc import labels_from_entry

    if len(data) != ROW_COUNT:
        raise ValueError('Expected the original 41,645 vacuum records')
    active = sorted(map(int, labels))
    lengths = []
    # Check all named rows, including QC-excluded ones: row numbers alone are not identities.
    for row, record in enumerate(data.select_columns(['label', 'atomic_numbers'])):
        if qm9_id(record['label']) != plan['qm9_ids'][row]:
            raise ValueError(f'Public archive row ordering/identity differs at row {row}')
        lengths.append(len(record['atomic_numbers']))
    if len(lengths) != ROW_COUNT:
        raise ValueError('Incomplete vacuum row metadata')
    audit = dict(complete=False, accepted=[], exclusions=plan['exclusions'])
    try:
        with h5py.File(path, 'x') as handle:
            for number, row in enumerate(active):
                record = data[row]
                label = labels_from_entry(record, labels[str(row)])
                if label['smiles'] != plan['smiles'][row]:
                    raise ValueError(f'Chemical identity changed at row {row}')
                values, vectors, error = hessian_eigensystem(record)
                group = handle.create_group(str(row))
                for key in ('coords', 'atomics', 'charges', 'bond_indices', 'bond_types'):
                    group.create_dataset(key, data=label[key], compression='lzf')
                group.create_dataset('eigvals', data=values, compression='lzf')
                group.create_dataset('eigvecs', data=vectors, compression='lzf')
                audit['accepted'].append(dict(row=row, qm9_id=plan['qm9_ids'][row],
                    raw_hessian_sha256=hashlib.sha256(np.asarray(record['hessian'], dtype='<f8').tobytes()).hexdigest(),
                    hessian_reconstruction_error=error))
                if number % 500 == 0:
                    print(f'QM9 labels/Hessians: {number + 1}/{len(active)}', flush=True)
    except Exception as exc:
        audit['error'] = f'{type(exc).__name__}: {exc}'
        write_json(audit_path, audit)
        raise RuntimeError('Preparation stopped; no new exclusions or training manifests issued') from exc
    audit['complete'] = True
    write_json(audit_path, audit)
    return lengths, active


def prepare(args):
    import h5py
    import numpy as np
    from rdkit import rdBase
    from datasets import load_from_disk
    from semlaflow.data.hessian_qm9 import json_digest, read_manifest
    from semlaflow.data.qm9_campaign import FRACTIONS, SCHEMA

    if rdBase.rdkitVersion != '2024.03.6':
        raise RuntimeError('Use semlaflow/environment.yaml: paper pack validation requires RDKit 2024.03.6')
    output, cache = Path(args.output).resolve(), Path(args.cache).resolve()
    if output.exists():
        raise FileExistsError(f'Output exists; preserved without changes: {output}')
    metadata = load_labels()
    plan, labels = metadata['plan'], metadata['labels']
    archive = download_checked(RAW_URL, cache / 'hessian_qm9_DatasetDict.zip', RAW_MD5, 'md5', args.download)
    if archive.stat().st_size != RAW_BYTES:
        raise ValueError('Wrong raw archive length')
    # Always freshly extract from the verified archive; an altered extracted cache is never trusted.
    stage = fresh_stage(output)
    raw = extract_vacuum(archive, stage / 'raw_vacuum')
    data = load_from_disk(str(raw))
    lengths, active = write_pack(data, labels, plan, stage / 'molecules.h5', stage / 'preparation_audit.json')
    source_files = {p.relative_to(stage).as_posix(): file_digest(p) for p in sorted(raw.rglob('*')) if p.is_file()}
    common = dict(schema=SCHEMA, complete=True, plan=plan, pack='molecules.h5',
        pack_sha256=file_digest(stage / 'molecules.h5'), audit_sha256=file_digest(stage / 'preparation_audit.json'),
        prepared_rows=active, hessians_checked=len(active), qm9_ids=plan['qm9_ids'],
        lengths=lengths, smiles=plan['smiles'], rdkit_version=rdBase.rdkitVersion,
        label_rdkit_version=metadata['label_rdkit_version'], label_bundle_sha256=LABEL_SHA256,
        public_source=dict(url=RAW_URL, md5=RAW_MD5, size=RAW_BYTES), raw_files_sha256=source_files,
        units=dict(positions='angstrom', hessian='eV/angstrom^2'),
        hessian_layout='N,3,N,3-direct-reshape-real-atoms-eigh-no-mass-weighting',
        hessian_threshold=1e-4, split_seed=42, subset_seed=0,
        preparation_software=dict(numpy=np.__version__, h5py=h5py.__version__),
        source_bundle_sha256=metadata['source_bundle_sha256'],
        provenance='Paper labels, exact paper memberships; locally rebuilt eigensystems and manifests')
    for fraction, amount in FRACTIONS.items():
        folder = stage / fraction
        folder.mkdir()
        # Same filesystem: a hard link avoids four copies, and keeps the unchanged loader's local-pack contract.
        os.link(stage / 'molecules.h5', folder / 'molecules.h5')
        manifest = dict(common, fraction_label=fraction, train_fraction=amount,
                        splits=plan['fraction_splits'][fraction], counts=plan['counts'][fraction])
        manifest['manifest_sha256'] = json_digest(manifest)
        write_json(folder / 'manifest.json', manifest)
        read_manifest(folder / 'manifest.json', verify_pack=False)
    write_json(stage / 'data_ready.json', dict(complete=True, dataset='qm9', counts=plan['counts'],
        manifests={f: f + '/manifest.json' for f in FRACTIONS},
        label_metadata_sha256=LABEL_SHA256, raw_archive_md5=RAW_MD5,
        note='Manifest hashes differ from historical cluster artifacts; no training or scoring performed.'))
    publish(stage, output)
    print('QM9 READY:', output, json.dumps(plan['counts']), flush=True)
