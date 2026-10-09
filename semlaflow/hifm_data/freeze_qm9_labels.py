"""Export compact, immutable paper label metadata from the archived label audit.

Maintainer utility only. End users use the bundled metadata, not this command.
No coordinates, Hessian tensors, checkpoints or machine paths are exported.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def freeze(source, output):
    source, output = Path(source), Path(output)
    bundle = json.loads((source / 'campaign_labels.json').read_text(encoding='utf-8'))
    if bundle['bundle_sha256'] != digest({k: v for k, v in bundle.items() if k != 'bundle_sha256'}):
        raise ValueError('Source bundle checksum mismatch')
    label_bytes = (source / 'source_labels.json.gz').read_bytes()
    if hashlib.sha256(label_bytes).hexdigest() != bundle['files_sha256']['source_labels.json.gz']:
        raise ValueError('Source labels checksum mismatch')
    entries = json.loads(gzip.decompress(label_bytes))
    keys = ('row', 'qm9_id', 'atomics', 'charges', 'bond_indices', 'bond_types', 'smiles')
    labels = {k: {f: e[f] for f in keys} for k, e in entries.items()}
    payload = dict(schema='hifm-paper-qm9-labels-v1', plan=bundle['plan'], labels=labels,
                   source_bundle_sha256=bundle['bundle_sha256'],
                   label_rdkit_version=bundle['rdkit_version'],
                   source_label_sha256=bundle['files_sha256']['source_labels.json.gz'],
                   source_reconciliation_sha256=bundle['reconciliation_code_sha256'],
                   label_sources_sha256=bundle['sources_sha256'])
    data = gzip.compress(json.dumps(payload, separators=(',', ':'), allow_nan=False).encode(), mtime=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as handle:
        handle.write(data)
    print(json.dumps(dict(file=output.name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                          labels=len(labels), counts=bundle['plan']['counts']), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    freeze(a.source, a.output)
