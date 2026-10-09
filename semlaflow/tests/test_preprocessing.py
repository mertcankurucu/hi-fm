"""Small CPU checks: no public downloads, full dataset preparation or training."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import h5py
import numpy as np

from hifm_data.common import download_checked, extract_vacuum, fresh_stage
from hifm_data.geom import derive
from hifm_data.geom_filter import classify_hessian, filter_training_rows
from hifm_data.geom_manifest import _canonical_memberships
from hifm_data.qm9 import load_labels, write_pack
from semlaflow.data.hessian_qm9 import hessian_eigensystem, json_digest
from semlaflow.data.qm9_campaign import validate_plan


class Preprocessing(unittest.TestCase):
    def test_frozen_labels_cover_exact_paper_cohorts(self):
        value = load_labels()
        plan = value['plan']
        validate_plan(plan)
        self.assertEqual(len(value['labels']), 41481)
        previous = set()
        for fraction, n in (('10pct', 3100), ('25pct', 7743), ('50pct', 15491), ('100pct', 30974)):
            splits = plan['fraction_splits'][fraction]
            self.assertEqual(list(map(len, (splits['train'], splits['val'], splits['test']))), [n, 6356, 4151])
            self.assertTrue(previous <= set(splits['train']))
            previous = set(splits['train'])
            for left, right in (('train', 'val'), ('train', 'test'), ('val', 'test')):
                a = {value['labels'][str(row)]['smiles'] for row in splits[left]}
                b = {value['labels'][str(row)]['smiles'] for row in splits[right]}
                self.assertFalse(a & b)

    def test_altered_split_is_rejected_not_redrawn(self):
        plan = copy.deepcopy(load_labels()['plan'])
        plan['fraction_splits']['10pct']['train'][0] = plan['fraction_splits']['10pct']['val'][0]
        with self.assertRaises(ValueError):
            validate_plan(plan)

    def test_download_is_opt_in_and_cache_checked(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'data.zip'
            with self.assertRaises(FileNotFoundError):
                download_checked('https://invalid.example/source', path, 'a' * 64)
            path.write_bytes(b'original')
            digest = hashlib.sha256(b'original').hexdigest()
            self.assertEqual(download_checked('https://invalid.example/source', path, digest), path)
            with self.assertRaises(ValueError):
                download_checked('https://invalid.example/source', path, 'b' * 64, download=True)
            self.assertEqual(path.read_bytes(), b'original')
            with self.assertRaises(FileExistsError):
                fresh_stage(path)

    def test_zip_extraction_is_vacuum_only_and_blocks_traversal(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / 'data.zip'
            with zipfile.ZipFile(archive, 'w') as handle:
                handle.writestr('DatasetDict/vacuum/dataset_info.json', '{}')
                handle.writestr('DatasetDict/vacuum/data.arrow', 'vacuum')
                handle.writestr('DatasetDict/water/data.arrow', 'water')
            extract_vacuum(archive, root / 'out')
            self.assertEqual((root / 'out/data.arrow').read_text(), 'vacuum')
            self.assertEqual(len(list((root / 'out').iterdir())), 2)
            with zipfile.ZipFile(root / 'bad.zip', 'w') as handle:
                handle.writestr('vacuum/../../outside', 'bad')
            with self.assertRaises(ValueError):
                extract_vacuum(root / 'bad.zip', root / 'bad')
            self.assertFalse((root / 'outside').exists())

    def test_qm9_packs_preserve_coordinates_graph_and_eigensystem(self):
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from semlaflow.util.rdkit import BOND_IDX_MAP
        mol = Chem.AddHs(Chem.MolFromSmiles('CO'))
        self.assertEqual(AllChem.EmbedMolecule(mol, randomSeed=7), 0)
        Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
        z = [a.GetAtomicNum() for a in mol.GetAtoms()]
        xyz = np.asarray(mol.GetConformer().GetPositions())
        hessian = np.diag(np.arange(1, 3 * len(z) + 1, dtype=float)).reshape(len(z), 3, len(z), 3)
        record = dict(label='gdb_1', atomic_numbers=z, positions=xyz, hessian=hessian)
        label = dict(row=0, qm9_id=1, atomics=z, charges=[a.GetFormalCharge() for a in mol.GetAtoms()],
            bond_indices=[[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in mol.GetBonds()],
            bond_types=[BOND_IDX_MAP[b.GetBondType()] for b in mol.GetBonds()],
            smiles=Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True))

        class Fixture:
            def __len__(self): return 1
            def select_columns(self, _): return [record]
            def __getitem__(self, row): return record

        plan = dict(qm9_ids=[1], smiles=[label['smiles']], exclusions=[])
        with tempfile.TemporaryDirectory() as temp, patch('hifm_data.qm9.ROW_COUNT', 1):
            root = Path(temp)
            write_pack(Fixture(), {'0': label}, plan, root / 'pack.h5', root / 'audit.json')
            with h5py.File(root / 'pack.h5') as handle:
                group = handle['0']
                np.testing.assert_array_equal(group['coords'][:], xyz)
                np.testing.assert_array_equal(group['charges'][:], label['charges'])
                np.testing.assert_array_equal(group['bond_indices'][:], label['bond_indices'])
                values, vectors, _ = hessian_eigensystem(record)
                np.testing.assert_array_equal(group['eigvals'][:], values)
                np.testing.assert_array_equal(group['eigvecs'][:], vectors)
            self.assertTrue(json.loads((root / 'audit.json').read_text())['complete'])
            record['hessian'][0, 0, 0, 0] = np.nan
            with self.assertRaises(RuntimeError):
                write_pack(Fixture(), {'0': label}, plan, root / 'bad.h5', root / 'bad.json')
            self.assertFalse(json.loads((root / 'bad.json').read_text())['complete'])

    def test_geom_filter_and_identity_preserving_intersection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = np.tile(np.eye(6).reshape(2, 3, 2, 3), (4, 1, 1, 1, 1))
            raw[1, 0, 0, 0, 0] = np.nan
            with h5py.File(root / '002.h5', 'w') as handle:
                data = handle.create_dataset('hessian', data=raw)
                kept, excluded = filter_training_rows(data, np.array([0, 1]), '002.h5', 2, 1e-4)
            self.assertEqual(kept.tolist(), [0])
            self.assertEqual(excluded[0]['row'], 1)
            self.assertEqual(classify_hessian(np.zeros((6, 6)), 1e-4)[0], 'no_eigenvalues_above_threshold')
            shard = dict(name='002.h5', n_atoms=2, n_rows=4, splits={}, molecule_ids={},
                         split_sha256={}, molecule_id_sha256={}, split_counts={})
            for split, rows in dict(train=[0, 1], val=[2], test=[3]).items():
                for field, values in (('splits', rows), ('molecule_ids', [10 + r for r in rows])):
                    name = f'{field}_{split}.npy'
                    np.save(root / name, np.array(values, dtype=np.int64))
                    shard[field][split] = name
            manifest = dict(shards=[shard], manifest_sha256='parent')
            (root / 'manifest.json').write_text(json.dumps(manifest))
            derived = derive(root / 'manifest.json', {'002.h5': kept}, {'002.h5': 'sourcehash'}, root / 'new', 'audit')
            self.assertEqual(derived['conformer_counts'], dict(train=1, val=1, test=1))
            for split, expected in dict(train=[10], val=[12], test=[13]).items():
                actual = np.load(root / 'new' / derived['shards'][0]['molecule_ids'][split])
                self.assertEqual(actual.tolist(), expected)
            self.assertEqual(derived['manifest_sha256'], json_digest({k: v for k, v in derived.items() if k != 'manifest_sha256'}))

    def test_geom_canonical_conversion_rejects_molecule_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            np.savez(root / 'split.npz', train__2=[0, 1], val__2=[2], test__2=[3],
                     train_frac10__2=[0], train_frac25__2=[0], train_frac50__2=[0, 1])
            np.savez(root / 'good.npz', ids__2=[10, 11, 12, 13])
            np.savez(root / 'bad.npz', ids__2=[10, 11, 10, 13])
            with np.load(root / 'split.npz') as splits, np.load(root / 'good.npz') as ids:
                membership = _canonical_memberships(splits, ids, {2: 4}, require_expected_counts=False)
                self.assertEqual(membership['train'], {10, 11})
            with np.load(root / 'split.npz') as splits, np.load(root / 'bad.npz') as ids:
                with self.assertRaisesRegex(ValueError, 'molecule leakage'):
                    _canonical_memberships(splits, ids, {2: 4}, require_expected_counts=False)


if __name__ == '__main__':
    unittest.main()
