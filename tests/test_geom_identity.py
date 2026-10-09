"""Unresolved conformers receive their own split identity and are counted."""
import argparse
import contextlib
import gzip
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("geom_identity", ROOT / "equivariant/tools/build_geom_smiles_index.py")
indexer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(indexer)


def arguments(root):
    return argparse.Namespace(data_path=str(root), out=str(root / "index.npz"),
                              inspect=False, n_workers=1, charge_col=1, chunk=4096)


class GeomIdentityTests(unittest.TestCase):
    def test_groups_conformers_and_preserves_existing_index(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "005.h5"
            features = np.array([[6, 0]] + [[1, 0]] * 4)
            bonds = np.zeros((5, 5), dtype=int)
            bonds[0, 1:] = bonds[1:, 0] = 1
            with h5py.File(path, "w") as pack:
                pack["C"] = np.repeat(features[None], 2, axis=0)
                pack["A"] = np.repeat(bonds[None], 2, axis=0)
            _, identities, rows, unparsed = indexer._shard_worker((str(path), 5, 1, 4096))
            self.assertEqual(len(identities), 1)
            self.assertEqual(rows.tolist(), [0, 0])
            self.assertEqual(unparsed, 0)
            args = arguments(root)
            with patch.object(indexer, "parse_args", return_value=args), \
                    contextlib.redirect_stdout(io.StringIO()):
                indexer.main()
                original = Path(args.out).read_bytes()
                with self.assertRaises(FileExistsError): indexer.main()
            self.assertEqual(Path(args.out).read_bytes(), original)

    def test_unresolved_conformers_get_own_identities_and_are_counted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ethylene = np.zeros((6, 6), dtype=int)
            ethylene[0, 1] = ethylene[1, 0] = 2
            ethylene[0, 2:4] = ethylene[2:4, 0] = 1
            ethylene[1, 4:6] = ethylene[4:6, 1] = 1
            pentavalent = np.zeros((6, 6), dtype=int)
            pentavalent[0, 1:] = pentavalent[1:, 0] = 1
            with h5py.File(root / "006.h5", "w") as pack:
                pack["C"] = np.array([
                    [[6, 0], [6, 0]] + [[1, 0]] * 4,
                    [[6, 0]] + [[1, 0]] * 5,
                    [[6, 0], [6, 0]] + [[1, 0]] * 4,
                    [[6, 0]] + [[1, 0]] * 5,
                ])
                pack["A"] = np.stack([ethylene, pentavalent, ethylene, pentavalent])
            _, identities, rows, unparsed = indexer._shard_worker((str(root / "006.h5"), 6, 1, 4096))
            self.assertEqual(unparsed, 2)
            self.assertEqual(rows.tolist(), [0, 1, 0, 2])
            self.assertEqual(identities[1:], ["\x00unparsed:6:1", "\x00unparsed:6:3"])
            args = arguments(root)
            output = io.StringIO()
            with patch.object(indexer, "parse_args", return_value=args), contextlib.redirect_stdout(output):
                indexer.main()
            with np.load(args.out) as index:
                self.assertEqual(index.files, ["ids__6"])
                self.assertEqual(index["ids__6"].tolist(), [0, 1, 0, 2])
            with gzip.open(args.out + ".smiles.gz", "rt") as handle:
                self.assertEqual(handle.read().splitlines()[1:], identities[1:])
            self.assertIn("distinct molecules : 3", output.getvalue())
            self.assertIn("unparsed (own id)  : 2 (50.0000%)", output.getvalue())


if __name__ == "__main__":
    unittest.main()
