"""prepare -> generate -> score -> aggregate on synthetic GEOM data with a tiny trained model (CPU)."""
import json
import multiprocessing
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from geom_core import protocol as gp
from hifm_eval import prepare as prep
from hifm_eval import protocol as P
from hifm_eval.aggregate import aggregate
from hifm_eval import generate as generation
from hifm_eval.generate import generate
from hifm_eval.score import score
from tests.test_integration import configure, train

COUNT = 12
# The protocol's workers are fork-started (Linux); elsewhere this test runs them in-process.
FORK = multiprocessing.get_start_method() == "fork"
MOLECULES = {  # methane and methanol with plain bond orders; Hessians are positive diagonal
    5: (np.array([[0., 0, 0], [.63, .63, .63], [.63, -.63, -.63], [-.63, .63, -.63], [-.63, -.63, .63]]),
        [6, 1, 1, 1, 1], [(0, 1), (0, 2), (0, 3), (0, 4)]),
    6: (np.array([[0., 0, 0], [1.43, 0, 0], [-.36, 1.03, 0], [-.36, -.51, .89], [-.36, -.51, -.89], [1.75, .9, 0]]),
        [6, 8, 1, 1, 1, 1], [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5)]),
}


def geom_fixture(root):
    """Two shards, nested training fractions, shared held-out rows with two conformers per test identity."""
    data = root/"data"; data.mkdir()
    layout = {5: dict(train=200, val=4, test=20), 6: dict(train=20, val=0, test=20)}
    train_fraction = {"10pct": {5: 180, 6: 0}, "25pct": {5: 200, 6: 20}}
    shards, next_id = {}, 1000
    for n, counts in layout.items():
        rows = sum(counts.values())
        xyz, z, bonds = MOLECULES[n]
        adjacency = np.zeros((n, n))
        for i, j in bonds:
            adjacency[i, j] = adjacency[j, i] = 1
        rng = np.random.default_rng(n)
        path = data/f"{n:03d}.h5"
        with h5py.File(path, "w") as f:
            f["X"] = xyz[None] + rng.normal(scale=0.02, size=(rows, n, 3))
            f["C"] = np.repeat(np.stack([z, np.zeros(n)], 1)[None], rows, axis=0)
            f["A"] = np.repeat(adjacency[None], rows, axis=0)
            f["hessian"] = np.repeat(np.diag(np.linspace(.1, 2., 3*n)).reshape(n, 3, n, 3)[None], rows, axis=0)
        start, ids = 0, {}
        for split, count in counts.items():
            rows_ = np.arange(start, start + count); start += count
            if split == "test":
                ids[split] = next_id + rows_ // 2  # two conformers per identity
            else:
                ids[split] = next_id + 10_000 + rows_
            ids[split + "_rows"] = rows_
        next_id += 1000
        shards[n] = (path, ids)
    manifests = {}
    for fraction, sizes in train_fraction.items():
        folder = root/fraction; folder.mkdir()
        entries = []
        for n, (path, ids) in shards.items():
            entry = {"name": path.name, "n_atoms": n, "n_rows": sum(layout[n].values()), "sha256": gp.sha(path),
                     "splits": {}, "split_sha256": {}, "molecule_ids": {}, "molecule_id_sha256": {}, "split_counts": {}}
            for split in ("train", "val", "test"):
                rows, identities = ids[split + "_rows"], ids[split]
                if split == "train":
                    rows, identities = rows[:sizes[n]], identities[:sizes[n]]
                for key, hashes, values in (("splits", "split_sha256", rows), ("molecule_ids", "molecule_id_sha256", identities)):
                    file = folder/f"{key}_{n}_{split}.npy"
                    np.save(file, values.astype(np.int64))
                    entry[key][split], entry[hashes][split] = file.name, gp.sha(file)
                entry["split_counts"][split] = len(rows)
            entries.append(entry)
        value = {"schema_version": 1, "manifest_kind": "canonical-molecule-split", "shards": entries,
                 "canonical_split": {"sha256": "synthetic"}, "identity_index": {"sha256": "synthetic"}}
        value["manifest_sha256"] = gp.digest(value)
        gp.write(folder/"manifest.json", value)
        manifests[fraction] = folder/"manifest.json"
    return manifests, data


class EndToEnd(unittest.TestCase):
    def test_geom_test_protocol(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary, \
                patch.object(P, "COUNT", COUNT), patch.object(P, "SMOKE_COUNT", 8), \
                patch.object(prep, "COUNT", COUNT), \
                patch.object(generation, "NUM_WORKERS", generation.NUM_WORKERS if FORK else 0):
            root = Path(temporary)
            manifests, data = geom_fixture(root)
            train(configure(manifests["10pct"], data, root/"runs/linear", "linear", 2))
            smoke_ckpt = root/"runs/linear/checkpoints/final.ckpt"
            saved = torch.load(smoke_ckpt, map_location="cpu", weights_only=False)
            saved["geom_core_protocol"]["smoke"] = False  # stands in for a completed full run
            final = root/"final.ckpt"; torch.save(saved, final)

            eval_dir = root/"eval"
            prep.prepare("geom", "test", manifests, eval_dir, data_path=data)
            prepared, _ = prep.load_prepared(eval_dir)
            self.assertEqual((prepared["split"], prepared["split_audit"]["identities"]), ("test", 20))
            for seed in P.GENERATION_SEEDS:
                records = prepared["references"][str(seed)]["records"]
                self.assertEqual(len({r["molecule_id"] for r in records}), COUNT)
                draw = prepared["generation_references"][str(seed)]
                self.assertEqual(len(set(draw["molecule_ids"])), COUNT)
            self.assertNotEqual(prepared["references"]["42"]["content_sha256"],
                                prepared["references"]["43"]["content_sha256"])

            with self.assertRaises(ValueError):  # a 10% model is never scored against the 25% manifest
                generate(eval_dir, "25pct", final, "ema", updates=2, device="cpu")
            with self.assertRaises(ValueError):  # smoke checkpoints only for smoke evaluation
                generate(eval_dir, "10pct", smoke_ckpt, "ema", updates=2, device="cpu")
            with self.assertRaises(ValueError):  # the training budget must match
                generate(eval_dir, "10pct", final, "ema", updates=3, device="cpu")
            for weights in ("ema", "raw"):
                generate(eval_dir, "10pct", final, weights, updates=2, device="cpu")
            generate(eval_dir, "10pct", smoke_ckpt, "ema", updates=2, smoke=True, device="cpu")
            generate(eval_dir, "10pct", final, "ema", updates=2, device="cpu")  # committed samples are reused

            score(eval_dir, workers=1)
            score(eval_dir, workers=1, smoke=True)
            folder = eval_dir/"models/10pct/linear_s12345/ema"
            result = P.read(folder/"scores_seed42.json")
            self.assertEqual(set(result["metrics"]), set(P.METRICS))
            self.assertEqual(result["families"]["native"]["coverage"]["generated"], COUNT)
            self.assertEqual(result["families"]["midi"]["coverage"]["reference_included"], COUNT)

            with self.assertRaises(ValueError):
                aggregate(eval_dir, "ema")  # one cell of the 4 x 4 grid
            tables = aggregate(eval_dir, "ema", allow_partial_grid=True)
            summary = P.read(tables/"summary.json")
            self.assertEqual((summary["split"], summary["weights"], summary["models"], summary["generation_replicates"]),
                             ("test", "ema", 1, 3))
            self.assertFalse(summary["matches_reported_protocol"]["full_grid"])
            for flag in ("cohorts", "four_gpus", "continuation", "rdkit"):  # not the reported data/runs
                self.assertIn(flag, summary["matches_reported_protocol"])
            self.assertFalse(summary["matches_reported_protocol"]["cohorts"])
            self.assertFalse(prepared["split_audit"]["paper_membership"])
            self.assertEqual(P.read(folder/"protocol.json")["cohort"], "manifest")
            self.assertFalse(summary["matches_reported_protocol"]["four_gpus"])
            self.assertIn("Differs from the reported protocol in:", (tables/"RESULTS.md").read_text(encoding="utf-8"))
            self.assertTrue(summary["matches_reported_protocol"]["split"])
            self.assertIn("population SD (ddof=0)", summary["sd_convention"])
            self.assertTrue(all(row["split"] == "test" and row["weights"] == "ema" for row in summary["rows"]))
            text = (tables/"RESULTS.md").read_text(encoding="utf-8")
            self.assertIn("test split, EMA weights", text)
            self.assertIn("SemlaFlow", text)
            raw = P.read(aggregate(eval_dir, "raw", allow_partial_grid=True)/"summary.json")
            self.assertEqual(raw["weights"], "raw")

            scores = folder/"scores_seed43.json"
            original = scores.read_text(encoding="utf-8")
            changed = json.loads(original); changed["identity"]["reference_sha256"] = "other"
            scores.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaises(ValueError):
                aggregate(eval_dir, "ema", allow_partial_grid=True)
            scores.unlink()
            with self.assertRaises(ValueError):  # a missing replicate is never averaged away
                aggregate(eval_dir, "ema", allow_partial_grid=True)
            with self.assertRaises(ValueError):  # evaluation directories are bound to one split
                prep.prepare("geom", "val", manifests, eval_dir, data_path=data)


if __name__ == "__main__":
    unittest.main()
