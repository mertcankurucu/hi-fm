"""Small CPU integration fixtures, not molecular QC or a full GPU benchmark."""
import argparse
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from geom_core import protocol as p
from geom_core import train as runner


def fixture(root, train_rows=200):
    """Synthetic five-atom shard; 168 molecules per global batch at batch cost 4096."""
    root = Path(root)
    n, rows = 5, train_rows + 8
    data = root / "data"
    data.mkdir(parents=True)
    path = data / "005.h5"
    xyz = np.array([[0.,0.,0.],[.6,.6,.6],[.6,-.6,-.6],[-.6,.6,-.6],[-.6,-.6,.6]])
    features = np.array([[6,0],[1,0],[1,0],[1,0],[1,0]])
    bonds = np.zeros((n,n)); bonds[0,1:] = 1; bonds[1:,0] = 1
    with h5py.File(path, "w") as f:
        f["X"] = np.repeat(xyz[None], rows, axis=0)
        f["C"] = np.repeat(features[None], rows, axis=0)
        f["A"] = np.repeat(bonds[None], rows, axis=0)
        matrix = np.diag(np.linspace(.1,2.,3*n)).reshape(n,3,n,3)
        f["hessian"] = np.repeat(matrix[None], rows, axis=0)
    shard = {"name":path.name,"n_atoms":n,"n_rows":rows,"sha256":p.sha(path),
        "splits":{},"split_sha256":{},"molecule_ids":{},"molecule_id_sha256":{},"split_counts":{}}
    splits = (("train",np.arange(train_rows)),("val",np.arange(train_rows,train_rows+4)),
              ("test",np.arange(train_rows+4,rows)))
    for split, ids in splits:
        for key, hashes, values in (("splits","split_sha256",ids),("molecule_ids","molecule_id_sha256",ids+10)):
            file = root / f"{key}_{split}.npy"
            np.save(file, values)
            shard[key][split] = file.name
            shard[hashes][split] = p.sha(file)
        shard["split_counts"][split] = len(ids)
    value = {"schema_version":1,"manifest_kind":"canonical-molecule-split","shards":[shard],
             "canonical_split":{"sha256":"synthetic"},"identity_index":{"sha256":"synthetic"}}
    value["manifest_sha256"] = p.digest(value)
    manifest = root / "manifest.json"
    p.write(manifest,value)
    return manifest, data


def configure(manifest, data, output, arm, updates, **extra):
    """Write <output>.json next to the run directory and return its path."""
    output = Path(output)
    config = {"data_path":str(data),"manifest":str(manifest),"output":str(output),
              "coordinate_path":arm,"max_steps":updates,"homotopy_budget_updates":updates,
              "seed":12345,"data_label":"synthetic",**extra}
    config = {k:v for k,v in config.items() if v is not None}
    path = output.with_name(output.name + ".json")
    p.write(path, config)
    return path


def train(config, boundary=None, **kwargs):
    """Fixture-sized smoke run on CPU with one process."""
    with patch.dict(os.environ, HIFM_GEOM_CONFIG=str(config)):
        _, task = p.task_config()
        if boundary:
            task["boundary_check"] = boundary
        runner.run(task, smoke=True, reference_one=True, device="cpu", fixture=True, **kwargs)
    return task


class IntegrationTests(unittest.TestCase):
    def test_all_four_paths_train_reload_raw_ema_and_sample(self):
        from semlaflow import train as native
        from semlaflow.evaluate import load_model
        from semlaflow.scriptutil import build_vocab
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            root = Path(temporary)
            manifest, data = fixture(root)
            vocab = build_vocab()
            args = p.arguments(manifest, data, "linear", 2, True)
            args.num_workers = 0
            dm = native.build_dm(args, vocab)
            try:
                prior = next(iter(dm.val_dataloader()))[0]
            finally:
                dm.train_dataset.close()
                dm.val_dataset.dataset.close()
            for arm in p.ARMS:
                with self.subTest(arm=arm):
                    task = train(configure(manifest, data, root / arm, arm, 2))
                    path = root / arm / "checkpoints/final.ckpt"
                    saved = torch.load(path, map_location="cpu", weights_only=False)
                    protocol = p.checkpoint_gate(saved, task["manifest_sha256"], 2, smoke=True, arm=arm)
                    self.assertEqual(protocol["source_sha256"], p.verify_code())
                    self.assertEqual(saved["global_step"], 2)
                    self.assertEqual(int(saved["state_dict"]["ema_gen.n_averaged"]), 2)
                    self.assertTrue(p.read(root / arm / "completed.json")["_complete"])
                    del saved
                    options = argparse.Namespace(ckpt_path=str(path), integration_steps=5,
                                                 cat_sampling_noise_level=1, ode_sampling_strategy="linear")
                    outputs = {}
                    for weights in ("raw", "ema"):
                        model = load_model(options, vocab).eval()
                        self.assertIsNotNone(model.ema_gen)
                        if weights == "raw":
                            model.ema_gen = None
                        torch.manual_seed(0)
                        with torch.inference_mode():
                            outputs[weights] = model._generate(prior, 5, "linear")
                        self.assertTrue(all(torch.isfinite(v.float()).all() for v in outputs[weights].values()))
                    self.assertFalse(torch.equal(outputs["raw"]["coords"], outputs["ema"]["coords"]))


if __name__ == "__main__":
    unittest.main()
