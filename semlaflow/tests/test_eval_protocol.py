"""Final-evaluation contracts: checkpoint gates, split draws, metrics, coverage and aggregation."""
import argparse
import copy
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from hifm_eval import aggregate as agg
from hifm_eval import checkpoints, kernels, prepare, protocol as P
from hifm_eval.midi import compute_midi_w1


def saved_checkpoint(dataset="qm9", arm="hifm-epoch", updates=33000):
    state = {"gen.w": torch.ones(2), "ema_gen.module.w": torch.ones(2), "ema_gen.n_averaged": torch.tensor(updates)}
    hp = {"use_ema": True, "self_condition": True, "train-coordinate-path": arm, "train-manifest-sha256": "m",
          **checkpoints.QM9_PATH_SETTINGS}
    args = dict(coordinate_path=arm, seed=12345, use_ema=True, self_condition=True, coord_noise_std_dev=0.0,
                optimal_transport="none", **checkpoints.GEOM_PATH_SETTINGS)
    p = dict(arguments=args, expected_steps=updates, smoke=False, manifest_sha256="m")
    if dataset == "qm9":
        return {"hessian_qm9_protocol": dict(p, code={"tree_sha256": "t"}), "global_step": updates,
                "hyper_parameters": hp, "state_dict": state}
    return {"geom_core_protocol": dict(p, schema=checkpoints.RELEASE_GEOM_SCHEMA, homotopy_budget_updates=522800,
                                       source_sha256="s"), "global_step": updates, "hyper_parameters": hp,
            "state_dict": state}


class CheckpointGates(unittest.TestCase):
    def inspect(self, saved, dataset="qm9", updates=33000, **kwargs):
        with patch.object(checkpoints.torch, "load", return_value=saved), \
                patch.object(checkpoints, "sha", return_value="c"):
            return checkpoints.inspect("final.ckpt", dataset, updates, **kwargs)

    def test_accepts_completed_ema_checkpoints_of_both_datasets(self):
        info = self.inspect(saved_checkpoint())
        self.assertEqual((info["arm"], info["training_seed"], info["updates"], info["epoch_homotopy_updates"]),
                         ("hifm-epoch", 12345, 33000, 33000))
        info = self.inspect(saved_checkpoint("geom", updates=1045600), "geom", 1045600)
        self.assertEqual((info["family"], info["epoch_homotopy_updates"]), ("geom", 522800))
        paper = saved_checkpoint("geom", updates=1045600)
        paper["geom_campaign_protocol"] = dict(paper.pop("geom_core_protocol"), schema=checkpoints.PAPER_GEOM_SCHEMA,
                                               source_sha256=checkpoints.PAPER_GEOM_SOURCE)
        self.assertEqual(self.inspect(paper, "geom", 1045600)["family"], "geom-paper")

    def test_rejects_incompatible_checkpoints(self):
        def broken(change):
            value = saved_checkpoint(); change(value); return value
        p = lambda v: v["hessian_qm9_protocol"]
        cases = {
            "budget": lambda v: v.update(global_step=32999),
            "ema count": lambda v: v["state_dict"].update({"ema_gen.n_averaged": torch.tensor(32999)}),
            "smoke": lambda v: p(v).update(smoke=True),
            "no ema": lambda v: v["hyper_parameters"].update(use_ema=False),
            "no raw": lambda v: v["state_dict"].pop("gen.w"),
            "coordinate noise": lambda v: p(v)["arguments"].update(coord_noise_std_dev=0.2),
            "optimal transport": lambda v: p(v)["arguments"].update(optimal_transport="equivariant"),
            "arm mismatch": lambda v: v["hyper_parameters"].update({"train-coordinate-path": "linear"}),
            "path settings": lambda v: v["hyper_parameters"].update({"train-hifm-kappa": 2.0}),
            "manifest": lambda v: v["hyper_parameters"].update({"train-manifest-sha256": "other"}),
            "nonfinite": lambda v: v["state_dict"].update({"gen.w": torch.tensor([float("nan")])}),
        }
        for name, change in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.inspect(broken(change))
        with self.assertRaises(ValueError):
            self.inspect(saved_checkpoint(), "geom", 33000)
        smoke = broken(cases["smoke"])
        self.assertTrue(self.inspect(smoke, allow_smoke=True)["smoke"])
        historical = saved_checkpoint("geom", updates=1045600)
        historical["geom_campaign_protocol"] = historical.pop("geom_core_protocol")
        with self.assertRaises(ValueError):
            self.inspect(historical, "geom", 1045600)


def qm9_fixture(root, n_test=6):
    """A two-pack synthetic QM9 layout with shared held-out rows."""
    rows = {"train": [0, 1, 2, 3], "val": [4, 5], "test": list(range(6, 6 + n_test))}
    lengths = [3] * 6 + [3 + (i % 3) for i in range(n_test)]
    smiles = [f"S{i}" for i in range(len(lengths))]
    for name in ("a.h5", "b.h5"):
        with h5py.File(root/name, "w") as pack:
            for row, n in enumerate(lengths):
                g = pack.create_group(str(row))
                g["coords"] = np.arange(3 * n, dtype=float).reshape(n, 3) * 0.7 + row
                g["atomics"] = np.array([6] + [1] * (n - 1))
                g["bond_indices"] = np.array([[0, i] for i in range(1, n)])
                g["bond_types"] = np.ones(n - 1, dtype=int)
                g["charges"] = np.zeros(n, dtype=int)
    manifests = {}
    for fraction, pack in (("10pct", "a.h5"), ("25pct", "b.h5")):
        manifests[fraction] = {"splits": rows, "lengths": lengths, "smiles": smiles, "pack": pack,
                               "pack_sha256": P.sha(root/pack), "manifest_sha256": fraction + "-manifest",
                               "schema": "hessian-qm9-semla-campaign-v1", "qm9_ids": list(range(len(lengths)))}
        P.write(root/f"{fraction}.json", manifests[fraction])
    return manifests


class Preparation(unittest.TestCase):
    def test_qm9_uses_all_records_and_reproducible_size_draws(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifests = qm9_fixture(root)
            lookup = lambda path, verify_pack=True: manifests[Path(path).stem]
            with patch("semlaflow.data.hessian_qm9.read_manifest", side_effect=lookup), \
                    patch.object(prepare, "COUNT", 20):
                prepare.prepare("qm9", "test", {f: root/f"{f}.json" for f in manifests}, root/"eval")
                prepared, _ = prepare.load_prepared(root/"eval")
                test = manifests["10pct"]["splits"]["test"]
                for seed in P.GENERATION_SEEDS:
                    draw = prepared["generation_references"][str(seed)]
                    expected = np.array(test)[np.random.RandomState(seed).choice(len(test), 20, replace=True)]
                    self.assertEqual(draw["rows"], expected.tolist())
                    self.assertEqual(prepared["references"][str(seed)]["count"], len(test))
                    self.assertEqual(prepared["references"][str(seed)]["stats"]["n_mols"], len(test))
                # The generation data module draws the same sizes from each fraction's own manifest.
                import lightning as L
                from hifm_eval.generate import build_dm
                from semlaflow import scriptutil as util
                for fraction in manifests:
                    L.seed_everything(43, workers=True)
                    _, selection, close = build_dm(prepared, str(root/f"{fraction}.json"), util.build_vocab(), {}, 20, 43)
                    close()
                    self.assertEqual(selection, prepared["generation_references"]["43"])
                with self.assertRaises(ValueError):  # frozen: a different preparation is never overwritten
                    prepare.prepare("qm9", "val", {f: root/f"{f}.json" for f in manifests}, root/"eval")
            leaky = copy.deepcopy(manifests)
            leaky["25pct"]["smiles"][6] = "S0"
            with self.assertRaises(ValueError):
                prepare.validate_qm9_splits(leaky, paper=False)
            moved = copy.deepcopy(manifests)
            moved["25pct"]["splits"] = dict(moved["25pct"]["splits"], test=moved["25pct"]["splits"]["test"][::-1])
            with self.assertRaises(ValueError):
                prepare.validate_qm9_splits(moved, paper=False)
            with self.assertRaises(ValueError):
                prepare.validate_qm9_splits(manifests, paper=True)  # the reported split has 4,151 test records


class Metrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from semlaflow import scriptutil as util
        cls.vocab = util.build_vocab()
        tokens = cls.vocab.tokens_from_indices(list(range(cls.vocab.size)))
        cls.numbers = [0 if t.startswith("<") else Chem.GetPeriodicTable().GetAtomicNumber(t) for t in tokens]
        cls.chunks = []
        for smiles in ("CCO", "O", "CCO"):
            mol = Chem.AddHs(Chem.MolFromSmiles(smiles)); AllChem.EmbedMolecule(mol, randomSeed=11)
            n = mol.GetNumAtoms()
            atomics = torch.nn.functional.one_hot(torch.tensor(cls.vocab.indices_from_tokens(
                [a.GetSymbol() for a in mol.GetAtoms()])), cls.vocab.size).float()
            adj = torch.zeros(n, n, dtype=torch.long)
            for bond in mol.GetBonds():
                i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(); adj[i, j] = adj[j, i] = int(bond.GetBondTypeAsDouble())
            cls.chunks.append(dict(coords=torch.tensor(mol.GetConformer().GetPositions(), dtype=torch.float32)[None],
                atomics=atomics[None], bonds=torch.nn.functional.one_hot(adj, 5).float()[None],
                charges=torch.nn.functional.one_hot(torch.zeros(n, dtype=torch.long), 7).float()[None],
                mask=torch.ones(1, n, dtype=torch.long)))

    def test_eight_metrics_native_decoding_and_zero_w1_against_itself(self):
        from hifm_eval.score import metric_families
        stats, coverage = kernels.accumulate_predictions(self.chunks, self.numbers)
        prepared = dict(atom_numbers=self.numbers, references={"42": dict(stats=json.loads(json.dumps(stats)), count=3)})
        result = dict(metric_families(self.chunks, prepared, 42, lambda message: None))
        native = result["native"]
        self.assertEqual((native["validity"], native["atom-stability"], native["molecule-stability"]), (1.0, 1.0, 1.0))
        self.assertAlmostEqual(native["uniqueness"], 2 / 3, places=6)
        self.assertEqual((native["coverage"]["generated"], native["coverage"]["smiles_accepted"]), (3, 3))
        self.assertEqual((result["midi"]["BondLengthsW1"], result["midi"]["BondAnglesW1"]), (0, 0))
        self.assertEqual(result["geometry"]["coverage"]["generated"], 3)
        self.assertGreater(result["geometry"]["coverage"]["optimization_converged"], 0)
        self.assertEqual(set(P.METRICS), {k for family in result.values() for k in family if k in P.METRICS})

    def test_failed_molecules_stay_in_denominators(self):
        chunks = copy.deepcopy(self.chunks)
        mask_token = self.numbers.index(0)
        chunks[0]["atomics"][0, 0] = 0
        chunks[0]["atomics"][0, 0, mask_token] = 1
        stats, coverage = kernels.accumulate_predictions(chunks, self.numbers)
        self.assertEqual((coverage["attempted"], coverage["included"]), (3, 2))
        self.assertEqual(coverage["failures"]["predicted_special_atom_token"], 1)
        # Incomplete generated coverage makes W1 undefined rather than survivor-conditioned.
        from hifm_eval.score import metric_families
        prepared = dict(atom_numbers=self.numbers, references={"42": dict(stats=json.loads(json.dumps(stats)), count=2)})
        result = dict(metric_families(chunks, prepared, 42, lambda message: None))
        self.assertIsNone(result["midi"]["BondLengthsW1"])
        self.assertLess(result["native"]["validity"], 1.0)
        restored = kernels.restore_stats(json.loads(json.dumps(stats)))
        self.assertEqual(compute_midi_w1(stats, restored)["BondLengthsW1"], 0)

    def test_population_shape_and_size_checks(self):
        chunk = dict(coords=torch.zeros(2, 3, 3), atomics=torch.zeros(2, 3, 4), bonds=torch.zeros(2, 3, 3, 5),
                     charges=torch.zeros(2, 3, 7), mask=torch.ones(2, 3))
        kernels.validate_chunks([chunk], [3, 3], 4, 2)
        for lengths, count in (([3, 2], 2), ([3, 3], 3)):
            with self.assertRaises(ValueError):
                kernels.validate_chunks([chunk], lengths, 4, count)


def fake_models(dataset, seeds, value=lambda seed: float(seed - 12344)):
    models = []
    for fraction in P.FRACTIONS:
        for arm in P.ARMS:
            for seed in seeds:
                mean = dict.fromkeys(P.METRICS, value(seed))
                models.append(dict(fraction=fraction, arm=arm, seed=seed, mean=mean,
                                   generation_sd=dict.fromkeys(P.METRICS, 0.2)))
    return models


class Aggregation(unittest.TestCase):
    def test_reporting_conventions(self):
        rows, seeds, _ = agg.summarize("qm9", fake_models("qm9", (12345, 12346, 12347)))
        self.assertEqual(len(rows), 16 * len(P.METRICS))
        self.assertTrue(all(r["mean"] == 2 and r["sd"] == 1 for r in rows))  # sample SD of 1, 2, 3
        self.assertIn("ddof=1", rows[0]["sd_convention"])
        rows, _, _ = agg.summarize("geom", fake_models("geom", (12345,)))
        self.assertTrue(all(r["mean"] == 1 and r["sd"] == 0.2 for r in rows))  # generation-replicate SD
        self.assertIn("ddof=0", rows[0]["sd_convention"])
        self.assertEqual(P.aggregate_values([1, 2, 3], 1), (2, 1))
        self.assertAlmostEqual(P.aggregate_values([1, 2, 3], 0)[1], float(np.std([1, 2, 3])))

    def test_no_partial_averages(self):
        self.assertEqual(P.aggregate_values([1, None, 3], 1), (None, None))
        self.assertEqual(P.aggregate_values([1, float("nan"), 3], 0), (None, None))
        models = fake_models("qm9", (12345, 12346, 12347))
        with self.assertRaises(ValueError):
            agg.summarize("qm9", models[:-1])  # one cell lacks a training seed
        with self.assertRaises(ValueError):
            agg.summarize("qm9", [m for m in models if m["fraction"] != "50pct"])
        rows, _, present = agg.summarize("qm9", [m for m in models if m["fraction"] != "50pct"], allow_partial_grid=True)
        self.assertEqual(len(present), 12)
        with self.assertRaises(ValueError):
            agg.summarize("geom", fake_models("geom", (12345, 12346)))
        models[0]["mean"]["validity"] = None
        rows, _, _ = agg.summarize("qm9", models)
        cell = [r for r in rows if (r["fraction"], r["arm"], r["metric"]) == ("10pct", "linear", "validity")][0]
        self.assertEqual((cell["mean"], cell["sd"]), (None, None))

    def test_protocol_labels_split_and_weights(self):
        for split in P.SPLITS:
            for weights in P.WEIGHTS:
                spec = P.protocol("qm9", split, weights)
                self.assertEqual((spec["split"], spec["weights"], spec["n_molecules"], spec["generation_seeds"]),
                                 (split, weights, 10000, [42, 43, 44]))
        self.assertEqual((P.protocol("geom", "test", "ema", smoke=True)["n_molecules"]), 32)
        for bad in (("qm9", "train", "ema"), ("qm9", "test", "best")):
            with self.assertRaises(ValueError):
                P.protocol(*bad)
        self.assertEqual(P.UNITS["BondLengthsW1"], "angstrom")
        self.assertEqual(P.UNITS["energy-per-atom"], "kcal mol^-1 atom^-1")


if __name__ == "__main__":
    unittest.main()
