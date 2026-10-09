"""GEOM configuration, batching, finalized-epoch resume and continuation on CPU fixtures."""
import copy
import csv
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from geom_core import protocol as p
from geom_core import train as runner
from geom_core.continuation import import_boundary, inspect_boundary, origin, start_step
from geom_core.data import checked_manifest
from geom_core.distributed import GlobalBatchDM, GlobalMaxSampler, adapt_dm
from geom_core.resume import CONTRACT, install_boundary_loop, state_digest, validate_boundary
from semlaflow.data.az_geom import DistributedAZBucketBatchSampler
from tests.test_integration import configure, fixture, train

CONFIGS = p.ROOT / "configs/geom"


def load(path):
    with patch.dict(os.environ, HIFM_GEOM_CONFIG=str(path)):
        return p.load_config()


def task_of(path):
    with patch.dict(os.environ, HIFM_GEOM_CONFIG=str(path)):
        return p.task_config()[1]


def trace(folder, rank=0):
    return [p.read(x) for x in sorted((Path(folder) / "boundary_trace").glob(f"rank{rank}_*.json"))]


def validation_counts(folder):
    counts = []
    for path in (Path(folder) / "metrics").glob("version_*/metrics.csv"):
        with path.open() as handle:
            counts.extend(float(r["val-generated-count"]) for r in csv.DictReader(handle) if r.get("val-generated-count"))
    return counts


_native_val_loader = GlobalBatchDM.val_dataloader


def multi_batch_validation(self):
    loader = _native_val_loader(self)
    if len(loader.dataset) != 4:
        raise ValueError("Fixture must contain exactly four validation examples")
    return torch.utils.data.DataLoader(loader.dataset, batch_sampler=[[0],[1,2],[3]],
                                       collate_fn=loader.collate_fn, num_workers=0)


def boundary_checkpoint():
    def counters(n): return {k:n for k in ("ready","started","processed","completed")}
    return {"global_step":10,"state_dict":{"ema_gen.n_averaged":torch.tensor(10)},
        "geom_resume_boundary":{"contract":CONTRACT,"step":10,"next_epoch":10,
            "batches_per_epoch":1,"validation_scheduled":True,"validation_batches":3},
        "loops":{"fit_loop":{"epoch_progress":{"current":counters(10)},
            "epoch_loop.batch_progress":{"current":counters(1)},
            "epoch_loop.val_loop.batch_progress":{"current":counters(3),"is_last_batch":True},
            "epoch_loop.automatic_optimization.optim_progress":{"optimizer":{"step":{"total":{"ready":10,"completed":10}}}}}}}


class ConfigTests(unittest.TestCase):
    def test_paper_configs(self):
        stage1, stage2, fresh = (load(CONFIGS / name) for name in ("stage1.json", "stage2.json", "fresh.json"))
        self.assertEqual((stage1["max_steps"], stage1["homotopy_budget_updates"], stage1["seed"]), (522800, 522800, 12345))
        self.assertEqual((stage2["max_steps"], stage2["homotopy_budget_updates"]), (1045600, 522800))
        self.assertEqual((fresh["max_steps"], fresh["homotopy_budget_updates"]), (1045600, 522800))
        self.assertEqual(stage2["continue_from"], stage1["output"])
        self.assertNotIn("continue_from", stage1)
        self.assertNotIn("continue_from", fresh)
        for config in (stage2, fresh):
            for key in ("data_path", "manifest", "coordinate_path", "seed", "data_label"):
                self.assertEqual(config[key], stage1[key])
        self.assertEqual(len({stage1["output"], stage2["output"], fresh["output"]}), 3)
        self.assertEqual(Path(stage1["data_path"]), (p.ROOT.parent / "data/geom/hdf5").resolve())  # repository-root data/

    def test_doubled_budget_preserves_original_homotopy_ramp(self):
        config = load(CONFIGS / "fresh.json")
        trainer = Mock(global_step=784200, current_epoch=150)
        callback = runner.Provenance({"expected_steps":config["max_steps"],
                                      "homotopy_budget_updates":config["homotopy_budget_updates"]}, ".")
        callback.on_train_epoch_start(trainer, None)
        trainer.datamodule.set_epoch.assert_called_once_with(150)
        trainer.datamodule.set_training_progress.assert_called_once_with(784200, 522800)

    def test_paths_share_every_non_path_hyperparameter(self):
        baseline = vars(p.arguments("manifest", "data", "linear", 522800))
        for arm in p.ARMS:
            values = vars(p.arguments("manifest", "data", arm, 522800))
            values["coordinate_path"] = "linear"
            self.assertEqual(values, baseline)
        self.assertEqual((baseline["batch_cost"], baseline["coord_noise_std_dev"],
                          baseline["optimal_transport"], baseline["lr_schedule"]), (4096, 0., "none", "constant"))

    def test_batch_cost_not_molecule_count(self):
        report = p.batch_report({24: 400, 48: 200})
        self.assertEqual(report["global_batch_sizes"][0], 168)
        self.assertEqual(report["global_batch_sizes"][6], 88)
        self.assertEqual(report["updates_per_epoch"], 4)

    def test_config_paths_relative_and_explicit_ramp(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "one.json"
            value = dict(data_path="data", manifest="prepared/manifest.json", output="runs/one",
                         coordinate_path="linear", max_steps=522800)
            def config(**changes):
                path.write_text(json.dumps({**value, **changes}))
                return load(path)
            self.assertEqual(config()["data_path"], str((root / "data").resolve()))
            self.assertEqual(config()["homotopy_budget_updates"], 522800)
            with self.assertRaisesRegex(ValueError, "hifm-epoch requires"):
                config(coordinate_path="hifm-epoch")
            self.assertEqual(config(coordinate_path="hifm-epoch", homotopy_budget_updates=261400)
                             ["homotopy_budget_updates"], 261400)
            child = config(coordinate_path="hifm-epoch", continue_from="runs/parent")
            self.assertEqual(child["continue_from"], str((root / "runs/parent").resolve()))
            self.assertNotIn("homotopy_budget_updates", child)
            for invalid in (0, -1, True, 3.5):
                with self.assertRaises(ValueError): config(homotopy_budget_updates=invalid)
            with self.assertRaises(ValueError): config(continue_from=1)
            with self.assertRaises(ValueError): config(silent_extra_setting=1)

    def test_manifest_detects_index_tampering(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            np.save(root / "rows.npy", np.array([0]))
            np.save(root / "ids.npy", np.array([1]))
            value = {"manifest_kind": "canonical-molecule-split", "shards": [{
                "splits": {"train": "rows.npy"}, "split_sha256": {"train": p.sha(root / "rows.npy")},
                "molecule_ids": {"train": "ids.npy"}, "molecule_id_sha256": {"train": p.sha(root / "ids.npy")}}]}
            value["manifest_sha256"] = p.digest(value)
            p.write(root / "manifest.json", value)
            checked_manifest(root / "manifest.json")
            np.save(root / "rows.npy", np.array([2]))
            with self.assertRaises(ValueError): checked_manifest(root / "manifest.json")

    def test_completed_gate_checks_budget_and_ema(self):
        saved = {"global_step": 10,
            "geom_core_protocol": {"schema": p.SCHEMA, "manifest_sha256": "a", "expected_steps": 10, "smoke": False},
            "hyper_parameters": {"use_ema": True, "self_condition": True},
            "state_dict": {"gen.x": torch.ones(1), "ema_gen.module.x": torch.ones(1), "ema_gen.n_averaged": torch.tensor(10)}}
        p.checkpoint_gate(saved, "a", 10)
        saved["state_dict"]["ema_gen.n_averaged"] = torch.tensor(9)
        with self.assertRaises(ValueError): p.checkpoint_gate(saved, "a", 10)


class BoundaryGuards(unittest.TestCase):
    def test_validation_never_changes_saved_state(self):
        saved = boundary_checkpoint(); before = copy.deepcopy(saved)
        self.assertEqual(validate_boundary(saved)["next_epoch"], 10)
        self.assertEqual(saved, before)

    def test_partial_validation_with_equal_counters_rejected(self):
        saved = boundary_checkpoint()
        val = saved["loops"]["fit_loop"]["epoch_loop.val_loop.batch_progress"]
        val["current"] = {k:1 for k in val["current"]}; val["is_last_batch"] = False
        with self.assertRaisesRegex(ValueError, "Partial validation"): validate_boundary(saved)

    def test_pre_finalized_partial_and_old_checkpoints_rejected(self):
        saved = boundary_checkpoint(); saved["loops"]["fit_loop"]["epoch_progress"]["current"]["completed"] = 9
        with self.assertRaises(ValueError): validate_boundary(saved)
        saved = boundary_checkpoint(); saved["geom_resume_boundary"]["batches_per_epoch"] = 2
        with self.assertRaises(ValueError): validate_boundary(saved)
        with self.assertRaises(ValueError): validate_boundary({})
        with self.assertRaises(ValueError): validate_boundary({"global_step": 100})

    def test_unknown_lightning_version_rejected(self):
        with patch("geom_core.resume.lightning.__version__", "2.5.0"):
            with self.assertRaisesRegex(RuntimeError, "2.4.0"): install_boundary_loop(None)


class BatchingTests(unittest.TestCase):
    def test_four_rank_union_matches_single_process_order_padding_and_drop_last(self):
        lengths = np.tile(np.arange(7,73), 45)
        limits = [24,28,32,36,40,44,48,52,56,60,64,72,96,192]
        for epoch in (0,1,17):
            with patch.dict(os.environ, {"WORLD_SIZE":"1","RANK":"0"}):
                native = DistributedAZBucketBatchSampler(limits, lengths, 4096, limits)
                native.set_epoch(epoch); expected = list(native)
            ranks = []
            for rank in range(4):
                with patch.dict(os.environ, {"WORLD_SIZE":"4","RANK":str(rank)}):
                    sampler = GlobalMaxSampler(limits, lengths, 4096, limits)
                    sampler.set_epoch(epoch); ranks.append(list(sampler))
            for index, whole in enumerate(expected):
                actual = [pair for rank_batches in ranks for pair in rank_batches[index]]
                self.assertEqual([pair[0] for pair in actual], whole)
                self.assertEqual(set(pair[1] for pair in actual), {int(lengths[whole].max())})
            self.assertEqual([len(x) for x in ranks], [len(expected)]*4)

    def test_global_padding_preserves_coordinate_loss_and_gradient(self):
        # Local maxima 2,3,4,5: averaging locally padded losses would differ from the N=5 global loss.
        torch.manual_seed(42)
        prediction = torch.randn(8,5,3,requires_grad=True)
        target = torch.randn_like(prediction)
        lengths = torch.tensor([2,2,3,3,4,4,5,5])
        mask = (torch.arange(5)[None,:] < lengths[:,None]).float().unsqueeze(-1)
        loss = ((prediction-target).square()*mask).mean()
        expected = torch.autograd.grad(loss, prediction, retain_graph=True)[0]
        split = sum((((prediction[i:i+2]-target[i:i+2]).square()*mask[i:i+2]).mean()) for i in range(0,8,2))/4
        torch.testing.assert_close(loss, split)
        torch.testing.assert_close(expected, torch.autograd.grad(split, prediction)[0])

    def test_global_padding_and_prior_metadata_reach_collation(self):
        from semlaflow import train as native
        from semlaflow.scriptutil import build_vocab
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            manifest, data = fixture(Path(temporary))
            args = p.arguments(manifest, data, "hifm-time", 100, True); args.num_workers = 0
            dm = adapt_dm(native.build_dm(args, build_vocab()))
            try:
                # A global padding size above these five-atom molecules also sizes the prior.
                batch = dm._collate([dm.train_dataset[(i,12)] for i in range(2)], "train")
                for component in batch[:3]: self.assertEqual(component["coords"].shape, (2,12,3))
                self.assertEqual(batch[1]["mask"].sum().item(), 10)
            finally:
                dm.train_dataset.close(); dm.val_dataset.dataset.close()


class ResumeTests(unittest.TestCase):
    def exercise(self, arm, interrupted_epoch, val_every, updates):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            root = Path(temporary)
            manifest, data = fixture(root / "fixture")
            boundary = {"val_every":val_every, "train_batches":1, "interrupt_after_epoch":interrupted_epoch}
            resumed = configure(manifest, data, root / "resumed", arm, updates)
            reference = configure(manifest, data, root / "reference", arm, updates)
            with patch.object(GlobalBatchDM, "val_dataloader", multi_batch_validation):
                with self.assertRaisesRegex(RuntimeError, "INTENTIONAL_RESUME_SMOKE_INTERRUPTION"):
                    train(resumed, boundary, interrupt=True)
                saved = torch.load(root / "resumed/checkpoints/last.ckpt", map_location="cpu", weights_only=False)
                self.assertEqual(validate_boundary(saved)["next_epoch"], interrupted_epoch + 1)
                train(resumed, boundary)
                train(reference, boundary)
            self.assertEqual(p.read(root / "resumed/restored_state_verified.json")["global_step"], interrupted_epoch + 1)
            self.assertEqual(trace(root / "resumed"), trace(root / "reference"))
            self.assertEqual([x["epoch"] for x in trace(root / "resumed")], list(range(updates)))
            self.assertTrue(all(x["batch_idx"] == 0 for x in trace(root / "resumed")))
            if arm == "hifm-epoch":
                self.assertGreater(trace(root / "resumed")[-1]["homotopy"], 0)
            for run in ("resumed", "reference"):
                saved = torch.load(root / run / "checkpoints/final.ckpt", map_location="cpu", weights_only=False)
                self.assertEqual(saved["global_step"], updates)
                self.assertEqual(int(saved["state_dict"]["ema_gen.n_averaged"]), updates)
                self.assertEqual(saved["lr_schedulers"][0]["last_epoch"], updates)
                self.assertTrue(all(int(v["step"]) == updates for v in saved["optimizer_states"][0]["state"].values()))
                self.assertEqual(validation_counts(root / run), [4.] * (updates // val_every))

    def test_validation_boundary_epoch_nine_nonzero_homotopy(self): self.exercise("hifm-epoch", 9, 10, 12)
    def test_every_epoch_validation_boundary_epoch_zero(self): self.exercise("linear", 0, 1, 3)


class ContinuationTests(unittest.TestCase):
    def test_two_stage_continuation_from_the_last_complete_epoch(self):
        torch.set_num_threads(1)
        arm = "hifm-epoch"
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            root = Path(temporary)
            # 400 rows and 168 molecules per global batch: two updates per epoch.
            manifest, data = fixture(root / "fixture", train_rows=400)
            parent_dir = root / "stage1"
            train(configure(manifest, data, parent_dir, arm, 3))
            parent = p.read(parent_dir / "run_manifest.json")
            self.assertEqual((parent["updates_per_epoch"], parent["homotopy_budget_updates"]), (2, 3))
            last, final = parent_dir / "checkpoints/last.ckpt", parent_dir / "checkpoints/final.ckpt"
            hashes = {path: p.sha(path) for path in (last, final)}
            saved = torch.load(last, map_location="cpu", weights_only=False)
            report = inspect_boundary(saved, parent, 3)
            self.assertEqual((report["step"], report["repeated_tail_updates"]), (2, 1))
            self.assertEqual(start_step(parent_dir), 2)
            with self.assertRaises(ValueError):
                inspect_boundary(torch.load(final, map_location="cpu", weights_only=False), parent, 3)
            with self.assertRaisesRegex(ValueError, "last complete epoch"):
                inspect_boundary(saved, parent, 5)
            def first_float(s):
                return next(v for v in s["state_dict"].values() if torch.is_tensor(v) and v.is_floating_point())
            for mutate, message in (
                    (lambda s: s["lr_schedulers"][0].update(last_epoch=0), "Scheduler counter"),
                    (lambda s: next(iter(s["optimizer_states"][0]["state"].values())).update(step=torch.tensor(1.)),
                     "Adam update counters"),
                    (lambda s: s.pop("geom_resume_boundary"), "Unknown finalized"),
                    (lambda s: first_float(s).fill_(float("nan")), "Nonfinite")):
                wrong = copy.deepcopy(saved); mutate(wrong)
                with self.assertRaisesRegex(ValueError, message): inspect_boundary(wrong, parent, 3)

            def child(name, child_arm=arm, updates=6, **extra):
                extra = {"continue_from":str(parent_dir), "homotopy_budget_updates":None, **extra}
                return configure(manifest, data, root / name, child_arm, updates, **extra)

            refusals = [(child("wrong_arm", "linear"), "identity differs"),
                        (child("wrong_seed", seed=7), "identity differs"),
                        (child("wrong_ramp", homotopy_budget_updates=6), "equal the parent budget"),
                        (child("short", updates=2), "must exceed 2")]
            original_arguments = runner.arguments
            def changed_lr(*args, **kwargs):
                values = original_arguments(*args, **kwargs); values.lr = 1e-4
                return values
            for config, message in refusals:
                with self.subTest(message=message):
                    with self.assertRaisesRegex((ValueError, RuntimeError), message): train(config)
            with patch.object(runner, "arguments", changed_lr):
                with self.assertRaisesRegex(RuntimeError, "training-setting change: lr"): train(child("wrong_lr"))
            (parent_dir / "completed.json").rename(parent_dir / "completed.moved")
            try:
                with self.assertRaisesRegex(RuntimeError, "Parent run is not complete"): train(child("incomplete"))
            finally:
                (parent_dir / "completed.moved").rename(parent_dir / "completed.json")
            for name in ("wrong_arm", "wrong_seed", "wrong_ramp", "short", "wrong_lr", "incomplete"):
                self.assertFalse((root / name / "run_manifest.json").exists())
                self.assertFalse((root / name / "checkpoints").exists())

            child_dir = root / "stage2"
            config = child("stage2")
            def stop(callback, trainer, model): raise RuntimeError("TEST_STOP_BEFORE_UPDATES")
            with patch.object(runner.Provenance, "on_train_start", stop):
                with self.assertRaisesRegex(RuntimeError, "TEST_STOP_BEFORE_UPDATES"): train(config)
            self.assertFalse((child_dir / "checkpoints/last.ckpt").exists())
            start = torch.load(child_dir / "checkpoints/start.ckpt", map_location="cpu", weights_only=False)
            for key in ("state_dict", "optimizer_states", "lr_schedulers", "loops"):
                self.assertEqual(state_digest(start[key]), state_digest(saved[key]))
            self.assertEqual(start["global_step"], 2)
            protocol = start["geom_core_protocol"]
            self.assertEqual(protocol, p.read(child_dir / "run_manifest.json"))
            record = protocol["continuation"]
            self.assertEqual({k: record[k] for k in ("parent_run", "parent_fingerprint",
                              "parent_last_checkpoint_sha256", "start_step", "original_budget")},
                             {"parent_run": str(parent_dir.resolve()), "parent_fingerprint": parent["fingerprint"],
                              "parent_last_checkpoint_sha256": hashes[last], "start_step": 2, "original_budget": 3})
            self.assertIn("not a bitwise replay", record["rng_policy"])
            self.assertEqual((protocol["expected_steps"], protocol["homotopy_budget_updates"]), (6, 3))
            self.assertEqual(p.read(child_dir / "continuation_import.json")["start_checkpoint_sha256"],
                             p.sha(child_dir / "checkpoints/start.ckpt"))
            task = task_of(config)
            with self.assertRaises(FileExistsError):
                import_boundary(task, protocol, child_dir)
            with self.assertRaisesRegex(ValueError, "identity differs"):
                import_boundary(task, {**protocol, "smoke": False}, root / "full")
            relaxed = {**protocol, "arguments": {**protocol["arguments"], "n_validation_mols": 7}}
            import_boundary(task, relaxed, root / "exempt")
            self.assertEqual(torch.load(root / "exempt/checkpoints/start.ckpt", map_location="cpu",
                                        weights_only=False)["geom_core_protocol"], relaxed)
            orphan = root / "orphan"
            (orphan / "checkpoints").mkdir(parents=True)
            shutil.copy(child_dir / "checkpoints/start.ckpt", orphan / "checkpoints/start.ckpt")
            with self.assertRaisesRegex(RuntimeError, "FileExistsError"): train(child("orphan"))

            calls = []
            native_progress = GlobalBatchDM.set_training_progress
            def spy(dm, completed, total):
                calls.append((completed, total))
                return native_progress(dm, completed, total)
            save = runner.Provenance.save_finalized_epoch
            def interrupt(callback, trainer, model):
                save(callback, trainer, model)
                if trainer.global_step == 4: raise RuntimeError("TEST_CONTINUATION_INTERRUPTION")
            with patch.object(GlobalBatchDM, "set_training_progress", spy):
                with patch.object(runner.Provenance, "save_finalized_epoch", interrupt):
                    with self.assertRaisesRegex(RuntimeError, "TEST_CONTINUATION_INTERRUPTION"): train(config)
                restored = p.read(child_dir / "restored_state_verified.json")
                self.assertEqual((restored["global_step"], restored["model_optimizer_scheduler_exact"]), (2, True))
                self.assertEqual(p.read(child_dir / "resume_boundary_report.json")["next_epoch"], 1)
                train(config)
            self.assertEqual(p.read(child_dir / "restored_state_verified.json")["global_step"], 4)
            self.assertEqual(calls, [(2, 3), (4, 3)])

            end = torch.load(child_dir / "checkpoints/final.ckpt", map_location="cpu", weights_only=False)
            p.checkpoint_gate(end, parent["manifest_sha256"], 6, smoke=True, arm=arm)
            self.assertEqual(int(end["state_dict"]["ema_gen.n_averaged"]), 6)
            self.assertEqual(end["lr_schedulers"][0]["last_epoch"], 6)
            self.assertTrue(all(int(v["step"]) == 6 for v in end["optimizer_states"][0]["state"].values()))
            self.assertEqual(end["geom_core_progress"]["homotopy_coefficient"], 1.)
            self.assertEqual(end["geom_core_protocol"]["continuation"], record)
            self.assertEqual(p.read(child_dir / "completed.json")["protocol"]["continuation"], record)
            self.assertEqual({path: p.sha(path) for path in hashes}, hashes)
            with self.assertRaisesRegex(FileExistsError, "Completed model"): train(config)
            self.assertEqual(origin(parent_dir, child_dir), record)
            with self.assertRaisesRegex(ValueError, "not continued from"): origin(root / "elsewhere", child_dir)


if __name__ == "__main__":
    unittest.main()
