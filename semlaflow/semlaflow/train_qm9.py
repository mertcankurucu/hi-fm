"""Hessian-QM9 training on one GPU: native SemlaFlow model, losses and optimizer with the HI-FM coordinate paths."""
import argparse
import copy
import json
import multiprocessing
import os
import time
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

import semlaflow.scriptutil as util
from semlaflow import train as native
from semlaflow.data.az_geom import HessianGeometricInterpolant
from semlaflow.data.hessian_qm9 import HessianQM9Dataset, HessianQM9DM, json_digest, write_json
from semlaflow.data.interpolate import GeometricNoiseSampler
from semlaflow.provenance import build_code_provenance


def model_arguments(args):
    # Architecture and all general training defaults are read from the existing
    # upstream-derived entry point, not maintained as a second model recipe.
    names = ("d_model n_layers d_message d_edge n_coord_sets n_attn_heads d_message_hidden "
             "coord_norm size_emb max_atoms arch lr acc_batches gradient_clip_val type_loss_weight "
             "charge_loss_weight categorical_strategy lr_schedule bucket_cost_scale "
             "n_validation_mols val_check_epochs num_inference_steps type_dist_temp time_alpha time_beta").split()
    values = {name: getattr(native, "DEFAULT_" + name.upper()) for name in names}
    values.update(dataset="qm9", data_format="hessian-qm9", batch_cost=4096, epochs=300,
                  warm_up_steps=2000, bond_loss_weight=0.5, use_ema=True, self_condition=True,
                  cat_sampling_noise_level=1, trial_run=args.smoke, max_steps=None,
                  seed=args.seed, coordinate_path=args.coordinate_path,
                  homotopy_budget_fraction=1.0, homotopy_phases=20,
                  coord_noise_std_dev=0.0 if args.profile == "strict-gaussian" else 0.2,
                  optimal_transport="none" if args.profile == "strict-gaussian" else "equivariant")
    return argparse.Namespace(**values)


def interpolant(vocab, config, training=True):
    prior = GeometricNoiseSampler(vocab.size, 5, coord_noise="gaussian",
                                 type_noise="uniform-sample", bond_noise="uniform-sample", zero_com=True)
    return HessianGeometricInterpolant(
        prior, coordinate_path=config.coordinate_path if training else "linear",
        cond_number=2.0, kappa=1.0, hyperbolize=True,
        homotopy_budget_fraction=getattr(config, "homotopy_budget_fraction", 1.0),
        homotopy_phases=getattr(config, "homotopy_phases", 20),
        type_interpolation="unmask", bond_interpolation="unmask",
        coord_noise_std=config.coord_noise_std_dev if training else 0.0,
        equivariant_ot=training and config.optimal_transport == "equivariant", batch_ot=False,
        time_alpha=2.0, time_beta=1.0, fixed_time=None if training else 0.9,
    )


def build_dm(args, config, vocab):
    train = HessianQM9Dataset(args.manifest, "train", vocab=vocab,
                             load_hessian=config.coordinate_path != "linear")
    val = HessianQM9Dataset(args.manifest, "val", vocab=vocab, load_hessian=False, verify_pack=False)
    val = val.sample(config.n_validation_mols, replacement=False)
    return HessianQM9DM(train, val, None, config.batch_cost,
                        train_interpolant=interpolant(vocab, config),
                        val_interpolant=interpolant(vocab, config, training=False),
                        bucket_limits=util.QM9_BUCKET_LIMITS, bucket_cost_scale="linear",
                        pad_to_bucket=False, num_workers=args.num_workers)


def sampler_report(dm, epochs=300):
    sampler = dm._sampler(dm.train_dataset, drop_last=True)
    buckets = []
    for limit, ids, size, batches in zip(dm.bucket_limits, sampler.buckets,
                                       sampler.bucket_batch_sizes, sampler.batches_per_bucket):
        buckets.append({"max_atoms": limit, "selected_molecules": len(ids), "batch_molecules": size,
                        "updates_per_epoch": batches, "omitted_per_epoch": len(ids) - size * batches,
                        "never_sampled": len(ids) if batches == 0 else 0})
    return {"policy": "official-round-to-8-drop-last-per-bucket", "buckets": buckets,
            "selected_molecules": len(dm.train_dataset), "optimizer_updates_per_epoch": len(sampler),
            "total_optimizer_updates": epochs * len(sampler),
            "never_sampled_molecules": sum(b["never_sampled"] for b in buckets),
            "omitted_molecules_per_epoch": sum(b["omitted_per_epoch"] for b in buckets)}


class ProvenanceCallback(L.Callback):
    def __init__(self, payload, output):
        self.payload, self.output = payload, output
        self._timing_start = None

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step == 20:
            self._timing_start = time.perf_counter()
        elif trainer.global_step == 100 and self._timing_start is not None:
            elapsed = time.perf_counter() - self._timing_start
            report = {"measured_updates": 80, "elapsed_seconds": elapsed,
                      "seconds_per_update": elapsed / 80,
                      "estimated_remaining_training_hours_excluding_validation_and_evaluation":
                      elapsed / 80 * (self.payload["expected_steps"] - 100) / 3600}
            write_json(self.output / "timing.json", report)
            print("QM9_TIMING:", json.dumps(report), flush=True)

    def on_train_epoch_start(self, trainer, pl_module):
        trainer.datamodule.set_training_progress(trainer.global_step, self.payload["expected_steps"])

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint["hessian_qm9_protocol"] = self.payload

    def on_train_end(self, trainer, pl_module):
        if trainer.global_step != self.payload["expected_steps"]:
            raise RuntimeError("Training ended short of the recorded budget; no final checkpoint issued")
        trainer.save_checkpoint(str(self.output / "checkpoints" / "final.ckpt"))


def apply_update_budget(config, report, max_steps=33000):
    updates = report["optimizer_updates_per_epoch"]
    if not updates:
        raise ValueError("Official bucket sampler produces zero updates")
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    config.epochs = (max_steps + updates - 1) // updates
    report["total_optimizer_updates"] = max_steps
    report["nominal_epoch_limit"] = config.epochs
    report["budget_basis"] = "explicit optimizer-update budget; the reported runs used 33000"
    return report


def main(args):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("The Hessian-QM9 trainer runs on one GPU")
    L.seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("high")
    util.disable_lib_stdout()
    config = model_arguments(args)
    vocab = util.build_vocab()
    dm = build_dm(args, config, vocab)
    report = apply_update_budget(config, sampler_report(dm), args.max_steps)
    print(json.dumps(report, indent=2), flush=True)
    if not report["optimizer_updates_per_epoch"]:
        raise ValueError("Official bucket sampler produces zero updates")
    if report["never_sampled_molecules"]:
        print("WARNING: official drop-last completely omits some small buckets; inspect the sampler report.", flush=True)
    if args.preflight:
        return
    if args.num_workers and multiprocessing.get_start_method() != "fork":
        raise RuntimeError("Data-loader workers must be fork-started; train on Linux")
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires one CUDA GPU; --preflight works on CPU")
    output = Path(args.output)
    if (output / "checkpoints/final.ckpt").exists():
        raise FileExistsError("Run already finished; refusing duplicate training")
    if args.smoke:
        config.num_inference_steps = 5
    expected = min(2, report["optimizer_updates_per_epoch"]) if args.smoke else report["total_optimizer_updates"]
    config.max_steps = expected
    provenance = build_code_provenance()
    protocol = {"arguments": vars(config), "profile": args.profile, "smoke": args.smoke,
                "manifest_sha256": dm.train_dataset.manifest["manifest_sha256"],
                "sampler": report, "expected_steps": expected, "code": provenance, "devices": 1}
    fingerprint = json_digest({"arguments": vars(config), "manifest": protocol["manifest_sha256"],
                               "source": provenance["tree_sha256"], "smoke": args.smoke})
    protocol["fingerprint"] = fingerprint
    old = output / "run_manifest.json"
    checkpoint = output / "checkpoints/last.ckpt"
    if old.exists():
        previous = json.loads(old.read_text())
        if previous.get("fingerprint") != fingerprint or not checkpoint.exists():
            raise ValueError("Existing run configuration changed or lacks a resume checkpoint; use a new run directory")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved.get("hessian_qm9_protocol", {}).get("fingerprint") != fingerprint:
            raise ValueError("Resume checkpoint protocol mismatch")
        if int(saved["state_dict"]["ema_gen.n_averaged"]) != saved["global_step"]:
            raise ValueError("Resume checkpoint has an inconsistent EMA update count")
        # Lightning builds the resumed epoch's loader before on_train_epoch_start;
        # set the epoch-homotopy coefficient for the restored step first.
        dm.set_training_progress(int(saved["global_step"]), expected)
        del saved
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError("Output directory is nonempty and has no recognized run manifest")
    output.mkdir(parents=True, exist_ok=True)
    write_json(old, protocol)
    # Build through the no-SMILES (HDF5) branch; this only disables the native
    # in-training novelty metric. The recorded protocol keeps "hessian-qm9".
    build_config = copy.copy(config)
    build_config.data_format = "az-hdf5"
    model = native.build_model(build_config, dm, vocab)
    callbacks = [LearningRateMonitor(logging_interval="step"),
                 ModelCheckpoint(dirpath=output / "checkpoints", save_last=True, save_top_k=0, every_n_epochs=1),
                 ModelCheckpoint(dirpath=output / "checkpoints", filename="best-{epoch:03d}",
                                 monitor="val-validity", mode="max", save_top_k=1, every_n_epochs=10),
                 ProvenanceCallback(protocol, output)]
    trainer = L.Trainer(accelerator="gpu", devices=1, precision="32", max_epochs=1 if args.smoke else config.epochs,
                        max_steps=expected, accumulate_grad_batches=1, gradient_clip_val=1.0,
                        check_val_every_n_epoch=1 if args.smoke else 10,
                        limit_train_batches=2 if args.smoke else 1.0,
                        limit_val_batches=1 if args.smoke else 1.0,
                        num_sanity_val_steps=0 if args.smoke else 2,
                        logger=CSVLogger(str(output), name="metrics"), log_every_n_steps=1 if args.smoke else 50,
                        callbacks=callbacks)
    trainer.fit(model, datamodule=dm, ckpt_path=str(checkpoint) if checkpoint.exists() else None)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(profile="strict-gaussian")
    p.add_argument("--max-steps", type=int, default=33000,
                   help="optimizer updates (reported: 33000); also the epoch-homotopy ramp length")
    p.add_argument("--coordinate-path", choices=["linear", "hifm", "hifm-time", "hifm-epoch"], required=True)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Two updates; separate output, never a paper checkpoint")
    return p


if __name__ == "__main__":
    main(parser().parse_args())
