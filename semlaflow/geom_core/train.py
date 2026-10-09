"""Train one GEOM model on one GPU, or on four GPUs under torch.distributed.run with the same global batches."""
import argparse
import multiprocessing
import os
import time
from pathlib import Path
import lightning as L
import numpy as np
import torch
import torch.distributed as dist
from lightning.pytorch.strategies import DDPStrategy
from lightning.pytorch.callbacks import LearningRateMonitor
from lightning.pytorch.loggers import CSVLogger
from geom_core.protocol import (SCHEMA, arguments, task_config, verify_code, read, write, digest,
                                checkpoint_gate, load_config)
from geom_core.data import checked_manifest
from geom_core.distributed import (setup, rank, world, rank_zero_call, run_lock,
    adapt_dm, adapt_model, AtomicCheckpointIO, replica_state_check)


class Provenance(L.Callback):
    def __init__(self, protocol, output):
        self.protocol, self.output = protocol, Path(output)
        self.starts, self.durations = {}, []
        self.wall_durations, self.previous_end = [], None

    def on_load_checkpoint(self, trainer, model, checkpoint):
        from geom_core.resume import validate_boundary, state_digest
        report = validate_boundary(checkpoint)
        self.restored_state_expected = [state_digest(checkpoint[key]) for key in
            ("state_dict","optimizer_states","lr_schedulers")]
        trainer._geom_boundary_validated = True
        rank_zero_call(lambda: write(self.output/"resume_boundary_report.json", report))
        if rank() == 0:
            print("FINALIZED_EPOCH_RESTORED", report, flush=True)

    def on_train_start(self, trainer, model):
        if hasattr(self,"restored_state_expected"):
            from geom_core.resume import state_digest
            actual=[state_digest(model.state_dict()),
                state_digest([opt.state_dict() for opt in trainer.optimizers]),
                state_digest([config.scheduler.state_dict() for config in trainer.lr_scheduler_configs])]
            if actual!=self.restored_state_expected:
                raise RuntimeError("Restored raw/EMA weights, optimizer moments or scheduler differ from checkpoint")
            rank_zero_call(lambda:write(self.output/"restored_state_verified.json",{
                "model_optimizer_scheduler_exact":True,"digests":actual,"global_step":trainer.global_step}))

    def on_train_epoch_start(self, trainer, model):
        trainer.datamodule.set_epoch(trainer.current_epoch)
        trainer.datamodule.set_training_progress(trainer.global_step,
            self.protocol.get("homotopy_budget_updates", self.protocol["expected_steps"]))

    def on_train_batch_start(self, trainer, model, batch, batch_idx):
        if self.protocol.get("boundary_check"):
            from itertools import islice
            indices = next(islice(iter(trainer.datamodule._train_sampler), batch_idx, None))
            item = {"step":trainer.global_step,"epoch":trainer.current_epoch,"batch_idx":batch_idx,
                "rows":indices,"homotopy":trainer.datamodule.train_interpolant.homotopy_fraction,
                "ema_updates":int(model.ema_gen.n_averaged),
                "lr":[g["lr"] for g in trainer.optimizers[0].param_groups]}
            # Diagnostic only. Per-rank files expose duplicate/replayed batches.
            write(self.output/"boundary_trace"/f"rank{rank()}_step{trainer.global_step:06d}.json",item)
        if len(self.durations) < 80:
            if model.device.type == "cuda": torch.cuda.synchronize()
            self.starts[batch_idx] = time.monotonic()

    def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
        loss = outputs.get("loss") if isinstance(outputs,dict) else outputs
        if loss is not None and not bool(torch.isfinite(loss).all()):
            raise ValueError("Nonfinite training loss; stop before wasting further updates")
        if batch_idx in self.starts:
            if model.device.type == "cuda": torch.cuda.synchronize()
            now = time.monotonic()
            elapsed = now - self.starts.pop(batch_idx)
            if trainer.global_step > 5:
                self.durations.append(elapsed)
                if self.previous_end is not None: self.wall_durations.append(now - self.previous_end)
            self.previous_end = now
            if self.durations:
                seconds = float(np.median(self.durations))
                wall_seconds = float(np.mean(self.wall_durations)) if self.wall_durations else seconds
                if rank() == 0: write(self.output/"timing.json", {"measured_updates":len(self.durations),
                    "median_seconds_per_update":seconds,"global_step":trainer.global_step,
                    "mean_wall_seconds_per_update_including_input_wait":wall_seconds,
                    "remaining_training_hours_excluding_validation":
                        wall_seconds*(self.protocol["expected_steps"]-trainer.global_step)/3600})

    def on_save_checkpoint(self, trainer, model, checkpoint):
        checkpoint["geom_core_protocol"] = self.protocol
        checkpoint["geom_core_progress"] = {"step":trainer.global_step,
            "epoch":trainer.current_epoch,"homotopy_coefficient":trainer.datamodule.train_interpolant.homotopy_fraction,
            "ema_updates":int(model.ema_gen.n_averaged),
            "learning_rates":[g["lr"] for g in trainer.optimizers[0].param_groups]}
        if getattr(self, "saving_boundary", False):
            from geom_core.resume import CONTRACT
            checkpoint["geom_resume_boundary"] = {"contract": CONTRACT,
                "next_epoch": trainer.current_epoch, "step": trainer.global_step,
                "batches_per_epoch": trainer.num_training_batches,
                "validation_scheduled": trainer.current_epoch % trainer.check_val_every_n_epoch == 0,
                "validation_batches": sum(trainer.num_val_batches) if trainer.val_dataloaders else 0}

    def on_validation_end(self, trainer, model):
        self.previous_end = None  # Do not mix chemistry-scoring time into update timing.

    def save_finalized_epoch(self, trainer, model):
        # Lightning calls callback batch-end hooks BEFORE MolecularCFM's EMA
        # batch-end update. A ModelCheckpoint there would save EMA one step late.
        # At this boundary every native EMA update is complete; no model hook changes.
        if int(model.ema_gen.n_averaged) != trainer.global_step:
            raise RuntimeError("Cannot save an inconsistent EMA/optimizer resume state")
        rank_zero_call(lambda: (self.output/"checkpoints").mkdir(parents=True,exist_ok=True))
        self.saving_boundary = True
        try:
            trainer.save_checkpoint(str(self.output/"checkpoints/last.ckpt"))
        finally:
            self.saving_boundary = False
        # All replicas checkpoint at the same completed update after native EMA.
        replica_state_check(model)
        if getattr(self,"interrupt_after_epoch",None) == trainer.current_epoch - 1:
            rank_zero_call(lambda:write(self.output/"intentional_interruption.json",
                {"step":trainer.global_step,"epoch":trainer.current_epoch-1,"reason":"resume-smoke-only"}))
            raise RuntimeError("INTENTIONAL_RESUME_SMOKE_INTERRUPTION")

    def on_train_end(self, trainer, model):
        if trainer.global_step != self.protocol["expected_steps"]:
            raise RuntimeError("Short training run: final checkpoint not issued")
        if int(model.ema_gen.n_averaged) != trainer.global_step:
            raise RuntimeError("EMA/optimizer update mismatch")
        rank_zero_call(lambda: (self.output/"checkpoints").mkdir(parents=True, exist_ok=True))
        trainer.save_checkpoint(str(self.output/"checkpoints/final.ckpt"))


def run(task, smoke=False, reference_one=False, interrupt=False, device="cuda", fixture=False):
    setup(device)
    with run_lock(task["run"]):
        return _run_locked(task, smoke, reference_one, interrupt, device, fixture)


def _run_locked(task, smoke=False, reference_one=False, interrupt=False, device="cuda", fixture=False):
    from semlaflow import train as native
    from semlaflow import scriptutil as util
    expected_world = 1 if reference_one else 4
    if world() != expected_world:
        raise ValueError(f"Expected {expected_world} ranks, got {world()}; no implicit GPU/batch changes")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    L.seed_everything(task["seed"], workers=True)
    config = load_config()
    output = Path(task["run"])
    boundary = task.get("boundary_check")
    if boundary and (not smoke or set(boundary)!={"val_every","train_batches","interrupt_after_epoch"}
                     or boundary["val_every"] not in (1,10) or boundary["train_batches"]!=1):
        raise ValueError("Boundary diagnostic is restricted to one-batch smoke epochs")
    if (output/"checkpoints/final.ckpt").exists():
        raise FileExistsError("Completed model already exists; no retraining")
    manifest = checked_manifest(task["manifest"])
    if manifest["manifest_sha256"] != task["manifest_sha256"]:
        raise ValueError("Changed prepared dataset")
    record = None
    ramp = task.get("homotopy_budget_updates")
    if task.get("continue_from"):
        from geom_core.continuation import origin
        record = rank_zero_call(lambda: origin(task["continue_from"], output))
        if ramp not in (None, record["original_budget"]):
            raise ValueError("homotopy_budget_updates must be omitted or equal the parent budget")
        floor = record["start_step"] if smoke else record["original_budget"]
        if task["updates"] <= floor:
            raise ValueError(f"Continuation max_steps must exceed {floor}")
        ramp = record["original_budget"]
    elif smoke:
        ramp = task["updates"]
    elif ramp is None:
        if task["arm"] == "hifm-epoch":
            raise ValueError("coordinate_path hifm-epoch requires an explicit homotopy_budget_updates")
        ramp = task["updates"]
    args = arguments(task["manifest"], config["data_path"], task["arm"], task["updates"], smoke)
    args.seed = task["seed"]
    util.disable_lib_stdout()
    if fixture:
        args.d_model=64; args.n_layers=2; args.n_coord_sets=8; args.n_attn_heads=8
        args.d_message=32; args.d_edge=32; args.d_message_hidden=32; args.size_emb=16
        args.num_workers=0
    if args.num_workers and multiprocessing.get_start_method() != "fork":
        raise RuntimeError("Data-loader workers must be fork-started; train on Linux")
    vocab = util.build_vocab(); dm = adapt_dm(native.build_dm(args, vocab))
    steps_per_epoch = len(dm.train_dataloader())
    if not steps_per_epoch: raise ValueError("Empty training loader")
    protocol = {"schema":SCHEMA, "arguments":vars(args),"source_sha256":verify_code(),
        "manifest_sha256":manifest["manifest_sha256"],"expected_steps":task["updates"],
        "smoke":smoke,"updates_per_epoch":steps_per_epoch,"fraction":task["fraction"],
        "training_max_atoms":config["training_max_atoms"],"world_size":world(),
        "execution":"global batch split across ranks; global padding and prior size; one self-conditioning draw per global update",
        "validation":"rank-zero native full population; broadcast scalar metrics; no duplicated scoring",
        "fixture":fixture,
        "boundary_check":boundary,
        "resume_policy":"finalized-epoch-v1 Lightning 2.4.0; next epoch, no replay; not claimed bitwise RNG replay",
        "homotopy_budget_updates":ramp,
        "epoch_homotopy":"20 phases over homotopy_budget_updates on the absolute update clock; refreshed at epoch boundaries; endpoint held afterwards"}
    if record is not None:
        protocol["continuation"] = record
    protocol["fingerprint"] = digest(protocol)
    last = output/"checkpoints/last.ckpt"
    metadata = output/"run_manifest.json"
    def prepare_output():
        if metadata.exists():
            previous=read(metadata)
            candidate = last if last.exists() else output/"checkpoints/start.ckpt"
            if previous["fingerprint"] != protocol["fingerprint"] or not candidate.exists():
                raise ValueError("Existing run changed or has no resumable checkpoint")
            saved=torch.load(candidate,map_location="cpu",weights_only=False)
            if saved.get("geom_core_protocol",{}).get("fingerprint") != protocol["fingerprint"]:
                raise ValueError("Resume checkpoint provenance differs")
            if int(saved["state_dict"]["ema_gen.n_averaged"]) != saved["global_step"]:
                raise ValueError("Resume checkpoint has an inconsistent EMA update count")
            return str(candidate)
        if output.exists() and any(x.name != ".writer.lock" for x in output.iterdir()): raise FileExistsError(output)
        if record is not None:
            from geom_core.continuation import import_boundary
            start = import_boundary(task, protocol, output)
            write(metadata,protocol)
            return str(start)
        write(metadata,protocol)
        return None
    resume_path=rank_zero_call(prepare_output)
    model = adapt_model(native.build_model(args,dm,vocab))
    # Select CUDA explicitly for each external torchrun rank before Trainer setup.
    if device == "cuda": model.to(torch.device("cuda",int(os.environ.get("LOCAL_RANK",0))))
    progress=Provenance(protocol,output)
    progress.interrupt_after_epoch=(boundary["interrupt_after_epoch"] if boundary else 0) if interrupt else None
    callbacks=[progress, LearningRateMonitor(logging_interval="step")]
    kwargs={}
    if world()>1:
        kwargs["strategy"]=DDPStrategy(find_unused_parameters=True,broadcast_buffers=False,
                                       process_group_backend="nccl" if device=="cuda" else "gloo")
    if smoke and record is None: kwargs["limit_train_batches"]=20 if fixture else 50
    if boundary: kwargs["limit_train_batches"]=boundary["train_batches"]
    trainer=L.Trainer(accelerator="gpu" if device=="cuda" else "cpu",devices=world(),precision="32",max_epochs=-1,max_steps=task["updates"],
        accumulate_grad_batches=1,gradient_clip_val=1.0,
        check_val_every_n_epoch=boundary["val_every"] if boundary else (1 if smoke else 10),
        num_sanity_val_steps=0 if resume_path or (smoke and not boundary) else 2, limit_val_batches=1.0,
        callbacks=callbacks,logger=CSVLogger(str(output/"metrics"),name=""),log_every_n_steps=10,
        use_distributed_sampler=False,enable_progress_bar=False,enable_checkpointing=False,
        plugins=[AtomicCheckpointIO()],**kwargs)
    from geom_core.resume import install_boundary_loop
    install_boundary_loop(trainer)
    try:
        trainer.fit(model,dm,ckpt_path=resume_path)
    finally:
        dm.train_dataset.close()
        dm.val_dataset.dataset.close()
    state_hash=replica_state_check(model)
    def finish():
        saved=torch.load(output/"checkpoints/final.ckpt",map_location="cpu",weights_only=False)
        checkpoint_gate(saved,manifest["manifest_sha256"],task["updates"],smoke,task["arm"])
        write(output/"completed.json",{"_complete":True,"protocol":protocol,
              "replica_state_sha256":state_hash,"progress":saved["geom_core_progress"]})
    rank_zero_call(finish)


if __name__=="__main__":
    p=argparse.ArgumentParser(description="Train one SemlaFlow GEOM model on one GPU, or on four GPUs under "
                              "python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4.")
    p.add_argument("--config", required=True, help="Per-run JSON configuration")
    p.add_argument("--smoke",action="store_true",
                   help="Two updates (after the continuation start step, if any); separate output directory required")
    p.add_argument("--preflight",action="store_true",help="Check manifest and print batch counts without training")
    a=p.parse_args()
    os.environ["HIFM_GEOM_CONFIG"] = str(Path(a.config).resolve())
    config, task = task_config()
    if a.preflight:
        from geom_core.protocol import batch_report
        manifest = checked_manifest(task["manifest"])
        report = batch_report({s["n_atoms"]: s["split_counts"]["train"] for s in manifest["shards"]})
        print(__import__("json").dumps({"task":task,"sampler":report,
            "equivalent_epochs":task["updates"]/report["updates_per_epoch"]},indent=2))
    else:
        if a.smoke:
            from geom_core.continuation import start_step
            task["updates"] = 2 + (start_step(task["continue_from"]) if task["continue_from"] else 0)
        run(task, smoke=a.smoke, reference_one=world()==1)
    if dist.is_initialized(): dist.destroy_process_group()
