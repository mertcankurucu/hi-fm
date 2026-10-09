"""Finalized-epoch checkpoints for the explicitly supported Lightning 2.4.0.

Save AFTER native epoch-end hooks, scheduler and completed counter. Restore
optimizer/EMA normally but start the NEXT epoch, not a completed-epoch replay.
This private-loop adapter rejects unknown versions and incomplete states.
"""
import hashlib
import json
import lightning
import torch
from lightning.pytorch.loops import _Loop
from lightning.pytorch.loops.fit_loop import _FitLoop

CONTRACT = "finalized-epoch-v1-lightning-2.4.0"
FIELDS = {"ready", "started", "processed", "completed"}


def state_digest(value):
    """Device-independent exact state fingerprint (no pickle serialization)."""
    digest=hashlib.sha256()
    def add(item):
        if isinstance(item,torch.Tensor):
            digest.update(str((str(item.dtype),tuple(item.shape))).encode())
            digest.update(item.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(item,dict):
            for key in sorted(item,key=lambda k:(type(k).__name__,str(k))):
                digest.update(repr(key).encode());add(item[key])
        elif isinstance(item,(list,tuple)):
            digest.update(str(len(item)).encode())
            for child in item:add(child)
        else:digest.update(json.dumps(item,sort_keys=True,allow_nan=False).encode())
    add(value)
    return digest.hexdigest()


def equal_counters(value, label):
    if (not isinstance(value, dict) or set(value) != FIELDS
            or any(type(v) is not int or v < 0 for v in value.values())
            or len(set(value.values())) != 1):
        raise ValueError("Incomplete/unknown " + label)
    return value["completed"]


def validate_boundary(checkpoint):
    """Only newly finalized, complete training-epoch checkpoints can resume."""
    try:
        marker = checkpoint["geom_resume_boundary"]
        fit = checkpoint["loops"]["fit_loop"]
        epoch = equal_counters(fit["epoch_progress"]["current"], "epoch boundary")
        batches = equal_counters(fit["epoch_loop.batch_progress"]["current"], "training boundary")
        validation = fit["epoch_loop.val_loop.batch_progress"]
        n_val = equal_counters(validation["current"], "validation boundary")
        step = checkpoint["global_step"]
        if (marker["contract"] != CONTRACT or marker["next_epoch"] != epoch
                or marker["step"] != step or marker["batches_per_epoch"] != batches
                or epoch < 1 or batches < 1 or step != epoch * batches):
            raise ValueError("Checkpoint is not a finalized complete epoch")
        # Equal counters alone accept a partial between-batches validation.
        if n_val and validation["is_last_batch"] is not True:
            raise ValueError("Partial validation population is not resumable")
        if marker["validation_scheduled"] and n_val != marker["validation_batches"]:
            raise ValueError("Incomplete scheduled validation population")
        ema = int(checkpoint["state_dict"]["ema_gen.n_averaged"])
        optim = fit["epoch_loop.automatic_optimization.optim_progress"]["optimizer"]["step"]["total"]
        if ema != step or optim["completed"] != step or optim["ready"] != step:
            raise ValueError("Optimizer/EMA counters disagree")
    except (KeyError, TypeError) as error:
        raise ValueError("Unknown finalized checkpoint schema; do not migrate old checkpoints implicitly") from error
    return {"contract": CONTRACT, "step": step, "next_epoch": epoch,
            "completed_validation_batches": n_val, "saved_state_changed": False}


class FinalizedEpochFitLoop(_FitLoop):
    def on_advance_end(self):
        super().on_advance_end()
        # A terminal partial epoch is valid for final evaluation, not resume.
        if self.epoch_loop.batch_progress.current.completed == self.trainer.num_training_batches:
            for callback in self.trainer.callbacks:
                save = getattr(callback, "save_finalized_epoch", None)
                if save is not None:
                    save(self.trainer, self.trainer.lightning_module)

    def load_state_dict(self, state_dict, prefix=""):
        if prefix or not getattr(self.trainer, "_geom_boundary_validated", False):
            raise ValueError("Unvalidated finalized-epoch resume")
        super().load_state_dict(state_dict, prefix)
        # Keep all progress and optimizer/scheduler totals. Native fresh-epoch
        # reset clears only per-epoch cursors when the NEXT epoch begins.
        _Loop.restarting.fset(self, False)


def install_boundary_loop(trainer):
    if lightning.__version__ != "2.4.0":
        raise RuntimeError("Finalized-epoch adapter requires Lightning 2.4.0; no automatic upgrade/downgrade")
    if type(trainer.fit_loop) is not _FitLoop:
        raise ValueError("Unexpected Lightning fit loop")
    trainer.fit_loop.__class__ = FinalizedEpochFitLoop
