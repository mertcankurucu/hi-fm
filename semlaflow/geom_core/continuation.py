"""Continue a completed run from its last finalized epoch under a larger update budget.

The parent run directory is only read. The child starts from
``checkpoints/start.ckpt``, a copy of the parent's ``last.ckpt`` whose training
state is unchanged and whose ``geom_core_protocol`` is the child protocol.
"""
from pathlib import Path
import torch
from geom_core.protocol import read, write, sha, digest, atomic_torch, checkpoint_gate
from geom_core.resume import validate_boundary, state_digest

RNG_POLICY = ("Weights, EMA, optimizer, scheduler and loop counters restored exactly; worker RNG streams "
              "restart from seed_everything (not a bitwise replay); updates after the parent's last "
              "completed epoch are trained again")
STATE_KEYS = ("state_dict", "optimizer_states", "lr_schedulers", "loops")


def start_step(folder):
    """Last finalized-epoch step at or before the parent budget."""
    parent = read(Path(folder) / "run_manifest.json")
    per_epoch = parent["updates_per_epoch"]
    return per_epoch * (parent["expected_steps"] // per_epoch)


def inspect_boundary(saved, parent, original_budget):
    report = validate_boundary(saved)
    if saved.get("geom_core_protocol") != parent:
        raise ValueError("Checkpoint and parent run manifest differ")
    if parent.get("fingerprint") != digest({k: v for k, v in parent.items() if k != "fingerprint"}):
        raise ValueError("Parent run fingerprint is invalid")
    step = report["step"]
    per_epoch = parent["updates_per_epoch"]
    if (parent["expected_steps"] != original_budget or per_epoch != saved["geom_resume_boundary"]["batches_per_epoch"]
            or not 0 < step <= original_budget or original_budget - step >= per_epoch):
        raise ValueError("Not the last complete epoch before the parent budget")
    if parent.get("homotopy_budget_updates") != original_budget:
        raise ValueError("Parent homotopy ramp does not end at its update budget")
    if parent["arguments"]["lr_schedule"] != "constant":
        raise ValueError("Only the constant-after-warmup learning rate is supported")
    if len(saved.get("optimizer_states", [])) != 1 or len(saved.get("lr_schedulers", [])) != 1:
        raise ValueError("Expected one optimizer and one scheduler")
    opt = saved["optimizer_states"][0]
    if not opt["state"] or any(int(s["step"]) != step for s in opt["state"].values()):
        raise ValueError("Adam update counters differ from the checkpoint clock")
    if saved["lr_schedulers"][0].get("last_epoch") != step:
        raise ValueError("Scheduler counter differs from optimizer clock")
    if step >= parent["arguments"]["warm_up_steps"]:
        if any(abs(g["lr"] - parent["arguments"]["lr"]) > 1e-12 for g in opt["param_groups"]):
            raise ValueError("Unexpected post-warmup learning rate")
    for value in saved["state_dict"].values():
        if torch.is_tensor(value) and value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError("Nonfinite model/EMA state")
    return {**report, "original_final_step": original_budget,
            "repeated_tail_updates": original_budget - step}


def verify_parent(folder):
    """Verify a completed parent run and return its continuation record."""
    folder = Path(folder)
    for name in ("run_manifest.json", "completed.json", "checkpoints/final.ckpt", "checkpoints/last.ckpt"):
        if not (folder / name).is_file():
            raise ValueError("Parent run is not complete: missing " + str(folder / name))
    parent = read(folder / "run_manifest.json")
    completed = read(folder / "completed.json")
    if completed.get("_complete") is not True or completed.get("protocol") != parent:
        raise ValueError("Parent run is not complete")
    budget = parent["expected_steps"]
    final = torch.load(folder / "checkpoints/final.ckpt", map_location="cpu", weights_only=False)
    checkpoint_gate(final, parent["manifest_sha256"], budget, parent["smoke"], parent["arguments"]["coordinate_path"])
    if final["geom_core_protocol"] != parent:
        raise ValueError("Parent final checkpoint and run manifest differ")
    del final
    last = folder / "checkpoints/last.ckpt"
    checksum = sha(last)
    report = inspect_boundary(torch.load(last, map_location="cpu", weights_only=False), parent, budget)
    if sha(last) != checksum:
        raise ValueError("Parent checkpoint changed while being inspected")
    return {"parent_run": str(folder.resolve()), "parent_fingerprint": parent["fingerprint"],
            "parent_last_checkpoint_sha256": checksum, "start_step": report["step"],
            "original_budget": budget, "repeated_tail_updates": report["repeated_tail_updates"],
            "rng_policy": RNG_POLICY}


def origin(folder, output):
    """Record stored by an earlier start of this run, else a fresh verification of the parent."""
    metadata = Path(output) / "run_manifest.json"
    if metadata.exists():
        record = read(metadata).get("continuation")
        if not record or record["parent_run"] != str(Path(folder).resolve()):
            raise ValueError("Existing run was not continued from " + str(folder))
        return record
    return verify_parent(folder)


def import_boundary(task, protocol, output):
    """Write the child's start.ckpt; only the protocol entry changes."""
    record = protocol["continuation"]
    path = Path(output) / "checkpoints/start.ckpt"
    if path.exists():
        raise FileExistsError(path)
    folder = Path(record["parent_run"])
    source = folder / "checkpoints/last.ckpt"
    if sha(source) != record["parent_last_checkpoint_sha256"]:
        raise ValueError("Parent checkpoint changed after verification")
    parent = read(folder / "run_manifest.json")
    saved = torch.load(source, map_location="cpu", weights_only=False)
    report = inspect_boundary(saved, parent, record["original_budget"])
    if (report["step"] != record["start_step"] or parent["fingerprint"] != record["parent_fingerprint"]
            or parent["schema"] != protocol["schema"] or parent["source_sha256"] != protocol["source_sha256"]
            or parent["manifest_sha256"] != task["manifest_sha256"]
            or parent["arguments"]["coordinate_path"] != task["arm"]
            or parent["arguments"]["seed"] != task["seed"]
            or parent["fixture"] != protocol["fixture"] or (parent["smoke"] and not protocol["smoke"])):
        raise ValueError("Continuation source identity differs")
    allowed = {"max_steps"}
    if protocol["smoke"]:
        allowed.add("n_validation_mols")
    for key in sorted(set(parent["arguments"]) | set(protocol["arguments"])):
        if key not in allowed and parent["arguments"].get(key) != protocol["arguments"].get(key):
            raise ValueError("Unexpected training-setting change: " + key)
    if parent["updates_per_epoch"] != protocol["updates_per_epoch"]:
        raise ValueError("Global batch sampler length changed")
    if parent["world_size"] != protocol["world_size"]:
        raise ValueError("World size changed")
    before = [state_digest(saved[k]) for k in STATE_KEYS]
    saved["geom_core_protocol"] = protocol
    if before != [state_digest(saved[k]) for k in STATE_KEYS]:
        raise RuntimeError("Checkpoint import changed training state")
    atomic_torch(path, saved)
    write(Path(output) / "continuation_import.json", {"_complete": True, **report, "continuation": record,
          "preserved_state_keys": list(STATE_KEYS), "preserved_state_digests": before,
          "start_checkpoint_sha256": sha(path)})
    return path
