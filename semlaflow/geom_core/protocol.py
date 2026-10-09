"""Scientific settings, immutable provenance and checkpoint gates."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path

SCHEMA = "hifm-core-geom-v1"
ARMS = ("linear", "hifm", "hifm-time", "hifm-epoch")
SEED = 12345
ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    """Atomic JSON replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp-" + str(os.getpid()))
    with temp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


@contextlib.contextmanager
def lock(directory):
    """Exclusive, non-blocking writer lock; the OS releases it if the process dies."""
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    f = (directory / ".writer.lock").open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0); f.write(b"0"); f.flush(); f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        f.close()


def atomic_torch(path, value):
    import torch
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + str(os.getpid()))
    with temporary.open("wb") as f:
        torch.save(value, f); f.flush(); os.fsync(f.fileno())
    os.replace(temporary, path)


def verify_code():
    """Fingerprint of the runtime training packages (semlaflow and geom_core)."""
    from semlaflow.provenance import source_digest
    return source_digest()


def load_config():
    """Per-run JSON configuration; paths are relative to the JSON file.

    ``continue_from`` names a completed run directory whose last finalized epoch
    starts this run; its homotopy budget is then inherited from that run.
    """
    path = Path(os.environ["HIFM_GEOM_CONFIG"]).resolve()
    value = read(path)
    required = {"data_path", "manifest", "output", "coordinate_path", "max_steps"}
    allowed = required | {"seed", "data_label", "homotopy_budget_updates", "continue_from"}
    if not required <= value.keys() or value.keys() - allowed:
        raise ValueError("Configuration needs " + str(sorted(required)) + "; unknown keys are rejected")
    if value["coordinate_path"] not in ARMS:
        raise ValueError("Unknown coordinate path")
    if type(value["max_steps"]) is not int or value["max_steps"] < 1:
        raise ValueError("max_steps must be a positive integer")
    if "homotopy_budget_updates" not in value and "continue_from" not in value:
        if value["coordinate_path"] == "hifm-epoch":
            raise ValueError("coordinate_path hifm-epoch requires an explicit homotopy_budget_updates")
        value["homotopy_budget_updates"] = value["max_steps"]
    ramp = value.get("homotopy_budget_updates", 1)
    if type(ramp) is not int or ramp < 1:
        raise ValueError("homotopy_budget_updates must be a positive integer")
    if type(value.get("seed", SEED)) is not int or value.get("seed", SEED) < 0:
        raise ValueError("seed must be a nonnegative integer")
    for key in ("data_path", "manifest", "output", "continue_from"):
        if key in value:
            if type(value[key]) is not str:
                raise ValueError(key + " must be a path")
            value[key] = str((path.parent / value[key]).resolve())
    value["training_max_atoms"] = 72
    return value


def arguments(manifest, data, arm, updates, smoke=False):
    from semlaflow import train as native
    names = ("d_model n_layers d_message d_edge n_coord_sets n_attn_heads d_message_hidden "
             "coord_norm size_emb max_atoms arch lr acc_batches gradient_clip_val type_loss_weight "
             "charge_loss_weight categorical_strategy lr_schedule bucket_cost_scale "
             "n_validation_mols val_check_epochs num_inference_steps type_dist_temp time_alpha time_beta").split()
    values = {n: getattr(native, "DEFAULT_" + n.upper()) for n in names}
    if arm not in ARMS or type(updates) is not int or updates <= 0:
        raise ValueError("Invalid path/update budget")
    values.update(dataset="geom-drugs", data_format="az-hdf5", data_path=str(data),
                  manifest_path=str(manifest), coordinate_path=arm, batch_cost=4096,
                  epochs=200, max_steps=updates, warm_up_steps=10000,
                  bond_loss_weight=1.0, use_ema=True, self_condition=True,
                  cat_sampling_noise_level=1, coord_noise_std_dev=0.0, optimal_transport="none",
                  hifm_cond_number=2.0, hifm_kappa=1.0, hifm_hyperbolize=True,
                  hifm_homotopy_budget_fraction=1.0, seed=SEED, num_workers=4,
                  az_charge_column=1, az_assume_neutral_charges=False, trial_run=False)
    if smoke:
        values.update(n_validation_mols=4)
    return argparse.Namespace(**values)


def batch_report(counts_by_atoms, cost=4096):
    from semlaflow.scriptutil import GEOM_DRUGS_BUCKET_LIMITS
    limits = GEOM_DRUGS_BUCKET_LIMITS
    counts = [0] * len(limits)
    for n, count in counts_by_atoms.items():
        eligible = [i for i, limit in enumerate(limits) if int(n) <= limit]
        if not eligible:
            raise ValueError("Molecule exceeds native GEOM bucket limits")
        counts[eligible[0]] += count
    sizes = [max(1, 8 * round(cost / n / 8)) for n in limits]
    batches = [n // size for n, size in zip(counts, sizes)]
    return {"global_batch_cost": cost, "bucket_limits": limits, "bucket_counts": counts,
            "global_batch_sizes": sizes, "updates_per_epoch": sum(batches),
            "observations_per_epoch": sum(n * s for n, s in zip(batches, sizes)),
            "never_sampled_rows": sum(n for n, b in zip(counts, batches) if not b),
            "dropped_rows_per_epoch": sum(n % s for n, s in zip(counts, sizes)),
            "selected_rows": sum(counts)}


def checkpoint_gate(checkpoint, manifest_digest, expected_steps, smoke=False, arm=None):
    protocol = checkpoint.get("geom_core_protocol", {})
    hp = checkpoint.get("hyper_parameters", {})
    if (protocol.get("schema") != SCHEMA or protocol.get("manifest_sha256") != manifest_digest
            or protocol.get("expected_steps") != expected_steps
            or protocol.get("smoke") is not smoke
            or checkpoint.get("global_step") != expected_steps):
        raise ValueError("Checkpoint/data/completion mismatch")
    state = checkpoint.get("state_dict", {})
    n = state.get("ema_gen.n_averaged")
    if n is None or int(n) != expected_steps:
        raise ValueError("EMA update count does not equal optimizer budget")
    if not hp.get("use_ema") or not hp.get("self_condition"):
        raise ValueError("Expected EMA and native self-conditioning")
    if not any(k.startswith("gen.") for k in state) or not any(k.startswith("ema_gen.module.") for k in state):
        raise ValueError("Both raw and EMA weights must be present")
    if arm is not None and (protocol.get("arguments",{}).get("coordinate_path") != arm
                            or hp.get("train-coordinate-path") != arm):
        raise ValueError("Checkpoint path differs from the requested comparison arm")
    return protocol


def task_config(index=None):
    if index is not None:
        raise ValueError("Standalone entry point accepts one run, not an experiment array")
    from geom_core.data import checked_manifest
    config = load_config()
    manifest = checked_manifest(config["manifest"])
    if any(s["n_atoms"] > 72 and s.get("split_counts", {}).get("train", 0)
           for s in manifest["shards"]):
        raise ValueError("Training cohort exceeds the established 72-atom cap")
    task = {"run": config["output"], "manifest": config["manifest"],
            "manifest_sha256": manifest["manifest_sha256"],
            "arm": config["coordinate_path"], "updates": config["max_steps"],
            "homotopy_budget_updates": config.get("homotopy_budget_updates"),
            "continue_from": config.get("continue_from"),
            "seed": config.get("seed", SEED), "fraction": config.get("data_label", "custom")}
    return config, task
