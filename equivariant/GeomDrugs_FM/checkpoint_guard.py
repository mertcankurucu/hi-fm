"""Read-only run preflight: never reinterpret old checkpoint architectures."""

import re
from pathlib import Path

import torch

from .model import architecture_from_config, edge_mode_from_config


def prepare_training_run(run_dir, resume, requested_edge_mode=None):
    """Return (edge_mode, exact_resume_path, saved_config), without writing files.

    New training defaults to directed. A resume inherits checkpoint semantics
    (including legacy for unversioned checkpoints), unless the requested mode
    matches explicitly. Migration requires a separately designed experiment.
    """
    root = Path(run_dir)
    if requested_edge_mode is not None:
        edge_mode_from_config({"edge_mode": requested_edge_mode})
    if not resume:
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise ValueError(f"Refusing to overwrite non-empty run directory: {root}; "
                             "choose a new run name or use --resume")
        return requested_edge_mode or "directed", None, None

    candidates = [(int(match.group(1)), path)
                  for path in root.glob("checkpoint_*.pt")
                  if path.is_file()
                  and (match := re.fullmatch(r"checkpoint_(\d+)\.pt", path.name))]
    if not candidates:
        raise ValueError(f"--resume requested but no checkpoints exist in {root}")
    _, latest = max(candidates, key=lambda entry: entry[0])
    ckpt = torch.load(latest, map_location="cpu", weights_only=False)
    config = dict(ckpt["config"])
    mode = edge_mode_from_config(config)
    if requested_edge_mode is not None and requested_edge_mode != mode:
        raise ValueError(f"Cannot change edge_mode on resume: checkpoint={mode}, "
                         f"requested={requested_edge_mode}. Do not relabel weights with another "
                         "edge mode; use a new training run.")
    if "scaling_factor" in ckpt:
        config["scaling_factor"] = ckpt["scaling_factor"]
    return mode, str(latest), config


def validate_resume_architecture(requested_config, saved_config):
    """Prevent changing shape-compatible semantics (e.g. cutoff) on resume."""
    requested = architecture_from_config(requested_config)
    saved = architecture_from_config(saved_config)
    differences = [f"{key}: {saved[key]!r} -> {value!r}"
                   for key, value in requested.items() if value != saved[key]]
    if differences:
        raise ValueError("Resume architecture mismatch: " + "; ".join(differences))


def validate_resume_training(requested_config, saved_config, world_size):
    """Do not silently change the data, method, batch, LR or EMA on resume."""
    fields = ("method", "flow_homo_t", "flow_homo_epoch", "warmup_epochs",
              "batch_size", "lr", "warmup_steps", "grad_clip", "seed",
              "ema_decay", "data_path", "split_file", "split_name",
              "data_fraction", "subset_seed", "invert_subset", "amp", "compile",
              "cond_number", "kappa")
    changes = [f"{key}: {saved_config[key]!r} -> {requested_config.get(key)!r}"
               for key in fields if key in saved_config and requested_config.get(key) != saved_config[key]]
    if "world_size" in saved_config and saved_config["world_size"] != world_size:
        changes.append(f"world_size: {saved_config['world_size']} -> {world_size}")
    if changes:
        raise ValueError("Resume training protocol mismatch: " + "; ".join(changes))
