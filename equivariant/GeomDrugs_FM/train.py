#!/usr/bin/env python
"""
GeomDrugs_FM/train.py — Training entry point for GEOM-Drugs flow matching.

Supports:
  - Linear-path baseline, OT-FM with independent coupling (--method ot)
  - HI-FM direct (--method flow_homo --flow-homo-epoch --warmup-epochs 0)
  - HI-FM time homotopy, a = t (--method flow_homo --flow-homo-t)
  - HI-FM epoch homotopy (--method flow_homo --flow-homo-epoch --warmup-epochs N)
  - --method flow_homo without a mode flag: a = s(epoch) * t, s ramped over
    --warmup-epochs
  - Optional mixed-precision (bf16) via --amp (default: off / fp32)
  - Multi-GPU DDP via torchrun
  - Exponential Moving Average (EMA) of model weights

Usage:
  python -m GeomDrugs_FM.train --method ot --epochs 100 --batch-size 256
  torchrun --nproc_per_node=8 -m GeomDrugs_FM.train --method ot --epochs 100
"""

import argparse
import csv
import json
import os
import time

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .dataset import Molecule, get_dataloader, compute_scaling_factor
from .model import FlowModel
from .checkpoint_guard import prepare_training_run, validate_resume_architecture, validate_resume_training
from .vocab import AtomVocab, GEOM_DRUGS_ATOMIC_NUMS
from .utils import seed_everything, scale_coords, remove_com
from .flow_matching import flow_matching_loss


# ========================= EMA =============================================

class EMA:
    """Exponential Moving Average of model parameters.

    Keeps a shadow copy of weights updated as:
        shadow = decay * shadow + (1 - decay) * param
    """

    def __init__(self, model, decay=0.999):
        if not 0.0 < decay < 1.0:
            raise ValueError("EMA decay must be in (0, 1)")
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        src = model.module if hasattr(model, "module") else model
        for name, param in src.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    @torch.no_grad()
    def update(self, model):
        src = model.module if hasattr(model, "module") else model
        for name, param in src.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(
                    param.data, alpha=1.0 - self.decay)

    def state_dict(self):
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state_dict):
        if set(state_dict) != set(self.shadow):
            raise ValueError("Cannot resume EMA: missing or mismatched parameter keys")
        for name, value in state_dict.items():
            if value.shape != self.shadow[name].shape or not torch.isfinite(value).all():
                raise ValueError(f"Cannot resume invalid EMA parameter: {name}")
        self.shadow = {k: v.clone() for k, v in state_dict.items()}

    def apply_shadow(self, model):
        """Replace model params with shadow (for eval / checkpoint)."""
        src = model.module if hasattr(model, "module") else model
        self.backup = {}
        for name, param in src.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self, model):
        """Restore original model params after apply_shadow."""
        src = model.module if hasattr(model, "module") else model
        for name, param in src.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}


def _bool_arg(s):
    """Accept true/false strings so shell scripts can pass --flag "${VAR}"."""
    if isinstance(s, bool):
        return s
    return str(s).strip().lower() in ("1", "true", "yes", "y", "t")


def parse_args():
    p = argparse.ArgumentParser(description="GEOM-Drugs flow matching training")
    # Method
    p.add_argument("--method", type=str, default="ot",
                   choices=["ot", "flow_homo"],
                   help="Training method: ot (linear-path baseline) or flow_homo "
                        "(HI-FM paths; see --flow-homo-t / --flow-homo-epoch)")
    p.add_argument("--warmup-epochs", type=int, default=100, dest="warmup_epochs",
                   help="Epochs for homotopy warmup (flow_homo only)")
    p.add_argument("--flow-homo-t", action="store_true", default=False,
                   dest="flow_homo_t",
                   help="Exact FlowHomo-t: use a=t for all epochs (no epoch "
                        "warmup ramp), matching QM9 flow_time mode. Overrides "
                        "--warmup-epochs.")
    p.add_argument("--flow-homo-epoch", action="store_true", default=False,
                   dest="flow_homo_epoch",
                   help="Pure epoch homotopy: a = s(epoch), constant in t, so "
                        "da/dt = 0.  Matches QM9 `epoch` mode.  Ramps over "
                        "--warmup-epochs then holds at a=1.")

    # Training
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=256, dest="batch_size")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=10000, dest="warmup_steps",
                   help="Linear LR warmup steps")
    p.add_argument("--grad-clip", type=float, default=1.0, dest="grad_clip")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every", type=int, default=10, dest="save_every")
    p.add_argument("--ema-decay", type=float, default=0.999, dest="ema_decay",
                   help="EMA decay (0 to disable)")
    p.add_argument("--resume", action="store_true", default=False,
                   help="Resume from the latest checkpoint_*.pt found in the "
                        "run directory (model + optimizer + EMA + epoch). Makes "
                        "long runs robust to walltime limits: just resubmit the "
                        "same command with --resume to continue.")

    # Data
    p.add_argument("--data-path", type=str,
                   required=True, dest="data_path",
                   help="Directory of GEOM HDF5 shards, one per atom count")
    p.add_argument("--num-workers", type=int, default=4, dest="num_workers")
    p.add_argument("--scaling-factor", type=float, default=None, dest="scaling_factor",
                   help="Coordinate scaling factor (auto-estimated if not given)")
    p.add_argument("--split-file", type=str, default=None, dest="split_file",
                   help="Molecule-level split from tools/make_geom_split.py. "
                        "THIS IS THE LITERATURE-STANDARD PATH: conformers are "
                        "grouped by canonical SMILES and the MOLECULES are "
                        "split 80/10/10, as in MiDi/EDM, so no molecule "
                        "appears in more than one split.")
    p.add_argument("--split-name", type=str, default="train", dest="split_name",
                   help="Which split to train on: train | train_frac10 | ...")
    p.add_argument("--data-fraction", type=float, default=1.0, dest="data_fraction",
                   help="LEGACY, conformer-level: keeps a random fraction of "
                        "HDF5 ROWS, so ~13 conformers per molecule means most "
                        "molecules appear in both the subset and its "
                        "complement. Prefer --split-file. Mutually exclusive "
                        "with it.")
    p.add_argument("--subset-seed", type=int, default=0, dest="subset_seed",
                   help="Seed for the legacy fractional subset selection.")

    # Model
    p.set_defaults(invert_subset=False)  # Core-only interface.
    p.add_argument("--h-dim", type=int, default=10, dest="h_dim",
                   help="Atom type one-hot dim (GEOM-Drugs=10)")
    p.add_argument("--t-dim", type=int, default=50, dest="t_dim")
    p.add_argument("--e-dim", type=int, default=64, dest="e_dim")
    p.add_argument("--hidden-dim", type=int, default=128, dest="hidden_dim")
    p.add_argument("--n-layers", type=int, default=4, dest="n_layers")
    p.add_argument("--edge-mode", choices=["legacy_undirected", "directed"],
                   default=None, dest="edge_mode",
                   help="New runs default to directed (permutation-equivariant). "
                        "Resume inherits the checkpoint mode; changing it is forbidden.")
    p.add_argument("--edge-cutoff", type=float, default=5.0, dest="edge_cutoff",
                   help="Radius cutoff for edges, in SCALED coordinate units "
                        "(0=fully-connected). The network operates on "
                        "coordinates divided by scaling_factor*log(n+1), so "
                        "the physical cutoff is 5*scaling_factor*log(n+1) A, "
                        "not 5 A.")
    p.set_defaults(non_equivariant=False)  # Core-only interface.

    # HI-FM knobs
    p.add_argument("--cond-number", type=float, default=2.0, dest="cond_number")
    p.add_argument("--kappa", type=float, default=1.0)

    # Speed
    p.add_argument("--amp", action="store_true", default=False,
                   help="Use bfloat16 mixed precision (default: off / fp32)")
    p.add_argument("--no-amp", action="store_false", dest="amp")
    p.add_argument("--compile", action="store_true", default=False,
                   help="torch.compile the model")

    # Output
    p.add_argument("--output-dir", type=str, default="models/geomdrugs", dest="output_dir")
    p.add_argument("--run-name", type=str, default=None, dest="run_name")

    args = p.parse_args()
    if args.flow_homo_t and args.flow_homo_epoch:
        p.error('--flow-homo-t and --flow-homo-epoch select different paths; give one')
    if args.method == 'flow_homo' and not (args.flow_homo_t or args.flow_homo_epoch) and args.warmup_epochs <= 0:
        p.error('--method flow_homo with --warmup-epochs 0 and no mode flag trains the linear path; '
                'use --flow-homo-epoch --warmup-epochs 0 for direct HI-FM')
    return args


def get_lr_with_warmup_steps(optimizer, global_step, warmup_steps, base_lr):
    """Linear warmup over `warmup_steps`, then constant."""
    if warmup_steps > 0 and global_step < warmup_steps:
        lr = base_lr * (global_step + 1) / warmup_steps
    else:
        lr = base_lr
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


def main():
    args = parse_args()
    if not 0.0 <= args.ema_decay < 1.0:
        raise ValueError("--ema-decay must be in [0, 1); zero disables EMA")
    seed_everything(args.seed)

    # ── DDP setup ──
    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        rank, world_size, local_rank = 0, 1, 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    is_main = (rank == 0)
    if is_main:
        print(f"Device: {device}  (DDP={ddp}, world_size={world_size})")

    # ── Run directory ──
    if args.run_name is None:
        if args.method == "ot":
            args.run_name = f"ot_baseline_s{args.seed}"
        elif args.flow_homo_t:
            args.run_name = f"flow_homo_t_s{args.seed}"
        elif args.flow_homo_epoch:
            args.run_name = f"flow_homo_ep{args.warmup_epochs}_s{args.seed}"
        else:
            args.run_name = f"flow_homo_w{args.warmup_epochs}_s{args.seed}"
        if args.non_equivariant:
            args.run_name = f"noneq_{args.run_name}"
        if args.data_fraction < 1.0:
            pct = int(round(args.data_fraction * 100))
            args.run_name = f"{args.run_name}_frac{pct}"

    run_dir = os.path.join(args.output_dir, args.run_name)
    # Preflight BEFORE writing config or opening the dataset. All DDP ranks
    # perform the same check; no rank starts training with a different mode.
    args.edge_mode, resume_path, resume_config = prepare_training_run(
        run_dir, args.resume, args.edge_mode)
    if resume_config is not None:
        validate_resume_architecture(vars(args), resume_config)
        validate_resume_training(vars(args), resume_config, world_size)
        saved_scale = resume_config.get("scaling_factor")
        if saved_scale is not None:
            if args.scaling_factor is not None and args.scaling_factor != saved_scale:
                raise ValueError("Cannot change scaling_factor on resume")
            args.scaling_factor = saved_scale
    if ddp:
        dist.barrier()  # no rank creates files before all preflights finish
    if is_main:
        os.makedirs(run_dir, exist_ok=True)

    # Save config
    config = vars(args)
    config["device"] = str(device)
    config["world_size"] = world_size
    config["global_batch_size"] = args.batch_size * world_size
    config["strict_finite_training"] = args.edge_mode == "directed"
    config["rng_state_restored"] = False  # Checkpoints do not save RNG state.
    if is_main:
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2)
        print(f"Config saved to {run_dir}/config.json")

    # ── Dataset ──
    load_hessian = (args.method != "ot")
    if is_main:
        print(f"Loading dataset from {args.data_path} ...")
        print(f"  load_hessian={load_hessian}")
        if args.split_file:
            print(f"  split: {args.split_name} from {args.split_file} "
                  f"(molecule-level, MiDi/EDM style)")
        elif args.data_fraction < 1.0:
            print(f"  data_fraction={args.data_fraction} "
                  f"(subset_seed={args.subset_seed})  [LEGACY conformer-level]")
    dataset = Molecule(args.data_path, load_hessian=load_hessian,
                       data_fraction=args.data_fraction,
                       subset_seed=args.subset_seed,
                       invert_subset=args.invert_subset,
                       allowed_atomic_numbers=GEOM_DRUGS_ATOMIC_NUMS,
                       split_file=args.split_file,
                       split_name=args.split_name if args.split_file else None)
    if is_main:
        print(f"  {len(dataset)} conformers, buckets: {sorted(dataset.lengths.keys())}")
        if dataset.n_excluded:
            print(f"  excluded {dataset.n_excluded} molecules containing atom "
                  f"types outside the {len(GEOM_DRUGS_ATOMIC_NUMS)}-element "
                  f"vocabulary")

    # ── Scaling factor ──
    if args.scaling_factor is None:
        if is_main:
            print("  Estimating scaling factor ...")
        args.scaling_factor = compute_scaling_factor(dataset, max_samples=2000)
        config["scaling_factor"] = args.scaling_factor
        if is_main:
            with open(os.path.join(run_dir, "config.json"), "w") as f:
                json.dump(config, f, indent=2)
    # Close HDF5 handles opened during scaling-factor estimation so
    # DataLoader workers (forked) don't inherit stale file descriptors.
    for v in dataset.h5files.values():
        try:
            v.close()
        except Exception:
            pass
    dataset.h5files = {}
    if is_main:
        print(f"  Scaling factor: {args.scaling_factor:.4f}")

    # ── Vocab ──
    vocab = AtomVocab()
    if is_main:
        print(f"  Atom types: {vocab.num_types} ({vocab.atomic_numbers})")

    # ── Scale function ──
    sf = args.scaling_factor

    def _scale_fn(x, valid):
        return scale_coords(x, valid, sf)

    # ── Model ──
    model = FlowModel(
        h_dim=args.h_dim,
        t_dim=args.t_dim,
        e_dim=args.e_dim,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        edge_cutoff=args.edge_cutoff,
        non_equivariant=args.non_equivariant,
        edge_mode=args.edge_mode,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if is_main:
        print(f"  Model: {n_params:,} trainable parameters")
        print(f"  Backbone: {'GNN (non-equivariant)' if args.non_equivariant else 'EGNN (equivariant)'}")
        print(f"  Edge cutoff: {args.edge_cutoff} A")
        model.report_model_protocol()

    # ── torch.compile ──
    if args.compile:
        if is_main:
            print("  Compiling model with torch.compile ...")
        model = torch.compile(model)

    # ── DDP wrap ──
    if ddp:
        model = DDP(model, device_ids=[local_rank])

    # ── AMP setup ──
    use_amp = args.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    if is_main:
        print(f"  AMP: {use_amp} (dtype={amp_dtype})")

    # ── EMA ──
    ema = None
    if args.ema_decay > 0:
        ema = EMA(model, decay=args.ema_decay)
        if is_main:
            print(f"  EMA: decay={args.ema_decay}")

    # ── Optimizer ──
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=1e-12, amsgrad=True)

    # ── Resume from latest checkpoint (walltime-robust chaining) ──
    start_epoch = 0
    global_step = 0
    optimizer_updates = 0
    if resume_path is not None:
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        validate_resume_architecture(config, ck["config"])
        (model.module if ddp else model).load_state_dict(ck["model_state_dict"])
        if "optimizer_state_dict" not in ck:
            raise ValueError("Resume checkpoint lacks optimizer state; refusing silent optimizer restart")
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        if ema is not None:
            if "ema_state_dict" not in ck:
                raise ValueError("Resume checkpoint lacks EMA; refusing to initialize it from raw")
            ema.load_state_dict(ck["ema_state_dict"])
        start_epoch = int(ck.get("epoch", -1)) + 1
        global_step = int(ck.get("global_step", 0))
        # global_step includes skipped batches; optimizer_updates is None when
        # the checkpoint did not record it, so no exact count is invented.
        optimizer_updates = ck.get("optimizer_updates")
        if is_main:
            print(f"  RESUME: loaded {resume_path} -> start_epoch={start_epoch}, "
                  f"global_step={global_step}")

    # ── Training loop ──
    resuming = start_epoch > 0
    csv_path = os.path.join(run_dir, "loss_curve.csv")
    csv_mode = "a" if (resuming and os.path.exists(csv_path)) else "w"
    csv_file = open(csv_path, csv_mode, newline="") if is_main else None
    csv_writer = csv.writer(csv_file) if is_main else None
    csv_header_written = (csv_mode == "a")
    t0 = time.time()

    if is_main:
        print(f"\n{'='*60}")
        print(f"Training: method={args.method}, epochs={args.epochs}")
        if resuming:
            print(f"  RESUMING at epoch {start_epoch}")
        if args.method == "flow_homo":
            print(f"  homotopy warmup: {args.warmup_epochs} epochs")
        print(f"  batch_size={args.batch_size} x {world_size} GPUs, lr={args.lr}, seed={args.seed}")
        print(f"  warmup_steps={args.warmup_steps}, amsgrad=True")
        print(f"  output: {run_dir}")
        print(f"{'='*60}\n")

    for epoch in range(start_epoch, args.epochs):
        model.train()

        # Homotopy warmup fraction
        if args.method == "flow_homo" and args.flow_homo_t:
            # Exact FlowHomo-t: a = t for all epochs (no epoch ramp).
            warmup_frac = 1.0
            homo_mode = "t_scaled"
        elif args.method == "flow_homo" and args.flow_homo_epoch:
            # Pure epoch homotopy: a = s(epoch), constant in t -> da/dt = 0.
            #
            # warmup_epochs == 0 means NO ramp at all: a = 1 from the FIRST
            # update, i.e. HI-FM (direct), matching QM9's --use-hifm.
            n_phases = 20
            if args.warmup_epochs <= 0:
                warmup_frac = 1.0
            else:
                phase = min(int(epoch / args.warmup_epochs * n_phases), n_phases)
                warmup_frac = phase / n_phases
            homo_mode = "epoch"
        elif args.method == "flow_homo" and args.warmup_epochs > 0:
            # Discretize to 20 phases (matches JAX implementation)
            n_phases = 20
            phase = min(int(epoch / max(args.warmup_epochs, 1) * n_phases), n_phases)
            warmup_frac = phase / n_phases
            homo_mode = "t_scaled"
        else:
            warmup_frac = 0.0
            homo_mode = "t_scaled"

        # Dataloader (re-created each epoch for proper bucketed shuffling)
        dataloader = get_dataloader(
            dataset, args.batch_size, start_epoch=epoch, start_batch=0,
            seed=args.seed, rank=rank, world_size=world_size,
            num_workers=args.num_workers, pin_memory=True)

        epoch_metrics = {}
        n_batches = 0
        n_skipped = 0   # non-finite batches, excluded from the epoch mean

        for batch in dataloader:
            # Move to device
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

            # Step-based LR warmup
            lr = get_lr_with_warmup_steps(
                optimizer, global_step, args.warmup_steps, args.lr)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype,
                                enabled=use_amp):
                loss, metrics = flow_matching_loss(
                    model, batch,
                    method=args.method,
                    warmup_frac=warmup_frac,
                    homo_mode=homo_mode,
                    cond_number=args.cond_number,
                    kappa=args.kappa,
                    scale_fn=_scale_fn,
                    vocab=vocab,
                )
            # NaN/inf guard. Three things matter here, and the obvious
            # implementation gets all three wrong:
            #  1. Under DDP a rank must NOT skip backward() on its own. The
            #     other ranks enter the gradient all-reduce and block forever.
            #     So every rank agrees first, then all of them skip together.
            #  2. A skipped batch must not count toward n_batches, or the epoch
            #     mean is divided by a denominator that includes batches which
            #     contributed nothing, biasing the reported loss downward.
            #  3. If the FIRST batch is skipped, epoch_metrics is still empty,
            #     so anything reading it later must tolerate that.
            bad = torch.tensor(
                [0.0 if torch.isfinite(loss) else 1.0], device=device)
            if world_size > 1:
                dist.all_reduce(bad, op=dist.ReduceOp.SUM)
            if bad.item() > 0:
                if args.edge_mode == "directed":
                    raise FloatingPointError("Nonfinite loss in directed-edge training; stopping all ranks")
                optimizer.zero_grad(set_to_none=True)
                n_skipped += 1
                global_step += 1
                continue

            loss.backward()

            if args.edge_mode == "directed":
                nn.utils.clip_grad_norm_(model.parameters(),
                    args.grad_clip if args.grad_clip > 0 else float("inf"), error_if_nonfinite=True)
            elif args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            optimizer.step()
            if optimizer_updates is not None:
                optimizer_updates += 1

            # EMA update
            if ema is not None:
                ema.update(model)

            global_step += 1

            # Accumulate
            if n_batches == 0:
                epoch_metrics = dict(metrics)
            else:
                for k in epoch_metrics:
                    epoch_metrics[k] += metrics[k]
            n_batches += 1

        if n_batches == 0:
            if args.edge_mode == "directed":
                raise RuntimeError("No optimizer updates in a directed-edge training epoch")
            if is_main:
                print(f"  [epoch {epoch}] WARNING: every batch was non-finite "
                      f"({n_skipped} skipped) - no update this epoch")
            continue
        if n_skipped and is_main:
            print(f"  [epoch {epoch}] WARNING: {n_skipped}/"
                  f"{n_batches + n_skipped} batches non-finite, excluded from "
                  f"the epoch mean")

        # Average
        epoch_metrics = {k: v / n_batches for k, v in epoch_metrics.items()}
        epoch_metrics["lr"] = lr
        epoch_metrics["warmup_frac"] = warmup_frac
        epoch_metrics["global_step"] = global_step
        wall = time.time() - t0

        if is_main:
            # Print
            if epoch % 1 == 0 or epoch == args.epochs - 1:
                print(f"  [epoch {epoch:4d}/{args.epochs}]  "
                      f"l_tot={epoch_metrics['l_total']:.5f}  "
                      f"l_euc={epoch_metrics['l_euc']:.5f}  "
                      f"l_sph={epoch_metrics['l_sph']:.5f}  "
                      f"a={warmup_frac:.2f}  lr={lr:.2e}  "
                      f"step={global_step}  "
                      f"wall={wall:.0f}s  "
                      f"({n_batches} batches)")

            # CSV
            if not csv_header_written:
                csv_writer.writerow(
                    ["epoch"] + list(epoch_metrics.keys()) + ["wall_clock_s"])
                csv_header_written = True
            csv_writer.writerow(
                [epoch] + [epoch_metrics[k] for k in epoch_metrics] + [wall])
            csv_file.flush()

            # Checkpoint
            if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
                ckpt_path = os.path.join(run_dir, f"checkpoint_{epoch}.pt")
                state_dict = (model.module.state_dict() if ddp
                              else model.state_dict())
                ckpt_data = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "optimizer_updates": optimizer_updates,
                    "optimizer_updates_exact": optimizer_updates is not None,
                    "rng_state_restored": False,
                    "model_state_dict": state_dict,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                    "scaling_factor": args.scaling_factor,
                    "metrics": epoch_metrics,
                }
                if ema is not None:
                    ckpt_data["ema_state_dict"] = ema.state_dict()
                # Readers never see a half-written final checkpoint filename.
                torch.save(ckpt_data, ckpt_path + ".tmp")
                os.replace(ckpt_path + ".tmp", ckpt_path)
                print(f"    -> saved {ckpt_path}")

    if is_main:
        csv_file.close()
        print(f"\nTraining complete. Loss curve: {csv_path}")
        print(f"Total wall time: {time.time() - t0:.0f}s")

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
