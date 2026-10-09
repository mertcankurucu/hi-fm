#!/usr/bin/env python3
# Modified from the original HI-FM implementation (Apache-2.0); see equivariant/LICENSE.
import argparse, os, json, hashlib
from pathlib import Path
from typing import NamedTuple
import numpy as np
import jax, jax.numpy as jnp, optax
import flax.nnx as nnx
from torch.utils.data import Subset
from hifm.flow import Equivariant
from hifm.matcher import Matcher
from hifm.ema import create_ema_model
from hifm.data import HessianQM9, DataLoader
from hifm.splits import qm9_splits, subsample_molecules, QM9_SPLIT_SEED
print(jax.devices())


# ── EDM-style adaptive gradient clipping (Hoogeboom et al.) ────────────────
# Maintains a rolling window of recent gradient norms and clips at
# 1.5 * mean + 2 * std.  Seed value = 3000 so early training is unclipped.
# Fully JIT-compatible: state is fixed-shape JAX arrays.
class _AdaptiveClipState(NamedTuple):
    norms: jax.Array   # (window_size,) circular buffer of gradient norms
    idx: jax.Array     # () int32, next write position
    count: jax.Array   # () int32, number of populated entries

def adaptive_gradient_clipping(
    window_size: int = 50,
    seed_value: float = 3000.0,
    mean_coeff: float = 1.5,
    std_coeff: float = 2.0,
    semantics: str = "historical",
) -> optax.GradientTransformation:
    """Adaptive gradient clipping under an explicitly named queue protocol.

    ``historical``: prefill all 50 entries with 3000, insert the current raw
    norm before computing its own threshold, and retain that raw norm.
    ``edm`` starts with one populated
    value, computes the threshold from prior history, and stores the clipped
    norm. The choice is protocol, not a safety implementation detail.
    """
    if window_size < 1:
        raise ValueError("window_size must be positive")
    if semantics not in ("historical", "edm"):
        raise ValueError("semantics must be 'historical' or 'edm'")

    def init_fn(params):
        del params
        if semantics == "historical":
            return _AdaptiveClipState(
                norms=jnp.full(window_size, seed_value, dtype=jnp.float32),
                idx=jnp.int32(0),
                count=jnp.int32(window_size),
            )
        return _AdaptiveClipState(
            norms=jnp.zeros(window_size, dtype=jnp.float32).at[0].set(
                seed_value),
            idx=jnp.int32(1 % window_size),
            count=jnp.int32(1),
        )

    def update_fn(updates, state, params=None):
        del params
        grad_norm = optax.global_norm(updates)
        if semantics == "historical":
            # The current raw norm participates in the threshold that clips
            # that same update and remains in history.
            norms = state.norms.at[state.idx].set(grad_norm)
            mean = jnp.mean(norms)
            std = jnp.std(norms)
            max_norm = mean_coeff * mean + std_coeff * std
            scale = jnp.minimum(
                1.0, max_norm / jnp.maximum(grad_norm, 1e-8))
            updates = jax.tree.map(lambda g: g * scale, updates)
            return updates, _AdaptiveClipState(
                norms=norms,
                idx=(state.idx + 1) % window_size,
                count=state.count,
            )

        # Match EDM's ordering: the current gradient is not part of the
        # history used to decide its own clipping threshold.
        populated = jnp.arange(window_size) < state.count
        denom = jnp.maximum(state.count, 1).astype(state.norms.dtype)
        mean = jnp.sum(jnp.where(populated, state.norms, 0.0)) / denom
        var = jnp.sum(jnp.where(
            populated, jnp.square(state.norms - mean), 0.0)) / denom
        std = jnp.sqrt(var)
        max_norm = mean_coeff * mean + std_coeff * std
        scale = jnp.minimum(1.0, max_norm / jnp.maximum(grad_norm, 1e-8))
        updates = jax.tree.map(lambda g: g * scale, updates)

        # EDM adds max_grad_norm when clipping occurred, otherwise raw norm.
        stored_norm = jnp.minimum(grad_norm, max_norm)
        norms = state.norms.at[state.idx].set(stored_norm)
        new_idx = (state.idx + 1) % window_size
        new_count = jnp.minimum(state.count + 1, window_size)
        return updates, _AdaptiveClipState(
            norms=norms, idx=new_idx, count=new_count)

    return optax.GradientTransformation(init_fn, update_fn)


def str2bool(v: str) -> bool:
    s = str(v).strip().lower()
    if s in ("y", "yes", "t", "true", "1"):
        return True
    if s in ("n", "no", "f", "false", "0"):
        return False
    raise argparse.ArgumentTypeError("boolean value expected (true/false)")

def main():

    # Parsing
    p = argparse.ArgumentParser(description="Train HIFM on Hessian-QM9")
    p.add_argument("--i", type=int, required=True, help="seed / run index")
    p.add_argument("--n-epochs", type=int, required=True, dest="n_epochs", help="number of epochs")
    p.add_argument("--batch-size", type=int, required=True, dest="batch_size", help="batch size")
    p.add_argument("--ema-decay", type=float, default=0.0, dest="ema_decay",
                   help="Per-optimizer-step parameter EMA decay. Zero disables "
                        "EMA; EDM uses 0.9999. EMA checkpoints are written to "
                        "<run-dir>/ema without replacing raw checkpoints.")
    p.add_argument("--edge-mode", choices=("legacy_undirected", "directed"),
                   required=True,
                   help="Explicit graph construction is required. directed "
                        "is permutation-equivariant; legacy_undirected "
                        "reproduces the older atom-order-dependent graph.")
    p.add_argument("--dataset-dir", type=str, default="datasets", dest="dataset_dir", help="path to dataset directory")
    p.add_argument("--models-dir", type=str, default="models", dest="models_dir", help="path to models root directory")
    p.add_argument("--lr-scale", type=float, default=1.0, dest="lr_scale",
                   help="multiply peak & end LR by this factor")
    p.add_argument("--lr", type=float, default=None,
                   help="Direct LR override (constant). Ignores --lr-scale. EDM uses 1e-4.")
    p.add_argument("--constant-lr", type=str2bool, default=False, dest="constant_lr",
                   help="Use fixed LR (no warmup/cosine), like EDM paper")
    p.add_argument("--grad-clip", type=float, default=0.0, dest="grad_clip",
                   help="max gradient norm (0 = disabled)")
    p.add_argument("--adaptive-grad-clip", type=str2bool, default=True,
                   dest="adaptive_grad_clip",
                   help="Adaptive gradient clipping (1.5*mean+2*std of a "
                        "rolling 50-step window). Queue semantics are selected "
                        "separately. Without clipping the EGNN can diverge to "
                        "nan early in training unless a long LR warmup keeps "
                        "the LR small.")
    p.add_argument(
        "--adaptive-clip-semantics", choices=("historical", "edm"),
        default="historical", dest="adaptive_clip_semantics",
        help="Adaptive-clip queue/update protocol. 'historical' (default) "
             "prefills the queue and includes the current norm in its own "
             "threshold; 'edm' follows EDM's queue ordering.")
    p.add_argument("--run-name", type=str, default=None, dest="run_name",
                   help="explicit run directory name (overrides auto naming)")
    p.add_argument("--overwrite-existing", type=str2bool, default=False,
                   dest="overwrite_existing",
                   help="Allow deleting a non-empty run directory. False by "
                        "default so a repeated launch cannot silently "
                        "destroy or mix experiment artifacts.")
    # --- Deterministic HI-FM (gamma=0 limit) args ---
    p.add_argument("--use-hifm", type=str2bool, default=False, dest="use_hifm",
                   help="Use HI-FM anisotropic conditional path")
    p.add_argument("--cond-number", type=float, default=2.0, dest="cond_number",
                   help="Target condition number c for eigenvalue rescaling")
    p.set_defaults(natural_c=False)  # Core-only interface.
    p.add_argument(
        "--gamma", type=float, default=0.0,
        help="Must be 0: this code implements the deterministic HI-FM limit, "
             "not the paper's nonzero-covariance Gaussian path.")
    p.add_argument("--kappa", type=float, default=1.0,
                   help="Interpolant speed parameter kappa")
    p.add_argument("--hyperbolize", type=str2bool, default=True,
                   help="Replace null-space eigenvalues with alpha_min")
    # --- Architecture args ---
    p.add_argument("--n-layers", type=int, default=3, dest="n_layers",
                   help="Number of EGNN layers")
    p.add_argument("--e-dim", type=int, default=32, dest="e_dim",
                   help="Edge feature dimension")
    p.add_argument("--hidden-dim", type=int, default=64, dest="hidden_dim",
                   help="Hidden dimension for all MLPs")
    p.add_argument("--independent-weights", type=str2bool, default=True,
                   dest="independent_weights",
                   help="Independent weights per EGNN layer, as EDM does "
                        "(egnn_new.py adds a separate e_block_i per layer). ON "
                        "by default. This also switches on EDM's coordinate "
                        "stabilisation -- tanh on the coord update and "
                        "norm_constant=1 (main_qm9.py: --tanh True, "
                        "--norm_constant 1) -- because the two go together in "
                        "EDM. False gives the shared-weight variant, which "
                        "applies one block n_layers times with an UNBOUNDED "
                        "coordinate update and is prone to blowing up.")
    p.set_defaults(non_equivariant=False)  # Core-only interface.
    # --- Rescaling variant ---
    p.set_defaults(log_rescale=False)  # Core-only interface.
    # --- Flow-side homotopy (mix OT & HI-FM targets) ---
    p.add_argument("--flow-homotopy-target", type=str2bool, default=False, dest="flow_homotopy_target",
                   help="Mix OT and HI-FM target velocities: v=(1-a)*v_OT + a*v_HI")
    p.add_argument("--flow-homotopy-epochs", type=int, default=1500, dest="flow_homotopy_epochs",
                   help="Epochs over which mixing coefficient s ramps 0 to 1")
    p.add_argument("--flow-homotopy-mode", type=str, default="epoch_times_t", dest="flow_homotopy_mode",
                   choices=["flow_time", "epoch", "epoch_times_t"],
                   help="Mixing schedule: flow_time a=t; epoch a=s(ep); "
                        "epoch_times_t a=s(ep)*t")
    p.set_defaults(flow_homotopy_vel_fix=True)  # Core-only interface.
    # --- Homotopy caps ---
    p.add_argument("--flow-homotopy-cap", type=float, default=1.0, dest="flow_homotopy_cap",
                   help="Cap for flow homotopy schedule (0-1, default 1.0 = no cap)")
    # --- Hessian eigenvalue conditioning (disabled) ---
    p.set_defaults(cond_dim=0)  # Core-only interface.
    # --- Multi-GPU ---
    p.add_argument("--multi-gpu", type=str2bool, default=False, dest="multi_gpu",
                   help="Enable multi-GPU data-parallel training via JAX SPMD")
    p.add_argument("--warmup-frac", type=float, default=0.25, dest="warmup_frac",
                   help="Fraction of total epochs used for LR warmup (default 0.25)")
    # --- Fine-tuning from existing checkpoint ---
    p.add_argument("--finetune-from", type=str, default=None, dest="finetune_from",
                   help="Path to an existing run dir whose checkpoint to load (model weights only)")
    p.add_argument("--finetune-lr-scale", type=float, default=0.1, dest="finetune_lr_scale",
                   help="LR multiplier applied ON TOP of --lr-scale for fine-tuning (default 0.1)")
    # --- Data fraction ---
    p.add_argument("--data-fraction", type=float, default=1.0, dest="data_fraction",
                   help="Fraction of training data to use (0-1, default 1.0 = all)")
    p.add_argument("--subset-seed", type=int, default=0, dest="subset_seed",
                   help="Seed for the random --data-fraction subset of the "
                        "train split (molecule level). Vary it to put the "
                        "choice of subset inside the error bars.")
    p.add_argument("--split-seed", type=int, default=QM9_SPLIT_SEED,
                   dest="split_seed",
                   help="Seed for the molecule-level train/val/test shuffle. "
                        "Default 42 matches FlowMol's random_state; changing "
                        "it repartitions the dataset, so keep it fixed across "
                        "every arm and seed being compared.")
    # --- Checkpoint saving ---
    p.add_argument("--save-every", type=int, default=50, dest="save_every",
                   help="Save checkpoint every N epochs (default 50)")
    p.add_argument("--save-keep", type=int, default=200, dest="save_keep",
                   help="Max checkpoints to keep (default 200 - keeps all of a 2000-epoch run with save_every=50/10).")
    # --eval-* are accepted and ignored: there is no in-training evaluation.
    # Evaluate saved checkpoints instead:
    #   scripts/evaluate_qm9.py --checkpoint-step N --ref-split val
    p.add_argument("--eval-every", type=int, default=0, dest="eval_every",
                   help=argparse.SUPPRESS)
    p.add_argument("--eval-n-samples", type=int, default=0, dest="eval_n_samples",
                   help=argparse.SUPPRESS)
    p.add_argument("--eval-n-times", type=int, default=0, dest="eval_n_times",
                   help=argparse.SUPPRESS)
    p.add_argument("--eval-n-ref", type=int, default=0, dest="eval_n_ref",
                   help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.gamma != 0.0:
        p.error("--gamma must be 0 for deterministic_hifm_gamma0; the "
                "nonzero-covariance conditional velocity is not implemented")
    if not 0.0 <= args.ema_decay < 1.0:
        p.error("--ema-decay must be in [0, 1); use 0 to disable EMA")
    if args.non_equivariant and args.edge_mode != "legacy_undirected":
        p.error("--edge-mode directed requires the equivariant EGNN")
    if args.finetune_from:
        source_arch_path = os.path.join(args.finetune_from, "arch_config.json")
        with open(source_arch_path) as f:
            source_arch = json.load(f)
        if source_arch.get("edge_mode", "legacy_undirected") != args.edge_mode:
            p.error("Do not reinterpret checkpoint edge_mode; start a new run")

    # Directories
    DATASET_DIR = args.dataset_dir
    MODELS_ROOT = args.models_dir

    # Run directory name. Pass --run-name to control it explicitly (every
    # experiment in the paper does); the fallback below only has to be
    # unique and readable.
    if args.run_name:
        name = args.run_name
    else:
        if args.use_hifm:
            method = "hifm"
        elif args.flow_homotopy_target:
            method = "fh-" + args.flow_homotopy_mode
        else:
            method = "ot"
        frac = int(round(args.data_fraction * 100))
        name = (f"{method}_ld{frac}_{args.n_layers}L"
                f"_{args.n_epochs}_{args.batch_size}_{args.i}")
    run_dir = os.path.join(MODELS_ROOT, name)
    if os.path.isdir(run_dir) and os.listdir(run_dir) and not args.overwrite_existing:
        raise FileExistsError(
            f"Refusing to overwrite non-empty run directory: {run_dir}. "
            "Choose a new --run-name, or pass --overwrite-existing true "
            "only after verifying the target."
        )
    os.makedirs(run_dir, exist_ok=True)

    # Dataset. Molecule-level train/val/test from one seeded shuffle, following
    # the EDM / FlowMol recipe (see hifm/splits.py). QM9 stores one conformer
    # per molecule, so this is molecule-disjoint by construction.
    full_dataset = HessianQM9(DATASET_DIR)
    n_data = len(full_dataset)
    train_idx, val_idx, test_idx = qm9_splits(n_data, seed=args.split_seed)
    print(f"Split (EDM/FlowMol recipe, seed={args.split_seed}): "
          f"{len(train_idx)} train / {len(val_idx)} val / {len(test_idx)} test "
          f"of {n_data} molecules")
    # val_idx / test_idx are not touched during training -- see the note on
    # evaluation in hifm/matcher.py.
    if args.data_fraction < 1.0:
        train_idx = subsample_molecules(train_idx, args.data_fraction,
                                        seed=args.subset_seed)
        print(f"Data fraction: {args.data_fraction} -> {len(train_idx)} "
              f"training molecules (random subset, "
              f"subset_seed={args.subset_seed})")
    n_train = len(train_idx)
    dataset = Subset(full_dataset, train_idx.tolist())
    dataloader = DataLoader(dataset, args.batch_size, args.i)

    # Optimizer / schedule
    n_batches = len(dataloader)
    n_steps = n_batches * args.n_epochs
    n_warmup = n_batches * int(args.warmup_frac * args.n_epochs)

    # LR: --lr takes priority (direct constant), else use --lr-scale on base LR
    if args.lr is not None:
        # Direct LR override — always constant, ignores lr_scale and constant_lr
        sched = args.lr
        print(f"Optimizer: Adam, constant LR={args.lr:.2e} (--lr override)")
    else:
        lr_mult = args.lr_scale * (args.finetune_lr_scale if args.finetune_from else 1.0)
        peak_lr = 5e-4 * lr_mult
        end_lr = 1e-4 * lr_mult
        if args.constant_lr:
            sched = peak_lr  # fixed LR
            print(f"Optimizer: Adam, constant LR={peak_lr:.2e}")
        else:
            sched = optax.warmup_cosine_decay_schedule(
                init_value=1e-5, peak_value=peak_lr, warmup_steps=n_warmup,
                decay_steps=n_steps, end_value=end_lr
            )
            print(f"Optimizer: Adam, warmup+cosine LR {1e-5:.2e} -> {peak_lr:.2e} -> {end_lr:.2e}")

    # Gradient clipping: adaptive (named semantics) > fixed > none.
    if args.adaptive_grad_clip:
        tx = optax.chain(adaptive_gradient_clipping(
            semantics=args.adaptive_clip_semantics), optax.adam(sched))
        print("Gradient clipping: adaptive "
              f"(semantics={args.adaptive_clip_semantics}, window=50, "
              "seed=3000)")
    elif args.grad_clip > 0:
        tx = optax.chain(optax.clip_by_global_norm(args.grad_clip), optax.adam(sched))
        print(f"Gradient clipping: fixed max_norm={args.grad_clip}")
    else:
        tx = optax.adam(sched)
        print("Gradient clipping: disabled")

    # Model
    hd = args.hidden_dim
    # EDM couples these: independent per-layer weights, tanh-bounded coordinate
    # updates (coords_range 15) and norm_constant 1. Verified against
    # ehoogeboom/e3_diffusion_for_molecules main_qm9.py. agg_norm_factor is 1
    # below for the same reason (EDM's --normalization_factor default is 1,
    # NOT the EGNN class default of 100).
    use_edm_stab = args.independent_weights
    flow = Equivariant(
        x_dim=3, x_hidden=[hd, hd], x_activation=nnx.swish,
        h_dim=5, h_hidden=[hd, hd], h_activation=nnx.swish,
        e_dim=args.e_dim, e_hidden=[hd, hd], e_activation=nnx.swish,
        a_hidden=[hd, hd], a_activation=nnx.swish,
        t_dim=50,
        n_layers=args.n_layers,
        rngs=nnx.Rngs(args.i),
        dir=run_dir,
        cond_dim=args.cond_dim,
        independent_weights=args.independent_weights,
        tanh_coords=use_edm_stab,
        coords_range=15.0,
        norm_constant=1.0 if use_edm_stab else 0.0,
        agg_norm_factor=1.0,       # Official EDM QM9 uses 1 (NOT class default 100)
        concat_edges=use_edm_stab,
        edge_mode=args.edge_mode,
        non_equivariant=args.non_equivariant,
    )
    flow.clear()

    # Fine-tune: load model weights from an existing checkpoint
    if args.finetune_from:
        src_ckpt = os.path.join(args.finetune_from, "checkpoints")
        if not os.path.isdir(src_ckpt):
            raise FileNotFoundError(f"No checkpoint dir at {src_ckpt}")
        import orbax.checkpoint as ocp
        manager = ocp.CheckpointManager(src_ckpt)
        _, graphstate = nnx.split(flow)
        graphstate = manager.restore(
            manager.latest_step(),
            args=ocp.args.StandardRestore(graphstate),
        )
        graphdef, _ = nnx.split(flow)
        flow = nnx.merge(graphdef, graphstate)
        flow.dir = run_dir  # point at new run dir for saving
        print(f"[FINETUNE] Loaded weights from {args.finetune_from} "
              f"(step {manager.latest_step()})")

    # Save architecture config AFTER clear() so it's not deleted
    os.makedirs(run_dir, exist_ok=True)
    arch_config = dict(n_layers=args.n_layers, e_dim=args.e_dim, hidden_dim=args.hidden_dim,
                        cond_dim=args.cond_dim, independent_weights=args.independent_weights,
                        tanh_coords=use_edm_stab, coords_range=15.0,
                        norm_constant=1.0 if use_edm_stab else 0.0,
                        agg_norm_factor=1.0,
                        concat_edges=use_edm_stab, edge_mode=args.edge_mode)
    arch_config["non_equivariant"] = args.non_equivariant
    with open(os.path.join(run_dir, "arch_config.json"), "w") as f:
        json.dump(arch_config, f, indent=2)
    # Save the complete training protocol, not only architecture fields.  In
    # particular, c/kappa, method flags, subset identity, LR schedule and the
    # intended update budget must remain recoverable without the command line.
    train_config = dict(vars(args))
    code_root = Path(__file__).resolve().parents[1]
    train_config["source_sha256"] = {
        name: hashlib.sha256((code_root / name).read_bytes()).hexdigest()
        for name in ("hifm/modules.py", "hifm/flow.py", "hifm/matcher.py",
                     "hifm/ema.py", "scripts/train_qm9.py")
    }
    train_config.update({
        "hifm_protocol": "deterministic_hifm_gamma0",
        "run_dir": os.path.abspath(run_dir),
        "ema_run_dir": (
            os.path.abspath(os.path.join(run_dir, "ema"))
            if args.ema_decay > 0.0 else None
        ),
        "n_total_molecules": int(n_data),
        "n_train_molecules": int(n_train),
        "batches_per_epoch": int(n_batches),
        "planned_optimizer_steps": int(n_steps),
        "planned_warmup_steps": int(n_warmup),
    })
    with open(os.path.join(run_dir, "train_config.json"), "w") as f:
        json.dump(train_config, f, indent=2, sort_keys=True)
    if args.finetune_from:
        ft_config = dict(source_run=args.finetune_from,
                         lr_scale=args.lr_scale,
                         finetune_lr_scale=args.finetune_lr_scale,
                         effective_lr_mult=lr_mult)
        with open(os.path.join(run_dir, "finetune_config.json"), "w") as f:
            json.dump(ft_config, f, indent=2)

    # Conditional flow model + train
    matcher = Matcher(
        eps=1e-5,
        # HI-FM knobs
        use_hifm=args.use_hifm,
        cond_number=args.cond_number,
        natural_c=args.natural_c,
        kappa=args.kappa,
        hyperbolize=args.hyperbolize,
        gamma=args.gamma,
        log_rescale=args.log_rescale,
        # Flow-side homotopy
        flow_homotopy=args.flow_homotopy_target,
        flow_homotopy_epochs=args.flow_homotopy_epochs,
        flow_homotopy_mode=args.flow_homotopy_mode,
        flow_homotopy_vel_fix=args.flow_homotopy_vel_fix,
        flow_homotopy_cap=args.flow_homotopy_cap,
    )

    # Multi-GPU: shard data across all visible devices
    if args.multi_gpu:
        import numpy as _np
        from jax.sharding import Mesh, PartitionSpec as PS, NamedSharding
        devices = jax.devices()
        print(f"Multi-GPU: {len(devices)} devices")
        mesh = Mesh(_np.array(devices), axis_names=('data',))
        matcher.data_sharding = NamedSharding(mesh, PS('data'))
        # Replicate model params across devices
        replicated = NamedSharding(mesh, PS())
        state = nnx.state(flow)
        state = jax.device_put(state, replicated)
        nnx.update(flow, state)

    # EMA is opt-in (--ema-decay 0 disables it). Keep a separate model
    # initialized from the exact raw state, then update only its Param state
    # after each optimizer step.
    ema_flow = None
    if args.ema_decay > 0.0:
        ema_flow = create_ema_model(flow)
        ema_dir = os.path.join(run_dir, "ema")
        ema_flow.dir = ema_dir
        os.makedirs(ema_dir, exist_ok=True)
        with open(os.path.join(ema_dir, "arch_config.json"), "w") as f:
            json.dump(arch_config, f, indent=2)
        ema_train_config = dict(train_config)
        ema_train_config.update({
            "run_dir": os.path.abspath(ema_dir),
            "parent_run_dir": os.path.abspath(run_dir),
            "weights": "exponential_moving_average",
        })
        with open(os.path.join(ema_dir, "train_config.json"), "w") as f:
            json.dump(ema_train_config, f, indent=2, sort_keys=True)
        with open(os.path.join(ema_dir, "ema_config.json"), "w") as f:
            json.dump({
                "decay": args.ema_decay,
                "update_frequency": "every_optimizer_step",
                "initialization": "raw_initial_parameters",
                "implementation": "independent_nnx_clone_v2",
                "parent_run_dir": os.path.abspath(run_dir),
            }, f, indent=2, sort_keys=True)
        print(f"EMA: decay={args.ema_decay} per optimizer step; "
              f"checkpoints={ema_dir}")

    # No in-training evaluation: checkpoints are written every --save-every
    # epochs, and scoring them offline against the VALIDATION split keeps test
    # untouched until the final table. See hifm/matcher.py.
    matcher(
        flow, dataloader, args.n_epochs, tx, jax.random.PRNGKey(args.i),
        args.save_every, args.save_keep,
        ema_flow=ema_flow, ema_decay=args.ema_decay,
    )


if __name__ == "__main__":
    main()
