#!/usr/bin/env python3
"""
evaluate_qm9.py – QM9 evaluation for HI-FM models.

Computes molecular-generation metrics under explicitly named protocols:
  1. Atom stability, molecule stability        (per bond-perception scheme)
  2. Validity, uniqueness, novelty              (per scheme)
  3. Energy per atom, strain per atom           (MMFF94)
  4. Number of function evaluations (NFE)
  5. JS divergence of interatomic distances     (vs --ref-split, default test)
  6. W1 distance of interatomic distances       (vs --ref-split, default test)
  7. MiDi-style bond length/angle/valency W1    (vs --ref-split)
  8. Diagnostics (clashes, H-detachment, etc.)

Bond-perception schemes:
  • edm_table    –  pinned reproduction of the original EDM QM9 evaluator
  • geom_table   –  local geometry table (not identical to EDM)
  • hueckel      –  extended-Hueckel bond perception (not native SemlaFlow metrics)
  • connectivity –  topology-based (more forgiving)

Usage:
    python scripts/evaluate_qm9.py \
        --run-dir  models/<run_name> \
        --dataset-dir <qm9-data-dir> \
        --n-samples 10000 --n-times 100 \
"""

import argparse, os, json, time, sys, hashlib, re
import numpy as np
import jax, jax.numpy as jnp
import flax.nnx as nnx
import orbax.checkpoint as ocp
import torch
from torch.utils.data import Subset

from hifm.data import HessianQM9
from hifm.splits import qm9_splits, subsample_molecules, QM9_SPLIT_SEED
from hifm.flow import Equivariant
from hifm.metrics import js_divergence_interatomic, w1_interatomic
from hifm_metrics.midi_metrics import accumulate, compute_midi_w1, empty_stats
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

print("JAX devices:", jax.devices())


# ═════════════════════════════════════════════════════════════════
#  Helpers
# ═════════════════════════════════════════════════════════════════

def _jsonify(obj):
    """JSON-safe conversion for numpy types."""
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, set):
        return list(obj)
    return obj


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_tree(path: str) -> str:
    """Content hash for an Orbax checkpoint directory."""
    root = os.path.abspath(path)
    digest = hashlib.sha256()
    for dirpath, _, filenames in os.walk(root):
        for filename in sorted(filenames):
            full = os.path.join(dirpath, filename)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            digest.update(rel.encode("utf-8"))
            with open(full, "rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
    return digest.hexdigest()


def _save_partial(result: dict, run_dir: str, out_name: str):
    """Save intermediate results so a cancelled job doesn't lose progress."""
    out_dir = os.path.join(run_dir, "eval_results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, out_name)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=_jsonify)
    print(f"  [checkpoint] Saved partial results to {out_path}", flush=True)


def str2bool(v: str) -> bool:
    s = str(v).strip().lower()
    if s in ("y", "yes", "t", "true", "1"):
        return True
    if s in ("n", "no", "f", "false", "0"):
        return False
    raise argparse.ArgumentTypeError("boolean value expected")


def build_flow(run_dir: str, seed: int = 0,
               n_layers: int = 3, e_dim: int = 32, hidden_dim: int = 64,
               cond_dim: int = 0, independent_weights: bool = False,
               non_equivariant: bool = False) -> Equivariant:
    # Auto-detect architecture from saved config
    cfg_path = os.path.join(run_dir, "arch_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        n_layers   = cfg.get("n_layers",   n_layers)
        e_dim      = cfg.get("e_dim",      e_dim)
        hidden_dim = cfg.get("hidden_dim", hidden_dim)
        cond_dim   = cfg.get("cond_dim",   cond_dim)
        independent_weights = cfg.get("independent_weights", independent_weights)
        concat_edges = cfg.get("concat_edges", independent_weights)
        edge_mode = cfg.get("edge_mode", "legacy_undirected")
        non_equivariant = cfg.get("non_equivariant", non_equivariant)
        print(f"  arch_config: n_layers={n_layers}, e_dim={e_dim}, hidden_dim={hidden_dim}, "
              f"cond_dim={cond_dim}, independent_weights={independent_weights}, "
              f"concat_edges={concat_edges}, edge_mode={edge_mode}, non_equivariant={non_equivariant}")
    else:
        concat_edges = independent_weights
        edge_mode = "legacy_undirected"
        print(f"  WARNING: No arch_config.json found in {run_dir}, using defaults")
    # EDM-style stabilisation (must match training: train.py)
    use_edm_stab = independent_weights
    hd = hidden_dim
    return Equivariant(
        x_dim=3, x_hidden=[hd, hd], x_activation=nnx.swish,
        h_dim=5, h_hidden=[hd, hd], h_activation=nnx.swish,
        e_dim=e_dim, e_hidden=[hd, hd], e_activation=nnx.swish,
        a_hidden=[hd, hd], a_activation=nnx.swish,
        t_dim=50, n_layers=n_layers,
        rngs=nnx.Rngs(seed), dir=run_dir,
        cond_dim=cond_dim,
        independent_weights=independent_weights,
        tanh_coords=use_edm_stab,
        coords_range=15.0,
        norm_constant=1.0 if use_edm_stab else 0.0,
        agg_norm_factor=1.0,
        concat_edges=concat_edges,
        edge_mode=edge_mode,
        non_equivariant=non_equivariant,
    )


def load_checkpoint(flow: Equivariant, checkpoint_step: int = None):
    """Load a specific checkpoint (or the latest if checkpoint_step is None)."""
    ckpt_dir = os.path.abspath(os.path.join(flow.dir, "checkpoints"))
    manager = ocp.CheckpointManager(ckpt_dir)
    if checkpoint_step is not None:
        step = checkpoint_step
    else:
        step = manager.latest_step()
    print(f"  Loading checkpoint step {step} from {ckpt_dir}")
    _, graphstate = nnx.split(flow)
    graphstate = manager.restore(step, args=ocp.args.StandardRestore(graphstate))
    graphdef, _ = nnx.split(flow)
    return nnx.merge(graphdef, graphstate), int(step), os.path.join(
        ckpt_dir, str(step))


# ═════════════════════════════════════════════════════════════════
#  Main
# ═════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(description="Full QM9 evaluation")

    # Paths / model
    p.add_argument("--run-dir",     type=str, required=True, dest="run_dir")
    p.add_argument("--dataset-dir", type=str, default="datasets", dest="dataset_dir")

    # Generation
    p.add_argument("--n-samples",   type=int, default=10000, dest="n_samples",
                   help="Number of molecules to generate (default 10 000)")
    p.add_argument("--n-times",     type=int, default=100,  dest="n_times",
                   help="Integration grid points; Euler uses n_times-1 "
                        "vector-field evaluations per generated batch")
    p.add_argument("--solver", type=str, default="euler",
                   choices=["euler", "adaptive"],
                   help="Sampling integrator. 'euler' = fixed --n-times grid "
                        "points (--n-times-1 updates), making "
                        "every arm NFE-matched. 'adaptive' = odeint RK45 at "
                        "1e-8: slower, and its step count "
                        "varies with field stiffness so the arms are NOT "
                        "compute-matched. Results from the two are not "
                        "comparable -- the solver is recorded in the output.")
    p.add_argument("--batch-gen",   type=int, default=100,  dest="batch_gen",
                   help="Generation batch size (reduce if OOM)")
    p.add_argument("--seed",        type=int, default=42)

    p.add_argument("--count-nfe", action="store_true", dest="count_nfe",
                   help="Count function evaluations during generation")
    p.add_argument("--nfe-batch",  type=int, default=10, dest="nfe_batch",
                   help="How many molecules to use for NFE measurement")

    # Fast mode: skip everything except W1/JS (for convergence curves)
    p.add_argument("--w1-js-only", action="store_true", dest="w1_js_only",
                   help="Skip chemistry metrics and NFE; only generate + W1 + JS")

    # Reference split for JS / W1 (interatomic-distance distribution comparison).
    # Generation atom-count distribution is also drawn from this split for fairness.
    # Novelty SMILES is always vs train, regardless of this flag.
    p.add_argument("--ref-split", type=str, default="test",
                   choices=["train", "val", "test"], dest="ref_split",
                   help="Reference split for JS/W1 and atom-count sampling. "
                        "'test' for the FINAL table (EDM/MiDi report against "
                        "held-out data). Use 'val' for anything you look at "
                        "repeatedly -- convergence curves, checkpoint sweeps, "
                        "hyperparameter choices -- so test is consulted once.")
    # The evaluation split MUST match the one training used, or novelty is
    # measured against molecules the model never saw and the held-out reference
    # is not actually held out.
    p.add_argument("--data-fraction", type=float, default=1.0,
                   dest="data_fraction",
                   help="Must match the training run's --data-fraction")
    p.add_argument("--subset-seed", type=int, default=0, dest="subset_seed",
                   help="Must match the training run's --subset-seed")
    p.add_argument("--split-seed", type=int, default=QM9_SPLIT_SEED,
                   dest="split_seed",
                   help="Must match the training run's --split-seed")

    # Output
    p.add_argument("--out-name", type=str, default=None,
                   dest="out_name")
    p.add_argument("--overwrite-output", action="store_true",
                   dest="overwrite_output",
                   help="Allow replacing an existing metrics file. False by "
                        "default so duplicate evaluation jobs fail closed.")
    p.add_argument(
        "--artifact-purpose", default="diagnostic",
        choices=["diagnostic", "smoke", "publication"],
        dest="artifact_purpose",
        help="Declare how this result may be used. Primary report builders "
             "accept only 'publication'; the conservative default is "
             "'diagnostic'.")

    # Checkpoint selection
    p.add_argument("--checkpoint-step", type=int, default=None,
                   dest="checkpoint_step",
                   help="Load a specific checkpoint step (default: latest)")

    args = p.parse_args()

    # Orbax requires absolute checkpoint paths
    args.run_dir = os.path.abspath(args.run_dir)
    train_config_path = os.path.join(args.run_dir, "train_config.json")
    if os.path.isfile(train_config_path):
        with open(train_config_path) as f:
            train_config = json.load(f)
        for key in ("split_seed", "data_fraction", "subset_seed"):
            if key in train_config and train_config[key] != getattr(args, key):
                raise SystemExit(f"--{key.replace('_', '-')}={getattr(args, key)} does not match the "
                                 f"training run ({train_config[key]}) in {train_config_path}")
    weights_protocol = {"type": "raw"}
    ema_config_path = os.path.join(args.run_dir, "ema_config.json")
    if os.path.isfile(ema_config_path):
        with open(ema_config_path) as f:
            ema_config = json.load(f)
        weights_protocol = {
            "type": "exponential_moving_average",
            "decay": ema_config.get("decay"),
            "update_frequency": ema_config.get("update_frequency"),
            "parent_run_dir": ema_config.get("parent_run_dir"),
        }

    # Default output name: include step suffix when evaluating intermediate checkpoints
    if args.out_name is None:
        suffix = "_w1js" if args.w1_js_only else ""
        if args.checkpoint_step is not None:
            args.out_name = f"metrics_full{suffix}_step{args.checkpoint_step}.json"
        else:
            args.out_name = f"metrics_full{suffix}.json"

    _artifact_stem = re.sub(
        r"[^A-Za-z0-9_.-]+", "_", os.path.splitext(args.out_name)[0])
    _artifact_suffix = "" if _artifact_stem == "metrics_full" \
        else f"_{_artifact_stem}"
    _expected_output = os.path.join(
        args.run_dir, "eval_results", args.out_name)
    if os.path.exists(_expected_output) and not args.overwrite_output:
        raise FileExistsError(
            f"Refusing to overwrite existing evaluation: {_expected_output}. "
            "Use a distinct --out-name, or pass --overwrite-output only "
            "after verifying the target."
        )

    # ── Dataset ──────────────────────────────────────────────────
    dataset = HessianQM9(args.dataset_dir)
    n_data  = len(dataset)
    # Same molecule-level partition the training run used (hifm/splits.py).
    train_idx, val_idx, test_idx = qm9_splits(n_data, seed=args.split_seed)
    if args.data_fraction < 1.0:
        train_idx = subsample_molecules(train_idx, args.data_fraction,
                                        seed=args.subset_seed)
    train_set = Subset(dataset, train_idx.tolist())
    val_set   = Subset(dataset, val_idx.tolist())
    test_set  = Subset(dataset, test_idx.tolist())

    print(f"Dataset: {n_data} total, {len(train_idx)} train "
          f"(data_fraction={args.data_fraction}), {len(val_idx)} val, "
          f"{len(test_idx)} test  [molecule-level, split_seed={args.split_seed}]")

    # ── Reference split for JS/W1 + atom-count sampling ─────────
    ref_set = {"test": test_set, "val": val_set, "train": train_set}[args.ref_split]
    print(f"Reference split for JS/W1: {args.ref_split} ({len(ref_set)} mols)")

    # ── Collect training SMILES (for novelty) ────────────────────
    print("Collecting training SMILES for novelty computation...")
    t0_smi = time.time()
    edm_train_smiles = set()
    # ALL training molecules, not a capped prefix: a cap would cover a smaller
    # share of the training set as data_fraction grows, and a prefix is
    # size-biased because HessianQM9 is stored in an order that correlates with
    # atom count.
    n_smi = len(train_set)
    for i in range(n_smi):
        x, h, _, _, m = train_set[i]
        smi = dataset.edm_smiles(
            np.asarray(x), np.asarray(h), np.asarray(m, dtype=bool))
        if smi:
            edm_train_smiles.add(smi)
    # Novelty is reconstruction-protocol dependent. Only report it for the
    # pinned primary scheme unless a matching reference set is built for each
    # other scheme; reusing one scheme's SMILES makes novelty invalid.
    train_smiles = {"edm_table": edm_train_smiles}
    print(f"  Collected {len(edm_train_smiles)} unique EDM-protocol train "
          f"SMILES in {time.time()-t0_smi:.1f}s")

    # ── Collect reference positions/masks for JS / W1 ────────────
    print(f"Collecting reference interatomic distances from {args.ref_split} set...")
    n_ref = min(len(ref_set), 5000)
    ref_positions = []
    ref_masks = []
    ref_h = []
    for i in range(n_ref):
        x, h, _, _, m = ref_set[i]
        ref_positions.append(np.asarray(x))
        ref_masks.append(np.asarray(m, dtype=bool))
        ref_h.append(np.asarray(h))
    ref_positions = np.stack(ref_positions)
    ref_masks = np.stack(ref_masks)
    ref_h = np.stack(ref_h)

    # ── Atom-count distribution from reference split ─────────────
    masks_ref = []
    for i in range(min(len(ref_set), 5000)):
        _, _, _, _, m = ref_set[i]
        masks_ref.append(m)
    masks_ref = torch.stack(masks_ref)
    n_atoms_ref = masks_ref.sum(dim=1).int()

    # ── Build generation masks ───────────────────────────────────
    rng = np.random.default_rng(args.seed)
    gen_n_atoms = rng.choice(np.asarray(n_atoms_ref), size=args.n_samples, replace=True)
    n_max = int(masks_ref.shape[1])
    gen_masks = np.zeros((args.n_samples, n_max), dtype=bool)
    for i, na in enumerate(gen_n_atoms):
        gen_masks[i, :na] = True
    gen_masks_jax = jnp.array(gen_masks)

    # ── Load model ───────────────────────────────────────────────
    flow = build_flow(args.run_dir, seed=0)
    flow, resolved_checkpoint_step, resolved_checkpoint_path = load_checkpoint(
        flow, checkpoint_step=args.checkpoint_step)
    checkpoint_sha256 = _sha256_tree(resolved_checkpoint_path)

    # ══════════════════════════════════════════════════════════════
    #  1. GENERATION
    # ══════════════════════════════════════════════════════════════
    all_x, all_h = [], []
    key = jax.random.PRNGKey(args.seed)
    bs = args.batch_gen
    n_batches = (args.n_samples + bs - 1) // bs
    print(f"\n{'='*60}")
    print(f"Generating {args.n_samples} molecules ({n_batches} batches of {bs})...", flush=True)
    t0_gen = time.time()

    for b in range(n_batches):
        lo = b * bs
        hi = min(lo + bs, args.n_samples)
        key, subkey = jax.random.split(key)
        x_gen, h_gen = flow(gen_masks_jax[lo:hi], subkey, args.n_times, False,
                            solver=args.solver)
        all_x.append(np.asarray(x_gen))
        all_h.append(np.asarray(h_gen))
        if (b + 1) % 10 == 0 or b == n_batches - 1:
            print(f"  batch {b+1}/{n_batches}", flush=True)

    gen_time = time.time() - t0_gen
    x_all = np.concatenate(all_x, axis=0)
    h_all = np.concatenate(all_h, axis=0)
    m_all = np.asarray(gen_masks)
    print(f"Generation: {gen_time:.1f}s ({args.n_samples/gen_time:.1f} mol/s)")

    # ══════════════════════════════════════════════════════════════
    #  2. MOLECULAR QUALITY METRICS  (all 3 schemes) — skipped in W1/JS-only mode
    # ══════════════════════════════════════════════════════════════
    if args.w1_js_only:
        print(f"\n[w1-js-only] Skipping chemistry metrics (validity/stability/energy/...)")
        metrics = {}
        met_time = 0.0
    else:
        print(f"\n{'='*60}")
        print("Computing molecular quality metrics...")
        t0_met = time.time()

        metrics = dataset.compute_metrics(
            x_all, h_all, m_all,
            schemes=("edm_table", "geom_table", "hueckel", "connectivity"),
            eval_energy=True,
            return_per_mol=True,
            train_smiles=train_smiles,
            diagnostics=True,
        )
        met_time = time.time() - t0_met
        print(f"  Metrics computed in {met_time:.1f}s")

        # Per-molecule rows go to CSV and are stripped from the JSON: 10k rows
        # per scheme would bloat metrics_full.json for no benefit, and the
        # aggregates alone cannot be stratified by molecule size afterwards.
        _pm_dir = os.path.join(args.run_dir, "eval_results")
        os.makedirs(_pm_dir, exist_ok=True)
        _pm_path = os.path.join(
            _pm_dir, f"per_molecule{_artifact_suffix}.csv")
        import csv as _csv
        with open(_pm_path, "w", newline="") as _fh:
            _w = _csv.writer(_fh)
            _w.writerow(["idx", "scheme", "n_atoms", "valid", "molecule_stable",
                         "atom_stable_frac", "energy_pa", "strain_pa"])
            for _scheme, _sm in metrics.get("schemes", {}).items():
                for _i, _r in enumerate(_sm.pop("per_molecule", [])):
                    _w.writerow([
                        _i, _scheme, _r["n_atoms"], int(_r["valid"]),
                        int(_r["molecule_stable"]),
                        "%.6f" % _r["atom_stable_frac"],
                        "" if _r.get("energy_pa") is None else "%.6f" % _r["energy_pa"],
                        "" if _r.get("strain_pa") is None else "%.6f" % _r["strain_pa"],
                    ])
        print(f"  Wrote per-molecule rows to {_pm_path}")

        # Generation dominates runtime, so keep the raw samples for later
        # per-molecule analysis.
        _np_path = os.path.join(_pm_dir, f"samples{_artifact_suffix}.npz")
        np.savez_compressed(_np_path, x=x_all.astype(np.float32),
                            h=h_all.astype(np.float32), mask=m_all)
        _np_sha256 = _sha256(_np_path)
        print(f"  Saved samples to {_np_path} "
              f"({os.path.getsize(_np_path)/1e6:.1f} MB, "
              f"sha256={_np_sha256})")

    # -- Save partial: generation + quality metrics --
    _partial = json.loads(json.dumps(metrics, default=_jsonify))
    _partial["_meta"] = {
        "artifact_status": "partial",
        "artifact_purpose": args.artifact_purpose,
        "evaluator_sha256": _sha256(__file__),
        "run_dir": args.run_dir, "n_samples": args.n_samples,
        "n_times": args.n_times, "seed": args.seed,
        "integration_intervals": args.n_times - 1,
        "nfe_per_generated_batch": (
            args.n_times - 1 if args.solver == "euler" else None),
        # Recorded so a table built from several runs can be checked for
        # consistency. Mixing solvers (or splits, or fractions) across rows
        # silently compares different things.
        "solver": args.solver,
        # Which weights were actually scored. Without this, an eval launched
        # while training was still running silently grades an early checkpoint
        # and the result is indistinguishable from a bad model.
        "checkpoint_step_requested": args.checkpoint_step,
        "checkpoint_step": resolved_checkpoint_step,
        "checkpoint_path": resolved_checkpoint_path,
        "checkpoint_sha256": checkpoint_sha256,
        "weights_protocol": weights_protocol,
        "ref_split": args.ref_split,
        "dataset_dir": os.path.abspath(args.dataset_dir),
        "dataset_kind": "HessianQM9",
        "data_fraction": args.data_fraction,
        "subset_seed": args.subset_seed,
        "split_seed": args.split_seed,
        "gen_time_s": round(gen_time, 2),
        "metrics_time_s": round(met_time, 2),
        "per_molecule_path": (
            os.path.relpath(_pm_path, args.run_dir)
            if not args.w1_js_only else None),
        "samples_path": (
            os.path.relpath(_np_path, args.run_dir)
            if not args.w1_js_only else None),
        "samples_sha256": _np_sha256 if not args.w1_js_only else None,
        "_partial": True,
    }
    _save_partial(_partial, args.run_dir, args.out_name)

    # ══════════════════════════════════════════════════════════════
    #  3. JS DIVERGENCE + W1 (interatomic distances)
    # ══════════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print("Computing interatomic distance distribution metrics...")
    t0_js = time.time()

    jsd = js_divergence_interatomic(x_all, m_all, ref_positions, ref_masks)
    w1  = w1_interatomic(x_all, m_all, ref_positions, ref_masks)

    js_time = time.time() - t0_js
    print(f"  JS divergence = {jsd:.6f}")
    print(f"  W1 distance   = {w1:.6f}")
    print(f"  Computed in {js_time:.1f}s")

    # -- Save partial: + JS/W1 --
    _partial["distance_metrics"] = {"js_divergence": jsd, "w1_distance": w1, "ref_split": args.ref_split}
    _save_partial(_partial, args.run_dir, args.out_name)

    # ══════════════════════════════════════════════════════════════
    #  3b. MiDi-style geometry metrics (BondLengths/Angles/Valency W1)
    # ══════════════════════════════════════════════════════════════
    if not args.w1_js_only:
        Z_LUT = np.array([1, 6, 7, 8, 9], dtype=int)

        def _build_mol(X, H, M):
            M = M.astype(bool)
            X, H = X[M], H[M]
            if X.shape[0] == 0:
                return None, "empty"
            Z = Z_LUT[H.argmax(axis=1)]
            rw = Chem.RWMol()
            for z in Z:
                a = Chem.Atom(int(z)); a.SetNoImplicit(True); rw.AddAtom(a)
            mol = rw.GetMol()
            conf = Chem.Conformer(len(Z)); conf.Set3D(True)
            for i, (a0, a1, a2) in enumerate(X):
                conf.SetAtomPosition(i, (float(a0), float(a1), float(a2)))
            mol.AddConformer(conf, assignId=True)
            try:
                rdDetermineBonds.DetermineBonds(mol, useHueckel=False)
                return mol, "determine_bonds"
            except Exception:
                try:
                    rdDetermineBonds.DetermineConnectivity(
                        mol, useHueckel=False, covFactor=1.25, useVdw=True)
                    return mol, "connectivity_fallback"
                except Exception:
                    return None, "failed"

        print(f"\n{'='*60}")
        print("Computing MiDi geometry metrics (bond lengths/angles/valency)...")
        t0_midi = time.time()
        midi_gen, midi_ref = empty_stats(), empty_stats()
        gen_graph_counts = {
            "determine_bonds": 0, "connectivity_fallback": 0,
            "failed": 0, "empty": 0,
        }
        ref_graph_counts = dict(gen_graph_counts)
        for k in range(x_all.shape[0]):
            mm, graph_path = _build_mol(x_all[k], h_all[k], m_all[k])
            gen_graph_counts[graph_path] += 1
            if mm is not None:
                accumulate(mm, midi_gen)
        for k in range(ref_positions.shape[0]):
            mm, graph_path = _build_mol(
                ref_positions[k], ref_h[k], ref_masks[k])
            ref_graph_counts[graph_path] += 1
            if mm is not None:
                accumulate(mm, midi_ref)
        midi = compute_midi_w1(midi_gen, midi_ref)
        midi["_protocol"] = {
            "name": "coordinate_inferred_rdkit_midi_style_v1",
            "reporting_status": (
                "diagnostic_only_not_official_midi_comparable"),
            "conditioning": "inputs_where_graph_perception_succeeds",
            "graph_source": (
                "RDKit DetermineBonds, with connectivity-only fallback"),
            "reference_bonds": "inferred_from_coordinates",
            "generated": {
                **gen_graph_counts,
                "n_included": int(midi_gen["n_mols"]),
                "coverage": float(midi_gen["n_mols"]) /
                            max(1, int(x_all.shape[0])),
            },
            "reference": {
                **ref_graph_counts,
                "n_included": int(midi_ref["n_mols"]),
                "coverage": float(midi_ref["n_mols"]) /
                            max(1, int(ref_positions.shape[0])),
            },
        }
        _partial["midi_metrics"] = midi
        _save_partial(_partial, args.run_dir, args.out_name)
        print(f"  BondLengthsW1={midi['BondLengthsW1']}  "
              f"BondAnglesW1={midi['BondAnglesW1']}  ValencyW1={midi['ValencyW1']}  "
              f"({time.time()-t0_midi:.1f}s)")

    # ══════════════════════════════════════════════════════════════
    #  4. NFE (Number of Function Evaluations)
    # ══════════════════════════════════════════════════════════════
    nfe_result = None
    if args.count_nfe and not args.w1_js_only:
        print(f"\n{'='*60}")
        print(f"Counting NFE ({args.nfe_batch} molecules)...")
        if args.solver == "euler":
            # One batched model call per integration interval. NFE is not
            # multiplied by the number of molecules in that batch.
            nfe_count = args.n_times - 1
            nfe_result = {
                "per_generated_batch": nfe_count,
                "per_molecule": nfe_count,
                "n_molecules_measured": args.nfe_batch,
                "exact": True,
            }
            print(f"  Exact Euler NFE = {nfe_count} per generated batch/sample")
        else:
            key, subkey = jax.random.split(key)
            nfe_masks = gen_masks_jax[:args.nfe_batch]
            _, _, nfe_count = flow.generate_with_nfe(
                nfe_masks, subkey, args.n_times)
            nfe_per_mol = nfe_count / max(1, args.nfe_batch)
            nfe_result = {
                "callback_total": nfe_count,
                "per_molecule": round(nfe_per_mol, 1),
                "n_molecules_measured": args.nfe_batch,
                "exact": False,
            }
            print(f"  Adaptive callback count = {nfe_count}, "
                  f"per molecule = {nfe_per_mol:.1f}")

    # -- Save partial: + NFE --
    if nfe_result is not None:
        _partial["nfe"] = nfe_result
    _save_partial(_partial, args.run_dir, args.out_name)

    # ══════════════════════════════════════════════════════════════
    #  6. ASSEMBLE & SAVE RESULTS
    # ══════════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print("Assembling results...")

    # Pretty-print per-scheme results
    scheme_key = "schemes" if "schemes" in metrics else None
    scheme_metrics = metrics.get("schemes", metrics) if scheme_key else {"default": metrics}

    for sname, svals in scheme_metrics.items():
        if not isinstance(svals, dict):
            continue
        print(f"\n-- {sname} --")
        for k, v in svals.items():
            if isinstance(v, float):
                print(f"  {k:30s}: {v:.4f}")
            elif isinstance(v, (int, str)):
                print(f"  {k:30s}: {v}")

    result = json.loads(json.dumps(metrics, default=_jsonify))
    result["distance_metrics"] = {
        "js_divergence": jsd,
        "w1_distance": w1,
        "ref_split": args.ref_split,
    }
    if nfe_result is not None:
        result["nfe"] = nfe_result
    if "midi_metrics" in _partial:
        result["midi_metrics"] = _partial["midi_metrics"]
    # Carry the SAME provenance the partial block records. This dict replaces
    # the partial one wholesale, so anything omitted here would be lost.
    result["_meta"] = {
        "artifact_status": "complete",
        "artifact_purpose": args.artifact_purpose,
        "evaluator_sha256": _sha256(__file__),
        "run_dir": args.run_dir,
        "n_samples": args.n_samples,
        "n_times": args.n_times,
        "integration_intervals": args.n_times - 1,
        "nfe_per_generated_batch": (
            args.n_times - 1 if args.solver == "euler" else None),
        "seed": args.seed,
        "solver": args.solver,
        "checkpoint_step_requested": args.checkpoint_step,
        "checkpoint_step": resolved_checkpoint_step,
        "checkpoint_path": resolved_checkpoint_path,
        "checkpoint_sha256": checkpoint_sha256,
        "weights_protocol": weights_protocol,
        "ref_split": args.ref_split,
        "dataset_dir": os.path.abspath(args.dataset_dir),
        "dataset_kind": "HessianQM9",
        "data_fraction": args.data_fraction,
        "subset_seed": args.subset_seed,
        "split_seed": args.split_seed,
        "gen_time_s": round(gen_time, 2),
        "metrics_time_s": round(met_time, 2),
        "n_train_smiles": len(edm_train_smiles),
        "train_smiles_protocol": "edm_table",
        "per_molecule_path": (
            os.path.relpath(_pm_path, args.run_dir)
            if not args.w1_js_only else None),
        "samples_path": (
            os.path.relpath(_np_path, args.run_dir)
            if not args.w1_js_only else None),
        "samples_sha256": _np_sha256 if not args.w1_js_only else None,
    }

    out_dir = os.path.join(args.run_dir, "eval_results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, args.out_name)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to {out_path}")
    print("Done!")


if __name__ == "__main__":
    main()
