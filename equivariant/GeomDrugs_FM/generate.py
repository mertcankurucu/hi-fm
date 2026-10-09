#!/usr/bin/env python
"""
GeomDrugs_FM/generate.py — Generate molecular samples from a trained model.

Loads a checkpoint, integrates the learned vector field from t=0 to t=1,
and saves generated molecules.

Supports two ODE backends:
  - torchdiffeq (pip install torchdiffeq) — adaptive Dormand-Prince
  - built-in Euler (no extra dependency)

Usage:
  python -m GeomDrugs_FM.generate \
      --checkpoint models/geomdrugs/ot_baseline_s42/checkpoint_499.pt \
      --n-samples 1000 --n-times 100 --output samples.pt
"""

import argparse
import json
import math
import os

import torch

from .model import FlowModel
from .vocab import AtomVocab
from .weights import load_selected_weights
from .utils import seed_everything, unscale_coords


def parse_args():
    p = argparse.ArgumentParser(
        description="Generate molecules from trained model")
    p.add_argument("--checkpoint", type=str, required=True,
                   help="Path to checkpoint .pt file")
    p.add_argument("--weights", choices=["auto", "raw", "ema"], default="auto")
    p.add_argument("--overwrite-output", action="store_true")
    p.add_argument("--n-samples", type=int, default=1000, dest="n_samples")
    p.add_argument("--n-atoms", type=int, default=None,
                   help="Fix number of atoms (default: sample uniformly "
                        "n-atoms-min..n-atoms-max)", dest="n_atoms")
    p.add_argument("--n-atoms-min", type=int, default=38, dest="n_atoms_min")
    p.add_argument("--n-atoms-max", type=int, default=48, dest="n_atoms_max")
    p.add_argument("--n-times", type=int, default=100, dest="n_times",
                   help="Integration grid points; Euler/Heun use n_times-1 "
                        "intervals")
    p.add_argument("--batch-size", type=int, default=100, dest="batch_size")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=str, default=None,
                   help="Output path (default: <run_dir>/samples.pt)")
    p.add_argument("--solver", type=str, default="euler",
                   choices=["euler", "heun", "dopri5", "rk4", "midpoint"],
                   help="ODE solver (euler/heun need no extra deps)")
    return p.parse_args()


def _euler_integrate(dynamics_fn, y0, ts):
    """Simple Euler integration (no extra dependencies)."""
    y = y0
    for i in range(len(ts) - 1):
        dt = ts[i + 1] - ts[i]
        y = y + dt * dynamics_fn(ts[i], y)
    return y


def _euler_integrate_sphere(dynamics_fn, y0, ts, B, N, K, valid_f,
                            return_trajectory=False):
    """Euler integration with sphere re-projection for atom types.

    After each step:
      - Project vz onto tangent plane of z (remove normal component)
      - Re-normalize z onto the unit sphere
      - Re-center positions to remove COM drift

    If ``return_trajectory`` is True, also returns every intermediate state
    stacked as (T, B, N*(3+K)) with T = len(ts), starting at y0.
    """
    y = y0
    eps = 1e-8
    n_valid = valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)  # (B, 1, 1)
    traj = [y0.clone()] if return_trajectory else None

    for i in range(len(ts) - 1):
        dt = ts[i + 1] - ts[i]
        dy = dynamics_fn(ts[i], y)

        # Unpack
        dy_r = dy.reshape(B, N, 3 + K)
        y_r = y.reshape(B, N, 3 + K)
        vx = dy_r[:, :, :3]
        vz = dy_r[:, :, 3:]
        z = y_r[:, :, 3:]

        # Project vz onto tangent plane of z: vz_tan = vz - (z·vz)z
        dot = (z * vz).sum(dim=-1, keepdim=True)
        vz = vz - dot * z

        # Euler step
        x_new = y_r[:, :, :3] + dt * vx
        z_new = z + dt * vz

        # Re-center positions
        com = (x_new * valid_f).sum(dim=1, keepdim=True) / n_valid
        x_new = (x_new - com) * valid_f

        # Re-normalize z onto unit sphere
        z_norm = z_new.norm(dim=-1, keepdim=True).clamp(min=eps)
        z_new = z_new / z_norm
        z_new = z_new * valid_f

        y = torch.cat([x_new, z_new], dim=-1).reshape(B, -1)
        if return_trajectory:
            traj.append(y.clone())

    if return_trajectory:
        return y, torch.stack(traj, dim=0)          # (T, B, N*(3+K))
    return y


def _heun_integrate_sphere(dynamics_fn, y0, ts, B, N, K, valid_f):
    """Heun (improved Euler / explicit trapezoidal) with sphere re-projection.

    2nd-order method:
      k1 = f(t, y)
      y_tilde = y + dt * k1          (Euler predictor)
      k2 = f(t + dt, y_tilde)        (evaluate at predicted point)
      y_new = y + dt/2 * (k1 + k2)   (corrector: average slopes)

    After each stage, z is re-projected onto the unit sphere and
    positions are re-centered.
    """
    y = y0
    eps = 1e-8
    n_valid = valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)

    def _reproject(y_flat):
        """Re-normalize z onto sphere and re-center x."""
        yr = y_flat.reshape(B, N, 3 + K)
        x = yr[:, :, :3]
        z = yr[:, :, 3:]
        # Re-center
        com = (x * valid_f).sum(dim=1, keepdim=True) / n_valid
        x = (x - com) * valid_f
        # Re-normalize z
        z_norm = z.norm(dim=-1, keepdim=True).clamp(min=eps)
        z = (z / z_norm) * valid_f
        return torch.cat([x, z], dim=-1).reshape(B, -1)

    def _tangent_project(dy_flat, y_flat):
        """Project vz onto tangent plane of z."""
        dy_r = dy_flat.reshape(B, N, 3 + K)
        y_r = y_flat.reshape(B, N, 3 + K)
        vx = dy_r[:, :, :3]
        vz = dy_r[:, :, 3:]
        z = y_r[:, :, 3:]
        dot = (z * vz).sum(dim=-1, keepdim=True)
        vz = vz - dot * z
        return torch.cat([vx, vz], dim=-1).reshape(B, -1)

    for i in range(len(ts) - 1):
        dt = ts[i + 1] - ts[i]

        # Stage 1: evaluate at (t, y)
        k1 = _tangent_project(dynamics_fn(ts[i], y), y)

        # Euler predictor
        y_tilde = _reproject(y + dt * k1)

        # Stage 2: evaluate at (t + dt, y_tilde)
        k2 = _tangent_project(dynamics_fn(ts[i + 1], y_tilde), y_tilde)

        # Corrector: trapezoidal average
        y = _reproject(y + (dt / 2.0) * (k1 + k2))

    return y


@torch.no_grad()
def generate_batch(model, n_atoms_list, n_times, scaling_factor, device,
                   solver="euler", vocab=None, return_trajectory=False):
    """Generate a batch of molecules.

    Args:
        model: FlowModel
        n_atoms_list: list of int, number of atoms per sample
        n_times: integration grid points (fixed-step methods use n_times - 1
            intervals)
        scaling_factor: coordinate scaling factor
        device: torch device
        solver: ODE solver method
        vocab: AtomVocab

    Returns:
        dict with x, atom_types, n_atoms, mask, h_probs
    """
    model.eval()
    B = len(n_atoms_list)
    N = max(n_atoms_list)
    K = vocab.num_types if vocab else 10

    # Build mask: 0=valid, 1=padded
    mask = torch.ones(B, N, dtype=torch.bool, device=device)
    for i, na in enumerate(n_atoms_list):
        mask[i, :na] = False
    valid = ~mask
    valid_f = valid.unsqueeze(-1).float()

    # Source positions: isotropic Gaussian, centered
    x0 = torch.randn(B, N, 3, device=device) * valid_f
    n_valid = valid.float().sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1)
    com = (x0 * valid_f).sum(dim=1, keepdim=True) / n_valid
    x0 = (x0 - com) * valid_f

    # Source atom types: sqrt(Dirichlet(1)) normalized
    gamma_samples = torch.zeros(
        B, N, K, device=device).exponential_().clamp(min=1e-8)
    h0 = gamma_samples / gamma_samples.sum(dim=-1, keepdim=True)
    z0 = torch.sqrt(h0)
    z0_norm = z0.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    z0 = z0 / torch.where(
        valid.unsqueeze(-1), z0_norm, torch.ones_like(z0_norm))
    z0 = z0 * valid_f

    # Pack initial state: (B, N*(3+K))
    y0 = torch.cat([x0, z0], dim=-1).reshape(B, -1)

    # ODE dynamics
    def dynamics(t_scalar, y):
        y_r = y.reshape(B, N, 3 + K)
        x = y_r[:, :, :3]
        z = y_r[:, :, 3:]
        t_batch = t_scalar.expand(B) if t_scalar.dim() == 0 else t_scalar
        vx, vz = model(x, z, mask, t_batch)
        return torch.cat([vx, vz], dim=-1).reshape(B, -1)

    # Integrate from t=0 to t=1
    ts = torch.linspace(0, 1, n_times, device=device)

    y_traj = None
    if return_trajectory:
        if solver != "euler":
            raise NotImplementedError(
                "return_trajectory is only implemented for solver='euler' "
                f"(got '{solver}')")
        y_final, y_traj = _euler_integrate_sphere(
            dynamics, y0, ts, B, N, K, valid_f, return_trajectory=True)
    elif solver == "euler":
        y_final = _euler_integrate_sphere(
            dynamics, y0, ts, B, N, K, valid_f)
    elif solver == "heun":
        y_final = _heun_integrate_sphere(
            dynamics, y0, ts, B, N, K, valid_f)
    else:
        try:
            from torchdiffeq import odeint
        except ImportError as exc:
            raise RuntimeError(
                f"solver={solver!r} requires torchdiffeq; refusing to "
                "silently substitute Euler and mislabel the result") from exc
        else:
            yt = odeint(dynamics, y0, ts, method=solver,
                        rtol=1e-5, atol=1e-5)
            y_final = yt[-1]

    y_final = y_final.reshape(B, N, 3 + K)
    x_gen = y_final[:, :, :3]
    z_gen = y_final[:, :, 3:]

    # Unscale coordinates
    n_atoms_t = torch.tensor(n_atoms_list, device=device, dtype=torch.float)
    scale = scaling_factor * torch.log(n_atoms_t + 1.0)
    x_gen = unscale_coords(x_gen, scale)

    # Atom types: z^2 -> argmax
    h_gen = z_gen ** 2
    atom_indices = h_gen.argmax(dim=-1)

    if vocab:
        atom_types = vocab.decode(atom_indices)
    else:
        atom_types = atom_indices

    x_gen = x_gen * valid_f
    atom_types = atom_types * valid.long()

    out = {
        "x": x_gen.cpu(),
        "atom_types": atom_types.cpu(),
        "n_atoms": torch.tensor(n_atoms_list),
        "mask": mask.cpu(),
        "h_probs": h_gen.cpu(),
    }

    if y_traj is not None:
        # (T, B, N*(3+K)) -> positions in Angstroms and type probabilities
        T = y_traj.shape[0]
        y_traj = y_traj.reshape(T, B, N, 3 + K)
        x_traj = y_traj[:, :, :, :3]
        # unscale each frame with the same per-molecule factor used above
        x_traj = torch.stack([unscale_coords(x_traj[i], scale)
                              for i in range(T)], dim=0)
        x_traj = x_traj * valid_f.unsqueeze(0)
        out["x_traj"] = x_traj.cpu()                       # (T, B, N, 3)
        out["h_traj"] = (y_traj[:, :, :, 3:] ** 2).cpu()   # (T, B, N, K)

    return out


def main():
    args = parse_args()
    if args.output is None:
        filename = "samples.pt" if args.weights == "auto" else f"samples_{args.weights}.pt"
        args.output = os.path.join(os.path.dirname(args.checkpoint), filename)
    if os.path.exists(args.output) and not args.overwrite_output:
        raise FileExistsError(f"Refusing to overwrite samples: {args.output}")
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load checkpoint ──
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = ckpt["config"]
    scaling_factor = ckpt.get("scaling_factor", 1.0)

    # ── Build model ──
    model = FlowModel.from_config(config).to(device)
    model.report_model_protocol()

    selected = load_selected_weights(model, ckpt, args.weights)
    print(f"  (loaded {selected['selected'].upper()} weights)")
    model.eval()
    print(f"  Model loaded (epoch {ckpt['epoch']})")
    print(f"  Scaling factor: {scaling_factor:.4f}")

    vocab = AtomVocab()

    # ── Generate ──
    all_results = {
        "x": [], "atom_types": [], "n_atoms": [], "mask": [], "h_probs": []}

    n_remaining = args.n_samples
    batch_idx = 0
    torch.manual_seed(args.seed)

    while n_remaining > 0:
        bs = min(args.batch_size, n_remaining)

        if args.n_atoms is not None:
            n_atoms_list = [args.n_atoms] * bs
        else:
            n_atoms_list = torch.randint(
                args.n_atoms_min, args.n_atoms_max + 1, (bs,)).tolist()

        print(f"  Generating batch {batch_idx}: {bs} molecules "
              f"(n_atoms: {min(n_atoms_list)}-{max(n_atoms_list)}) ...")

        result = generate_batch(
            model, n_atoms_list, args.n_times, scaling_factor, device,
            solver=args.solver, vocab=vocab)

        for k in all_results:
            all_results[k].append(result[k])

        n_remaining -= bs
        batch_idx += 1

    # ── Concatenate (pad to common N) ──
    max_N = max(r.shape[1] for r in all_results["x"])
    for i in range(len(all_results["x"])):
        x = all_results["x"][i]
        if x.shape[1] < max_N:
            pad = max_N - x.shape[1]
            all_results["x"][i] = torch.nn.functional.pad(
                x, (0, 0, 0, pad))
            all_results["atom_types"][i] = torch.nn.functional.pad(
                all_results["atom_types"][i], (0, pad))
            all_results["mask"][i] = torch.nn.functional.pad(
                all_results["mask"][i], (0, pad), value=True)
            all_results["h_probs"][i] = torch.nn.functional.pad(
                all_results["h_probs"][i], (0, 0, 0, pad))

    samples = {
        "x": torch.cat(all_results["x"], dim=0),
        "atom_types": torch.cat(all_results["atom_types"], dim=0),
        "n_atoms": torch.cat(all_results["n_atoms"], dim=0),
        "mask": torch.cat(all_results["mask"], dim=0),
        "h_probs": torch.cat(all_results["h_probs"], dim=0),
        "config": config,
        "scaling_factor": scaling_factor,
        "weights_protocol": selected,
    }

    # ── Save ──
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    torch.save(samples, args.output)
    print(f"\nSaved {args.n_samples} samples to {args.output}")
    print(f"  x shape:          {samples['x'].shape}")
    print(f"  atom_types shape: {samples['atom_types'].shape}")


if __name__ == "__main__":
    main()
