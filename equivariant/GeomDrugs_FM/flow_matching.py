# Modified from the original HI-FM implementation (Apache-2.0); see equivariant/LICENSE.
"""
GeomDrugs_FM/flow_matching.py — Flow matching losses (OT + HI-FM homotopy).

Port of hifm/matcher.py and hifm/hessian_path.py to PyTorch.
Mask convention:  0 = valid atom, 1 = padded atom.
"""

import math
import torch
import torch.nn.functional as F

from .utils import remove_com


# ── HI-FM — eigenvalue rescaling (Algorithm 1) ──────────────────────

def rescale_eigenvalues(eigvals, cond_number=2.0, threshold=1e-4):
    """Rescale hyperbolic eigenvalues to target condition number c.

    Maps [α_min, α_max] → [α_min, c·α_min] linearly.

    Args:
        eigvals: (D,) raw ascending eigenvalues
        cond_number: target condition number c > 0
        threshold: below this = null-space

    Returns:
        alpha, hyp_mask, alpha_min
    """
    ev = eigvals.clamp(min=0.0)
    hyp_mask = ev > threshold

    big = torch.finfo(ev.dtype).max
    alpha_min_raw = torch.where(hyp_mask, ev, torch.full_like(ev, big)).min()

    if cond_number <= 0:
        alpha = torch.where(hyp_mask, ev, torch.zeros_like(ev))
        return alpha, hyp_mask, alpha_min_raw

    alpha_max_raw = torch.where(hyp_mask, ev, torch.zeros_like(ev)).max()
    denom = (alpha_max_raw - alpha_min_raw).clamp(min=1e-12)
    a = (cond_number - 1.0) * alpha_min_raw / denom
    b = alpha_min_raw * (1.0 - a)
    alpha = torch.where(hyp_mask, a * ev + b, torch.zeros_like(ev))
    alpha_min = torch.where(hyp_mask, alpha, torch.full_like(alpha, big)).min()
    return alpha, hyp_mask, alpha_min


def hyperbolize_eigenvalues(alpha, hyp_mask, alpha_min):
    """Replace null-space eigenvalues with α_min."""
    return torch.where(hyp_mask, alpha, alpha_min), torch.ones_like(hyp_mask)


# ── HI-FM — anisotropic conditional interpolant ─────────────────────

def hessian_interpolant(y0, y1, eigvecs, alpha, alpha_min, kappa, z):
    """Position and velocity on the HI-FM path.

    μ_y(z) = y1 + P diag[(1-z)^{r_i}] Pᵀ (y0 - y1)
    v_y(z) = P diag[-r_i (1-z)^{r_i-1}] Pᵀ (y0 - y1)

    Args:
        y0, y1: (D,) source/target (flattened positions)
        eigvecs: (D, D) columns = Hessian eigenvectors
        alpha: (D,) rescaled eigenvalues
        alpha_min: scalar
        kappa: interpolant speed κ > 0
        z: scalar ∈ (0, 1)

    Returns:
        y_z, v_z: (D,) interpolated point and velocity
    """
    r = alpha / (kappa * alpha_min).clamp(min=1e-12)
    r = torch.where(alpha > 0, r, torch.zeros_like(r))

    delta = y0 - y1
    eta_delta = eigvecs.T @ delta

    omz = (1.0 - z).clamp(min=1e-8)
    decay = omz ** r

    y_z = y1 + eigvecs @ (decay * eta_delta)
    v_z = eigvecs @ (-r * (omz ** (r - 1.0)) * eta_delta)

    return y_z, v_z


# ── OT straight-line interpolant ─────────────────────────────────────

def ot_interpolant(x1, mask, t, generator=None, x0=None):
    """OT-FM (straight-line) interpolant for positions.

    Args:
        x1:   (B, N, 3) target positions (will be centered)
        mask: (B, N)     0=valid, 1=padded
        t:    (B,)       flow time
        generator: torch.Generator (optional)
        x0:   (B, N, 3) pre-sampled source noise (optional)

    Returns:
        xt:  (B, N, 3) interpolated positions
        vxt: (B, N, 3) target velocity (x1 - x0)
        x0:  (B, N, 3) source noise
    """
    valid = (mask == 0)
    valid_f = valid.unsqueeze(-1).float()

    # Center target
    x1 = remove_com(x1, valid)

    # Sample and center source (isotropic Gaussian), or use provided x0
    if x0 is None:
        x0 = torch.randn(x1.shape, device=x1.device, dtype=x1.dtype,
                          generator=generator) * valid_f
        x0 = remove_com(x0, valid)

    # Straight-line interpolation
    t_ = t[:, None, None]
    xt = (1 - t_) * x0 + t_ * x1
    xt = xt * valid_f

    vxt = (x1 - x0) * valid_f
    return xt, vxt, x0


def hessian_interpolant_batch(x1, mask, eigvals, eigvecs, t, cond_number=2.0,
                           kappa=1.0, do_hyperbolize=True, generator=None,
                           x0=None):
    """HI-FM interpolant, batched over molecules.

    Eigendecomposition is pre-computed in DataLoader workers (CPU/LAPACK)
    so GPUs never block on eigh.

    Args:
        x1:      (B, N, 3) target positions
        mask:    (B, N)     0=valid, 1=padded
        eigvals: (B, D) pre-computed eigenvalues  (D = 3*N)
        eigvecs: (B, D, D) pre-computed eigenvectors
        t:       (B,)
        cond_number, kappa, do_hyperbolize: HI-FM knobs
        generator: torch.Generator
        x0:      (B, N, 3) pre-sampled source noise (optional)

    Returns:
        xt:  (B, N, 3)
        vxt: (B, N, 3)
    """
    B, N, _ = x1.shape
    valid = (mask == 0)
    valid_f = valid.unsqueeze(-1).float()
    device = x1.device

    x1c = remove_com(x1, valid)

    # Source noise — use provided x0, or sample fresh
    if x0 is None:
        x0 = torch.randn(x1.shape, device=device, dtype=x1.dtype,
                          generator=generator) * valid_f
        x0 = remove_com(x0, valid)

    # NaN/Inf guard on pre-computed eigenvalues
    if torch.isnan(eigvals).any() or torch.isinf(eigvals).any():
        return ot_interpolant(x1, mask, t, generator=generator, x0=x0)[:2]

    # Ensure float32 for matmuls (bf16 kills precision on D×D matrices)
    eigvals = eigvals.float()
    eigvecs = eigvecs.float()

    xt_list, vxt_list = [], []
    for b in range(B):
        alpha, hyp_mask, alpha_min = rescale_eigenvalues(
            eigvals[b], cond_number)
        if do_hyperbolize:
            alpha, hyp_mask = hyperbolize_eigenvalues(
                alpha, hyp_mask, alpha_min)

        y0 = x0[b].reshape(-1).float()   # ensure float32
        y1 = x1c[b].reshape(-1).float()  # ensure float32
        y_z, v_z = hessian_interpolant(
            y0, y1, eigvecs[b], alpha, alpha_min, kappa, t[b])

        xt_list.append(y_z.reshape(N, 3))
        vxt_list.append(v_z.reshape(N, 3))

    xt = torch.stack(xt_list) * valid_f
    vxt = torch.stack(vxt_list) * valid_f
    return xt, vxt


# ── Spherical flow (atom types) ──────────────────────────────────────

def spherical_interpolant(h1, mask, t, eps=1e-5, generator=None):
    """Spherical geodesic interpolant for atom types.

    Args:
        h1:   (B, N, K) one-hot target
        mask: (B, N)    0=valid, 1=padded
        t:    (B,)

    Returns:
        zt:  (B, N, K) spherical position at time t
        vzt: (B, N, K) spherical velocity at time t
    """
    B, N, K = h1.shape
    valid = (mask == 0)
    valid_f = valid.unsqueeze(-1).float()

    # Target: z1 = sqrt(h1) normalized per atom
    z1 = torch.sqrt(h1.clamp(min=0))
    z1_norm = z1.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    z1 = z1 / torch.where(valid.unsqueeze(-1), z1_norm,
                           torch.ones_like(z1_norm))
    z1 = z1 * valid_f

    # Source: sqrt(Dirichlet(1)) normalized
    # Dirichlet(1,...,1) via Gamma(1,1) samples
    gamma_samples = torch.zeros(B, N, K, device=h1.device,
                                dtype=h1.dtype).exponential_(
                                    generator=generator)
    gamma_samples = gamma_samples.clamp(min=1e-8)
    h0 = gamma_samples / gamma_samples.sum(dim=-1, keepdim=True)
    z0 = torch.sqrt(h0)
    z0_norm = z0.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    z0 = z0 / torch.where(valid.unsqueeze(-1), z0_norm,
                           torch.ones_like(z0_norm))
    z0 = z0 * valid_f

    # Geodesic (SLERP)
    dot = (z1 * z0).sum(dim=-1).clamp(-1.0 + eps, 1.0 - eps)    # (B, N)
    theta = torch.arccos(dot)                                      # (B, N)
    sin_theta = torch.sin(theta)                                   # (B, N)

    t_ = t[:, None]  # (B, 1)
    a = torch.sin((1 - t_) * theta)       # (B, N)
    b_coeff = torch.sin(t_ * theta)        # (B, N)
    zt = (a.unsqueeze(-1) * z0 + b_coeff.unsqueeze(-1) * z1) / \
         (sin_theta.unsqueeze(-1) + eps)
    zt_norm = zt.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    zt = zt / torch.where(valid.unsqueeze(-1), zt_norm,
                           torch.ones_like(zt_norm))
    zt = zt * valid_f

    # Velocity on sphere
    alpha_ = (1.0 - t_) * theta                     # (B, N)
    sin_alpha = torch.sin(alpha_)
    cos_alpha = torch.cos(alpha_)
    vzt = theta.unsqueeze(-1) * \
          (z1 - cos_alpha.unsqueeze(-1) * zt) / \
          (sin_alpha.unsqueeze(-1) + eps)
    vzt = vzt * valid_f
    return zt, vzt


# ── Combined loss ────────────────────────────────────────────────────

def flow_matching_loss(model, batch, method="ot", warmup_frac=0.0,
                       homo_mode="t_scaled",
                       cond_number=2.0, kappa=1.0, eps=1e-5,
                       scale_fn=None, vocab=None, generator=None):
    """Compute flow matching loss for one batch.

    Args:
        model: FlowModel (forward: x, h, mask, t -> vx, vh)
        batch: dict with keys x, c, hessian, mask
        method: "ot" | "flow_homo"
        warmup_frac: current homotopy warmup fraction a(tau) in [0,1]
        homo_mode: "t_scaled" -> a = warmup_frac * t   (da/dt = warmup_frac)
                   "epoch"    -> a = warmup_frac       (da/dt = 0)
                   The QM9 equivalents are epoch_times_t / flow_time for
                   "t_scaled" and epoch for "epoch".
        cond_number: HI-FM condition number
        kappa: HI-FM interpolant speed
        eps: time clipping
        scale_fn: callable(x, valid) -> (x_scaled, scale) or None
        vocab: AtomVocab instance
        generator: torch.Generator

    Returns:
        loss: scalar
        metrics: dict of {l_total, l_euc, l_sph}
    """
    x1 = batch["x"].float()
    c = batch["c"]
    mask = batch["mask"]
    B, N, _ = x1.shape
    device = x1.device
    valid = (mask == 0)
    valid_f = valid.unsqueeze(-1).float()

    # Extract atom-type column if c has a feature dimension (B, N, F)
    if c.dim() == 3:
        c = c[:, :, 0]

    # One-hot atom types.
    #
    # NOT vocab.one_hot(): its `max() < num_types` heuristic is unsafe, because
    # N=7, O=8 and F=9 all sit below num_types=10. A batch of H/C/N/O/F-only
    # molecules is then read as class indices and its carbons encoded as
    # sulfur, so decide the convention explicitly instead.
    #
    # The decision pools only REAL atoms: padding is 0, which is not a valid
    # atomic number and would otherwise force the "index" reading.
    if vocab is not None:
        conv = getattr(vocab, "convention", None)
        if conv is None:
            conv = vocab.decide_convention([c[valid]])
        idx = torch.zeros_like(c, dtype=torch.long)   # padding -> 0, as before
        idx[valid] = vocab.to_indices(c[valid], conv).to(idx.device)
        h1 = F.one_hot(idx, vocab.num_types).float()
    else:
        h1 = F.one_hot(c.long(), num_classes=10).float()

    # Coordinate scaling  (both OT and HI-FM operate in scaled space;
    # Hessian eigenvectors are pure rotations, invariant to scaling)
    scale = None
    if scale_fn is not None:
        x1, scale = scale_fn(x1, valid)

    # Sample time
    t = torch.rand(B, device=device, generator=generator) * (1 - 2 * eps) + eps

    # ── Position interpolant ──
    if method == "ot" or warmup_frac <= 0.0:
        xt, vxt, _ = ot_interpolant(x1, mask, t, generator=generator)
    elif method == "flow_homo":
        eigvals = batch["eigvals"]   # (B, D) pre-computed in DataLoader
        eigvecs = batch["eigvecs"]   # (B, D, D)

        # Pre-sample shared source noise so OT and HI-FM use the same x0
        x0_shared = torch.randn(x1.shape, device=device, dtype=x1.dtype,
                                generator=generator) * valid_f
        x0_shared = remove_com(x0_shared, valid)

        # OT branch
        xt_ot, vxt_ot, _ = ot_interpolant(x1, mask, t, generator=generator,
                                           x0=x0_shared)

        # HI-FM branch: disable AMP autocast (bf16 kills D×D matmuls)
        with torch.autocast(device_type=device.type, enabled=False):
            xt_eq, vxt_eq = hessian_interpolant_batch(
                x1.float(), mask, eigvals, eigvecs, t,
                cond_number=cond_number, kappa=kappa,
                generator=generator, x0=x0_shared.float())

        # Cast back to working dtype
        xt_eq = xt_eq.to(xt_ot.dtype)
        vxt_eq = vxt_eq.to(vxt_ot.dtype)

        # Homotopy mix.  The conditional velocity of x_t = (1-a) x_ot + a x_eq
        # includes a (da/dt)(x_eq - x_ot) term; dropping it makes v_t != dx_t/dt.
        #   t_scaled: a = warmup_frac * t   -> da/dt = warmup_frac
        #   epoch:    a = warmup_frac       -> da/dt = 0
        t_ = t[:, None, None]
        if homo_mode == "epoch":
            a = warmup_frac
            dadt = 0.0
        else:
            a = warmup_frac * t_     # attenuated near t=0 for stability
            dadt = warmup_frac
        xt = (1.0 - a) * xt_ot + a * xt_eq
        xt = xt * valid_f
        vxt = ((1.0 - a) * vxt_ot + a * vxt_eq
               + dadt * (xt_eq - xt_ot))
        vxt = vxt * valid_f
    else:
        xt, vxt, _ = ot_interpolant(x1, mask, t, generator=generator)

    # ── Spherical interpolant ──
    zt, vzt = spherical_interpolant(h1, mask, t, eps=eps, generator=generator)

    # ── Predict ──
    vxp, vhp = model(xt, zt, mask, t)

    # Project predicted spherical velocity onto tangent plane
    vhp = vhp - (zt * vhp).sum(dim=-1, keepdim=True) * zt

    # ── Euclidean loss ──
    d_euc = (vxp - vxt) * valid_f
    n_atoms = valid.float().sum(dim=1).clamp(min=1.0)     # (B,)
    l_euc_per_mol = d_euc.pow(2).sum(dim=(1, 2)) / n_atoms
    # Clamp per-molecule loss to prevent one bad molecule from ruining batch
    l_euc_per_mol = l_euc_per_mol.clamp(max=1e4)
    l_euc = l_euc_per_mol.mean()

    # ── Spherical loss ──
    d_sph = (vhp - vzt) * valid_f
    l_sph_per_mol = d_sph.pow(2).sum(dim=(1, 2)) / n_atoms
    l_sph_per_mol = l_sph_per_mol.clamp(max=1e4)
    l_sph = l_sph_per_mol.mean()

    l_total = l_euc + l_sph

    metrics = {
        "l_total": l_total.item(),
        "l_euc": l_euc.item(),
        "l_sph": l_sph.item(),
    }
    return l_total, metrics
