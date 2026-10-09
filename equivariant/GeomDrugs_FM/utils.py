"""
Utility functions for GeomDrugs_FM.

Mask convention throughout: 0 = valid atom, 1 = padded atom.
"""

import random
import numpy as np
import torch


def remove_com(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Remove center-of-mass from positions, mask-aware.

    Args:
        x:     (B, N, 3) coordinates
        valid: (B, N)    boolean, True where atom is real

    Returns:
        (B, N, 3) centered coordinates (padded positions stay zero)
    """
    valid_f = valid.unsqueeze(-1).float()          # (B, N, 1)
    n_valid = valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)  # (B, 1, 1)
    com = (x * valid_f).sum(dim=1, keepdim=True) / n_valid     # (B, 1, 3)
    return (x - com) * valid_f


def scale_coords(
    x: torch.Tensor,
    valid: torch.Tensor,
    factor: float,
) -> tuple:
    """Per-molecule coordinate rescaling: x_scaled = x / (factor * log(n+1)).

    Args:
        x:      (B, N, 3) coordinates
        valid:  (B, N)    boolean
        factor: global scaling constant

    Returns:
        x_scaled: (B, N, 3)
        scale:    (B,) per-molecule scale values
    """
    n_atoms = valid.float().sum(dim=1)                          # (B,)
    scale = factor * torch.log(n_atoms + 1.0)                   # (B,)
    x_scaled = x / scale[:, None, None].clamp(min=1e-6)
    return x_scaled, scale


def unscale_coords(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Reverse scale_coords."""
    return x * scale[:, None, None]


def hessian_eigen(hessian: torch.Tensor):
    """Eigendecompose padded Hessians.

    Args:
        hessian: (B, N, 3, N, 3) block Hessian from collate_fn

    Returns:
        eigvals: (B, 3N) ascending eigenvalues
        eigvecs: (B, 3N, 3N) eigenvector columns
    """
    B, N = hessian.shape[0], hessian.shape[1]
    H = hessian.reshape(B, 3 * N, 3 * N)
    H = 0.5 * (H + H.transpose(-1, -2))       # symmetrise
    eigvals, eigvecs = torch.linalg.eigh(H)    # ascending
    return eigvals, eigvecs


def seed_everything(seed: int):
    """Set seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
