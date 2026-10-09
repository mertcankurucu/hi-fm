"""Hessian-informed coordinate paths used by the SemlaFlow integration.

The functions in this module operate on one unpadded molecule.  Coordinates
and Hessian eigenvectors use atom-major order: ``(x0, y0, z0, x1, ...)``.
"""

from __future__ import annotations

import torch


def rescale_eigenvalues(
    eigvals: torch.Tensor,
    cond_number: float = 2.0,
    threshold: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply HI-FM Algorithm 1 using the paper's linear rescaling."""

    if cond_number <= 0:
        raise ValueError("cond_number must be positive for the SemlaFlow experiments")

    values = eigvals.float().clamp(min=0.0)
    hyperbolic = values > threshold
    if not bool(hyperbolic.any()):
        raise ValueError("Hessian has no eigenvalues above the HI-FM threshold")

    positive = values[hyperbolic]
    raw_min = positive.min()
    raw_max = positive.max()
    denom = (raw_max - raw_min).clamp(min=1e-12)
    slope = (cond_number - 1.0) * raw_min / denom
    intercept = raw_min * (1.0 - slope)
    scaled = torch.where(hyperbolic, slope * values + intercept, torch.zeros_like(values))
    scaled_min = scaled[hyperbolic].min()
    return scaled, hyperbolic, scaled_min


def hifm_coordinate_path(
    source: torch.Tensor,
    target: torch.Tensor,
    eigvals: torch.Tensor,
    eigvecs: torch.Tensor,
    time: torch.Tensor | float,
    *,
    cond_number: float = 2.0,
    kappa: float = 1.0,
    hyperbolize: bool = True,
    threshold: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the HI-FM coordinate and its exact time derivative."""

    if source.shape != target.shape or source.ndim != 2 or source.shape[-1] != 3:
        raise ValueError("source and target must both have shape (n_atoms, 3)")

    dimension = source.numel()
    if eigvals.shape != (dimension,) or eigvecs.shape != (dimension, dimension):
        raise ValueError("Hessian eigensystem shape does not match the molecule")
    if kappa <= 0:
        raise ValueError("kappa must be positive")

    alpha, hyperbolic, alpha_min = rescale_eigenvalues(eigvals, cond_number, threshold)
    if hyperbolize:
        alpha = torch.where(hyperbolic, alpha, alpha_min)

    rates = alpha / (kappa * alpha_min).clamp(min=1e-12)
    rates = torch.where(alpha > 0, rates, torch.zeros_like(rates))

    t = torch.as_tensor(time, dtype=source.dtype, device=source.device)
    one_minus_t = (1.0 - t).clamp(min=1e-8)
    vectors = eigvecs.to(device=source.device, dtype=source.dtype)
    rates = rates.to(device=source.device, dtype=source.dtype)

    delta_modes = vectors.T @ (source.reshape(-1) - target.reshape(-1))
    decay = one_minus_t**rates
    coords = target.reshape(-1) + vectors @ (decay * delta_modes)
    velocity = vectors @ (-rates * one_minus_t ** (rates - 1.0) * delta_modes)
    return coords.reshape_as(target), velocity.reshape_as(target)


def mixed_coordinate_path(
    source: torch.Tensor,
    target: torch.Tensor,
    eigvals: torch.Tensor,
    eigvecs: torch.Tensor,
    time: torch.Tensor | float,
    *,
    mode: str,
    epoch_fraction: float = 0.0,
    cond_number: float = 2.0,
    kappa: float = 1.0,
    hyperbolize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build linear, pure-HI, time-homotopy, or epoch-homotopy paths."""

    if mode not in {"linear", "hifm", "hifm-time", "hifm-epoch"}:
        raise ValueError(f"Unknown coordinate path '{mode}'")

    t = torch.as_tensor(time, dtype=source.dtype, device=source.device)
    linear_coords = (1.0 - t) * source + t * target
    linear_velocity = target - source
    if mode == "linear":
        return linear_coords, linear_velocity

    hi_coords, hi_velocity = hifm_coordinate_path(
        source,
        target,
        eigvals,
        eigvecs,
        t,
        cond_number=cond_number,
        kappa=kappa,
        hyperbolize=hyperbolize,
    )
    if mode == "hifm":
        return hi_coords, hi_velocity

    if mode == "hifm-time":
        coefficient = t
        derivative = torch.ones_like(t)
    else:
        if not 0.0 <= epoch_fraction <= 1.0:
            raise ValueError("epoch_fraction must lie in [0, 1]")
        coefficient = torch.as_tensor(epoch_fraction, dtype=source.dtype, device=source.device)
        derivative = torch.zeros_like(coefficient)

    coords = (1.0 - coefficient) * linear_coords + coefficient * hi_coords
    velocity = (
        (1.0 - coefficient) * linear_velocity
        + coefficient * hi_velocity
        + derivative * (hi_coords - linear_coords)
    )
    return coords, velocity


def equivalent_endpoint(coords: torch.Tensor, velocity: torch.Tensor, time: torch.Tensor | float) -> torch.Tensor:
    """Convert a velocity target to SemlaFlow's endpoint parameterisation.

    SemlaFlow integrates ``(prediction - x_t) / (1 - t)``.  Supervising the
    prediction with this value therefore produces the requested velocity.
    For a linear path it is exactly the clean target coordinate.
    """

    t = torch.as_tensor(time, dtype=coords.dtype, device=coords.device)
    return coords + (1.0 - t) * velocity


def rotate_eigenvectors(eigvecs: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """Apply one spatial rotation to every atom block of every eigenvector."""

    if rotation.shape != (3, 3):
        raise ValueError("rotation must have shape (3, 3)")
    if eigvecs.ndim != 2 or eigvecs.shape[0] != eigvecs.shape[1] or eigvecs.shape[0] % 3:
        raise ValueError("eigvecs must be a square atom-major 3N x 3N matrix")

    n_atoms = eigvecs.shape[0] // 3
    blocks = eigvecs.reshape(n_atoms, 3, -1)
    rotated = torch.einsum("ab,ibk->iak", rotation.to(eigvecs), blocks)
    return rotated.reshape_as(eigvecs)
