"""Hessian-informed conditional paths and analytic velocity targets.

Eigenvalues are rescaled to a target condition number, with optional hyperbolic
mode shaping. The interpolant uses the Hessian eigenbasis to evolve the Gaussian
source toward the target coordinates. All functions support JAX jit and vmap.
"""

import jax
import jax.numpy as jnp


# ───────────────────────────────────────────────────────────────────
# Algorithm 1 — eigenvalue processing
# ───────────────────────────────────────────────────────────────────

def rescale_eigenvalues(
    eigvals: jnp.ndarray,
    cond_number: float,
    threshold: float = 1e-4,
    log_rescale: bool = False,
) -> tuple:
    """Rescale hyperbolic eigenvalues to achieve condition number *c*.

    Linear map  α_i ← a·α_i + b  such that
        α_min → α_min   and   α_max → c · α_min.

    When ``log_rescale=True``, the mapping is performed in log-space so
    that eigenvalues are distributed *geometrically* between α_min and
    c·α_min instead of arithmetically.

    Parameters
    ----------
    eigvals     : (D,)  raw eigenvalues (ascending, from ``eigh``).
    cond_number : target condition number  c > 0.
    threshold   : below this value an eigenvalue counts as zero.
    log_rescale : if True, use log-space (geometric) rescaling.

    Returns
    -------
    alpha     : (D,)  rescaled eigenvalues (0 for null-space modes).
    hyp_mask  : (D,)  boolean — True for hyperbolic modes.
    alpha_min : scalar — smallest rescaled hyperbolic eigenvalue.
    """
    ev = jnp.clip(eigvals, 0.0)                          # drop negatives
    hyp_mask = ev > threshold

    big = jnp.finfo(ev.dtype).max
    alpha_min_raw = jnp.where(hyp_mask, ev, big).min()

    # cond_number <= 0  →  "natural-c" mode: skip Algorithm 1 rescaling,
    # use the molecule's own DFT eigenvalue spread directly.
    if cond_number <= 0:
        alpha = jnp.where(hyp_mask, ev, 0.0)
        alpha_min = alpha_min_raw
        return alpha, hyp_mask, alpha_min

    alpha_max_raw = jnp.where(hyp_mask, ev, 0.0).max()

    if log_rescale:
        # Log-space rescaling: geometric distribution of eigenvalues
        # Maps [α_min, α_max] → [α_min, c·α_min] on a log scale
        log_ev  = jnp.log(jnp.maximum(ev, 1e-12))
        log_min = jnp.log(jnp.maximum(alpha_min_raw, 1e-12))
        log_max = jnp.log(jnp.maximum(alpha_max_raw, 1e-12))
        log_denom = jnp.maximum(log_max - log_min, 1e-12)
        log_c = jnp.log(cond_number)
        log_new = log_min + log_c * (log_ev - log_min) / log_denom
        alpha = jnp.where(hyp_mask, jnp.exp(log_new), 0.0)
        alpha_min = jnp.where(hyp_mask, alpha, big).min()
        return alpha, hyp_mask, alpha_min

    # Linear rescaling: [α_min, α_max] → [α_min, c·α_min]
    denom = jnp.maximum(alpha_max_raw - alpha_min_raw, 1e-12)
    a = (cond_number - 1.0) * alpha_min_raw / denom
    b = alpha_min_raw * (1.0 - a)

    alpha = jnp.where(hyp_mask, a * ev + b, 0.0)
    alpha_min = jnp.where(hyp_mask, alpha, big).min()

    return alpha, hyp_mask, alpha_min


def hyperbolize_eigenvalues(alpha, hyp_mask, alpha_min):
    """Replace null-space eigenvalues with ``alpha_min``."""
    return (
        jnp.where(hyp_mask, alpha, alpha_min),
        jnp.ones_like(hyp_mask),
    )
def hessian_interpolant(y0_flat, y1_flat, eigvecs, alpha, alpha_min, kappa, z):
    r"""Position and velocity on the HI-FM conditional path.

    .. math::
        \mu_y(z) = y_1 + P\,\mathrm{diag}\!\bigl[(1-z)^{r_i}\bigr]\,
                   P^\top (y_0 - y_1)

        v_y(z)   = \frac{d\mu_y}{dz}
                 = P\,\mathrm{diag}\!\bigl[-r_i\,(1-z)^{r_i-1}\bigr]\,
                   P^\top (y_0 - y_1)

    where  :math:`r_i = \alpha_i / (\kappa \cdot \alpha_{\min})`.

    Parameters
    ----------
    y0_flat, y1_flat : (D,)  source / target (flattened positions).
    eigvecs          : (D,D) columns = Hessian eigenvectors.
    alpha            : (D,)  rescaled eigenvalues.
    alpha_min        : scalar.
    kappa            : interpolant speed  κ > 0.
    z                : scalar in (0, 1).

    Returns
    -------
    y_z : (D,) interpolated point.
    v_z : (D,) conditional velocity  dμ/dz.
    """
    # Exponent ratios  r_i = α_i / (κ · α_min)
    r = alpha / jnp.maximum(kappa * alpha_min, 1e-12)
    r = jnp.where(alpha > 0, r, 0.0)           # null modes: r = 0

    # Eigenspace difference
    delta = y0_flat - y1_flat                    # (D,)
    eta_delta = eigvecs.T @ delta                # eigenspace

    # Decay per mode
    omz = jnp.maximum(1.0 - z, 1e-8)            # clamped (1 − z)
    decay = omz ** r                             # (1 − z)^{r_i}

    # Position: y₁ + P diag[decay] Pᵀ (y₀ − y₁)
    y_z = y1_flat + eigvecs @ (decay * eta_delta)

    # Velocity: P diag[−r_i (1−z)^{r_i−1}] Pᵀ (y₀ − y₁)
    v_z = eigvecs @ (-r * (omz ** (r - 1.0)) * eta_delta)

    return y_z, v_z
