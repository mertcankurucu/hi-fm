"""
hifm/metrics.py – Extra evaluation metrics for QM9 3D molecular generation.

  • JS divergence of interatomic distance distributions
  • W1 (Wasserstein-1) distance of interatomic distance distributions
"""

import numpy as np
from typing import Optional


# ────────────────────────────────────────────────────────────────
#  Jensen–Shannon divergence of interatomic-distance histograms
# ────────────────────────────────────────────────────────────────

def _all_pairwise_distances(positions: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Collect all pairwise interatomic distances across a batch.

    Args:
        positions: (B, n_max, 3) Cartesian coordinates.
        masks:     (B, n_max)    boolean mask of real atoms.

    Returns:
        1-D array of all pairwise distances (Angstroms).
    """
    dists = []
    B = positions.shape[0]
    for b in range(B):
        m = masks[b].astype(bool)
        x = positions[b][m]               # (n_real, 3)
        n = x.shape[0]
        if n < 2:
            continue
        # upper triangle of distance matrix
        diff = x[:, None, :] - x[None, :, :]   # (n, n, 3)
        D = np.linalg.norm(diff, axis=-1)       # (n, n)
        iu = np.triu_indices(n, k=1)
        dists.append(D[iu])
    if len(dists) == 0:
        return np.array([], dtype=np.float64)
    return np.concatenate(dists)


def js_divergence_interatomic(
    gen_positions: np.ndarray,
    gen_masks: np.ndarray,
    ref_positions: np.ndarray,
    ref_masks: np.ndarray,
    n_bins: int = 100,
    range_max: float = 13.0,
    clip_overflow: bool = True,
) -> float:
    """Jensen–Shannon divergence between interatomic-distance distributions.

    Matches EDM (Hoogeboom et al. 2022), `qm9/analyze.py`:
    ``Histogram_cont(num_bins=100, range=(0., 13.), ignore_zeros=True)`` with
    overflow CLIPPED into the final bin (``i = min(i, len(self.bins) - 1)``),
    then ``js_divergence`` on the normalised histograms with a 1e-10 offset.

    ``n_bins=200, range_max=5.0, clip_overflow=False`` instead measures only
    the local distance structure over [0, 5] Å and discards longer pairs; that
    statistic is not comparable with EDM's Table 6.

    Args:
        gen_positions: (B_gen, n_max, 3) generated positions.
        gen_masks:     (B_gen, n_max)    boolean masks.
        ref_positions: (B_ref, n_max, 3) reference positions.
        ref_masks:     (B_ref, n_max)    boolean masks.
        n_bins:  histogram bins (EDM: 100).
        range_max:  histogram upper edge in Å (EDM: 13.0).
        clip_overflow: fold distances above `range_max` into the last bin, as
            EDM does. False discards them.

    Returns:
        JSD in nats (base-e logarithm).
    """
    d_gen = _all_pairwise_distances(gen_positions, gen_masks)
    d_ref = _all_pairwise_distances(ref_positions, ref_masks)

    # EDM's Histogram_cont(ignore_zeros=True) drops near-zero separations.
    d_gen = d_gen[d_gen > 1e-8]
    d_ref = d_ref[d_ref > 1e-8]
    if clip_overflow:
        # EDM clips the bin INDEX, which is equivalent to clamping the value
        # just inside the top bin rather than dropping it.
        top = range_max - 1e-9
        d_gen = np.minimum(d_gen, top)
        d_ref = np.minimum(d_ref, top)

    bins = np.linspace(0.0, range_max, n_bins + 1)
    p, _ = np.histogram(d_gen, bins=bins, density=False)
    q, _ = np.histogram(d_ref, bins=bins, density=False)

    # normalise to probability mass, add EDM's epsilon
    eps = 1e-10
    p = p.astype(np.float64) / max(p.sum(), 1) + eps
    q = q.astype(np.float64) / max(q.sum(), 1) + eps
    p /= p.sum()
    q /= q.sum()

    m = 0.5 * (p + q)
    jsd = 0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m))
    return float(jsd)


# ─────────────────────────────────
#  Wasserstein-1 (Earth Mover's)
# ─────────────────────────────────

def w1_interatomic(
    gen_positions: np.ndarray,
    gen_masks: np.ndarray,
    ref_positions: np.ndarray,
    ref_masks: np.ndarray,
) -> float:
    """Wasserstein-1 distance between interatomic-distance distributions.

    Uses ``scipy.stats.wasserstein_distance`` (exact 1-D computation).
    """
    from scipy.stats import wasserstein_distance

    d_gen = _all_pairwise_distances(gen_positions, gen_masks)
    d_ref = _all_pairwise_distances(ref_positions, ref_masks)
    if d_gen.size == 0 or d_ref.size == 0:
        return float("nan")
    return float(wasserstein_distance(d_gen, d_ref))
