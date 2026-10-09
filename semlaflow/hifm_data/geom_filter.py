#!/usr/bin/env python3
"""Create a derived AZ split manifest with unusable training Hessians removed."""

from __future__ import annotations

import numpy as np


def classify_hessian(matrix: np.ndarray, threshold: float):
    nonfinite_count = int(np.count_nonzero(~np.isfinite(matrix)))
    if nonfinite_count:
        return "nonfinite_hessian_entries", nonfinite_count, None

    # A diagonal entry is a Rayleigh quotient, so any diagonal value above the
    # threshold proves that at least one eigenvalue is above it.  Only unusual
    # candidates need the much more expensive full eigendecomposition.
    if float(np.max(np.diagonal(matrix))) > threshold:
        return None, 0, None

    try:
        maximum = float(np.linalg.eigvalsh(0.5 * (matrix + matrix.T))[-1])
    except np.linalg.LinAlgError:
        return "eigendecomposition_did_not_converge", 0, None
    if not np.isfinite(maximum):
        return "nonfinite_eigenvalue", 0, maximum
    if maximum <= threshold:
        return "no_eigenvalues_above_threshold", 0, maximum
    return None, 0, maximum


def filter_training_rows(dataset, rows: np.ndarray, shard_name: str, chunk_rows: int, threshold: float):
    kept = []
    excluded = []
    rows = np.asarray(rows, dtype=np.int64)
    if len(rows) and np.any(rows[1:] <= rows[:-1]):
        raise ValueError(f"Training indices for {shard_name} must be strictly increasing")

    for start in range(0, len(rows), chunk_rows):
        selected = rows[start : start + chunk_rows]
        raw = np.asarray(dataset[selected])
        matrices = raw.reshape(len(selected), raw.shape[1] * 3, raw.shape[1] * 3)
        for row, matrix in zip(selected.tolist(), matrices):
            reason, nonfinite_count, maximum = classify_hessian(matrix, threshold)
            if reason is None:
                kept.append(row)
                continue
            excluded.append(
                {
                    "source": f"{shard_name}:{row}",
                    "shard": shard_name,
                    "row": row,
                    "reason": reason,
                    "nonfinite_entry_count": nonfinite_count,
                    "maximum_eigenvalue": maximum,
                }
            )
        print(
            f"{shard_name}: scanned {min(start + chunk_rows, len(rows)):,}/{len(rows):,}; "
            f"excluded {len(excluded):,}",
            flush=True,
        )
    return np.asarray(kept, dtype=np.int64), excluded
