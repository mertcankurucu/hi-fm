"""
Lightweight atom-type vocabulary for GEOM-Drugs.

Maps between raw atomic numbers (from HDF5 `c` field) and contiguous
indices used for one-hot encoding.  Auto-detects whether `c` already
contains indices or raw atomic numbers.
"""

import torch

# GEOM-Drugs 10 atom types: symbol -> atomic number
GEOM_DRUGS_MAP = {
    "C": 6, "H": 1, "N": 7, "O": 8, "F": 9,
    "P": 15, "S": 16, "Cl": 17, "Br": 35, "I": 53,
}

# Canonical ordering (same as FlowMol configs)
GEOM_DRUGS_ATOMS = ["C", "H", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
GEOM_DRUGS_ATOMIC_NUMS = [GEOM_DRUGS_MAP[s] for s in GEOM_DRUGS_ATOMS]


class AtomVocab:
    """Bidirectional mapping between atomic numbers and contiguous indices."""

    def __init__(self, atomic_numbers=None):
        if atomic_numbers is None:
            atomic_numbers = GEOM_DRUGS_ATOMIC_NUMS
        self.atomic_numbers = list(atomic_numbers)
        self._num2idx = {z: i for i, z in enumerate(self.atomic_numbers)}
        self._idx2num = {i: z for i, z in enumerate(self.atomic_numbers)}
        # Settled once per dataset by decide_convention(); see the note above
        # to_indices(). None means "not yet decided".
        self.convention = None

    @property
    def num_types(self):
        return len(self.atomic_numbers)

    # ── encoding ──────────────────────────────────────────────────────

    def encode(self, c: torch.Tensor) -> torch.Tensor:
        """Atomic numbers (or already-indices) -> contiguous 0..K-1.

        Auto-detect: if all values < num_types, assume already indices.
        Otherwise map through the atomic-number table.
        """
        if c.max().item() < self.num_types:
            return c.long()
        # Map atomic numbers -> indices via lookup
        out = torch.zeros_like(c, dtype=torch.long)
        for z, idx in self._num2idx.items():
            out[c == z] = idx
        return out

    def one_hot(self, c: torch.Tensor) -> torch.Tensor:
        """Atomic numbers (or indices) -> (*, K) float one-hot."""
        idx = self.encode(c)
        return torch.nn.functional.one_hot(idx, self.num_types).float()

    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        """Contiguous indices -> atomic numbers."""
        out = torch.zeros_like(indices, dtype=torch.long)
        for i, z in self._idx2num.items():
            out[indices == i] = z
        return out

    def decode_probs(self, probs: torch.Tensor) -> torch.Tensor:
        """(*, K) probability vectors -> argmax -> atomic numbers."""
        return self.decode(probs.argmax(dim=-1))

    # ── explicit conventions ──────────────────────────────────────────
    #
    # encode()'s `max() < num_types` heuristic is only safe on a LARGE batch.
    # On a single molecule it silently fails: N=7, O=8 and F=9 all sit below
    # num_types=10, so an ordinary H/C/N/O/F molecule looks like class indices
    # and its carbons get one-hot encoded as sulfur, nitrogens as chlorine,
    # oxygens as bromine, fluorines as iodine. Anything that encodes molecules
    # ONE AT A TIME must decide the convention over the whole dataset first and
    # then use the explicit helpers below.

    def decide_convention(self, cols) -> str:
        """'atomic' or 'index', decided over a pooled sample of type columns.

        `cols` is an iterable of 1-D arrays/tensors of raw atom-type values.
        """
        vals = set()
        for c in cols:
            t = torch.as_tensor(c).reshape(-1).tolist()
            vals.update(int(v) for v in t)
        if not vals:
            return "atomic"
        if max(vals) >= self.num_types:
            return "atomic"          # outside index range
        if 0 in vals:
            return "index"           # 0 is not a valid atomic number
        if not vals.issubset(set(self.atomic_numbers)):
            return "index"           # a value no atom in the vocab has
        # All values are valid atomic numbers AND valid indices, with no 0.
        # Index 0 is carbon, so a real index encoding would contain 0.
        return "atomic"

    def to_indices(self, col, convention: str) -> torch.Tensor:
        """Raw atom-type values -> contiguous indices, no heuristic.

        Raises on anything outside the vocabulary. A zero-initialised lookup
        would map an unknown atomic number to index 0 -- carbon -- turning a
        data problem into a silent chemistry error.
        """
        t = torch.as_tensor(col).long().reshape(-1)
        if convention == "index":
            bad = t[(t < 0) | (t >= self.num_types)]
            if bad.numel():
                raise ValueError(
                    "index-encoded atom types outside [0, %d): %s"
                    % (self.num_types, sorted(set(bad.tolist()))))
            return t
        out = torch.full_like(t, -1)
        for z, idx in self._num2idx.items():
            out[t == z] = idx
        if bool((out < 0).any()):
            unknown = sorted(set(t[out < 0].tolist()))
            raise ValueError(
                "atomic numbers not in the vocabulary %s: %s"
                % (self.atomic_numbers, unknown))
        return out

    def one_hot_explicit(self, col, convention: str) -> torch.Tensor:
        """Raw atom-type values -> (*, K) one-hot, under a settled convention."""
        idx = self.to_indices(col, convention)
        return torch.nn.functional.one_hot(idx, self.num_types).float()
