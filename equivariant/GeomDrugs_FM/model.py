# Modified from the original HI-FM implementation (Apache-2.0); see equivariant/LICENSE.
"""
PyTorch EGNN and FlowModel — ported from hifm/modules.py and hifm/flow.py.

Mask convention: 0 = valid atom, 1 = padded atom (from dataloader).
Internally we work with `valid = (mask == 0)` where True = real atom.
"""

from typing import List

import torch
import torch.nn as nn

from .utils import remove_com


EDGE_MODES = ("legacy_undirected", "directed")


def edge_mode_from_config(config):
    """Unversioned checkpoints always retain their original edge semantics."""
    mode = config.get("edge_mode", "legacy_undirected")
    if mode not in EDGE_MODES:
        raise ValueError(f"Unknown GEOM edge_mode: {mode!r}")
    return mode


def architecture_from_config(config):
    """Shared reconstruction defaults for training, sampling and evaluation."""
    defaults = dict(
        h_dim=10, t_dim=50, e_dim=64, hidden_dim=128, n_layers=4,
        independent_weights=True, tanh_coords=True, coords_range=15.0,
        norm_constant=1.0, agg_norm_factor=1.0, concat_edges=True,
        edge_cutoff=0.0, non_equivariant=False,
    )
    result = {key: config.get(key, default) for key, default in defaults.items()}
    result["edge_mode"] = edge_mode_from_config(config)
    return result


# ─── MLP ────────────────────────────────────────────────────────────────

class MLP(nn.Module):
    """Simple feedforward MLP (port of hifm/modules.py::MLP)."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dims: List[int],
                 activation=nn.SiLU):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(activation())
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ─── Fourier Time Embedding ─────────────────────────────────────────────

class FourierTimeEmbedding(nn.Module):
    """Sinusoidal time embedding (port of hifm/modules.py::Fourier)."""

    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0, "dim must be even"
        half = dim // 2
        exp = torch.arange(half, dtype=torch.float32) / max(half - 1, 1)
        freqs = 2 * torch.pi * (10000.0 ** (-exp))
        self.register_buffer("freqs", freqs)   # (half,)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: (B,) -> (B, dim)"""
        ang = t[:, None] * self.freqs[None, :]   # (B, half)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


# ─── EGNN ────────────────────────────────────────────────────────────────

class EGNN(nn.Module):
    """Batched Equivariant Graph Neural Network.

    Port of hifm/modules.py::EGNN to PyTorch with native (B, N, ...) tensors.
    """

    def __init__(
        self,
        h_dim: int,
        e_dim: int = 64,
        hidden_dim: int = 128,
        n_layers: int = 6,
        independent_weights: bool = True,
        tanh_coords: bool = True,
        coords_range: float = 15.0,
        norm_constant: float = 1.0,
        agg_norm_factor: float = 1.0,
        concat_edges: bool = True,
        edge_cutoff: float = 0.0,
        edge_mode: str = "legacy_undirected",
    ):
        super().__init__()
        self.edge_mode = edge_mode_from_config({"edge_mode": edge_mode})
        self.n_layers = n_layers
        self.independent_weights = independent_weights
        self.concat_edges = concat_edges
        self.tanh_coords = tanh_coords
        self.coords_range = coords_range
        self.norm_constant = norm_constant
        self.agg_norm_factor = agg_norm_factor
        self.edge_cutoff = edge_cutoff

        h_edge_dim = 2 * h_dim if concat_edges else h_dim
        e_in_dim = e_dim + h_edge_dim + 1      # edge + node-pair + distance
        enc_in_dim = h_edge_dim + 1             # initial encoding

        self.enc_module = nn.Linear(enc_in_dim, e_dim)

        hidden = [hidden_dim, hidden_dim]

        if independent_weights:
            self.x_modules = nn.ModuleList([
                MLP(e_dim, 1, hidden) for _ in range(n_layers)])
            self.h_modules = nn.ModuleList([
                MLP(h_dim + e_dim, h_dim, hidden) for _ in range(n_layers)])
            self.e_modules = nn.ModuleList([
                MLP(e_in_dim, e_dim, hidden) for _ in range(n_layers)])
            self.a_modules = nn.ModuleList([
                MLP(e_dim, 1, hidden) for _ in range(n_layers)])
        else:
            self.x_module = MLP(e_dim, 1, hidden)
            self.h_module = MLP(h_dim + e_dim, h_dim, hidden)
            self.e_module = MLP(e_in_dim, e_dim, hidden)
            self.a_module = MLP(e_dim, 1, hidden)

    # ── single layer ────────────────────────────────────────────────────

    def _layer(self, x_mod, h_mod, e_mod, a_mod,
               x, h, valid, e, src, dst):
        """One EGNN message-passing layer.

        Args:
            x: (B, N, 3)   positions
            h: (B, N, H)   node features
            valid: (B, N)   bool True=real atom
            e: (B, E, e_dim) current edge features
            src, dst: (E,) edge indices; directed mode includes both orientations
        Returns:
            dx, dh: position / feature increments
            e_new:  updated edge features
        """
        B, N, _ = x.shape
        E = src.shape[0]
        H = h.shape[-1]
        e_dim = e.shape[-1]
        device = x.device

        edge_valid = valid[:, src] & valid[:, dst]   # (B, E)
        ev_f = edge_valid.unsqueeze(-1).float()       # (B, E, 1)

        xi, xj = x[:, src], x[:, dst]                # (B, E, 3)
        hi, hj = h[:, src], h[:, dst]                # (B, E, H)
        d2 = (xi - xj).pow(2).sum(-1, keepdim=True)  # (B, E, 1)

        # ── Edge update ──
        if self.concat_edges:
            de_in = torch.cat([e, hi, hj, d2], dim=-1)
        else:
            de_in = torch.cat([e, hi + hj, d2], dim=-1)
        de = e_mod(de_in) * ev_f

        # ── Degree (number of valid edges per node) ──
        one = edge_valid.float()                      # (B, E)
        deg = torch.zeros(B, N, device=device)
        src_exp = src.unsqueeze(0).expand(B, E)
        dst_exp = dst.unsqueeze(0).expand(B, E)
        deg.scatter_add_(1, src_exp, one)
        if self.edge_mode == "legacy_undirected":
            deg.scatter_add_(1, dst_exp, one)
        deg = deg.clamp(min=1.0)

        # ── Coordinate update (equivariant) ──
        coord_diff = xi - xj                          # (B, E, 3)
        if self.norm_constant > 0.0:
            dist = torch.sqrt(d2 + 1e-8)
            coord_diff = coord_diff / (dist + self.norm_constant)

        dx_scale = x_mod(de) * ev_f                   # (B, E, 1)
        if self.tanh_coords:
            dx_scale = torch.tanh(dx_scale) * self.coords_range

        dx_edges = coord_diff * dx_scale               # (B, E, 3)

        # Directed edges update only their receiver (src). The reverse edge
        # has its own ordered features/message. Keep legacy aggregation exact.
        idx_src = src_exp.unsqueeze(-1).expand(B, E, 3)
        idx_dst = dst_exp.unsqueeze(-1).expand(B, E, 3)
        dx = torch.zeros(B, N, 3, device=device)
        dx.scatter_add_(1, idx_src, dx_edges)
        if self.edge_mode == "legacy_undirected":
            dx.scatter_add_(1, idx_dst, -dx_edges)
        dx = dx * valid.unsqueeze(-1).float()
        dx = dx / (deg.unsqueeze(-1) * self.agg_norm_factor)

        # ── Feature update (invariant) ──
        attn = torch.sigmoid(a_mod(de))                # (B, E, 1)
        dh_edges = de * attn * ev_f                    # (B, E, e_dim)

        idx_src_e = src_exp.unsqueeze(-1).expand(B, E, e_dim)
        idx_dst_e = dst_exp.unsqueeze(-1).expand(B, E, e_dim)
        dh_agg = torch.zeros(B, N, e_dim, device=device)
        dh_agg.scatter_add_(1, idx_src_e, dh_edges)
        if self.edge_mode == "legacy_undirected":
            dh_agg.scatter_add_(1, idx_dst_e, dh_edges)
        dh_agg = dh_agg * valid.unsqueeze(-1).float()
        dh_agg = dh_agg / (deg.unsqueeze(-1) * self.agg_norm_factor)

        dh = h_mod(torch.cat([h, dh_agg], dim=-1))
        dh = dh * valid.unsqueeze(-1).float()

        return dx, dh, de

    # ── radius-graph layer ────────────────────────────────────────────

    def _layer_radius(self, x_mod, h_mod, e_mod, a_mod,
                      x, h, valid, e, src_b, dst_b, edge_valid):
        """EGNN layer with per-batch radius-graph edge indices.

        Args:
            src_b, dst_b: (B, E) per-batch edge indices
            edge_valid:   (B, E) bool
        """
        B, N, _ = x.shape
        E = src_b.shape[1]
        H = h.shape[-1]
        e_dim = e.shape[-1]
        device = x.device

        ev_f = edge_valid.unsqueeze(-1).float()  # (B, E, 1)

        # Gather edge endpoints
        si3 = src_b.unsqueeze(-1).expand(B, E, 3)
        di3 = dst_b.unsqueeze(-1).expand(B, E, 3)
        xi = torch.gather(x, 1, si3)
        xj = torch.gather(x, 1, di3)

        siH = src_b.unsqueeze(-1).expand(B, E, H)
        diH = dst_b.unsqueeze(-1).expand(B, E, H)
        hi = torch.gather(h, 1, siH)
        hj = torch.gather(h, 1, diH)

        d2 = (xi - xj).pow(2).sum(-1, keepdim=True)  # (B, E, 1)

        # Edge update
        if self.concat_edges:
            de_in = torch.cat([e, hi, hj, d2], dim=-1)
        else:
            de_in = torch.cat([e, hi + hj, d2], dim=-1)
        de = e_mod(de_in) * ev_f

        # Degree
        one = edge_valid.float()  # (B, E)
        deg = torch.zeros(B, N, device=device)
        deg.scatter_add_(1, src_b, one)
        if self.edge_mode == "legacy_undirected":
            deg.scatter_add_(1, dst_b, one)
        deg = deg.clamp(min=1.0)

        # Coordinate update
        coord_diff = xi - xj
        if self.norm_constant > 0.0:
            dist = torch.sqrt(d2 + 1e-8)
            coord_diff = coord_diff / (dist + self.norm_constant)

        dx_scale = x_mod(de) * ev_f
        if self.tanh_coords:
            dx_scale = torch.tanh(dx_scale) * self.coords_range
        dx_edges = coord_diff * dx_scale  # (B, E, 3)

        # Scatter to receiver only in directed mode.
        dx = torch.zeros(B, N, 3, device=device)
        dx.scatter_add_(1, si3, dx_edges)
        if self.edge_mode == "legacy_undirected":
            dx.scatter_add_(1, di3, -dx_edges)
        dx = dx * valid.unsqueeze(-1).float()
        dx = dx / (deg.unsqueeze(-1) * self.agg_norm_factor)

        # Feature update
        attn = torch.sigmoid(a_mod(de))
        dh_edges = de * attn * ev_f  # (B, E, e_dim)

        si_e = src_b.unsqueeze(-1).expand(B, E, e_dim)
        di_e = dst_b.unsqueeze(-1).expand(B, E, e_dim)
        dh_agg = torch.zeros(B, N, e_dim, device=device)
        dh_agg.scatter_add_(1, si_e, dh_edges)
        if self.edge_mode == "legacy_undirected":
            dh_agg.scatter_add_(1, di_e, dh_edges)
        dh_agg = dh_agg * valid.unsqueeze(-1).float()
        dh_agg = dh_agg / (deg.unsqueeze(-1) * self.agg_norm_factor)

        dh = h_mod(torch.cat([h, dh_agg], dim=-1))
        dh = dh * valid.unsqueeze(-1).float()

        return dx, dh, de

    # ── forward ───────────────────────────────────────────────────────

    def forward(self, x, h, mask):
        """
        Args:
            x:    (B, N, 3)  positions
            h:    (B, N, H)  node features (includes time embedding)
            mask: (B, N)     0=valid, 1=padded
        Returns:
            vx: (B, N, 3) cumulative coordinate update (velocity)
            vh: (B, N, H) cumulative feature update
        """
        B, N, _ = x.shape
        valid = (mask == 0)
        device = x.device

        # ── Edge construction ──
        if self.edge_cutoff > 0:
            # Radius-graph: only edges within cutoff distance
            # Compute pairwise distances
            dist = torch.cdist(x, x)  # (B, N, N)
            # Lower-triangular mask (i > j) + within cutoff + both atoms valid
            tril_mask = torch.ones(N, N, dtype=torch.bool, device=device)
            tril_mask = torch.tril(tril_mask, diagonal=-1)  # (N, N)
            valid_pair = valid.unsqueeze(-1) & valid.unsqueeze(-2)  # (B, N, N)
            edge_mask = tril_mask.unsqueeze(0) & (dist < self.edge_cutoff) & valid_pair  # (B, N, N)
            # Find max edges across batch for uniform tensor shape
            max_E = edge_mask.sum(dim=(1, 2)).max().item()
            if max_E == 0:
                max_E = 1  # safety
            # Build per-batch src/dst + validity mask
            src_list, dst_list, eval_list = [], [], []
            for b_idx in range(B):
                nz = edge_mask[b_idx].nonzero(as_tuple=False)  # (E_b, 2)
                E_b = nz.shape[0]
                pad_len = max_E - E_b
                if E_b > 0:
                    src_list.append(torch.cat([nz[:, 0], nz.new_zeros(pad_len)]))
                    dst_list.append(torch.cat([nz[:, 1], nz.new_zeros(pad_len)]))
                    eval_list.append(torch.cat([nz.new_ones(E_b, dtype=torch.bool),
                                                nz.new_zeros(pad_len, dtype=torch.bool)]))
                else:
                    src_list.append(nz.new_zeros(max_E))
                    dst_list.append(nz.new_zeros(max_E))
                    eval_list.append(nz.new_zeros(max_E, dtype=torch.bool))
            # (B, max_E)
            src_b = torch.stack(src_list)  # (B, max_E)
            dst_b = torch.stack(dst_list)  # (B, max_E)
            edge_valid_init = torch.stack(eval_list)  # (B, max_E)
            if self.edge_mode == "directed":
                src_b, dst_b = (torch.cat([src_b, dst_b], dim=1),
                                torch.cat([dst_b, src_b], dim=1))
                edge_valid_init = torch.cat([edge_valid_init, edge_valid_init], dim=1)
            # In radius mode we use per-batch edge indices
            use_radius = True
        else:
            # Fully-connected lower-triangular edges (shared across batch)
            src, dst = torch.tril_indices(N, N, offset=-1, device=device)
            if self.edge_mode == "directed":
                src, dst = torch.cat([src, dst]), torch.cat([dst, src])
            use_radius = False

        if use_radius:
            E = src_b.shape[1]
            edge_valid = edge_valid_init
            ev_f = edge_valid.unsqueeze(-1).float()  # (B, E, 1)
            # Gather node features using per-batch indices
            # src_b, dst_b: (B, E) -> expand for gather
            si = src_b.unsqueeze(-1).expand(B, E, h.shape[-1])  # (B, E, H)
            di = dst_b.unsqueeze(-1).expand(B, E, h.shape[-1])
            hi = torch.gather(h, 1, si)
            hj = torch.gather(h, 1, di)
            si3 = src_b.unsqueeze(-1).expand(B, E, 3)
            di3 = dst_b.unsqueeze(-1).expand(B, E, 3)
            xi = torch.gather(x, 1, si3)
            xj = torch.gather(x, 1, di3)
        else:
            E = src.shape[0]
            edge_valid = valid[:, src] & valid[:, dst]
            ev_f = edge_valid.unsqueeze(-1).float()
            hi, hj = h[:, src], h[:, dst]
            xi, xj = x[:, src], x[:, dst]

        # Initial edge encoding
        if self.concat_edges:
            hij = torch.cat([hi, hj], dim=-1)
        else:
            hij = hi + hj
        d2 = (xi - xj).pow(2).sum(-1, keepdim=True)
        e = self.enc_module(torch.cat([hij, d2], dim=-1)) * ev_f

        x0, h0 = x, h
        x_cur, h_cur = x, h
        valid_f = valid.unsqueeze(-1).float()

        for i in range(self.n_layers):
            if self.independent_weights:
                x_mod = self.x_modules[i]
                h_mod = self.h_modules[i]
                e_mod = self.e_modules[i]
                a_mod = self.a_modules[i]
            else:
                x_mod = self.x_module
                h_mod = self.h_module
                e_mod = self.e_module
                a_mod = self.a_module

            if use_radius:
                dx, dh, e = self._layer_radius(
                    x_mod, h_mod, e_mod, a_mod,
                    x_cur, h_cur, valid, e, src_b, dst_b, edge_valid,
                )
            else:
                dx, dh, e = self._layer(
                    x_mod, h_mod, e_mod, a_mod,
                    x_cur, h_cur, valid, e, src, dst,
                )
            x_cur = x_cur + dx * valid_f
            h_cur = h_cur + dh * valid_f

        vx = x_cur - x0
        vh = h_cur - h0
        return vx, vh


# ─── GNN (non-equivariant ablation) ─────────────────────────────────────

class GNN(nn.Module):
    """Batched standard (non-equivariant) message-passing GNN.

    Drop-in replacement for ``EGNN`` with an identical constructor signature
    and ``forward(x, h, mask) -> (vx, vh)`` interface, used as an architecture
    ablation. Unlike ``EGNN`` it does NOT use the equivariant coordinate update
    ``dx = (x_i - x_j) * scalar``. Instead, raw coordinates ``x_i``/``x_j`` are
    fed into the edge MLPs as ordinary input features, and the 3D velocity is
    predicted directly by an MLP readout on the final node features. This breaks
    rotation equivariance, so any symmetry observed in the vector-field Jacobian
    must come from the training objective rather than from the architecture.

    Because coordinates are treated as static input features (never updated),
    the edge geometry (``x_i``, ``x_j``, ``d2``) is computed once and reused
    across layers; only node features propagate.

    ``tanh_coords``, ``coords_range`` and ``norm_constant`` are accepted for
    signature compatibility with ``EGNN`` but are unused.
    """

    def __init__(
        self,
        h_dim: int,
        e_dim: int = 64,
        hidden_dim: int = 128,
        n_layers: int = 6,
        independent_weights: bool = True,
        tanh_coords: bool = True,
        coords_range: float = 15.0,
        norm_constant: float = 1.0,
        agg_norm_factor: float = 1.0,
        concat_edges: bool = True,
        edge_cutoff: float = 0.0,
        x_coord_dim: int = 3,
        edge_mode: str = "legacy_undirected",
    ):
        super().__init__()
        self.edge_mode = edge_mode_from_config({"edge_mode": edge_mode})
        self.n_layers = n_layers
        self.independent_weights = independent_weights
        self.concat_edges = concat_edges
        self.agg_norm_factor = agg_norm_factor
        self.edge_cutoff = edge_cutoff
        self.x_coord_dim = x_coord_dim

        h_edge_dim = 2 * h_dim if concat_edges else h_dim
        # edge MLP input: current edge + node-pair feats + raw coords x_i,x_j + d2
        e_in_dim = e_dim + h_edge_dim + 2 * x_coord_dim + 1
        enc_in_dim = h_edge_dim + 2 * x_coord_dim + 1

        self.enc_module = nn.Linear(enc_in_dim, e_dim)

        hidden = [hidden_dim, hidden_dim]

        if independent_weights:
            self.h_modules = nn.ModuleList([
                MLP(h_dim + e_dim, h_dim, hidden) for _ in range(n_layers)])
            self.e_modules = nn.ModuleList([
                MLP(e_in_dim, e_dim, hidden) for _ in range(n_layers)])
            self.a_modules = nn.ModuleList([
                MLP(e_dim, 1, hidden) for _ in range(n_layers)])
        else:
            self.h_module = MLP(h_dim + e_dim, h_dim, hidden)
            self.e_module = MLP(e_in_dim, e_dim, hidden)
            self.a_module = MLP(e_dim, 1, hidden)

        # Direct (non-equivariant) velocity readout from final node features
        self.x_readout = MLP(h_dim, x_coord_dim, hidden)

    def forward(self, x, h, mask):
        """
        Args:
            x:    (B, N, 3)  positions (used as input features only)
            h:    (B, N, H)  node features (includes time embedding)
            mask: (B, N)     0=valid, 1=padded
        Returns:
            vx: (B, N, 3) predicted coordinate velocity (direct readout)
            vh: (B, N, H) cumulative feature update
        """
        B, N, _ = x.shape
        valid = (mask == 0)
        device = x.device
        valid_f = valid.unsqueeze(-1).float()
        Hd = h.shape[-1]
        e_dim = self.enc_module.out_features

        # ── Edge construction (static: coordinates never update) ──
        if self.edge_cutoff > 0:
            dist = torch.cdist(x, x)                      # (B, N, N)
            tril = torch.tril(
                torch.ones(N, N, dtype=torch.bool, device=device), diagonal=-1)
            valid_pair = valid.unsqueeze(-1) & valid.unsqueeze(-2)
            edge_mask = tril.unsqueeze(0) & (dist < self.edge_cutoff) & valid_pair
            max_E = int(edge_mask.sum(dim=(1, 2)).max().item())
            max_E = max(max_E, 1)
            src_list, dst_list, eval_list = [], [], []
            for b in range(B):
                nz = edge_mask[b].nonzero(as_tuple=False)  # (E_b, 2)
                E_b = nz.shape[0]
                pad = max_E - E_b
                if E_b > 0:
                    src_list.append(torch.cat([nz[:, 0], nz.new_zeros(pad)]))
                    dst_list.append(torch.cat([nz[:, 1], nz.new_zeros(pad)]))
                    eval_list.append(torch.cat([
                        nz.new_ones(E_b, dtype=torch.bool),
                        nz.new_zeros(pad, dtype=torch.bool)]))
                else:
                    src_list.append(nz.new_zeros(max_E))
                    dst_list.append(nz.new_zeros(max_E))
                    eval_list.append(nz.new_zeros(max_E, dtype=torch.bool))
            src_b = torch.stack(src_list)                 # (B, E)
            dst_b = torch.stack(dst_list)
            edge_valid = torch.stack(eval_list)
            if self.edge_mode == "directed":
                src_b, dst_b = (torch.cat([src_b, dst_b], dim=1),
                                torch.cat([dst_b, src_b], dim=1))
                edge_valid = torch.cat([edge_valid, edge_valid], dim=1)
            E = src_b.shape[1]
            ev_f = edge_valid.unsqueeze(-1).float()

            si3 = src_b.unsqueeze(-1).expand(B, E, 3)
            di3 = dst_b.unsqueeze(-1).expand(B, E, 3)
            xi = torch.gather(x, 1, si3)
            xj = torch.gather(x, 1, di3)
            siH = src_b.unsqueeze(-1).expand(B, E, Hd)
            diH = dst_b.unsqueeze(-1).expand(B, E, Hd)
            si_e = src_b.unsqueeze(-1).expand(B, E, e_dim)
            di_e = dst_b.unsqueeze(-1).expand(B, E, e_dim)

            def gather_h(hc):
                return torch.gather(hc, 1, siH), torch.gather(hc, 1, diH)

            one = edge_valid.float()
            deg = torch.zeros(B, N, device=device)
            deg.scatter_add_(1, src_b, one)
            if self.edge_mode == "legacy_undirected":
                deg.scatter_add_(1, dst_b, one)
            deg = deg.clamp(min=1.0)

            def scatter_e(dh_edges):
                out = torch.zeros(B, N, e_dim, device=device)
                out.scatter_add_(1, si_e, dh_edges)
                if self.edge_mode == "legacy_undirected":
                    out.scatter_add_(1, di_e, dh_edges)
                return out
        else:
            src, dst = torch.tril_indices(N, N, offset=-1, device=device)
            if self.edge_mode == "directed":
                src, dst = torch.cat([src, dst]), torch.cat([dst, src])
            E = src.shape[0]
            edge_valid = valid[:, src] & valid[:, dst]
            ev_f = edge_valid.unsqueeze(-1).float()
            xi, xj = x[:, src], x[:, dst]
            idx_src_e = src.view(1, E, 1).expand(B, E, e_dim)
            idx_dst_e = dst.view(1, E, 1).expand(B, E, e_dim)

            def gather_h(hc):
                return hc[:, src], hc[:, dst]

            one = edge_valid.float()
            deg = torch.zeros(B, N, device=device)
            src_exp = src.unsqueeze(0).expand(B, E)
            dst_exp = dst.unsqueeze(0).expand(B, E)
            deg.scatter_add_(1, src_exp, one)
            if self.edge_mode == "legacy_undirected":
                deg.scatter_add_(1, dst_exp, one)
            deg = deg.clamp(min=1.0)

            def scatter_e(dh_edges):
                out = torch.zeros(B, N, e_dim, device=device)
                out.scatter_add_(1, idx_src_e, dh_edges)
                if self.edge_mode == "legacy_undirected":
                    out.scatter_add_(1, idx_dst_e, dh_edges)
                return out

        d2 = (xi - xj).pow(2).sum(-1, keepdim=True)      # (B, E, 1)
        deg_agg = deg.unsqueeze(-1) * self.agg_norm_factor

        # ── Initial edge encoding (raw coords -> non-equivariant) ──
        hi, hj = gather_h(h)
        hij = torch.cat([hi, hj], dim=-1) if self.concat_edges else hi + hj
        e = self.enc_module(torch.cat([hij, xi, xj, d2], dim=-1)) * ev_f

        h0 = h
        h_cur = h

        for i in range(self.n_layers):
            if self.independent_weights:
                h_mod = self.h_modules[i]
                e_mod = self.e_modules[i]
                a_mod = self.a_modules[i]
            else:
                h_mod = self.h_module
                e_mod = self.e_module
                a_mod = self.a_module

            hi, hj = gather_h(h_cur)
            if self.concat_edges:
                de_in = torch.cat([e, hi, hj, xi, xj, d2], dim=-1)
            else:
                de_in = torch.cat([e, hi + hj, xi, xj, d2], dim=-1)
            de = e_mod(de_in) * ev_f

            attn = torch.sigmoid(a_mod(de))
            dh_edges = de * attn * ev_f                    # (B, E, e_dim)
            dh_agg = scatter_e(dh_edges) * valid_f
            dh_agg = dh_agg / deg_agg

            dh = h_mod(torch.cat([h_cur, dh_agg], dim=-1)) * valid_f
            h_cur = h_cur + dh * valid_f
            e = de

        # Direct velocity prediction (breaks equivariance)
        vx = self.x_readout(h_cur) * valid_f
        vh = h_cur - h0
        return vx, vh


# ─── Flow Model (wraps EGNN with time conditioning) ─────────────────────

class FlowModel(nn.Module):
    """Equivariant flow model for molecular generation.

    Port of hifm/flow.py::Equivariant.
    """

    def __init__(
        self,
        h_dim: int = 10,
        t_dim: int = 50,
        e_dim: int = 64,
        hidden_dim: int = 128,
        n_layers: int = 6,
        independent_weights: bool = True,
        tanh_coords: bool = True,
        coords_range: float = 15.0,
        norm_constant: float = 1.0,
        agg_norm_factor: float = 1.0,
        concat_edges: bool = True,
        edge_cutoff: float = 0.0,
        non_equivariant: bool = False,
        edge_mode: str = "legacy_undirected",
    ):
        super().__init__()
        self.edge_mode = edge_mode_from_config({"edge_mode": edge_mode})
        self.h_dim = h_dim
        self.non_equivariant = non_equivariant
        total_h_dim = h_dim + t_dim

        self.time_embed = FourierTimeEmbedding(t_dim)
        module_cls = GNN if non_equivariant else EGNN
        self.egnn = module_cls(
            h_dim=total_h_dim,
            e_dim=e_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            independent_weights=independent_weights,
            tanh_coords=tanh_coords,
            coords_range=coords_range,
            norm_constant=norm_constant,
            agg_norm_factor=agg_norm_factor,
            concat_edges=concat_edges,
            edge_cutoff=edge_cutoff,
            edge_mode=self.edge_mode,
        )
        self.decoder = nn.Linear(total_h_dim, h_dim)

    @classmethod
    def from_config(cls, config):
        return cls(**architecture_from_config(config))

    def model_protocol(self):
        """Architecture provenance, not a claim about molecular quality."""
        return {
            "backbone": "GNN" if self.non_equivariant else "EGNN",
            "edge_mode": self.edge_mode,
            "concat_edges": self.egnn.concat_edges,
            "edge_cutoff": self.egnn.edge_cutoff,
            "architecture_protocol": ("geom_directed_v1" if self.edge_mode == "directed"
                                      else "geom_legacy_undirected_v1"),
            "legacy_atom_order_warning": self.edge_mode == "legacy_undirected"
                and (self.egnn.concat_edges or self.non_equivariant),
        }

    def report_model_protocol(self):
        protocol = self.model_protocol()
        print(f"  Model protocol: {protocol['architecture_protocol']} "
              f"(edge_mode={self.edge_mode})")
        if protocol["legacy_atom_order_warning"]:
            print("  WARNING: legacy atom-order-dependent architecture; loaded "
                  "faithfully, NOT converted to the directed architecture.")

    def forward(self, x, h, mask, t):
        """
        Args:
            x:    (B, N, 3)   positions at time t
            h:    (B, N, h_dim)  atom features at time t
            mask: (B, N)      0=valid, 1=padded
            t:    (B,)        flow time in [0, 1]

        Returns:
            vx: (B, N, 3)     predicted coordinate velocity
            vh: (B, N, h_dim)  predicted feature velocity
        """
        B, N, _ = x.shape
        valid = (mask == 0)
        valid_f = valid.unsqueeze(-1).float()

        # Time embedding broadcast to all nodes
        t_emb = self.time_embed(t)                    # (B, t_dim)
        t_emb = t_emb.unsqueeze(1).expand(B, N, -1)  # (B, N, t_dim)

        # Augmented node features
        h_aug = torch.cat([h, t_emb], dim=-1) * valid_f

        # EGNN forward
        vx, vh = self.egnn(x, h_aug, mask)

        # Decode features back to h_dim
        vh = self.decoder(vh)

        # Remove center-of-mass from coordinate velocity
        vx = remove_com(vx, valid)

        # Zero padded
        vh = vh * valid_f
        return vx, vh
