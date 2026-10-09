# Modified from the original HI-FM implementation (Apache-2.0); see equivariant/LICENSE.
import jax, jax.numpy as jnp, flax.nnx as nnx
from typing import Sequence, Callable, Tuple


class MLP(nnx.Module):

    def __init__(
        self, 
        *,
        in_dim: int, out_dim: int, hidden: Sequence[int], 
        activation: Callable[[jax.Array], jax.Array], 
        rngs: nnx.Rngs
    ):
        
        '''
        Args:
            in_dim: (int) number of input features
            out_dim: (int) number of output features
            hidden: (Sequence[int]) list of number of layer nodes
            activation: (Callable) activation function form nnx
            rngs: (nnx.Rngs) random number generation
        '''

        layers = [nnx.Linear(in_dim, hidden[0], rngs=rngs), activation]
        for i in range(len(hidden) - 1):
            layers += [nnx.Linear(hidden[i], hidden[i+1], rngs=rngs)]
            layers += [activation]
        layers += [nnx.Linear(hidden[-1], out_dim, rngs=rngs)]
        self.module = nnx.Sequential(*layers)

    def __call__(self, x: jax.Array) -> jax.Array:
        y = self.module(x)
        return y
    
class Fourier(nnx.Module):

    def __init__(self, *, dim: int):

        '''
        dim: (int) dimension of the embedding
        '''

        if dim % 2 != 0:
            raise ValueError("Dimension must be even.")
        half = dim // 2
        exp = jnp.arange(half) / jnp.maximum(half - 1, 1)
        max_freq = 10000.0
        self.freqs = 2 * jnp.pi * (max_freq ** (-exp))

    def __call__(self, t: jax.Array) -> jax.Array:
        '''
        Args:
            t: () time scalar

        Returns:
            fourier: (dim,) embedding of time 
        '''
        ang = t[..., None] * self.freqs
        sin, cos = jnp.sin(ang), jnp.cos(ang)
        fourier = jnp.concatenate([sin, cos], axis=-1)
        fourier = fourier.reshape(*t.shape[:-1], -1)
        return fourier

class EGNN(nnx.Module):

    def __init__(
        self,
        *,
        # Node coordinates
        x_hidden: Sequence[int], x_activation: Callable[[jax.Array], jax.Array],
        # Node features
        h_dim: int, h_hidden: Sequence[int], h_activation: Callable[[jax.Array], jax.Array],
        # Edge features
        e_dim: int, e_hidden: Sequence[int], e_activation: Callable[[jax.Array], jax.Array],
        # Edge attention
        a_hidden: Sequence[int], a_activation: Callable[[jax.Array], jax.Array],
        # Misc
        n_layers: int, rngs: nnx.Rngs,
        independent_weights: bool = False,
        # EDM-style coordinate stabilisation (Hoogeboom et al.)
        tanh_coords: bool = False,
        coords_range: float = 15.0,
        norm_constant: float = 0.0,
        agg_norm_factor: float = 1.0,
        # Ordered concatenation is permutation-equivariant only with directed
        # edges (or an explicitly symmetric edge function).
        concat_edges: bool = False,
        edge_mode: str = "legacy_undirected",
    ):
        '''
        Equivariant graph neural network (EGNN) module w/
        updated symmetric edge features.
        https://arxiv.org/abs/2410.09867

        Args:
            x_hidden (Sequence[int]): Hidden layer sizes for node coordinates
            x_activation (Callable): Activation function for node coordinates
            h_dim (int): Dimension of node features
            h_hidden (Sequence[int]): Hidden layer sizes for node features
            h_activation (Callable): Activation function for node features
            e_dim (int): Dimension of edge features
            e_hidden (Sequence[int]): Hidden layer sizes for edge features
            e_activation (Callable): Activation function for edge features
            a_hidden (Sequence[int]): Hidden layer sizes for edge attention
            a_activation (Callable): Activation function for edge attention
            n_layers (int): Number of EGNN layers
            rngs (nnx.Rngs): Random number generators for initialization
            independent_weights (bool): If True, each layer gets its own MLP
                weights (EDM-style). If False, weights are shared across layers
                via fori_loop (original HI-FM).
            tanh_coords (bool): If True, apply tanh to x_mod output and scale
                by coords_range (EDM-style bounding).
            coords_range (float): Max coord update range per layer.
                Only used when tanh_coords=True.  Official EDM QM9 uses 15.0.
            norm_constant (float): Added to distance norm when normalising
                displacement vectors (EDM uses 1.0).  0 = no normalisation.
            agg_norm_factor (float): Divide aggregated messages by this factor.
                Official EDM QM9 CLI default is 1.0 (class default 100 is NOT
                used for QM9).  1.0 = no extra normalisation.
            concat_edges (bool): If True, use concat(h_i, h_j) for edge input.
                If False, use h_i + h_j (original HI-FM).
            edge_mode (str): 'directed' computes both ordered messages and
                aggregates each at its source. 'legacy_undirected' preserves
                old checkpoint behavior, including its ordering defect when
                concat_edges=True. Never silently reinterpret old weights.
        '''
        # Hyperparameters
        self.n_layers = n_layers
        self.independent_weights = independent_weights
        self.concat_edges = concat_edges
        if edge_mode not in ("legacy_undirected", "directed"):
            raise ValueError(f"Unknown edge_mode: {edge_mode}")
        self.edge_mode = edge_mode

        # EDM stabilisation knobs
        self.tanh_coords = tanh_coords
        # Official EDM does NOT divide coords_range by n_layers;
        # each EquivariantBlock receives the full coords_range.
        self.coords_range = coords_range
        self.norm_constant = norm_constant
        self.agg_norm_factor = agg_norm_factor

        # Edge input dims depend on concat vs sum mode
        h_edge_dim = 2 * h_dim if concat_edges else h_dim  # concat(h_i,h_j) vs h_i+h_j
        e_in_dim = e_dim + h_edge_dim + 1           # edge MLP input

        if independent_weights:
            # Per-layer independent MLPs (EDM-style)
            # Use nnx.List so Flax registers them as data (pytree children)
            self.x_modules = nnx.List([MLP(in_dim=e_dim, out_dim=1, hidden=x_hidden,
                                  activation=x_activation, rngs=rngs) for _ in range(n_layers)])
            self.h_modules = nnx.List([MLP(in_dim=h_dim + e_dim, out_dim=h_dim, hidden=h_hidden,
                                  activation=h_activation, rngs=rngs) for _ in range(n_layers)])
            self.e_modules = nnx.List([MLP(in_dim=e_in_dim, out_dim=e_dim, hidden=e_hidden,
                                  activation=e_activation, rngs=rngs) for _ in range(n_layers)])
            self.a_modules = nnx.List([MLP(in_dim=e_dim, out_dim=1, hidden=a_hidden,
                                  activation=a_activation, rngs=rngs) for _ in range(n_layers)])
        else:
            # Shared weights across all layers (original HI-FM)
            self.x_module = MLP(
                in_dim=e_dim, out_dim=1, hidden=x_hidden, 
                activation=x_activation, rngs=rngs
            )
            self.h_module = MLP(
                in_dim=h_dim + e_dim, out_dim=h_dim, hidden=h_hidden,
                activation=h_activation, rngs=rngs
            )
            self.e_module = MLP(
                in_dim=e_in_dim, out_dim=e_dim, hidden=e_hidden,
                activation=e_activation, rngs=rngs
            )
            self.a_module = MLP(
                in_dim=e_dim, out_dim=1, hidden=a_hidden,
                activation=a_activation, rngs=rngs
            )
        enc_in_dim = h_edge_dim + 1   # initial edge encoding input
        self.enc_module = nnx.Linear(enc_in_dim, e_dim, rngs=rngs)

    def __call__(self, x: jax.Array, h: jax.Array, m: jax.Array):
        '''
        Args:
            x (jax.Array): (n, x_dim) node coordinates
            h (jax.Array): (n, h_dim) node features
            m (jax.Array): (n,) node mask
        '''

        # Graph connectivity
        n = x.shape[0]
        src, dst = jnp.tril_indices(n, -1)
        if self.edge_mode == "directed":
            src, dst = jnp.concatenate([src, dst]), jnp.concatenate([dst, src])
        valid = m[src] & m[dst]

        # Construct initial edge features
        if self.concat_edges:
            hij = jnp.concatenate([h[src], h[dst]], axis=-1)  # (n_tril, 2*h_dim)
        else:
            hij = h[src] + h[dst]                             # (n_tril, h_dim)
        d2ij = jnp.sum((x[src] - x[dst])**2, axis=-1, keepdims=True)
        e = jnp.concatenate([hij, d2ij], axis=-1)
        e = jnp.where(valid[:, None], self.enc_module(e), 0.0) # (n_tril, e_dim)

        # # EGNN layers
        # def body(_, carry):
        #     x, h, e = carry
        #     return self.layer(x, h, m, e, src, dst)
        # x, h, _ = jax.lax.fori_loop(0, self.n_layers, body, (x, h, e))
        # return x, h

        x0, h0 = x, h

        if self.independent_weights:
            # Unrolled loop with per-layer weights (EDM-style)
            x_cur, h_cur, e_cur = x, h, e
            for i in range(self.n_layers):
                dx, dh, e_cur = self.layer_i(
                    i, x_cur, h_cur, m, e_cur, src, dst)
                x_cur = jnp.where(m[:, None], x_cur + dx, x_cur)
                h_cur = jnp.where(m[:, None], h_cur + dh, h_cur)
            x_final, h_final = x_cur, h_cur
        else:
            # Shared-weight loop via fori_loop (original HI-FM)
            def body(_, carry):
                x_cur, h_cur, e_cur = carry
                dx, dh, e_next = self.layer(
                    x_cur, h_cur, m, e_cur, src, dst)
                x_new = jnp.where(m[:, None], x_cur + dx, x_cur)
                h_new = jnp.where(m[:, None], h_cur + dh, h_cur)
                return (x_new, h_new, e_next)

            x_final, h_final, _ = jax.lax.fori_loop(
                0, self.n_layers, body, (x, h, e))

        # Return cumulative updates as velocities
        vx = x_final - x0
        vh = h_final - h0
        return vx, vh

    def _layer_core(
        self,
        x_mod, h_mod, e_mod, a_mod,
        x: jax.Array, h: jax.Array, m: jax.Array,
        e: jax.Array, src: jax.Array, dst: jax.Array
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Shared implementation for one EGNN layer, parameterised by modules."""
        n = x.shape[0]
        valid = m[src] & m[dst]

        xi, xj = x[src], x[dst]
        hi, hj = h[src], h[dst]
        d2ij = jnp.sum((xi - xj)**2, axis=-1, keepdims=True)

        # Edge updates
        if self.concat_edges:
            de = jnp.concatenate([e, hi, hj, d2ij], axis=-1)  # (n_edges, e_dim+2*h_dim+1)
        else:
            de = jnp.concatenate([e, hi + hj, d2ij], axis=-1) # (n_edges, e_dim+h_dim+1)
        de = jnp.where(valid[:, None], e_mod(de), 0.0)

        # Degree
        one = valid.astype(x.dtype)
        deg = jnp.zeros((n,), dtype=x.dtype).at[src].add(one)
        if self.edge_mode == "legacy_undirected":
            deg = deg.at[dst].add(one)
        deg = jnp.maximum(deg, 1.0)

        # Node coordinate update (equivariant w.r.t x)
        coord_diff = xi - xj                                      # (n_edges, 3)
        if self.norm_constant > 0.0:
            dist = jnp.sqrt(d2ij + 1e-8)                           # (n_edges, 1)
            coord_diff = coord_diff / (dist + self.norm_constant)  # ~unit-length

        dx_scale = jnp.where(valid[:, None], x_mod(de), 0.0)      # (n_edges, 1)
        if self.tanh_coords:
            dx_scale = jnp.tanh(dx_scale) * self.coords_range

        dx = coord_diff * dx_scale
        if self.edge_mode == "directed":
            dx = jax.ops.segment_sum(dx, src, n)
        else:
            dx = jax.ops.segment_sum(
                jnp.concatenate([dx, -dx], axis=0),
                jnp.concatenate([src, dst], axis=0), n)
        dx = jnp.where(m[:, None], dx, 0.0)
        dx /= (deg[:, None] * self.agg_norm_factor)

        # Node feature update
        dh = de * nnx.sigmoid(a_mod(de))
        dh: jax.Array = jnp.where(valid[:, None], dh, 0.0)
        if self.edge_mode == "directed":
            dh = jax.ops.segment_sum(dh, src, n)
        else:
            dh = jax.ops.segment_sum(
                jnp.concatenate([dh, dh], axis=0),
                jnp.concatenate([src, dst], axis=0), n)
        dh = jnp.where(m[:, None], dh, 0.0)
        dh /= (deg[:, None] * self.agg_norm_factor)
        dh = jnp.concatenate([h, dh], axis=-1)
        dh = h_mod(dh) * m[:, None]

        return dx, dh, de

    def layer(
        self,
        x: jax.Array, h: jax.Array, m: jax.Array,
        e: jax.Array, src: jax.Array, dst: jax.Array
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Shared-weight layer (used by fori_loop path)."""
        return self._layer_core(
            self.x_module, self.h_module, self.e_module, self.a_module,
            x, h, m, e, src, dst)

    def layer_i(
        self,
        i: int,
        x: jax.Array, h: jax.Array, m: jax.Array,
        e: jax.Array, src: jax.Array, dst: jax.Array
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Independent-weight layer (used by unrolled loop path)."""
        return self._layer_core(
            self.x_modules[i], self.h_modules[i], self.e_modules[i], self.a_modules[i],
            x, h, m, e, src, dst)


class GNN(nnx.Module):
    """Standard (non-equivariant) message-passing GNN.

    Drop-in replacement for ``EGNN`` with an identical constructor signature and
    ``__call__(x, h, m) -> (vx, vh)`` interface, used as an architecture ablation.

    Unlike ``EGNN`` it does NOT use the equivariant coordinate update
    ``dx = (x_i - x_j) * scalar``. Instead, raw coordinates ``x_i``/``x_j`` are fed
    into the edge MLP as ordinary input features, and the 3D velocity is predicted
    directly by an MLP on the final node features. This breaks rotation
    equivariance, so any symmetry observed in the vector-field Jacobian must come
    from the training objective rather than from the architecture.

    Coordinate-stabilisation kwargs (``tanh_coords``, ``coords_range``,
    ``norm_constant``) are accepted for signature compatibility but unused.
    """

    def __init__(
        self,
        *,
        # Node coordinates (repurposed: x_hidden/x_activation size the velocity readout MLP)
        x_hidden: Sequence[int], x_activation: Callable[[jax.Array], jax.Array],
        # Node features
        h_dim: int, h_hidden: Sequence[int], h_activation: Callable[[jax.Array], jax.Array],
        # Edge features
        e_dim: int, e_hidden: Sequence[int], e_activation: Callable[[jax.Array], jax.Array],
        # Edge attention
        a_hidden: Sequence[int], a_activation: Callable[[jax.Array], jax.Array],
        # Misc
        n_layers: int, rngs: nnx.Rngs,
        independent_weights: bool = False,
        # Accepted for signature compat with EGNN (unused)
        tanh_coords: bool = False,
        coords_range: float = 15.0,
        norm_constant: float = 0.0,
        agg_norm_factor: float = 1.0,
        concat_edges: bool = False,
        # Coordinate dimensionality (3D molecules)
        x_coord_dim: int = 3,
    ):
        # Hyperparameters
        self.n_layers = n_layers
        self.independent_weights = independent_weights
        self.concat_edges = concat_edges
        self.agg_norm_factor = agg_norm_factor
        self.x_coord_dim = x_coord_dim

        # Edge input dims: concat(h_i,h_j) vs h_i+h_j, plus raw coords x_i, x_j and d2
        h_edge_dim = 2 * h_dim if concat_edges else h_dim
        e_in_dim = e_dim + h_edge_dim + 2 * x_coord_dim + 1

        if independent_weights:
            self.h_modules = nnx.List([MLP(in_dim=h_dim + e_dim, out_dim=h_dim, hidden=h_hidden,
                                  activation=h_activation, rngs=rngs) for _ in range(n_layers)])
            self.e_modules = nnx.List([MLP(in_dim=e_in_dim, out_dim=e_dim, hidden=e_hidden,
                                  activation=e_activation, rngs=rngs) for _ in range(n_layers)])
            self.a_modules = nnx.List([MLP(in_dim=e_dim, out_dim=1, hidden=a_hidden,
                                  activation=a_activation, rngs=rngs) for _ in range(n_layers)])
        else:
            self.h_module = MLP(
                in_dim=h_dim + e_dim, out_dim=h_dim, hidden=h_hidden,
                activation=h_activation, rngs=rngs
            )
            self.e_module = MLP(
                in_dim=e_in_dim, out_dim=e_dim, hidden=e_hidden,
                activation=e_activation, rngs=rngs
            )
            self.a_module = MLP(
                in_dim=e_dim, out_dim=1, hidden=a_hidden,
                activation=a_activation, rngs=rngs
            )

        # Initial edge encoder: concat(h_i,h_j), raw coords x_i, x_j, and d2
        enc_in_dim = h_edge_dim + 2 * x_coord_dim + 1
        self.enc_module = nnx.Linear(enc_in_dim, e_dim, rngs=rngs)

        # Direct (non-equivariant) velocity readout from final node features
        self.x_readout = MLP(
            in_dim=h_dim, out_dim=x_coord_dim, hidden=x_hidden,
            activation=x_activation, rngs=rngs
        )

    def __call__(self, x: jax.Array, h: jax.Array, m: jax.Array):
        '''
        Args:
            x (jax.Array): (n, x_coord_dim) node coordinates (used as input features only)
            h (jax.Array): (n, h_dim) node features
            m (jax.Array): (n,) node mask
        '''
        # Graph connectivity
        n = x.shape[0]
        src, dst = jnp.tril_indices(n, -1)
        valid = m[src] & m[dst]

        # Construct initial edge features (with raw coordinates -> non-equivariant)
        if self.concat_edges:
            hij = jnp.concatenate([h[src], h[dst]], axis=-1)  # (n_tril, 2*h_dim)
        else:
            hij = h[src] + h[dst]                             # (n_tril, h_dim)
        d2ij = jnp.sum((x[src] - x[dst])**2, axis=-1, keepdims=True)
        e = jnp.concatenate([hij, x[src], x[dst], d2ij], axis=-1)
        e = jnp.where(valid[:, None], self.enc_module(e), 0.0)  # (n_tril, e_dim)

        h0 = h

        if self.independent_weights:
            h_cur, e_cur = h, e
            for i in range(self.n_layers):
                dh, e_cur = self.layer_i(i, x, h_cur, m, e_cur, src, dst)
                h_cur = jnp.where(m[:, None], h_cur + dh, h_cur)
            h_final = h_cur
        else:
            def body(_, carry):
                h_cur, e_cur = carry
                dh, e_next = self.layer(x, h_cur, m, e_cur, src, dst)
                h_new = jnp.where(m[:, None], h_cur + dh, h_cur)
                return (h_new, e_next)

            h_final, _ = jax.lax.fori_loop(
                0, self.n_layers, body, (h, e))

        # Direct velocity prediction (breaks equivariance)
        vx = self.x_readout(h_final)
        vx = jnp.where(m[:, None], vx, jnp.zeros_like(vx))
        vh = h_final - h0
        return vx, vh

    def _layer_core(
        self,
        h_mod, e_mod, a_mod,
        x: jax.Array, h: jax.Array, m: jax.Array,
        e: jax.Array, src: jax.Array, dst: jax.Array
    ) -> Tuple[jax.Array, jax.Array]:
        """Shared implementation for one GNN layer, parameterised by modules."""
        n = x.shape[0]
        valid = m[src] & m[dst]

        xi, xj = x[src], x[dst]
        hi, hj = h[src], h[dst]
        d2ij = jnp.sum((xi - xj)**2, axis=-1, keepdims=True)

        # Edge updates (raw coords as features -> non-equivariant)
        if self.concat_edges:
            de = jnp.concatenate([e, hi, hj, xi, xj, d2ij], axis=-1)
        else:
            de = jnp.concatenate([e, hi + hj, xi, xj, d2ij], axis=-1)
        de = jnp.where(valid[:, None], e_mod(de), 0.0)

        # Degree
        one = valid.astype(x.dtype)
        deg = jnp.zeros((n,), dtype=x.dtype).at[src].add(one).at[dst].add(one)
        deg = jnp.maximum(deg, 1.0)

        # Node feature update (invariant aggregation over edges)
        dh = de * nnx.sigmoid(a_mod(de))
        dh = jnp.where(valid[:, None], dh, 0.0)
        dh = jax.ops.segment_sum(
            jnp.concatenate([dh, dh], axis=0),
            jnp.concatenate([src, dst], axis=0),
            n
        )
        dh = jnp.where(m[:, None], dh, 0.0)
        dh /= (deg[:, None] * self.agg_norm_factor)
        dh = jnp.concatenate([h, dh], axis=-1)
        dh = h_mod(dh) * m[:, None]

        return dh, de

    def layer(
        self,
        x: jax.Array, h: jax.Array, m: jax.Array,
        e: jax.Array, src: jax.Array, dst: jax.Array
    ) -> Tuple[jax.Array, jax.Array]:
        """Shared-weight layer (used by fori_loop path)."""
        return self._layer_core(
            self.h_module, self.e_module, self.a_module,
            x, h, m, e, src, dst)

    def layer_i(
        self,
        i: int,
        x: jax.Array, h: jax.Array, m: jax.Array,
        e: jax.Array, src: jax.Array, dst: jax.Array
    ) -> Tuple[jax.Array, jax.Array]:
        """Independent-weight layer (used by unrolled loop path)."""
        return self._layer_core(
            self.h_modules[i], self.e_modules[i], self.a_modules[i],
            x, h, m, e, src, dst)
