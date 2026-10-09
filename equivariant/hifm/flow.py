# Modified from the original HI-FM implementation (Apache-2.0); see equivariant/LICENSE.
import jax, jax.numpy as jnp, flax.nnx as nnx
from jax.experimental.ode import odeint
from abc import ABC, abstractmethod
from typing import Tuple, Callable, Sequence, Optional
from .modules import Fourier, EGNN, GNN, MLP
from functools import partial
import orbax.checkpoint as ocp
import os
import shutil
import numpy as _np

# Checkpoint managers are cached per directory rather than stored on the Flow:
# an nnx.Module tracks its attributes, and a CheckpointManager is not a pytree.
_CKPT_MANAGERS = {}


def _euler_integrate(dyn, y0, ts):
    """Fixed-step forward Euler over `ts`, returning a value at every t.

    SemlaFlow integrates with 100 fixed steps and FlowMol with 250; every method
    in this literature reports an explicit step count. `odeint` is adaptive
    RK45 at rtol=atol=1.4e-8, so its cost -- and its number of function
    evaluations -- depends on how stiff the field is. HI-FM paths are stiffer
    than OT near t=1, so the arms would not be NFE-matched. Fixed Euler makes
    the comparison exact and is what the paper describes.
    """
    def step(y, t_dt):
        t, dt = t_dt
        y_next = y + dt * dyn(y, t)
        return y_next, y_next

    # Scan over (t_k, dt_k) pairs: y_{k+1} = y_k + dt_k * dyn(y_k, t_k).
    # ts[:-1] are the left endpoints, so the last carry is y at ts[-1].
    _, ys = jax.lax.scan(step, y0, (ts[:-1], jnp.diff(ts)))
    # Prepend y0 so the result has one entry per t, matching odeint's contract.
    return jnp.concatenate([y0[None, ...], ys], axis=0)


class Flow(nnx.Module):

    def __init__(self, x_dim: int, h_dim: int, dir: str):
        '''
        Args:
            x_dim: the dimension of the atom positions
            h_dim: the number of atom types
            dir: the directory where to save checkpoints and metrics 
        '''
        self.x_dim = x_dim
        self.h_dim = h_dim
        self.dir = dir
        # Optional generation-time source covariance / conditioning; unused by
        # the training and evaluation scripts (None keeps the isotropic source).
        self._avg_noise_chol = None    # (n_max, D, D) stacked Cholesky or None
        self._avg_eigvals = None       # (n_max, D) array or None

    @abstractmethod
    def vector_field(self, x: jax.Array, z: jax.Array, m: jax.Array, t: jax.Array,
                     eigvals: Optional[jax.Array] = None) -> Tuple[jax.Array, jax.Array]:
        '''
        Args:
            x: (n_max, d) positions
            z: (n_max, k) spherical projections of one-hot encodings
            m: (n_max,) mask
            t: () time
            eigvals: (D,) Hessian eigenvalues for conditioning (optional)

        Returns:
            vxt: (n_max, d) Euclidian velocities
            vzt: (n_max, k) Spherical velocities
        '''

    @partial(nnx.jit, static_argnames=('n_times', 'trajectory', 'solver'))
    def __call__(
        self,
        m_batch: jax.Array,
        key: jax.Array,
        n_times: int,
        trajectory: bool,
        solver: str = "euler",
    ) -> Tuple[jax.Array, jax.Array]:
        '''
        Args:
            m_batch: (n_samples, n_max) batch of masks
            key: PRNGKey
            n_times: number of grid points / outputs. With solver='euler' the
                vector field is evaluated n_times - 1 times.
            trajectory: whether or not to return whole trajectory
            solver: 'euler' (default) integrates with fixed steps, so every arm
                uses exactly the same NFE and the reported step count is true.
                'adaptive' uses jax.experimental.ode.odeint (RK45,
                rtol=atol=1.4e-8): far more accurate, far slower, and its NFE
                depends on how stiff the field is -- HI-FM paths are stiffer
                than OT near t=1, so the arms would NOT be compute-matched.
                Numbers from the two solvers are not comparable; do not mix
                them in one table.

        Returns:
            if trajectory:
                x: (n_samples, n_times, n_max, 3) positions
                h: (n_samples, n_times, n_max, k) one-hot encodings
            else:
                x: (n_samples, n_max, 3) positions
                h: (n_samples, n_max, k) one-hot encodings
        '''

        # Capture generation-time extras
        _avg_noise_chol = self._avg_noise_chol   # (n_max, D, D) or None
        _avg_eigvals = self._avg_eigvals           # (n_max, D) or None

        # Single sample
        def f(m: jax.Array, key: jax.Array) -> Tuple[jax.Array, jax.Array]:

            # Keys
            n = m.shape[0]
            kx, kh = jax.random.split(key)
            
            # Initial euclidian positions
            x = jax.random.normal(kx, (n, self.x_dim))
            x = jnp.where(m[:, None], x, jnp.zeros_like(x))
            x -= x.sum(axis=0) / jnp.maximum(1.0, m.sum())
            x: jax.Array = jnp.where(m[:, None], x, jnp.zeros_like(x))

            # Optional shaped-noise Cholesky at generation time
            if _avg_noise_chol is not None:
                n_atoms = jnp.sum(m).astype(jnp.int32)
                D = n * self.x_dim
                x_flat = x.reshape(-1)[:D]
                L = _avg_noise_chol[n_atoms - 1]     # (D, D) Cholesky factor
                x_flat = L @ x_flat
                x = x_flat.reshape(n, self.x_dim)
                x = jnp.where(m[:, None], x, jnp.zeros_like(x))
                x -= x.sum(axis=0) / jnp.maximum(1.0, m.sum())
                x = jnp.where(m[:, None], x, jnp.zeros_like(x))

            # Initial spherical positions
            h = jax.random.dirichlet(kh, jnp.ones(self.h_dim), (n,))
            z = jnp.sqrt(h)
            z_norm = jnp.linalg.norm(z, axis=1, keepdims=True)
            z = z / jnp.where(m[:, None], z_norm, 1.0)
            z: jax.Array = jnp.where(m[:, None], z, jnp.zeros_like(z))

            # Optional average eigvals for conditioning (cond_dim > 0)
            cond_eigvals = None
            if _avg_eigvals is not None:
                n_atoms = jnp.sum(m).astype(jnp.int32)
                cond_eigvals = _avg_eigvals[n_atoms - 1]  # (D,)

            # Dynamics
            def f(y: jax.Array, t: jax.Array) -> jax.Array:
                y = y.reshape(n, -1)
                x, z = y[:, :self.x_dim], y[:, self.x_dim:]
                vx, vz = self.vector_field(x, z, m, t, eigvals=cond_eigvals)
                vy = jnp.concatenate([vx, vz], axis=1)
                return vy.reshape(-1)
            
            y0 = jnp.concatenate([x, z], axis=1).reshape(-1)
            ts = jnp.linspace(0.0, 1.0, n_times)
            if solver == "euler":
                yt = _euler_integrate(f, y0, ts)
            elif solver == "adaptive":
                yt = odeint(f, y0, ts)
            else:
                raise ValueError("solver must be 'euler' or 'adaptive', got %r"
                                 % (solver,))
            yt = yt.reshape(n_times, n, -1)
            xt = yt[:, :, :self.x_dim]
            zt = yt[:, :, self.x_dim:]
            ht = jnp.square(zt)
            if trajectory:
                return xt, ht
            else:
                return xt[-1], ht[-1]
        
        # Multiple samples
        keys = jax.random.split(key, m_batch.shape[0])
        xts, hts = jax.vmap(f, in_axes=(0, 0))(m_batch, keys)
        return xts, hts

    # ── Generate *with* NFE counting ──────────────────────────────
    def generate_with_nfe(
        self,
        m_batch: jax.Array,
        key: jax.Array,
        n_times: int,
    ) -> Tuple[jax.Array, jax.Array, int]:
        """Same as ``__call__`` with ``trajectory=False`` but also returns
        the number of vector-field evaluations (NFE).

        Because ``jax.experimental.ode.odeint`` is a *compiled* adaptive
        solver we cannot easily mutate a Python counter inside the traced
        function.  Instead we use a lightweight ``jax.debug.callback`` to
        increment a mutable Python list – this works under ``jit`` as a
        side-effect that does **not** affect numerical results.

        Returns:
            x, h, nfe  –  positions, one-hot types, NFE (int).
        """
        _nfe_counter: list[int] = [0]

        def _counted_vf(x, z, m, t, eigvals=None):
            """Call the real vector field and bump the counter."""
            def _bump():
                _nfe_counter[0] += 1
            jax.debug.callback(_bump)
            return self.vector_field(x, z, m, t, eigvals=eigvals)

        _avg_noise_chol = self._avg_noise_chol
        _avg_eigvals = self._avg_eigvals

        def _single(m, key):
            n = m.shape[0]
            kx, kh = jax.random.split(key)
            x = jax.random.normal(kx, (n, self.x_dim))
            x = jnp.where(m[:, None], x, 0.0)
            x -= x.sum(0) / jnp.maximum(1.0, m.sum())
            x = jnp.where(m[:, None], x, 0.0)

            # Optional shaped-noise Cholesky
            if _avg_noise_chol is not None:
                n_atoms = jnp.sum(m).astype(jnp.int32)
                D = n * self.x_dim
                x_flat = x.reshape(-1)[:D]
                L = _avg_noise_chol[n_atoms - 1]
                x_flat = L @ x_flat
                x = x_flat.reshape(n, self.x_dim)
                x = jnp.where(m[:, None], x, 0.0)
                x -= x.sum(0) / jnp.maximum(1.0, m.sum())
                x = jnp.where(m[:, None], x, 0.0)

            h = jax.random.dirichlet(kh, jnp.ones(self.h_dim), (n,))
            z = jnp.sqrt(h)
            z_norm = jnp.linalg.norm(z, axis=1, keepdims=True)
            z = z / jnp.where(m[:, None], z_norm, 1.0)
            z = jnp.where(m[:, None], z, 0.0)

            # Optional conditioning eigvals
            cond_eigvals = None
            if _avg_eigvals is not None:
                n_atoms = jnp.sum(m).astype(jnp.int32)
                cond_eigvals = _avg_eigvals[n_atoms - 1]

            def f(y, t):
                y = y.reshape(n, -1)
                x, z = y[:, :self.x_dim], y[:, self.x_dim:]
                vx, vz = _counted_vf(x, z, m, t, eigvals=cond_eigvals)
                return jnp.concatenate([vx, vz], axis=1).reshape(-1)

            y0 = jnp.concatenate([x, z], axis=1).reshape(-1)
            yt = odeint(f, y0, jnp.linspace(0.0, 1.0, n_times))
            yt = yt.reshape(n_times, n, -1)
            return yt[-1, :, :self.x_dim], jnp.square(yt[-1, :, self.x_dim:])

        keys = jax.random.split(key, m_batch.shape[0])
        xs, hs = jax.vmap(_single)(m_batch, keys)
        # Force computation so callbacks fire
        xs.block_until_ready()
        nfe = _nfe_counter[0]
        return xs, hs, nfe

    def save(self, i: int, every: int, keep: int, force: bool = False):
        """Checkpoint epoch `i`, cheaply on the epochs that do not save.

        The manager is built once per directory, non-saving epochs return
        before any work happens, and the blocking wait is in finalize().
        """
        if not force and every > 0 and (i % every) != 0:
            return
        dir = os.path.join(self.dir, 'checkpoints')
        mgr = _CKPT_MANAGERS.get(dir)
        if mgr is None:
            os.makedirs(dir, exist_ok=True)
            # `save` already enforces the requested cadence before reaching
            # the manager.  Keep Orbax's own interval at one so a later
            # force-save of the final, off-cadence epoch is not rejected by
            # options cached when the manager was first constructed.
            mgr = ocp.CheckpointManager(dir, options=ocp.CheckpointManagerOptions(
                save_interval_steps=1, max_to_keep=keep))
            _CKPT_MANAGERS[dir] = mgr
        _, graphstate = nnx.split(self)
        saved = mgr.save(
            i, args=ocp.args.StandardSave(graphstate), force=force)
        if force and not saved:
            raise RuntimeError(f"Orbax rejected forced checkpoint step {i}")

    def finalize(self):
        """Block until every queued checkpoint write has landed."""
        mgr = _CKPT_MANAGERS.get(os.path.join(self.dir, 'checkpoints'))
        if mgr is not None:
            mgr.wait_until_finished()

    def load(self, i: int) -> nnx.Module:
        dir = os.path.join(self.dir, 'checkpoints')
        manager = ocp.CheckpointManager(dir)
        graphdef, graphstate = nnx.split(self)
        graphstate = manager.restore(
            manager.latest_step() if i == -1 else i,
            args=ocp.args.StandardRestore(graphstate)
        )
        return nnx.merge(graphdef, graphstate)
    
    def clear(self):
        shutil.rmtree(self.dir, ignore_errors=True)
        

class Equivariant(Flow):

    def __init__(
        self,
        *,
        x_dim: int, x_hidden: Sequence[int], x_activation: Callable,
        h_dim: int, h_hidden: Sequence[int], h_activation: Callable,
        e_dim: int, e_hidden: Sequence[int], e_activation: Callable,
        a_hidden: Sequence[int], a_activation: Callable,
        t_dim: int,
        n_layers: int,
        rngs: nnx.Rngs,
        dir: str,
        cond_dim: int = 0,
        eigval_input_dim: int = 87,
        independent_weights: bool = False,
        # EDM-style coordinate stabilisation
        tanh_coords: bool = False,
        coords_range: float = 15.0,
        norm_constant: float = 0.0,
        agg_norm_factor: float = 1.0,
        # Versioned edge construction; old configurations stay unchanged.
        concat_edges: bool = False,
        edge_mode: str = "legacy_undirected",
        # Architecture ablation: use a standard non-equivariant GNN instead of EGNN
        non_equivariant: bool = False,
    ):
        super().__init__(x_dim, h_dim, dir)
        self.cond_dim = cond_dim
        total_h_dim = h_dim + t_dim + cond_dim
        if non_equivariant and edge_mode != "legacy_undirected":
            raise ValueError("directed edge_mode is only implemented for EGNN")
        module_cls = GNN if non_equivariant else EGNN
        self.egnn_module = module_cls(
            x_hidden=x_hidden, x_activation=x_activation,
            h_dim=total_h_dim, h_hidden=h_hidden, h_activation=h_activation,
            e_dim=e_dim, e_hidden=e_hidden, e_activation=e_activation,
            a_hidden=a_hidden, a_activation=a_activation,
            n_layers=n_layers, rngs=rngs,
            independent_weights=independent_weights,
            tanh_coords=tanh_coords,
            coords_range=coords_range,
            norm_constant=norm_constant,
            agg_norm_factor=agg_norm_factor,
            concat_edges=concat_edges,
            **({"edge_mode": edge_mode} if not non_equivariant else {}),
        )
        self.t_module = Fourier(dim=t_dim)
        self.dec_module = nnx.Linear(total_h_dim, h_dim, rngs=rngs)
        self.x_dim = x_dim
        # Optional Hessian eigenvalue conditioning MLP (cond_dim > 0)
        if cond_dim > 0:
            self.eigval_mlp = MLP(
                in_dim=eigval_input_dim, out_dim=cond_dim,
                hidden=[64], activation=nnx.silu, rngs=rngs,
            )

    def vector_field(
        self, 
        x: jax.Array, 
        z: jax.Array,
        m: jax.Array, 
        t: jax.Array,
        eigvals: Optional[jax.Array] = None,
    ) -> Tuple[jax.Array, jax.Array]:

        # Euclidian and spherical
        n = x.shape[0]
        t_vec = self.t_module(t)
        t_emb = jnp.broadcast_to(t_vec, (n, t_vec.shape[-1]))

        # Optional Hessian eigenvalue conditioning
        if self.cond_dim > 0 and eigvals is not None:
            c_vec = self.eigval_mlp(eigvals)                       # (cond_dim,)
            c_emb = jnp.broadcast_to(c_vec, (n, self.cond_dim))    # (n, cond_dim)
            h_aug = jnp.concatenate([z, t_emb, c_emb], axis=-1)    # (n, h+t+c)
        else:
            h_aug = jnp.concatenate([z, t_emb], axis=-1)           # (n, h+t)
            if self.cond_dim > 0:
                # Pad with zeros when eigvals not available (unconditional)
                zeros_c = jnp.zeros((n, self.cond_dim))
                h_aug = jnp.concatenate([h_aug, zeros_c], axis=-1)

        h_aug = jnp.where(m[:, None], h_aug, jnp.zeros_like(h_aug))
        vx, vh = self.egnn_module(x, h_aug, m)
        vh = self.dec_module(vh)

        # Center euclidian
        vx = jnp.where(m[:, None], vx, jnp.zeros_like(vx))
        vx -= vx.sum(axis=0) / jnp.maximum(1.0, m.sum())
        vx = jnp.where(m[:, None], vx, jnp.zeros_like(vx))

        # Project spherical
        vh = vh - (z * vh).sum(axis=-1, keepdims=True) * z
        vh = jnp.where(m[:, None], vh, jnp.zeros_like(vh))
        return vx, vh
    
    def is_symmetric(self, key: jax.Array):

        # Keys and random mask
        n = 30
        kx, kh, km, kxyz, ktheta, kt = jax.random.split(key, 6)
        m = jax.random.bernoulli(km, 0.5, (n,))
        t = jax.random.uniform(kt)

        # Random Euclidian point
        x = jax.random.normal(kx, (n, self.x_dim))
        x = jnp.where(m[:, None], x, jnp.zeros_like(x))
        x -= x.sum(axis=0) / jnp.maximum(1.0, m.sum())
        x: jax.Array = jnp.where(m[:, None], x, jnp.zeros_like(x))

        # Random spherical point
        z = jnp.sqrt(jax.random.dirichlet(kh, jnp.ones(self.h_dim), (n,)))
        z_norm = jnp.linalg.norm(z, axis=1)[:, None]
        z = z / jnp.where(m[:, None], z_norm, 1.0)
        z: jax.Array = jnp.where(m[:, None], z, jnp.zeros_like(z))

        # Random rotation matrix
        xyz = jax.random.normal(kxyz, (3,))
        xyz /= jnp.linalg.norm(xyz)
        a, b, c = xyz
        K = jnp.array([
            [0, -c, b],
            [c, 0, -a],
            [-b, a, 0]
        ])
        I = jnp.eye(3)
        theta = jax.random.uniform(ktheta, maxval=2*jnp.pi)
        R = I + jnp.sin(theta) * K + (1 - jnp.cos(theta)) * (K @ K)

        # Transformed Euclidian
        xt = x @ R.T
        xt: jax.Array = jnp.where(m[:, None], xt, jnp.zeros_like(xt))

        # Vectors
        vx, vz = self.vector_field(x, z, m, t)
        vxt, vzt = self.vector_field(xt, z, m, t)
        vxtt = vx @ R.T
        
        # Equivariance
        equivariant = jnp.allclose(vxt, vxtt)
        invariant = jnp.allclose(vz, vzt)
        print(f'Equivariant vx w.r.t x: {equivariant}')
        print(f'Invariant vh w.r.t x: {invariant}')
