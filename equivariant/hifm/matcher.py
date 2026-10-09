# Modified from the original HI-FM implementation (Apache-2.0); see equivariant/LICENSE.
import jax, jax.numpy as jnp, flax.nnx as nnx
from abc import ABC, abstractmethod
from typing import Tuple, Callable, Sequence, Dict, List
from .modules import Fourier, EGNN
from functools import partial
from .flow import Flow
import optax
from tqdm import tqdm
from .data import DataLoader
from .ema import assert_independent_parameters
from torch.utils.tensorboard import SummaryWriter
import os
import csv
import time as _time
import warnings
import math

from .hessian_path import (
    rescale_eigenvalues as hessian_rescale,
    hyperbolize_eigenvalues as hessian_hyperbolize,
    hessian_interpolant,
)

class Matcher(ABC, nnx.Module):

    def __init__(
        self,
        eps: float,
        # Deterministic HI-FM (gamma=0 limit) knobs
        use_hifm: bool = False,
        cond_number: float = 2.0,
        natural_c: bool = False,
        kappa: float = 1.0,
        hyperbolize: bool = True,
        gamma: float = 0.0,
        log_rescale: bool = False,
        # Flow-side homotopy: mix the OT and HI-FM conditional targets
        flow_homotopy: bool = False,
        flow_homotopy_epochs: int = 1500,
        flow_homotopy_mode: str = "epoch_times_t",
        # False omits the (da/dt)(x_hifm - x_linear) term, so v_t != dx_t/dt.
        # Ablation only; True is correct.
        flow_homotopy_vel_fix: bool = True,
        flow_homotopy_cap: float = 1.0,
    ):
        self.eps = eps

        # HI-FM config
        self.use_hifm = use_hifm
        # natural_c=True -> sentinel 0.0 tells rescale_eigenvalues to skip Algorithm 1
        self.cond_number = 0.0 if natural_c else cond_number
        self.natural_c = natural_c
        self.kappa = kappa
        self.hyperbolize = hyperbolize
        if gamma != 0.0:
            raise ValueError(
                "Matcher implements deterministic_hifm_gamma0 only; "
                "nonzero covariance requires a different conditional path")
        self.gamma = 0.0
        self.log_rescale = log_rescale

        # Flow-side homotopy
        self.flow_homotopy = flow_homotopy
        self.flow_homotopy_epochs = flow_homotopy_epochs
        self.flow_homotopy_mode = flow_homotopy_mode
        self.flow_homotopy_vel_fix = flow_homotopy_vel_fix
        self.flow_homotopy_cap = flow_homotopy_cap
        self._flow_homotopy_s = 0.0

        self._total_epochs = 0         # set at start of __call__
        self.data_sharding = None      # set externally for multi-GPU

    def __call__(
        self, 
        flow: Flow,
        dataloader: DataLoader, 
        epochs: int, 
        tx: optax.GradientTransformation, 
        key: jax.Array,
        every: int,
        keep: int,
        ema_flow: Flow | None = None,
        ema_decay: float = 0.0,
        start_epoch: int = 0,
        save_steps: Sequence[int] = (),
        expected_batches: int | None = None,
    ):
        
        '''
        Args:
            flow (Flow): Flow
            dataloader (DataLoader): dataloader
            epochs (int): Number of epochs
            tx: Optax algorithm
            key (jax.Array): Random key
            every: how often to save the flow
            keep: how many checkpoints to keep
            ema_flow: optional independent model holding averaged parameters
            ema_decay: per-update exponential moving-average decay
            start_epoch: first absolute, zero-based epoch (weights continuation)
            save_steps: additional absolute checkpoint indices to force-save
            expected_batches: continuation guard against dropped batches/nonfinite loss

        Return:
            metrics (dict): dictionary of training metrics

        There is deliberately NO in-training evaluation, so training never
        consults the validation or test split. Checkpoints are written every
        `every` epochs; score them offline with
        `scripts/evaluate_qm9.py --checkpoint-step N --ref-split val`, which
        gives the full metric set against the held-out validation split and
        leaves test untouched until the final numbers.
        '''
        
        if not 0 <= start_epoch < epochs:
            raise ValueError("Require 0 <= start_epoch < epochs")
        save_steps = frozenset(save_steps)
        if any(s < start_epoch or s >= epochs for s in save_steps):
            raise ValueError("Extra checkpoint steps must lie in the training interval")
        # Optimizer and metrics. Existing checkpoints do not contain this state.
        if ema_flow is not None:
            assert_independent_parameters(flow, ema_flow)
        optimizer = nnx.ModelAndOptimizer(flow, tx)
        metrics = None
        self._total_epochs = epochs

        # ── Loss-curve CSV (one row per epoch) ──
        _csv_path = os.path.join(flow.dir, 'loss_curve.csv')
        _csv_file = open(_csv_path, 'w', newline='')
        _csv_writer = csv.writer(_csv_file)
        _csv_header_written = False
        _t0 = _time.time()

        # Epoch loop
        with _csv_file, SummaryWriter(log_dir=os.path.join(flow.dir, 'runs')) as writer:
            for i in (pb := tqdm(range(start_epoch, epochs))):

                # Flow-side homotopy schedule: s ramps 0 -> 1
                if self.flow_homotopy:
                    n_fh = 20
                    fh_phase = min(int(i / max(self.flow_homotopy_epochs, 1) * n_fh), n_fh)
                    self._flow_homotopy_s = round(fh_phase / n_fh * self.flow_homotopy_cap, 4)

                # Batch loop
                n, epoch_metrics = 0, dict()
                for (x_batch, h_batch, eigval_batch, eigvec_batch, m_batch) in dataloader:
                    # Multi-GPU: skip incomplete batches (not divisible by n_devices)
                    if self.data_sharding is not None:
                        n_devices = len(self.data_sharding.mesh.devices.flat)
                        if x_batch.shape[0] % n_devices != 0:
                            continue
                        x_batch = jax.device_put(x_batch, self.data_sharding)
                        h_batch = jax.device_put(h_batch, self.data_sharding)
                        eigval_batch = jax.device_put(eigval_batch, self.data_sharding)
                        eigvec_batch = jax.device_put(eigvec_batch, self.data_sharding)
                        m_batch = jax.device_put(m_batch, self.data_sharding)
                    key, trainkey = jax.random.split(key)
                    if ema_flow is None:
                        batch_metrics = self.step(
                            flow, optimizer,
                            x_batch, h_batch,
                            eigval_batch, eigvec_batch,
                            m_batch,
                            trainkey
                        )
                    else:
                        batch_metrics = self.step_with_ema(
                            flow, optimizer, ema_flow, ema_decay,
                            x_batch, h_batch,
                            eigval_batch, eigvec_batch,
                            m_batch,
                            trainkey
                        )
                    # Accumulate ON DEVICE. Calling .item() here would force a
                    # device->host sync per metric per batch, blocking JAX's
                    # async dispatch. One conversion per epoch is enough.
                    if n == 0:
                        epoch_metrics = dict(batch_metrics)
                    else:
                        epoch_metrics = {
                            k: epoch_metrics[k] + batch_metrics[k]
                            for k in epoch_metrics.keys()
                        }
                    n += 1

                # Fail fast if all batches were skipped (batch_size not divisible by n_devices)
                if n == 0:
                    n_dev = len(self.data_sharding.mesh.devices.flat) if self.data_sharding is not None else 1
                    raise RuntimeError(
                        f"Epoch {i}: ALL batches skipped! "
                        f"batch_size={dataloader.batch_size} is not divisible by "
                        f"n_devices={n_dev}. Use a batch_size divisible by {n_dev}."
                    )

                # Record epochs (single device->host transfer, right here)
                epoch_metrics = {k: float(epoch_metrics[k]) / n
                                 for k in epoch_metrics.keys()}
                if expected_batches is not None:
                    if n != expected_batches:
                        raise RuntimeError(f"Epoch {i}: processed {n}, expected {expected_batches} batches")
                    if not all(math.isfinite(v) for v in epoch_metrics.values()):
                        raise FloatingPointError(f"Epoch {i}: nonfinite training metrics: {epoch_metrics}")
                if metrics is None:
                    metrics = {k: [epoch_metrics[k]] for k in epoch_metrics.keys()}
                else:
                    for k in metrics.keys():
                        metrics[k].append(epoch_metrics[k])

                # Feedback, save, record
                pb.set_postfix(epoch_metrics)
                flow.save(i, every, keep, force=(i in save_steps))
                if ema_flow is not None:
                    ema_flow.save(i, every, keep, force=(i in save_steps))
                for k in metrics.keys():
                    writer.add_scalar(k, metrics[k][-1], i)
                # flush() is a disk sync. SummaryWriter flushes on its own
                # schedule and on close, so this only needs to be occasional.
                if (i % 100) == 0:
                    writer.flush()

                # ── Append row to loss_curve.csv ──
                if not _csv_header_written:
                    _csv_writer.writerow(['epoch'] + list(epoch_metrics.keys()) + ['wall_clock_s'])
                    _csv_header_written = True
                _csv_writer.writerow([i] + [epoch_metrics[k] for k in epoch_metrics.keys()] + [_time.time() - _t0])
                _csv_file.flush()

        # Force-save the final epoch if it is not on a save boundary, then block
        # once until every queued checkpoint write has landed.
        if (epochs - 1) % every != 0 and epochs - 1 not in save_steps:
            flow.save(epochs - 1, every, keep, force=True)
            if ema_flow is not None:
                ema_flow.save(epochs - 1, every, keep, force=True)
        flow.finalize()
        if ema_flow is not None:
            ema_flow.finalize()

        _csv_file.close()
        return metrics

    @nnx.jit
    def step(
        self,
        flow: Flow,
        optimizer: nnx.ModelAndOptimizer, 
        x_batch: jax.Array, 
        h_batch: jax.Array,
        eigval_batch: jax.Array,
        eigvec_batch: jax.Array,
        m_batch: jax.Array,
        key: jax.Array
    ) -> Dict[str, jax.Array]:
        (_, metrics), grad = nnx.value_and_grad(Matcher.loss, has_aux=True, argnums=1)(
            self, flow, x_batch, h_batch, eigval_batch, eigvec_batch, m_batch, key
        )
        optimizer.update(grad)
        return metrics

    @nnx.jit
    def step_with_ema(
        self,
        flow: Flow,
        optimizer: nnx.ModelAndOptimizer,
        ema_flow: Flow,
        ema_decay: float,
        x_batch: jax.Array,
        h_batch: jax.Array,
        eigval_batch: jax.Array,
        eigvec_batch: jax.Array,
        m_batch: jax.Array,
        key: jax.Array,
    ) -> Dict[str, jax.Array]:
        """One optimizer update followed by an EMA parameter update."""
        (_, metrics), grad = nnx.value_and_grad(
            Matcher.loss, has_aux=True, argnums=1
        )(
            self, flow, x_batch, h_batch,
            eigval_batch, eigvec_batch, m_batch, key
        )
        optimizer.update(grad)
        # Compatible with the repository's deployed pre-EMA Flax NNX as well
        # as newer versions. ``nnx.state(..., nnx.Param)`` produces matching
        # parameter pytrees; NNX propagates the in-place update through jit.
        ema_params = nnx.state(ema_flow, nnx.Param)
        raw_params = nnx.state(flow, nnx.Param)
        ema_params = jax.tree.map(
            lambda avg, new: ema_decay * avg + (1.0 - ema_decay) * new,
            ema_params,
            raw_params,
        )
        nnx.update(ema_flow, ema_params)
        return metrics

    def euclidian(
        self, x: jax.Array, m: jax.Array, t: jax.Array, key: jax.Array,
        eigvals: jax.Array = None, eigvecs: jax.Array = None,
    ) -> Tuple[jax.Array, jax.Array]:
        '''
        OT-FM straight-line interpolant, with optional Hessian-shaped source.

        Args:
            x: (n_max, d) positions
            m: (n_max,) mask
            t: () time
            key: PRNGKey
            eigvals: (D,) Hessian eigenvalues
            eigvecs: (D, D) Hessian eigenvectors

        Returns:
            xt: (n_max, d) positions at time t
            vxt: (n_max, d) velocities at time t
        '''

        # Target positions
        x = jnp.where(m[:, None], x, 0.0)
        x -= x.sum(axis=0) / jnp.maximum(m.sum(), 1.0) # (n_max, 3)
        x = jnp.where(m[:, None], x, 0.0)

        # Initial positions (isotropic Gaussian)
        x0 = jax.random.normal(key, x.shape)
        x0 = jnp.where(m[:, None], x0, 0.0)
        x0 -= x0.sum(axis=0) / jnp.maximum(m.sum(), 1.0)
        x0 = jnp.where(m[:, None], x0, 0.0)

        # Euclidian geodesic
        xt = (1 - t) * x0 + t * x
        xt = jnp.where(m[:, None], xt, 0.0)

        # Velocities
        vxt = x - x0
        vxt = jnp.where(m[:, None], vxt, 0.0)
        return xt, vxt
    
    def euclidean_hifm(
        self,
        x: jax.Array,
        m: jax.Array,
        eigvals: jax.Array,
        eigvecs: jax.Array,
        t: jax.Array,
        key: jax.Array,
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        '''
        HI-FM anisotropic conditional interpolant for positions.

        Args:
            x:       (n_max, 3) target positions
            m:       (n_max,) mask
            eigvals: (D,) eigenvalues  (D = 3*n_max)
            eigvecs: (D, D) eigenvector matrix
            t:       () interpolation time z ∈ (0, 1)
            key:     PRNGKey

        Returns:
            xt:       (n_max, 3) interpolated positions
            vxt:      (n_max, 3) target conditional velocity
            hyp_mask: (D,) boolean mask of hyperbolic modes
        '''
        # Center and mask target
        x = jnp.where(m[:, None], x, 0.0)
        x -= x.sum(axis=0) / jnp.maximum(m.sum(), 1.0)
        x = jnp.where(m[:, None], x, 0.0)
        y1 = x.reshape(-1)  # (D,)

        # Sample and center source
        x0 = jax.random.normal(key, x.shape)
        x0 = jnp.where(m[:, None], x0, 0.0)
        x0 -= x0.sum(axis=0) / jnp.maximum(m.sum(), 1.0)
        x0 = jnp.where(m[:, None], x0, 0.0)
        y0 = x0.reshape(-1)  # (D,)

        # Algorithm 1: eigenvalue rescaling
        alpha, hyp_mask, alpha_min = hessian_rescale(
            eigvals, self.cond_number,
            log_rescale=self.log_rescale,
        )

        # Optionally hyperbolize null-space modes
        if self.hyperbolize:
            alpha, hyp_mask = hessian_hyperbolize(alpha, hyp_mask, alpha_min)

        # Optionally temper eigenvalue spectrum

        # HI-FM interpolant
        y_z, v_z = hessian_interpolant(
            y0, y1, eigvecs, alpha, alpha_min, self.kappa, t,
        )

        # Reshape back to (n_max, 3)
        xt = y_z.reshape(-1, 3)
        vxt = v_z.reshape(-1, 3)

        # Mask padding atoms
        xt = jnp.where(m[:, None], xt, 0.0)
        vxt = jnp.where(m[:, None], vxt, 0.0)

        return xt, vxt, hyp_mask

    def spherical(self, h: jax.Array, m: jax.Array, t: jax.Array, key: jax.Array) -> Tuple[jax.Array, jax.Array]:
        '''
        Args:
            h: (n_max, k) one-hot encodings
            m: (n_max,) mask
            t: () time
            key: PRNGKey

        Returns:
            zt: (n_max, k) positions at time t on sphere
            vzt: (n_max, k) velocities at time t on sphere
        '''

        # Target spherical projection (safe norm to avoid NaN-through-where)
        z = jnp.sqrt(h)
        z_norm = jnp.linalg.norm(z, axis=1, keepdims=True)
        z = z / jnp.where(m[:, None], z_norm, 1.0)
        z: jax.Array = jnp.where(m[:, None], z, jnp.zeros_like(z))

        # Source spherical projection
        n, k = h.shape
        h0 = jax.random.dirichlet(key, jnp.ones(k), (n,))
        z0 = jnp.sqrt(h0)
        z0_norm = jnp.linalg.norm(z0, axis=1, keepdims=True)
        z0 = z0 / jnp.where(m[:, None], z0_norm, 1.0)
        z0: jax.Array = jnp.where(m[:, None], z0, jnp.zeros_like(z0))

        # Spherical geodesic
        dot = jnp.clip(jnp.sum(z * z0, axis=1), -1.0 + self.eps, 1.0 - self.eps)
        theta = jnp.arccos(dot)
        sin_theta = jnp.sin(theta)
        a = jnp.sin((1 - t) * theta)
        b = jnp.sin(t * theta)
        zt = (a[:, None] * z0 + b[:, None] * z) / (sin_theta[:, None] + self.eps)
        zt_norm = jnp.linalg.norm(zt, axis=1, keepdims=True)
        zt = zt / jnp.where(m[:, None], zt_norm, 1.0)
        zt: jax.Array = jnp.where(m[:, None], zt, jnp.zeros_like(zt))

        # Spherical velocities
        alpha = (1.0 - t) * theta
        sin_alpha = jnp.sin(alpha)
        cos_alpha = jnp.cos(alpha)
        vzt = theta[:, None] * (z - cos_alpha[:, None] * zt) / (sin_alpha[:, None] + self.eps)
        vzt: jax.Array = jnp.where(m[:, None], vzt, jnp.zeros_like(vzt))
        return zt, vzt
    
    def _loss(
        self,
        flow: Flow,
        x: jax.Array, 
        h: jax.Array, 
        eigvals: jax.Array, 
        eigvecs: jax.Array, 
        m: jax.Array,
        key: jax.Array
    ) -> Tuple[jax.Array, jax.Array]:
        '''
        Args:
            x: (n_max, d) positions
            h: (n_max, k) one-hot encodings
            eigvals: (n_max*d,) Hessian eigenvalues
            eigvecs: (n_max*d, n_max*d) Hessian eigenvectors
            m: (n_max,) mask
            key: PRNGKey

        Returns:
            loss: scalar (total)
            l_euc: scalar (Euclidian)
            l_sph: scalar (Spherical)
        '''

        # Conditionals
        kt, keuc, ksph = jax.random.split(key, 3)
        t = jax.random.uniform(kt, minval=self.eps, maxval=1.0 - self.eps)

        if self.flow_homotopy:
            # Mix OT and HI-FM target velocities
            xt_ot, vxt_ot = self.euclidian(x, m, t, keuc)
            xt_eq, vxt_eq, _ = self.euclidean_hifm(
                x, m, eigvals, eigvecs, t, keuc,
            )
            # Compute mixing coefficient a based on flow_homotopy_mode, plus
            # its derivative da/dt.  The conditional velocity of the mixed
            # path x_t = (1-a) x_ot + a x_eq is, by the product rule,
            #     (1-a) v_ot + a v_eq + (da/dt)(x_eq - x_ot),
            # so the last term must not be dropped whenever a depends on t.
            if self.flow_homotopy_mode == "flow_time":
                a = t                                    # a(t) = t
                dadt = 1.0
            elif self.flow_homotopy_mode == "epoch":
                a = self._flow_homotopy_s                # a(τ) = s(τ)
                dadt = 0.0
            else:                                        # epoch_times_t
                a = self._flow_homotopy_s * t            # a(t,tau) = s(tau)*t
                dadt = self._flow_homotopy_s
            if not self.flow_homotopy_vel_fix:
                # Ablation: drop the (da/dt) term entirely.
                # Makes v_t != dx_t/dt whenever a depends on t.
                dadt = 0.0
            xt = (1.0 - a) * xt_ot + a * xt_eq
            xt = jnp.where(m[:, None], xt, 0.0)
            vxt = ((1.0 - a) * vxt_ot + a * vxt_eq
                   + dadt * (xt_eq - xt_ot))
            vxt = jnp.where(m[:, None], vxt, 0.0)
        elif self.use_hifm:
            xt, vxt, hyp_mask = self.euclidean_hifm(
                x, m, eigvals, eigvecs, t, keuc,
            )
        else:
            xt, vxt = self.euclidian(x, m, t, keuc,
                                     eigvals=eigvals, eigvecs=eigvecs)

        zt, vzt = self.spherical(h, m, t, ksph)

        # Predicted (eigvals are used only when cond_dim > 0)
        vxtp, vztp = flow.vector_field(xt, zt, m, t, eigvals=eigvals)
        vztp = vztp - jnp.sum(vztp * zt, axis=1)[:, None] * zt

        # Euclidian loss
        d_euc = vxtp - vxt
        d_euc = jnp.where(m[:, None], d_euc, jnp.zeros_like(d_euc))

        if self.flow_homotopy:
            # ── Flow homotopy: plain L2 (anisotropy is in the mixed target) ──
            l_euc = jnp.square(d_euc).sum(axis=1)
            l_euc = jnp.sum(l_euc, axis=0) / jnp.maximum(m.sum(), 1.0)
            l_l2_debug = l_euc
            # beta_eff = a (same formula as the interpolant block above)
            if self.flow_homotopy_mode == "flow_time":
                beta_eff = t
            elif self.flow_homotopy_mode == "epoch":
                beta_eff = self._flow_homotopy_s
            else:
                beta_eff = self._flow_homotopy_s * t
        elif self.use_hifm:
            # HI-FM path: plain L2 -- the anisotropy lives in the path, not the loss
            l_euc = jnp.square(d_euc).sum(axis=1)
            l_euc = jnp.sum(l_euc, axis=0) / jnp.maximum(m.sum(), 1.0)
            l_l2_debug = l_euc
            beta_eff = jnp.zeros(())
        else:
            l_euc = jnp.square(d_euc).sum(axis=1)
            l_euc = jnp.sum(l_euc, axis=0) / jnp.maximum(m.sum(), 1.0)
            l_l2_debug = l_euc
            beta_eff = jnp.zeros(())

        # Spherical loss
        d_sph = vztp - vzt
        l_sph = jnp.square(d_sph).sum(axis=1)
        l_sph = jnp.where(m, l_sph, jnp.zeros_like(l_sph))
        l_sph = jnp.sum(l_sph, axis=0) / jnp.maximum(m.sum(), 1.0)
        return l_euc, l_sph, l_l2_debug, beta_eff
    
    def loss(
        self, 
        flow: Flow,
        x_batch: jax.Array, 
        h_batch: jax.Array, 
        eigval_batch: jax.Array,
        eigvec_batch: jax.Array,
        m_batch:jax.Array, 
        key: jax.Array
    ) -> Tuple[jax.Array, Dict[str, jax.Array]]:
        
        '''
        Args:
            x_batch: (b, n_max, d) positions
            h_batch: (b, n_max, k) one-hot encodings
            eigval_batch: (b, d*n_max) Hessian eigenvalues
            eigvec_batch: (b, d*n_max, d*n_max) Hessian eigenvectors
            m_batch: (b, n_max,) mask
            key: PRNGKey

        Returns:
            loss: scalar (total)
            metrics: dict
        '''

        keys = jax.random.split(key, x_batch.shape[0])
        l_euc, l_sph, l_l2_dbg, beta_eff_dbg = jax.vmap(
            self._loss, in_axes=(None, 0, 0, 0, 0, 0, 0)
        )(flow, x_batch, h_batch, eigval_batch, eigvec_batch, m_batch, keys)
        l_euc, l_sph = l_euc.mean(), l_sph.mean()
        l_l2_dbg = l_l2_dbg.mean()
        beta_eff_dbg = beta_eff_dbg.mean()
        return l_euc + l_sph, dict(
            l_euc=l_euc, l_sph=l_sph, l_l2=l_l2_dbg,
            beta_eff=beta_eff_dbg,
            flow_hom_s=jnp.float32(self._flow_homotopy_s),
        )
