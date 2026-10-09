"""Cross-implementation HI-FM path checks; the JAX comparison runs only when JAX is installed."""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = importlib.util.find_spec("jax") is not None


def load_source(name, relative):
    specification = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


semla_path = load_source("parity_semla", "semlaflow/semlaflow/data/hifm_paths.py")
sys.path.insert(0, str(ROOT / "equivariant"))
try:
    from GeomDrugs_FM import flow_matching as geom_path
    from GeomDrugs_FM.utils import remove_com
finally:
    sys.path.pop(0)

GRID = [(condition, hyperbolize, kappa, time) for condition in (1., 2., 4.) for hyperbolize in (False, True)
        for kappa in (1., 2.) for time in (.0, .1, .5, .9, .99)]


def unpadded_system():
    rng = np.random.default_rng(19)
    x0, x1 = (rng.normal(size=(5, 3)).astype(np.float32) for _ in range(2))
    vectors = np.linalg.qr(rng.normal(size=(15, 15)))[0].astype(np.float32)
    values = np.array([-.1, 0., 1e-7] + list(np.linspace(.1, 2., 12)), dtype=np.float32)
    return x0, x1, values, vectors


def geom_hessian_path(x0, x1, values, vectors, condition, hyperbolize, kappa, time):
    alpha, mask, alpha_min = geom_path.rescale_eigenvalues(torch.tensor(values), condition)
    if hyperbolize:
        alpha, _ = geom_path.hyperbolize_eigenvalues(alpha, mask, alpha_min)
    return geom_path.hessian_interpolant(torch.tensor(x0.ravel()), torch.tensor(x1.ravel()),
                                         torch.tensor(vectors), alpha, alpha_min, kappa, torch.tensor(time))


def padded_batch():
    rng = np.random.default_rng(23)
    sizes, n_max = (5, 4), 5
    x = torch.zeros(len(sizes), n_max, 3)
    types = torch.zeros(len(sizes), n_max, dtype=torch.long)
    mask = torch.ones(len(sizes), n_max, dtype=torch.bool)
    eigvals = torch.zeros(len(sizes), 3 * n_max)
    eigvecs = torch.zeros(len(sizes), 3 * n_max, 3 * n_max)
    for b, n in enumerate(sizes):
        d = 3 * n
        x[b, :n] = torch.tensor(rng.normal(size=(n, 3)) + 1.5, dtype=torch.float32)
        types[b, :n] = torch.tensor(rng.integers(0, 10, size=n))
        mask[b, :n] = False
        values = np.concatenate([[-.2, 0., 1e-4], rng.uniform(.05, 3., d - 3)])
        eigvals[b, :d] = torch.tensor(values, dtype=torch.float32)
        eigvecs[b, :d, :d] = torch.tensor(np.linalg.qr(rng.normal(size=(d, d)))[0], dtype=torch.float32)
    return {"x": x, "c": types, "mask": mask, "eigvals": eigvals, "eigvecs": eigvecs}, sizes


class Probe(torch.nn.Module):
    def __init__(self, velocity):
        super().__init__()
        self.velocity = velocity

    def forward(self, x, h, mask, t):
        self.inputs = x.detach().clone(), t.detach().clone()
        return self.velocity, torch.zeros_like(h)


class TorchPathParityTests(unittest.TestCase):
    def test_geom_port_matches_semlaflow_unpadded_path(self):
        x0, x1, values, vectors = unpadded_system()
        for condition, hyperbolize, kappa, time in GRID:
            with self.subTest(condition=condition, hyperbolize=hyperbolize, kappa=kappa, time=time):
                geom = geom_hessian_path(x0, x1, values, vectors, condition, hyperbolize, kappa, time)
                semla = semla_path.hifm_coordinate_path(torch.tensor(x0), torch.tensor(x1),
                    torch.tensor(values), torch.tensor(vectors), time,
                    cond_number=condition, kappa=kappa, hyperbolize=hyperbolize)
                for first, second in zip(geom, semla):
                    torch.testing.assert_close(first, second.ravel(), atol=1e-6, rtol=1e-6)

    def test_geom_training_arms_match_semlaflow_coordinate_paths(self):
        batch, sizes = padded_batch()
        valid = ~batch["mask"]
        target = remove_com(batch["x"], valid)
        eps = 1e-5
        arms = [("linear", 0., "ot", 0., "t_scaled"),
                ("hifm", 0., "flow_homo", 1., "epoch"),
                ("hifm-time", 0., "flow_homo", 1., "t_scaled")]
        arms += [("hifm-epoch", fraction, "flow_homo", fraction, "epoch") for fraction in (0., .05, .5, .95, 1.)]
        for mode, fraction, method, warmup_frac, homo_mode in arms:
            with self.subTest(mode=mode, fraction=fraction):
                generator = torch.Generator().manual_seed(7)
                t = torch.rand(len(sizes), generator=generator) * (1 - 2 * eps) + eps
                source = remove_com(torch.randn(target.shape, generator=generator) * valid.unsqueeze(-1).float(), valid)
                coords, velocity = torch.zeros_like(target), torch.zeros_like(target)
                for b, n in enumerate(sizes):
                    d = 3 * n
                    coords[b, :n], velocity[b, :n] = semla_path.mixed_coordinate_path(
                        source[b, :n], target[b, :n], batch["eigvals"][b, :d], batch["eigvecs"][b, :d, :d],
                        t[b], mode=mode, epoch_fraction=fraction, cond_number=2., kappa=1., hyperbolize=True)
                probe = Probe(velocity)
                _, metrics = geom_path.flow_matching_loss(
                    probe, batch, method=method, warmup_frac=warmup_frac, homo_mode=homo_mode,
                    cond_number=2., kappa=1., generator=torch.Generator().manual_seed(7))
                seen_coords, seen_t = probe.inputs
                torch.testing.assert_close(seen_t, t, atol=0, rtol=0)
                torch.testing.assert_close(seen_coords, coords, atol=2e-6, rtol=2e-6)
                self.assertLess(metrics["l_euc"], 1e-10)


@unittest.skipUnless(HAS_JAX, "JAX comparison needs the equivariant QM9 dependencies")
class JaxPathParityTests(unittest.TestCase):
    def test_jax_reference_matches_both_pytorch_paths(self):
        import jax.numpy as jnp
        jax_path = load_source("parity_jax", "equivariant/hifm/hessian_path.py")
        x0, x1, values, vectors = unpadded_system()
        for condition, hyperbolize, kappa, time in GRID:
            with self.subTest(condition=condition, hyperbolize=hyperbolize, kappa=kappa, time=time):
                a, mask, amin = jax_path.rescale_eigenvalues(jnp.asarray(values), condition)
                if hyperbolize:
                    a, _ = jax_path.hyperbolize_eigenvalues(a, mask, amin)
                reference = jax_path.hessian_interpolant(jnp.asarray(x0.ravel()), jnp.asarray(x1.ravel()),
                    jnp.asarray(vectors), a, amin, kappa, time)
                geom = geom_hessian_path(x0, x1, values, vectors, condition, hyperbolize, kappa, time)
                semla = semla_path.hifm_coordinate_path(torch.tensor(x0), torch.tensor(x1),
                    torch.tensor(values), torch.tensor(vectors), time,
                    cond_number=condition, kappa=kappa, hyperbolize=hyperbolize)
                for expected, first, second in zip(reference, geom, semla):
                    np.testing.assert_allclose(first.numpy(), np.asarray(expected), atol=3e-5, rtol=3e-5)
                    np.testing.assert_allclose(second.numpy().ravel(), np.asarray(expected), atol=3e-5, rtol=3e-5)


if __name__ == "__main__":
    unittest.main()
