"""HI-FM paths against an independent float64 reference; interpolant labels and schedules."""
import types
import unittest

import numpy as np
import torch

from semlaflow import scriptutil as util
from semlaflow.data.az_geom import AZGeomHessianDataset, HessianGeometricInterpolant, HessianSample
from semlaflow.data.hifm_paths import equivalent_endpoint, mixed_coordinate_path, rescale_eigenvalues
from semlaflow.data.interpolate import GeometricNoiseSampler
from semlaflow.util.molrepr import GeometricMol

ARMS = ("linear", "hifm", "hifm-time", "hifm-epoch")


def reference_path(x0, x1, eigvals, eigvecs, t, mode, lam=0.0, c=2.0, kappa=1.0):
    """Algorithm 1 (linear rescaling, hyperbolized inactive modes) in NumPy float64."""
    v = np.clip(eigvals, 0.0, None)
    active = v > 1e-4
    m, big = v[active].min(), v[active].max()
    slope = (c - 1.0) * m / max(big - m, 1e-12)
    alpha = np.where(active, slope * v + m * (1.0 - slope), 0.0)
    alpha = np.where(active, alpha, alpha[active].min())
    rates = alpha / (kappa * alpha[active].min())
    s = max(1.0 - t, 1e-8)
    delta = eigvecs.T @ (x0 - x1).ravel()
    x_hi = (x1.ravel() + eigvecs @ (s ** rates * delta)).reshape(x1.shape)
    u_hi = (eigvecs @ (-rates * s ** (rates - 1.0) * delta)).reshape(x1.shape)
    x_lin, u_lin = (1 - t) * x0 + t * x1, x1 - x0
    if mode == "linear":
        return x_lin, u_lin
    if mode == "hifm":
        return x_hi, u_hi
    a, da = (t, 1.0) if mode == "hifm-time" else (lam, 0.0)
    return (1 - a) * x_lin + a * x_hi, (1 - a) * u_lin + a * u_hi + da * (x_hi - x_lin)


def spectrum(n_atoms=5, seed=3):
    """Six zero modes, one negative mode, one exactly at the 1e-4 threshold, the rest stiff."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3 * n_atoms, 3 * n_atoms)))
    values = np.concatenate([np.zeros(6), [-0.3, 1e-4], np.linspace(0.05, 3.0, 3 * n_atoms - 8)])
    return values, q


class ReferencePathTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.x0, self.x1 = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
        self.values, self.vectors = spectrum()
        self.torch = [torch.tensor(a) for a in (self.x0, self.x1, self.values, self.vectors)]

    def test_matches_independent_reference(self):
        for mode in ARMS:
            for t in (0.0, 0.1, 0.5, 0.9, 0.99, 1.0 - 2 ** -24, 1.0):
                for lam in (0.0, 0.05, 0.95, 1.0):
                    x, u = mixed_coordinate_path(*self.torch, t, mode=mode, epoch_fraction=lam)
                    rx, ru = reference_path(self.x0, self.x1, self.values, self.vectors, t, mode, lam)
                    np.testing.assert_allclose(x.numpy(), rx, rtol=1e-5, atol=1e-5)
                    if t < 1.0 - 1e-6:
                        np.testing.assert_allclose(u.numpy(), ru, rtol=1e-5, atol=1e-5)

    def test_velocity_is_the_time_derivative(self):
        h = 1e-6
        for mode in ARMS:
            for t in (0.05, 0.43, 0.9, 0.99):
                path = lambda s: mixed_coordinate_path(*self.torch, s, mode=mode, epoch_fraction=0.65)
                numeric = (path(t + h)[0] - path(t - h)[0]) / (2 * h)
                torch.testing.assert_close(path(t)[1], numeric, rtol=1e-5, atol=1e-5)

    def test_endpoint_target_and_rates(self):
        for mode in ARMS:
            x, u = mixed_coordinate_path(*self.torch, 0.4, mode=mode, epoch_fraction=0.3)
            label = equivalent_endpoint(x, u, 0.4)
            torch.testing.assert_close(label, x + 0.6 * u)
            if mode == "linear":  # the interpolant returns x_1 itself for this arm
                torch.testing.assert_close(label, self.torch[1])
        alpha, active, alpha_min = rescale_eigenvalues(torch.tensor(self.values))
        self.assertEqual(int(active.sum()), len(self.values) - 8)  # zero, negative and exactly-1e-4 modes inactive
        rates = torch.where(active, alpha, alpha_min) / alpha_min
        self.assertTrue(torch.all(rates[~active] == 1.0))
        self.assertAlmostEqual(float(rates[active].min()), 1.0, places=6)
        self.assertAlmostEqual(float(rates[active].max()), 2.0, places=5)
        # Rates depend on Hessian units only through the absolute 1e-4 activity threshold.
        clear = torch.tensor(np.concatenate([np.zeros(6), np.linspace(0.05, 3.0, 9)]))
        base = rescale_eigenvalues(clear)
        for scale in (1e-2, 27.2, 1e3):
            scaled = rescale_eigenvalues(clear * scale)
            torch.testing.assert_close(scaled[0] / scaled[2], base[0] / base[2])


def sample(n_atoms=5, seed=0):
    rng = np.random.default_rng(seed)
    coords = torch.tensor(rng.normal(size=(n_atoms, 3)), dtype=torch.float32)
    atomics = torch.tensor([6] + [1] * (n_atoms - 1))
    bonds = torch.tensor([[0, i] for i in range(1, n_atoms)])
    mol = GeometricMol(coords, atomics, bond_indices=bonds, bond_types=torch.ones(n_atoms - 1, dtype=torch.long),
                       charges=torch.zeros(n_atoms, dtype=torch.long))
    values, vectors = spectrum(n_atoms, seed + 1)
    raw = HessianSample(mol, torch.tensor(values, dtype=torch.float32), torch.tensor(vectors, dtype=torch.float32), "m")
    view = types.SimpleNamespace(vocab=util.build_vocab(), n_bonds=5, coord_std=1.0, augment_rotation=False)
    return AZGeomHessianDataset._transform(view, raw)


def interpolant(arm, vocab):
    prior = GeometricNoiseSampler(vocab.size, 5, coord_noise="gaussian", type_noise="uniform-sample",
                                  bond_noise="uniform-sample", zero_com=True)
    return HessianGeometricInterpolant(prior, coordinate_path=arm, cond_number=2.0, kappa=1.0, hyperbolize=True,
                                       homotopy_budget_fraction=1.0, homotopy_phases=20, type_interpolation="unmask",
                                       bond_interpolation="unmask", coord_noise_std=0.0, equivariant_ot=False,
                                       batch_ot=False, time_alpha=2.0, time_beta=1.0)


class InterpolantTests(unittest.TestCase):
    def test_arms_share_randomness_and_use_the_transformed_endpoint(self):
        vocab = util.build_vocab()
        batch = [sample(5, 0), sample(4, 1)]
        outputs = {}
        for arm in ARMS:
            item = interpolant(arm, vocab)
            item._homotopy_fraction.value = 0.35
            torch.manual_seed(5)
            outputs[arm] = item.interpolate(batch)
        prior, labels, interp, times = outputs["linear"]
        for mol, target in zip(labels, batch):
            self.assertTrue(torch.equal(mol.coords, target.molecule.coords))
        for arm in ARMS[1:]:
            p, lab, xt, ts = outputs[arm]
            self.assertEqual(ts, times)
            for a, b, c, d in zip(p, prior, xt, interp):
                self.assertTrue(torch.equal(a.coords, b.coords) and torch.equal(c.atomics, d.atomics)
                                and torch.equal(c.bond_types, d.bond_types))
            for source, target, x, label, t in zip(p, batch, xt, lab, ts):
                path, velocity = mixed_coordinate_path(source.coords, target.molecule.coords, target.eigvals,
                                                       target.eigvecs, float(t), mode=arm, epoch_fraction=0.35)
                self.assertTrue(torch.equal(x.coords, path))
                self.assertTrue(torch.equal(label.coords, equivalent_endpoint(path, velocity, float(t))))

    def test_epoch_homotopy_schedules(self):
        vocab = util.build_vocab()
        item = interpolant("hifm-epoch", vocab)
        for step, expected in ((0, 0.0), (1649, 0.0), (1650, 0.05), (31350, 0.95), (32999, 0.95)):
            item.set_training_progress(step, 33000)  # Hessian-QM9: ramp over the 33,000-update budget
            self.assertAlmostEqual(item.homotopy_fraction, expected)
        for step, expected in ((522799, 0.95), (522800, 1.0), (1045599, 1.0)):
            item.set_training_progress(step, 522800)  # GEOM: denominator kept at 522,800 in the continuation
            self.assertAlmostEqual(item.homotopy_fraction, expected)
        other = interpolant("hifm", vocab)
        other.set_training_progress(30000, 33000)
        self.assertEqual(other.homotopy_fraction, 0.0)


if __name__ == "__main__":
    unittest.main()
