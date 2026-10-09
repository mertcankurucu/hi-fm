import unittest

import torch

from semlaflow.data.hifm_paths import equivalent_endpoint, mixed_coordinate_path, rotate_eigenvectors


class HIFMPathTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.source = torch.randn(4, 3, dtype=torch.float64)
        self.target = torch.randn(4, 3, dtype=torch.float64)
        q, _ = torch.linalg.qr(torch.randn(12, 12, dtype=torch.float64))
        self.eigvecs = q
        self.eigvals = torch.linspace(0.2, 3.0, 12, dtype=torch.float64)

    def path(self, time, mode, epoch_fraction=0.65):
        return mixed_coordinate_path(
            self.source,
            self.target,
            self.eigvals,
            self.eigvecs,
            time,
            mode=mode,
            epoch_fraction=epoch_fraction,
            cond_number=2.0,
            kappa=1.0,
            hyperbolize=True,
        )

    def test_linear_endpoint_parameterisation_is_clean_target(self):
        time = torch.tensor(0.37, dtype=torch.float64)
        coords, velocity = self.path(time, "linear")
        self.assertTrue(torch.allclose(equivalent_endpoint(coords, velocity, time), self.target, atol=1e-12))

    def test_path_velocities_match_central_differences(self):
        time = 0.43
        step = 1e-6
        for mode in ("linear", "hifm", "hifm-time", "hifm-epoch"):
            with self.subTest(mode=mode):
                _, velocity = self.path(time, mode)
                plus, _ = self.path(time + step, mode)
                minus, _ = self.path(time - step, mode)
                finite_difference = (plus - minus) / (2 * step)
                self.assertTrue(torch.allclose(velocity, finite_difference, rtol=2e-6, atol=2e-6))

    def test_rotation_equivariance(self):
        q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
        if torch.linalg.det(q) < 0:
            q[:, 0] *= -1
        rotated_vectors = rotate_eigenvectors(self.eigvecs, q)
        coords, velocity = self.path(0.31, "hifm-time")
        rotated_coords, rotated_velocity = mixed_coordinate_path(
            self.source @ q.T,
            self.target @ q.T,
            self.eigvals,
            rotated_vectors,
            0.31,
            mode="hifm-time",
        )
        self.assertTrue(torch.allclose(rotated_coords, coords @ q.T, atol=1e-9))
        self.assertTrue(torch.allclose(rotated_velocity, velocity @ q.T, atol=1e-9))

    def test_atom_permutation_equivariance(self):
        permutation = torch.tensor([2, 0, 3, 1])
        coordinate_indices = torch.stack((3 * permutation, 3 * permutation + 1, 3 * permutation + 2), dim=1).reshape(-1)
        vectors = self.eigvecs[coordinate_indices]
        coords, velocity = self.path(0.29, "hifm")
        permuted_coords, permuted_velocity = mixed_coordinate_path(
            self.source[permutation],
            self.target[permutation],
            self.eigvals,
            vectors,
            0.29,
            mode="hifm",
        )
        self.assertTrue(torch.allclose(permuted_coords, coords[permutation], atol=1e-9))
        self.assertTrue(torch.allclose(permuted_velocity, velocity[permutation], atol=1e-9))


if __name__ == "__main__":
    unittest.main()
