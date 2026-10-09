"""Executable JAX regression tests; run on CPU or GPU."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import subprocess

if any(importlib.util.find_spec(name) is None for name in ("jax", "flax", "optax", "orbax")):
    raise unittest.SkipTest("requires the equivariant QM9 dependencies (JAX, Flax, Optax, Orbax)")

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
import numpy as np
import jax
import jax.numpy as jnp
import flax.nnx as nnx
import optax
from hifm.flow import Equivariant
from hifm.ema import create_ema_model, assert_independent_parameters
from hifm.matcher import Matcher


def make_flow(directory="unused", edge_mode="directed", independent=True):
    return Equivariant(
        x_dim=3, x_hidden=[8, 8], x_activation=nnx.swish,
        h_dim=5, h_hidden=[8, 8], h_activation=nnx.swish,
        e_dim=8, e_hidden=[8, 8], e_activation=nnx.swish,
        a_hidden=[8, 8], a_activation=nnx.swish,
        t_dim=4, n_layers=2, rngs=nnx.Rngs(0), dir=directory,
        independent_weights=independent, tanh_coords=True,
        norm_constant=1.0, coords_range=15.0, concat_edges=True,
        edge_mode=edge_mode)


def arrays(model):
    return [np.array(v, copy=True) for v in jax.tree_util.tree_leaves(nnx.state(model, nnx.Param))]


def inputs():
    rng = np.random.default_rng(731)
    m = np.array([True, True, True, True, False, False])
    x = rng.normal(size=(6, 3)).astype(np.float32)
    x[~m] = 0
    x[m] -= x[m].mean(axis=0)
    z = np.sqrt(rng.dirichlet(np.ones(5), 6)).astype(np.float32)
    z[~m] = 0
    return tuple(jnp.asarray(a) for a in (x, z, m))


class SymmetryTests(unittest.TestCase):
    def test_training_requires_explicit_graph_mode(self):
        with tempfile.TemporaryDirectory(prefix="qm9-cli-test-") as tmp:
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(
                filter(None, (str(ROOT), os.environ.get("PYTHONPATH")))))
            result = subprocess.run([sys.executable, str(ROOT / "scripts/train_qm9.py")],
                                    cwd=tmp, env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("--edge-mode", result.stderr)
            self.assertIn("required", result.stderr)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_directed_permutations_including_padding(self):
        x, z, m = inputs()
        for independent in (True, False):
            model = make_flow(independent=independent)
            for time in (0.1, 0.5, 0.9):
                expected = model.vector_field(x, z, m, jnp.asarray(time))
                for p in (np.array([3, 0, 2, 1, 4, 5]), np.array([4, 3, 0, 5, 2, 1])):
                    actual = model.vector_field(x[p], z[p], m[p], jnp.asarray(time))
                    for a, e in zip(actual, expected):
                        np.testing.assert_allclose(a, np.asarray(e)[p], rtol=3e-5, atol=3e-5)
                        self.assertTrue(np.isfinite(a).all())

    def test_rotation_translation_and_masking(self):
        model = make_flow()
        x, z, m = inputs()
        t = jnp.asarray(0.9)
        angle = .7
        r = jnp.asarray([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]], dtype=jnp.float32)
        vx, vz = model.vector_field(x, z, m, t)
        moved = jnp.where(m[:, None], x @ r.T + jnp.array([2., -1., 3.]), 0)
        rx, rz = model.vector_field(moved, z, m, t)
        np.testing.assert_allclose(rx, vx @ r.T, rtol=5e-5, atol=5e-5)
        np.testing.assert_allclose(rz, vz, rtol=5e-5, atol=5e-5)
        np.testing.assert_array_equal(np.asarray(vx)[~np.asarray(m)], 0)
        np.testing.assert_array_equal(np.asarray(vz)[~np.asarray(m)], 0)
        np.testing.assert_allclose(np.asarray(vx).sum(axis=0), 0, atol=2e-5)

    def test_legacy_defect_is_reproduced_not_silently_repaired(self):
        model = make_flow(edge_mode="legacy_undirected")
        x, z, m = inputs()
        p = np.array([3, 2, 1, 0, 4, 5])
        expected = model.vector_field(x, z, m, jnp.asarray(.5))
        actual = model.vector_field(x[p], z[p], m[p], jnp.asarray(.5))
        error = max(np.linalg.norm(np.asarray(a) - np.asarray(e)[p]) for a, e in zip(actual, expected))
        self.assertGreater(error, 1e-2)

    def test_invalid_edge_mode_rejected(self):
        with self.assertRaises(ValueError):
            make_flow(edge_mode="typo")


class EMATests(unittest.TestCase):
    def test_old_split_merge_alias_is_rejected(self):
        raw = nnx.Linear(2, 3, rngs=nnx.Rngs(0))
        aliased = nnx.merge(*nnx.split(raw))
        # On Flax 0.12 this demonstrates the exact original failure.
        if raw.kernel is aliased.kernel:
            with self.assertRaisesRegex(ValueError, "share mutable"):
                assert_independent_parameters(raw, aliased)

    def test_clone_is_independent_and_initially_equal(self):
        raw = nnx.Linear(2, 3, rngs=nnx.Rngs(0))
        ema = create_ema_model(raw)
        self.assertIsNot(raw.kernel, ema.kernel)
        for a, b in zip(arrays(raw), arrays(ema)):
            np.testing.assert_array_equal(a, b)
        before = np.asarray(ema.kernel.value).copy()
        raw.kernel.value = raw.kernel.value + 1
        np.testing.assert_array_equal(ema.kernel.value, before)

    def test_empty_parameters_rejected(self):
        with self.assertRaisesRegex(ValueError, "nonempty"):
            assert_independent_parameters(nnx.Module(), nnx.Module())

    def test_production_decay_is_applied_numerically(self):
        raw = nnx.Linear(2, 3, rngs=nnx.Rngs(0))
        ema = create_ema_model(raw)
        before = arrays(ema)
        nnx.update(raw, jax.tree.map(lambda a: a + .25, nnx.state(raw, nnx.Param)))
        @nnx.jit
        def update(raw, ema):
            averaged = jax.tree.map(lambda a, b: .9999 * a + .0001 * b,
                                   nnx.state(ema, nnx.Param), nnx.state(raw, nnx.Param))
            nnx.update(ema, averaged)
        update(raw, ema)
        for a, old, new in zip(arrays(ema), before, arrays(raw)):
            np.testing.assert_allclose(a, .9999 * old + .0001 * new, rtol=3e-6, atol=1e-7)
        self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(arrays(raw), arrays(ema))))

    def test_actual_training_step_matches_ema_formula_and_raw_only_update(self):
        for method in ("ot", "fhT"):
            raw = make_flow()
            reference = nnx.clone(raw)
            ema = create_ema_model(raw)
            matcher = Matcher(eps=1e-5, flow_homotopy=(method == "fhT"), flow_homotopy_mode="flow_time")
            ref_matcher = nnx.clone(matcher)
            tx = optax.chain(optax.clip_by_global_norm(1.), optax.adam(1e-4))
            optimizer = nnx.ModelAndOptimizer(raw, tx)
            ref_optimizer = nnx.ModelAndOptimizer(reference, tx)
            x, z, mask = inputs()
            h = jax.nn.one_hot(jnp.arange(6) % 5, 5) * mask[:, None]
            batch = (x[None], h[None], jnp.ones((1, 18)), jnp.eye(18)[None], mask[None])
            for index in range(3):
                before = arrays(ema)
                key = jax.random.PRNGKey(index)
                metrics = matcher.step_with_ema(raw, optimizer, ema, .9, *batch, key)
                ref_matcher.step(reference, ref_optimizer, *batch, key)
                self.assertTrue(all(np.isfinite(v).all() for v in metrics.values()))
                for avg, old, new in zip(arrays(ema), before, arrays(raw)):
                    np.testing.assert_allclose(avg, .9 * old + .1 * new, rtol=3e-6, atol=1e-7)
                for a, b in zip(arrays(raw), arrays(reference)):
                    np.testing.assert_allclose(a, b, rtol=3e-6, atol=1e-7)
                self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(arrays(raw), arrays(ema))))

    def test_checkpoint_roundtrip_preserves_distinct_models(self):
        import orbax.checkpoint as ocp
        with tempfile.TemporaryDirectory(prefix="qm9-ema-roundtrip-") as tmp:
            raw = make_flow(directory=str(Path(tmp) / "raw"))
            ema = create_ema_model(raw)
            ema.dir = str(Path(tmp) / "ema")
            state = nnx.state(raw, nnx.Param)
            nnx.update(raw, jax.tree.map(lambda a: a + .1, state))
            for model in (raw, ema):
                path = str(Path(model.dir).resolve())
                graphdef, state = nnx.split(model)
                checkpointer = ocp.StandardCheckpointer()
                checkpointer.save(path, state)
                checkpointer.wait_until_finished()
                restored = nnx.merge(graphdef, checkpointer.restore(path, state))
                for a, b in zip(arrays(model), arrays(restored)):
                    np.testing.assert_array_equal(a, b)
                checkpointer.close()
            self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(arrays(raw), arrays(ema))))

    def test_loader_preserves_legacy_default_and_reads_directed(self):
        from evaluate_qm9 import build_flow
        with tempfile.TemporaryDirectory(prefix="qm9-arch-test-") as tmp:
            cfg = {"n_layers": 2, "e_dim": 8, "hidden_dim": 8, "independent_weights": True}
            p = Path(tmp) / "arch_config.json"
            p.write_text(json.dumps(cfg), encoding="utf-8")
            self.assertEqual(build_flow(tmp).egnn_module.edge_mode, "legacy_undirected")
            cfg["edge_mode"] = "directed"
            p.write_text(json.dumps(cfg), encoding="utf-8")
            self.assertEqual(build_flow(tmp).egnn_module.edge_mode, "directed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
