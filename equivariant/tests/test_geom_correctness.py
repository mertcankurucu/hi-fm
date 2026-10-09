"""CPU regression tests for versioned GEOM directed edges and legacy loading."""

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from GeomDrugs_FM.model import EGNN, FlowModel, edge_mode_from_config
from GeomDrugs_FM.checkpoint_guard import prepare_training_run, validate_resume_architecture
from GeomDrugs_FM.utils import remove_com

torch.set_num_threads(1)


def error_record(actual, expected, rtol, atol):
    difference = actual - expected
    return {
        "relative_l2": float(difference.norm() / expected.norm().clamp_min(1e-12)),
        "max_abs": float(difference.abs().max()),
        "passed": bool(torch.isfinite(actual).all() and torch.isfinite(expected).all()
                       and torch.allclose(actual, expected, rtol=rtol, atol=atol)),
    }


@torch.no_grad()
def check_symmetry(model, n_atoms=16, times=(0.5, 0.9), trials=3,
                   seed=42, rtol=1e-4, atol=1e-5):
    """Synthetic padded states; compare vector/scalar outputs under symmetries."""
    device = next(model.parameters()).device
    generator = torch.Generator(device="cpu").manual_seed(seed)
    n = n_atoms + 2
    mask = torch.ones(1, n, dtype=torch.long, device=device)
    mask[:, :n_atoms] = 0
    valid = mask == 0
    x = torch.randn(1, n, 3, generator=generator).to(device)
    x = remove_com(x, valid)
    probabilities = torch.rand(1, n, model.h_dim, generator=generator).to(device)
    h = (probabilities / probabilities.sum(-1, keepdim=True)).sqrt()
    h = h * valid.unsqueeze(-1)
    rotation, _ = torch.linalg.qr(torch.randn(3, 3, generator=generator))
    rotation[:, 0] *= torch.linalg.det(rotation).sign()
    rotation = rotation.to(device)
    reflection = torch.diag(torch.tensor([-1., 1., 1.], device=device))
    translation = torch.tensor([2.0, -1.0, 0.5], device=device)
    records = []
    for time in times:
        t = torch.tensor([time], device=device)
        vx, vh = model(x, h, mask, t)
        for trial in range(trials):
            permutation = torch.randperm(n, generator=generator).to(device)
            px, ph = model(x[:, permutation], h[:, permutation], mask[:, permutation], t)
            records.append({
                "test": "permutation", "trial": trial, "t": time,
                "coordinates": error_record(px, vx[:, permutation], rtol, atol),
                "features": error_record(ph, vh[:, permutation], rtol, atol),
            })
        if not model.non_equivariant:
            for name, matrix in (("rotation", rotation), ("reflection", reflection)):
                rx, rh = model(x @ matrix.T, h, mask, t)
                records.append({
                    "test": name, "t": time,
                    "coordinates": error_record(rx, vx @ matrix.T, rtol, atol),
                    "features": error_record(rh, vh, rtol, atol),
                })
            tx, th = model(x + translation * valid.unsqueeze(-1), h, mask, t)
            records.append({
                "test": "translation", "t": time,
                "coordinates": error_record(tx, vx, rtol, atol),
                "features": error_record(th, vh, rtol, atol),
            })
    return records


def small_config(**kwargs):
    return dict(h_dim=3, t_dim=4, e_dim=4, hidden_dim=6, n_layers=2, **kwargs)


def inputs():
    x = torch.tensor([[[0., 0., 0.], [1., .5, 0.], [-.5, 1.5, .25],
                       [2., -.5, 0.], [0., 0., 0.]]])
    h = torch.arange(15).float().reshape(1, 5, 3) / 15
    return x, h, torch.tensor([[0, 0, 0, 0, 1]]), torch.tensor([.9])


class GeomCorrectnessTests(unittest.TestCase):
    def test_directed_symmetries_dense_radius_and_shared_weights(self):
        for cutoff in (0., 2.2, .001):
            for independent in (True, False):
                for noneq in (False, True):
                    with self.subTest(cutoff=cutoff, independent=independent, noneq=noneq):
                        torch.manual_seed(41)
                        model = FlowModel.from_config(small_config(
                            edge_mode="directed", edge_cutoff=cutoff,
                            independent_weights=independent, non_equivariant=noneq)).eval()
                        checks = check_symmetry(model, n_atoms=6, trials=4)
                        for row in checks:
                            self.assertTrue(row["coordinates"]["passed"], row)
                            self.assertTrue(row["features"]["passed"], row)

    def test_legacy_atom_order_failure_is_reproduced_not_hidden(self):
        torch.manual_seed(41)
        model = FlowModel.from_config(small_config()).eval()
        checks = check_symmetry(model, n_atoms=6, trials=4, rtol=1e-6, atol=1e-7)
        self.assertTrue(any(not r["coordinates"]["passed"] for r in checks
                            if r["test"] == "permutation"))
        self.assertTrue(model.model_protocol()["legacy_atom_order_warning"])

    def test_legacy_matches_frozen_prepatch_outputs(self):
        # Recorded from the pre-directed model.py (sha256 fa6dd29e...18181841).
        expected = {
            0.: [1.2075231075, .9486424923, .1267191470, -.7743492126,
                 -.5708702803, .1145214364, 1.4531271458, -1.6302102804,
                 -.2923640609, -1.8863010406, 1.2524381876, .0511234850, 0, 0, 0],
            2.2: [1.3976595402, 1.1114809513, .2186070681, -.6149240732,
                  -.4178889394, .2215071917, .7310769558, -1.3903245926,
                  -.3352036476, -1.5138123035, .6967326999, -.1049106345, 0, 0, 0],
        }
        for cutoff, values in expected.items():
            torch.manual_seed(41)
            model = FlowModel.from_config(small_config(edge_cutoff=cutoff)).eval()
            with torch.no_grad():
                vx, _ = model(*inputs())
            torch.testing.assert_close(vx.flatten(), torch.tensor(values), rtol=2e-6, atol=2e-6)

    def test_directed_does_not_double_degree_normalization(self):
        # Symmetric pair features yield the same field with one or two orientations.
        for cutoff in (0., 2.2):
            torch.manual_seed(41)
            old = FlowModel.from_config(small_config(edge_cutoff=cutoff, concat_edges=False))
            new = FlowModel.from_config(small_config(edge_cutoff=cutoff, concat_edges=False,
                                                    edge_mode="directed"))
            new.load_state_dict(old.state_dict())
            with torch.no_grad():
                for actual, expected in zip(new(*inputs()), old(*inputs())):
                    torch.testing.assert_close(actual, expected)

    def test_dense_matches_radius_when_all_edges_are_included(self):
        for noneq in (False, True):
            torch.manual_seed(41)
            dense = FlowModel.from_config(small_config(edge_mode="directed", non_equivariant=noneq))
            radius = FlowModel.from_config(small_config(edge_mode="directed", edge_cutoff=100.,
                                                       non_equivariant=noneq))
            radius.load_state_dict(dense.state_dict())
            with torch.no_grad():
                for actual, expected in zip(radius(*inputs()), dense(*inputs())):
                    torch.testing.assert_close(actual, expected)

    def test_masking_batching_isolated_atoms_and_gradients(self):
        for cutoff in (0., 2.2, .001):
            model = FlowModel.from_config(small_config(edge_mode="directed", edge_cutoff=cutoff))
            x, h, mask, t = inputs()
            x, h, mask, t = [v.repeat(3, *([1] * (v.ndim-1))) for v in (x, h, mask, t)]
            mask[1, 1:] = 1  # single valid atom
            mask[2, :] = 1   # all padding
            x.requires_grad_(True)
            vx, vh = model(x, h, mask, t)
            self.assertTrue(torch.isfinite(vx).all() and torch.isfinite(vh).all())
            self.assertEqual(int(torch.count_nonzero(vx[mask != 0])), 0)
            self.assertEqual(int(torch.count_nonzero(vh[mask != 0])), 0)
            torch.testing.assert_close(vx.sum(1), torch.zeros(3, 3), atol=1e-5, rtol=0)
            (vx.square().sum() + vh.square().sum()).backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                for p in model.parameters()))

    def test_missing_metadata_is_legacy_and_unknown_mode_fails_closed(self):
        self.assertEqual(edge_mode_from_config({}), "legacy_undirected")
        self.assertEqual(FlowModel.from_config(small_config()).edge_mode, "legacy_undirected")
        for mode in ("typo", None):
            with self.assertRaises(ValueError):
                FlowModel.from_config(small_config(edge_mode=mode))

    def test_run_preflight_and_resume_mode_guards_do_not_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            self.assertEqual(prepare_training_run(run, False), ("directed", None, None))
            self.assertFalse(run.exists())
            with self.assertRaisesRegex(ValueError, "no checkpoints"):
                prepare_training_run(run, True)
            run.mkdir()
            config_file = run / "config.json"
            config_file.write_text('{"original": true}', encoding="utf-8")
            before = config_file.read_bytes()
            with self.assertRaisesRegex(ValueError, "non-empty"):
                prepare_training_run(run, False)
            for epoch in (9, 19):
                torch.save({"config": small_config(), "epoch": epoch}, run / f"checkpoint_{epoch}.pt")
            mode, path, saved = prepare_training_run(run, True)
            self.assertEqual(mode, "legacy_undirected")
            self.assertEqual(Path(path).name, "checkpoint_19.pt")
            with self.assertRaisesRegex(ValueError, "Cannot change edge_mode"):
                prepare_training_run(run, True, "directed")
            self.assertEqual(config_file.read_bytes(), before)
            validate_resume_architecture(small_config(edge_mode=mode), saved)
            with self.assertRaisesRegex(ValueError, "edge_cutoff"):
                validate_resume_architecture(small_config(edge_mode=mode, edge_cutoff=5.), saved)
            torch.save({"config": small_config(edge_mode="directed")}, run / "checkpoint_29.pt")
            self.assertEqual(prepare_training_run(run, True)[0], "directed")
            with self.assertRaisesRegex(ValueError, "Cannot change edge_mode"):
                prepare_training_run(run, True, "legacy_undirected")

    def test_evaluation_restores_exact_mode_and_ema(self):
        from GeomDrugs_FM.evaluate import load_model as load_eval
        for mode in (None, "directed"):
            config = small_config() if mode is None else small_config(edge_mode=mode)
            torch.manual_seed(41)
            model = FlowModel.from_config(config).eval()
            ema = {name: p.detach().clone() + .001 for name, p in model.named_parameters()}
            payload = dict(config=config, epoch=99, model_state_dict=model.state_dict(),
                           ema_state_dict=ema, scaling_factor=2.)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "checkpoint_99.pt"
                torch.save(payload, path)
                before = hashlib.sha256(path.read_bytes()).hexdigest()
                state = dict(payload["model_state_dict"])
                state.update(ema)
                model.load_state_dict(state)
                with torch.no_grad():
                    expected = model(*inputs())
                    restored, _, sf, _ = load_eval(str(path), torch.device("cpu"))
                    self.assertEqual(restored.edge_mode, mode or "legacy_undirected")
                    self.assertEqual(sf, 2.)
                    for a, b in zip(restored(*inputs()), expected):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)


if __name__ == "__main__":
    unittest.main()
