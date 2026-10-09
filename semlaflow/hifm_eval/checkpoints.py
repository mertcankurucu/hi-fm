"""Gates for completed training checkpoints and explicit EMA/raw model loading.

Accepted checkpoints: this release's QM9 (hessian_qm9_protocol) and GEOM
(geom_core_protocol) trainers, and the checkpoints of the reported runs, which
carry the same QM9 record and, for GEOM, the historical geom_campaign_protocol.
"""
import argparse

import torch

from hifm_eval.protocol import ARMS, sha

RELEASE_GEOM_SCHEMA = "hifm-core-geom-v1"
PAPER_GEOM_SCHEMA = "semla-hessian-geom-x2-20260910"
PAPER_GEOM_SOURCE = "c22aef5fb6030adc74c5c4540797488f74c0788a86568456f5766c5f989d8554"
QM9_PATH_SETTINGS = {"train-hifm-condition-number": 2.0, "train-hifm-kappa": 1.0, "train-hifm-hyperbolize": True,
                     "train-hifm-homotopy-budget-fraction": 1.0, "train-hifm-homotopy-phases": 20}
GEOM_PATH_SETTINGS = {"hifm_cond_number": 2.0, "hifm_kappa": 1.0, "hifm_hyperbolize": True,
                      "hifm_homotopy_budget_fraction": 1.0}


def _protocol(saved, dataset):
    if dataset == "qm9":
        if "hessian_qm9_protocol" not in saved:
            raise ValueError("Not a Hessian-QM9 SemlaFlow checkpoint")
        protocol = saved["hessian_qm9_protocol"]
        return "qm9", protocol, protocol.get("code", {}).get("tree_sha256")
    if "geom_core_protocol" in saved:
        protocol = saved["geom_core_protocol"]
        if protocol.get("schema") != RELEASE_GEOM_SCHEMA:
            raise ValueError("Unknown GEOM checkpoint schema")
        return "geom", protocol, protocol.get("source_sha256")
    if "geom_campaign_protocol" in saved:
        protocol = saved["geom_campaign_protocol"]
        if protocol.get("schema") != PAPER_GEOM_SCHEMA or protocol.get("source_sha256") != PAPER_GEOM_SOURCE:
            raise ValueError("Historical GEOM checkpoint is not from the reported continuation source")
        return "geom-paper", protocol, protocol["source_sha256"]
    raise ValueError("Not a Hessian-GEOM SemlaFlow checkpoint")


def inspect(path, dataset, updates, allow_smoke=False):
    """Validate a completed checkpoint; return the facts that identify the model."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    family, p, training_source = _protocol(saved, dataset)
    args, hp, state = p.get("arguments", {}), saved.get("hyper_parameters", {}), saved.get("state_dict", {})
    expected = p.get("expected_steps")
    if type(expected) is not int or expected != updates or saved.get("global_step") != expected:
        raise ValueError(f"Expected a completed {updates}-update checkpoint")
    if "ema_gen.n_averaged" not in state or int(state["ema_gen.n_averaged"]) != expected:
        raise ValueError("EMA update count does not equal the optimizer budget")
    if p.get("smoke") is not False and not (allow_smoke and p.get("smoke") is True):
        raise ValueError("Smoke-test checkpoints are accepted only for smoke evaluation")
    if not hp.get("use_ema") or not hp.get("self_condition"):
        raise ValueError("Expected EMA weights and native self-conditioning")
    if not any(k.startswith("gen.") for k in state) or not any(k.startswith("ema_gen.module.") for k in state):
        raise ValueError("Raw and EMA weights must both be present")
    arm = args.get("coordinate_path")
    expected_args = dict(use_ema=True, self_condition=True, coord_noise_std_dev=0.0, optimal_transport="none")
    if (arm not in ARMS or hp.get("train-coordinate-path") != arm or type(args.get("seed")) is not int
            or any(args.get(k) != v for k, v in expected_args.items())):
        raise ValueError("Checkpoint is not one of the four compared SemlaFlow arms")
    if p.get("manifest_sha256") != hp.get("train-manifest-sha256", p.get("manifest_sha256")):
        raise ValueError("Checkpoint records two different training manifests")
    settings = QM9_PATH_SETTINGS if dataset == "qm9" else GEOM_PATH_SETTINGS
    values = hp if dataset == "qm9" else args
    if any(values.get(k) != v for k, v in settings.items()):
        raise ValueError("Checkpoint path settings differ from c=2, kappa=1, hyperbolized rates")
    if any(v.is_floating_point() and not bool(torch.isfinite(v).all())
           for v in state.values() if torch.is_tensor(v)):
        raise ValueError("Checkpoint contains nonfinite model state")
    homotopy = expected if dataset == "qm9" else p.get("homotopy_budget_updates", expected)
    continued = None if dataset == "qm9" else bool(p.get("continuation"))
    return dict(family=family, arm=arm, training_seed=args["seed"], updates=expected,
                epoch_homotopy_updates=homotopy, manifest_sha256=p["manifest_sha256"],
                training_source=training_source, world_size=p.get("world_size", p.get("devices")),
                continuation=continued,
                smoke=p.get("smoke"), checkpoint_sha256=sha(path))


def load_model(path, weights, device):
    """EMA weights are the native eval-time generator; raw weights drop the EMA copy."""
    from semlaflow import scriptutil as util
    from semlaflow.evaluate import load_model as native_load
    if weights not in ("ema", "raw"):
        raise ValueError("Choose weights explicitly: ema or raw")
    vocab = util.build_vocab()
    args = argparse.Namespace(ckpt_path=str(path), integration_steps=100,
                              cat_sampling_noise_level=1, ode_sampling_strategy="log")
    model = native_load(args, vocab).eval()
    if model.ema_gen is None or not model.hparams["self_condition"]:
        raise ValueError("EMA/native self-conditioning missing")
    if weights == "raw":
        model.ema_gen = None
    return model.to(device), vocab
