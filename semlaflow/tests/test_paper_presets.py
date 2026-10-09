"""Training presets equal the arguments recorded by the reported runs (all arms and fractions)."""
import argparse
import unittest

from semlaflow import scriptutil as util
from semlaflow.train_qm9 import apply_update_budget, interpolant, model_arguments

# Recorded identically by all 48 Hessian-QM9 runs (except seed, coordinate path and epoch limit).
QM9_RECORDED = {
    "acc_batches": 1, "arch": "semla", "batch_cost": 4096, "bond_loss_weight": 0.5, "bucket_cost_scale": "linear",
    "cat_sampling_noise_level": 1, "categorical_strategy": "uniform-sample", "charge_loss_weight": 1.0,
    "coord_noise_std_dev": 0.0, "coord_norm": "length", "d_edge": 128, "d_message": 128, "d_message_hidden": 128,
    "d_model": 384, "data_format": "hessian-qm9", "dataset": "qm9", "gradient_clip_val": 1.0,
    "homotopy_budget_fraction": 1.0, "homotopy_phases": 20, "lr": 0.0003, "lr_schedule": "constant",
    "max_atoms": 256, "max_steps": 33000, "n_attn_heads": 32, "n_coord_sets": 64, "n_layers": 12,
    "n_validation_mols": 2000, "num_inference_steps": 100, "optimal_transport": "none", "self_condition": True,
    "size_emb": 64, "time_alpha": 2.0, "time_beta": 1.0, "trial_run": False, "type_dist_temp": 1.0,
    "type_loss_weight": 0.2, "use_ema": True, "val_check_epochs": 10, "warm_up_steps": 2000,
}
QM9_UPDATES_PER_EPOCH = {"10pct": 11, "25pct": 33, "50pct": 68, "100pct": 141}
QM9_EPOCH_LIMITS = {"10pct": 3000, "25pct": 1000, "50pct": 486, "100pct": 235}
# Recorded identically by all 16 Hessian-GEOM runs (except coordinate path and data locations).
GEOM_RECORDED = {
    "acc_batches": 1, "arch": "semla", "az_assume_neutral_charges": False, "az_charge_column": 1,
    "batch_cost": 4096, "bond_loss_weight": 1.0, "bucket_cost_scale": "linear", "cat_sampling_noise_level": 1,
    "categorical_strategy": "uniform-sample", "charge_loss_weight": 1.0, "coord_noise_std_dev": 0.0,
    "coord_norm": "length", "d_edge": 128, "d_message": 128, "d_message_hidden": 128, "d_model": 384,
    "data_format": "az-hdf5", "dataset": "geom-drugs", "epochs": 200, "gradient_clip_val": 1.0,
    "hifm_cond_number": 2.0, "hifm_homotopy_budget_fraction": 1.0, "hifm_hyperbolize": True, "hifm_kappa": 1.0,
    "lr": 0.0003, "lr_schedule": "constant", "max_atoms": 256, "max_steps": 1045600, "n_attn_heads": 32,
    "n_coord_sets": 64, "n_layers": 12, "n_validation_mols": 2000, "num_inference_steps": 100, "num_workers": 4,
    "optimal_transport": "none", "seed": 12345, "self_condition": True, "size_emb": 64, "time_alpha": 2.0,
    "time_beta": 1.0, "trial_run": False, "type_dist_temp": 1.0, "type_loss_weight": 0.2, "use_ema": True,
    "val_check_epochs": 10, "warm_up_steps": 10000,
}
ARMS = ("linear", "hifm", "hifm-time", "hifm-epoch")


class PaperPresets(unittest.TestCase):
    def test_qm9_arguments_and_update_budget(self):
        for arm in ARMS:
            for fraction, updates in QM9_UPDATES_PER_EPOCH.items():
                config = model_arguments(argparse.Namespace(smoke=False, seed=12346, coordinate_path=arm,
                                                            profile="strict-gaussian"))
                report = apply_update_budget(config, {"optimizer_updates_per_epoch": updates}, 33000)
                config.max_steps = report["total_optimizer_updates"]
                values = vars(config)
                self.assertEqual((values.pop("seed"), values.pop("coordinate_path"), values.pop("epochs")),
                                 (12346, arm, QM9_EPOCH_LIMITS[fraction]))
                self.assertEqual(values, QM9_RECORDED)

    def test_qm9_interpolants(self):
        vocab = util.build_vocab()
        for arm in ARMS:
            config = model_arguments(argparse.Namespace(smoke=False, seed=1, coordinate_path=arm, profile="strict-gaussian"))
            train, val = interpolant(vocab, config), interpolant(vocab, config, training=False)
            self.assertEqual((train.coordinate_path, train.cond_number, train.kappa, train.hyperbolize,
                              train.homotopy_budget_fraction, train.homotopy_phases, train.coord_noise_std,
                              train.equivariant_ot, train.batch_ot, train.fixed_time),
                             (arm, 2.0, 1.0, True, 1.0, 20, 0.0, False, False, None))
            self.assertEqual((float(train.time_dist.concentration1), float(train.time_dist.concentration0)), (2.0, 1.0))
            self.assertEqual((val.coordinate_path, val.coord_noise_std, val.fixed_time), ("linear", 0.0, 0.9))

    def test_geom_arguments(self):
        from geom_core.protocol import arguments
        for arm in ARMS:
            values = vars(arguments("manifest.json", "data", arm, 1045600))
            self.assertEqual((values.pop("coordinate_path"), values.pop("manifest_path"), values.pop("data_path")),
                             (arm, "manifest.json", "data"))
            self.assertEqual(values, GEOM_RECORDED)


if __name__ == "__main__":
    unittest.main()
