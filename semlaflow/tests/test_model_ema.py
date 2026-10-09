import unittest

import torch

from semlaflow.models.fm import Integrator, MolecularCFM
from semlaflow.models.semla import MolecularGenerator
from semlaflow.util.tokeniser import Vocabulary


class _TinyGenerator(MolecularGenerator):
    def __init__(self):
        super().__init__(test_generator=True)
        self.projection = torch.nn.Linear(2, 2)

    def forward(
        self,
        coords,
        inv_feats,
        edge_feats=None,
        cond_coords=None,
        cond_atomics=None,
        cond_bonds=None,
        atom_mask=None,
    ):
        return self.projection(inv_feats)


class ModelEmaTests(unittest.TestCase):
    def _build_model(self):
        return MolecularCFM(
            _TinyGenerator(),
            Vocabulary(["H"]),
            lr=3e-4,
            integrator=Integrator(steps=1, type_strategy="uniform-sample", bond_strategy="uniform-sample"),
            pairwise_metrics=False,
            use_ema=True,
            compile_model=False,
            self_condition=False,
        )

    def test_ema_copy_is_not_trainable(self):
        model = self._build_model()

        self.assertTrue(all(parameter.requires_grad for parameter in model.gen.parameters()))
        self.assertTrue(all(not parameter.requires_grad for parameter in model.ema_gen.parameters()))

    def test_frozen_ema_still_updates_explicitly(self):
        model = self._build_model()
        with torch.no_grad():
            for parameter in model.gen.parameters():
                parameter.add_(1.0)

        model.ema_gen.update_parameters(model.gen)

        for current, averaged in zip(model.gen.parameters(), model.ema_gen.module.parameters()):
            self.assertTrue(torch.equal(current, averaged))
            self.assertFalse(averaged.requires_grad)


if __name__ == "__main__":
    unittest.main()
