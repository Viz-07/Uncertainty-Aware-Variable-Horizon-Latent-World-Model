import unittest

import torch

from worldmodels.config import ModelConfig
from worldmodels.diagnostics import compare_direct_and_iterated
from worldmodels.model import JumpPredictor


class RolloutDiagnosticTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1)
        self.model = JumpPredictor(
            ModelConfig(
                latent_tokens=3,
                latent_dim=6,
                action_dim=2,
                max_horizon=8,
                model_dim=24,
                action_heads=4,
                action_layers=1,
                predictor_layers=1,
            )
        ).eval()

    def test_one_step_paths_match_exactly(self) -> None:
        self.model.train()
        z_t = torch.randn(2, 3, 6)
        actions = torch.randn(2, 4, 2)
        target = torch.randn(2, 3, 6)
        result = compare_direct_and_iterated(self.model, z_t, actions, target, horizon=1)
        self.assertTrue(torch.allclose(result["direct_cosine"], result["iterated_cosine"]))
        self.assertTrue(torch.allclose(result["improvement"], torch.zeros(2)))
        self.assertTrue(self.model.training)

    def test_multi_step_paths_return_finite_metrics(self) -> None:
        z_t = torch.randn(2, 3, 6)
        actions = torch.randn(2, 4, 2)
        target = torch.randn(2, 3, 6)
        result = compare_direct_and_iterated(self.model, z_t, actions, target, horizon=4)
        for value in result.values():
            self.assertEqual(value.shape, (2,))
            self.assertTrue(torch.isfinite(value).all())


if __name__ == "__main__":
    unittest.main()
