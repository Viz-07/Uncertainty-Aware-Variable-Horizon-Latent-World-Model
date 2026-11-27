import unittest

import torch

from worldmodels.config import ModelConfig
from worldmodels.model import JumpPredictor, jump_loss
from worldmodels.uncertainty import ManifoldIndex


class JumpPredictorTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.config = ModelConfig(
            latent_tokens=4,
            latent_dim=8,
            action_dim=3,
            max_horizon=8,
            model_dim=32,
            action_heads=4,
            action_layers=1,
            predictor_layers=1,
        )
        self.model = JumpPredictor(self.config)
        batch_size = 3
        horizons = torch.tensor([1, 4, 8])
        mask = torch.arange(self.config.max_horizon).unsqueeze(0) < horizons.unsqueeze(1)
        self.batch = {
            "z_t": torch.randn(batch_size, 4, 8),
            "z_target": torch.randn(batch_size, 4, 8),
            "actions": torch.randn(batch_size, 8, 3),
            "action_mask": mask,
            "horizon": horizons,
        }

    def test_forward_and_loss_shapes(self) -> None:
        prediction = self.model(
            self.batch["z_t"],
            self.batch["actions"],
            self.batch["action_mask"],
            self.batch["horizon"],
        )
        self.assertEqual(prediction.mu.shape, (3, 4, 8))
        self.assertEqual(prediction.log_var.shape, (3, 4, 8))
        self.assertEqual(prediction.inverse_actions.shape, (3, 8, 3))
        self.assertGreaterEqual(
            float(prediction.log_var.min().detach()),
            self.config.min_log_var,
        )
        self.assertLessEqual(
            float(prediction.log_var.max().detach()),
            self.config.max_log_var,
        )
        losses = jump_loss(prediction, self.batch, self.config)
        self.assertTrue(torch.isfinite(losses["loss"]))
        losses["loss"].backward()
        for parameter in self.model.parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_action_chunk_order_changes_the_prediction(self) -> None:
        config = ModelConfig(
            latent_tokens=2,
            latent_dim=4,
            action_dim=2,
            max_horizon=2,
            model_dim=8,
            action_heads=2,
            action_layers=1,
            predictor_layers=1,
        )
        model = JumpPredictor(config).eval()
        z_t = torch.randn(1, 2, 4)
        first = torch.tensor([[[0.2, -0.4], [0.7, 0.3]]])
        second = first.flip(1)
        mask = torch.ones(1, 2, dtype=torch.bool)
        horizon = torch.tensor([2])
        with torch.no_grad():
            first_prediction = model(z_t, first, mask, horizon).mu
            second_prediction = model(z_t, second, mask, horizon).mu
        self.assertFalse(torch.allclose(first_prediction, second_prediction))

    def test_variance_warmup_disables_variance_gradient(self) -> None:
        prediction = self.model(
            self.batch["z_t"],
            self.batch["actions"],
            self.batch["action_mask"],
            self.batch["horizon"],
        )
        losses = jump_loss(prediction, self.batch, self.config, train_variance=False)
        losses["loss"].backward()
        self.assertIsNone(self.model.log_var_head.weight.grad)
        self.assertIsNone(self.model.log_var_head.bias.grad)

    def test_manifold_drift_detects_off_manifold_states(self) -> None:
        reference = torch.randn(12, 4, 8)
        index = ManifoldIndex().fit(reference)
        identical = index.cosine_drift(reference[:3])
        orthogonal = torch.zeros(3, 4, 8)
        orthogonal[:, :, 0] = 1.0
        drifted = index.cosine_drift(orthogonal)
        self.assertLess(float(identical.max()), 1e-5)
        self.assertGreater(float(drifted.min()), float(identical.max()))


if __name__ == "__main__":
    unittest.main()
