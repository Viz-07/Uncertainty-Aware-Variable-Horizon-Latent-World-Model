import unittest
from dataclasses import replace

import torch
from torch import Tensor

from worldmodels.config import ModelConfig, TrainingConfig
from worldmodels.model import (
    JumpPredictor,
    Prediction,
    corrupt_action_batch,
    jump_loss,
)
from worldmodels.training import train_steps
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

    def test_deterministic_variant_uses_mse_and_zero_uncertainty(self) -> None:
        config = replace(
            self.config,
            deterministic=True,
            cosine_weight=0.0,
            inverse_dynamics_weight=0.0,
        )
        model = JumpPredictor(config)
        prediction = model(
            self.batch["z_t"],
            self.batch["actions"],
            self.batch["action_mask"],
            self.batch["horizon"],
        )
        losses = jump_loss(prediction, self.batch, config)
        expected = 0.5 * (prediction.mu - self.batch["z_target"]).square().mean()
        self.assertTrue(torch.allclose(losses["regression"], expected))
        self.assertTrue(torch.equal(prediction.log_var, torch.zeros_like(prediction.log_var)))
        uncertainty = model.uncertainty(prediction, ManifoldIndex().fit(torch.randn(8, 4, 8)))
        self.assertTrue(torch.equal(uncertainty, torch.zeros_like(uncertainty)))
        losses["loss"].backward()
        self.assertIsNone(model.log_var_head.weight.grad)
        self.assertIsNone(model.log_var_head.bias.grad)

    def test_ensemble_combines_member_means_and_variances(self) -> None:
        config = replace(
            self.config,
            ensemble_size=3,
            min_log_var=-20.0,
            max_log_var=20.0,
        )
        model = JumpPredictor(config).eval()
        prediction = model(
            self.batch["z_t"],
            self.batch["actions"],
            self.batch["action_mask"],
            self.batch["horizon"],
        )
        self.assertEqual(len(prediction.members), 3)
        self.assertEqual(prediction.mu.shape, (3, 4, 8))
        self.assertEqual(prediction.log_var.shape, (3, 4, 8))
        self.assertEqual(prediction.inverse_actions.shape, (3, 8, 3))
        member_mus = torch.stack([member.mu for member in prediction.members])
        member_variances = torch.stack(
            [member.log_var.exp() for member in prediction.members]
        )
        expected_mean = member_mus.mean(dim=0)
        expected_variance = member_variances.mean(dim=0) + member_mus.var(
            dim=0,
            unbiased=False,
        )
        self.assertTrue(torch.allclose(prediction.mu, expected_mean))
        self.assertTrue(torch.allclose(prediction.log_var.exp(), expected_variance))
        self.assertTrue(
            torch.allclose(
                model.uncertainty(prediction),
                expected_variance.mean(dim=(1, 2)),
            )
        )

    def test_ensemble_loss_trains_every_member(self) -> None:
        config = replace(
            self.config,
            ensemble_size=3,
            min_log_var=-20.0,
            max_log_var=20.0,
            cosine_weight=0.0,
            inverse_dynamics_weight=0.0,
        )
        model = JumpPredictor(config)
        prediction = model(
            self.batch["z_t"],
            self.batch["actions"],
            self.batch["action_mask"],
            self.batch["horizon"],
        )
        losses = jump_loss(prediction, self.batch, config)
        target = self.batch["z_target"]

        def nll(mu: Tensor, log_var: Tensor) -> Tensor:
            return 0.5 * ((mu - target).square() / log_var.exp() + log_var).mean()

        expected_regression = config.beta_nll * (
            nll(prediction.mu, prediction.log_var)
            + torch.stack(
                [nll(member.mu, member.log_var) for member in prediction.members]
            ).mean()
        )
        self.assertTrue(
            torch.allclose(losses["regression"], expected_regression)
        )
        losses["loss"].backward()
        for mu_head, log_var_head in zip(model.mu_heads, model.log_var_heads):
            self.assertIsNotNone(mu_head.weight.grad)
            self.assertIsNotNone(log_var_head.weight.grad)
            self.assertTrue(torch.isfinite(mu_head.weight.grad).all())
            self.assertTrue(torch.isfinite(log_var_head.weight.grad).all())

    def test_ensemble_rejects_deterministic_configuration(self) -> None:
        config = replace(self.config, deterministic=True, ensemble_size=3)
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            JumpPredictor(config)

    def test_beta_nll_matches_hand_computed_value_and_gradient(self) -> None:
        config = ModelConfig(
            latent_tokens=1,
            latent_dim=1,
            action_dim=1,
            max_horizon=1,
            beta_nll=0.5,
            cosine_weight=0.0,
            inverse_dynamics_weight=0.0,
        )
        prediction = Prediction(
            mu=torch.tensor([[[2.0]]]),
            log_var=torch.tensor([[[0.0]]], requires_grad=True),
            inverse_actions=torch.zeros(1, 1, 1),
        )
        batch = {
            "z_target": torch.zeros(1, 1, 1),
            "actions": torch.zeros(1, 1, 1),
            "action_mask": torch.ones(1, 1, dtype=torch.bool),
        }
        losses = jump_loss(prediction, batch, config)
        self.assertAlmostEqual(float(losses["regression"].detach()), 1.0)
        losses["regression"].backward()
        self.assertAlmostEqual(float(prediction.log_var.grad), -0.75)

    def test_beta_nll_rejects_invalid_weight(self) -> None:
        config = ModelConfig(beta_nll=0.0)
        prediction = self.model(
            self.batch["z_t"],
            self.batch["actions"],
            self.batch["action_mask"],
            self.batch["horizon"],
        )
        with self.assertRaisesRegex(ValueError, "beta-nll"):
            jump_loss(prediction, self.batch, config)

    def test_action_contrast_evaluates_corrupted_actions_and_trains_variance(self) -> None:
        class CountingPredictor(JumpPredictor):
            def __init__(self, config: ModelConfig) -> None:
                super().__init__(config)
                self.forward_calls = 0

            def forward(self, *args, **kwargs):
                self.forward_calls += 1
                return super().forward(*args, **kwargs)

        config = replace(
            self.config,
            cosine_weight=0.0,
            inverse_dynamics_weight=0.0,
            action_contrast_weight=1.0,
            action_contrast_margin=2.0,
        )
        model = CountingPredictor(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        metrics = train_steps(
            model,
            [self.batch],
            optimizer,
            TrainingConfig(batch_size=3, variance_warmup_steps=0, grad_clip=1.0),
            "cpu",
            num_steps=1,
            action_contrast_seed=7,
        )
        self.assertEqual(model.forward_calls, 2)
        self.assertGreaterEqual(metrics["action_contrast"], 0.0)
        self.assertTrue(torch.isfinite(model.log_var_head.weight.grad).all())
        self.assertGreater(float(model.log_var_head.weight.grad.abs().sum()), 0.0)

    def test_action_contrast_penalizes_per_sample_log_variance_gap(self) -> None:
        class StubPredictor(JumpPredictor):
            def __init__(self, config: ModelConfig, outputs: list[Prediction]) -> None:
                super().__init__(config)
                self.outputs = list(outputs)

            def forward(self, *args, **kwargs) -> Prediction:
                return self.outputs.pop(0)

        config = replace(
            self.config,
            cosine_weight=0.0,
            inverse_dynamics_weight=0.0,
            action_contrast_weight=1.0,
            action_contrast_margin=0.5,
        )
        clean_log_var = torch.zeros(2, 4, 8, requires_grad=True)
        shuffled_log_var = torch.stack(
            [torch.full((4, 8), 1.0), torch.full((4, 8), 0.2)]
        ).requires_grad_(True)
        predictions = [
            Prediction(
                mu=torch.zeros(2, 4, 8),
                log_var=clean_log_var,
                inverse_actions=torch.zeros(2, 8, 3),
            ),
            Prediction(
                mu=torch.zeros(2, 4, 8),
                log_var=shuffled_log_var,
                inverse_actions=torch.zeros(2, 8, 3),
            ),
        ]
        batch = {
            "z_t": torch.randn(2, 4, 8),
            "z_target": torch.zeros(2, 4, 8),
            "actions": torch.randn(2, 8, 3),
            "action_mask": torch.ones(2, 8, dtype=torch.bool),
            "horizon": torch.tensor([8, 8]),
        }
        model = StubPredictor(config, predictions)
        metrics = train_steps(
            model,
            [batch],
            torch.optim.SGD(model.parameters(), lr=0.0),
            TrainingConfig(batch_size=2, variance_warmup_steps=0, grad_clip=1.0),
            "cpu",
            num_steps=1,
            action_contrast_seed=3,
        )
        self.assertAlmostEqual(metrics["action_contrast"], 0.15, places=5)
        scale = 1.0 / (2 * config.latent_tokens * config.latent_dim)
        self.assertTrue(torch.equal(shuffled_log_var.grad[0], torch.zeros(4, 8)))
        self.assertTrue(
            torch.allclose(shuffled_log_var.grad[1], torch.full((4, 8), -scale))
        )
        self.assertTrue(
            torch.allclose(
                clean_log_var.grad[1] - clean_log_var.grad[0],
                torch.full((4, 8), scale),
            )
        )

    def test_corrupt_action_batch_preserves_invalid_positions(self) -> None:
        generator = torch.Generator().manual_seed(19)
        actions = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
        horizons = torch.tensor([2, 4])
        mask = torch.arange(4).unsqueeze(0) < horizons.unsqueeze(1)
        actions = torch.where(mask.unsqueeze(-1), actions, torch.full_like(actions, -99.0))
        corrupted = corrupt_action_batch(actions, mask, horizons, generator)
        self.assertTrue(torch.equal(corrupted[~mask], actions[~mask]))
        self.assertFalse(torch.equal(corrupted[0, :2], actions[0, :2]))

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
