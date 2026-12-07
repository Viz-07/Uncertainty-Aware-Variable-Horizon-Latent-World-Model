import unittest
from unittest.mock import patch

import torch

from worldmodels.config import ModelConfig
from worldmodels.diagnostics import (
    compare_direct_and_iterated,
    evaluate_latent_batches,
    evaluate_uncertainty_regimes,
)
from worldmodels.model import JumpPredictor, Prediction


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


class RecordingPredictor(JumpPredictor):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.calls: list[dict[str, torch.Tensor]] = []

    def forward(
        self,
        z_t: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
        horizon: torch.Tensor,
    ) -> Prediction:
        self.calls.append(
            {
                "z_t": z_t.detach().clone(),
                "actions": actions.detach().clone(),
                "action_mask": action_mask.detach().clone(),
            }
        )
        return super().forward(z_t, actions, action_mask, horizon)


class UncertaintyRegimeDiagnosticTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1)
        self.model = RecordingPredictor(
            ModelConfig(
                latent_tokens=3,
                latent_dim=6,
                action_dim=2,
                max_horizon=4,
                model_dim=24,
                action_heads=4,
                action_layers=1,
                predictor_layers=1,
            )
        ).eval()

    def _batch(self, horizons: list[int]) -> dict[str, torch.Tensor]:
        generator = torch.Generator().manual_seed(41)
        batch_size = len(horizons)
        actions = torch.arange(batch_size * 4 * 2, dtype=torch.float32).reshape(
            batch_size, 4, 2
        ) + 1.0
        horizon_tensor = torch.tensor(horizons, dtype=torch.long)
        mask = torch.arange(4).unsqueeze(0) < horizon_tensor.unsqueeze(1)
        actions = torch.where(
            mask.unsqueeze(-1), actions, torch.full_like(actions, -99.0)
        )
        z_t = torch.randn(batch_size, 3, 6, generator=generator)
        return {
            "z_t": z_t,
            "z_target": z_t
            + 0.1 * torch.randn(batch_size, 3, 6, generator=generator),
            "actions": actions,
            "action_mask": mask,
            "horizon": horizon_tensor,
        }

    def test_horizon_one_random_replacement_changes_actions_and_preserves_padding(
        self,
    ) -> None:
        batch = self._batch([1])
        evaluate_uncertainty_regimes(self.model, [batch], "cpu", seed=17)

        clean, corrupted, noised, negated, ood = self.model.calls
        self.assertFalse(torch.equal(clean["actions"], corrupted["actions"]))
        self.assertTrue(torch.equal(clean["action_mask"], corrupted["action_mask"]))
        self.assertTrue(
            torch.equal(clean["actions"][:, 1:], corrupted["actions"][:, 1:])
        )
        self.assertTrue(torch.equal(clean["actions"], ood["actions"]))
        for variant in (noised, negated):
            self.assertTrue(torch.equal(clean["action_mask"], variant["action_mask"]))
            self.assertTrue(
                torch.equal(clean["actions"][:, 1:], variant["actions"][:, 1:])
            )
        valid = clean["action_mask"].unsqueeze(-1).expand_as(clean["actions"])
        self.assertTrue(
            torch.allclose(clean["actions"][valid], -negated["actions"][valid])
        )
        self.assertTrue(
            torch.equal(clean["actions"][~valid], negated["actions"][~valid])
        )

    def test_longer_horizons_permute_valid_actions_and_preserve_mask_and_padding(
        self,
    ) -> None:
        batch = self._batch([2, 3, 4])
        evaluate_uncertainty_regimes(self.model, [batch], "cpu", seed=23)

        clean, corrupted, _, _, _ = self.model.calls
        self.assertTrue(torch.equal(clean["action_mask"], corrupted["action_mask"]))
        for index, horizon in enumerate(batch["horizon"].tolist()):
            original_actions = clean["actions"][index, :horizon]
            corrupted_actions = corrupted["actions"][index, :horizon]
            self.assertFalse(torch.equal(original_actions, corrupted_actions))
            self.assertEqual(
                sorted(original_actions.tolist()),
                sorted(corrupted_actions.tolist()),
            )
            padding = ~batch["action_mask"][index]
            self.assertTrue(
                torch.equal(
                    clean["actions"][index, padding],
                    corrupted["actions"][index, padding],
                )
            )

    def test_action_corruptions_and_ood_noise_are_seed_reproducible(self) -> None:
        batch = self._batch([1, 2, 4])
        first = evaluate_uncertainty_regimes(self.model, [batch], "cpu", seed=123)
        first_calls = self.model.calls
        self.model.calls = []

        torch.manual_seed(999)
        second = evaluate_uncertainty_regimes(self.model, [batch], "cpu", seed=123)
        self.assertEqual(first, second)
        self.assertEqual(len(first_calls), len(self.model.calls))
        for expected, actual in zip(first_calls, self.model.calls, strict=True):
            for name in expected:
                self.assertTrue(torch.equal(expected[name], actual[name]))
        self.assertFalse(torch.equal(first_calls[0]["z_t"], first_calls[4]["z_t"]))

        self.model.calls = []
        third = evaluate_uncertainty_regimes(self.model, [batch], "cpu", seed=124)
        self.assertNotEqual(first["corruption_seed"], third["corruption_seed"])
        self.assertFalse(
            torch.equal(first_calls[1]["actions"], self.model.calls[1]["actions"])
        )
        self.assertFalse(
            torch.equal(first_calls[4]["z_t"], self.model.calls[4]["z_t"])
        )

    def test_per_horizon_reports_cover_every_observed_horizon(self) -> None:
        batch = self._batch([1, 2, 2, 3, 4])
        report = evaluate_uncertainty_regimes(self.model, [batch], "cpu", seed=31)

        self.assertEqual(set(report["per_horizon"]), {"1", "2", "3", "4"})
        expected_counts = {"1": 1, "2": 2, "3": 1, "4": 1}
        for horizon, expected_count in expected_counts.items():
            metrics = report["per_horizon"][horizon]
            self.assertEqual(metrics["count"], expected_count)
            self.assertEqual(
                set(metrics["regimes"]),
                {
                    "in_distribution",
                    "shuffled_actions",
                    "noised_actions",
                    "negated_actions",
                    "ood_state",
                },
            )
            for regime in metrics["regimes"].values():
                self.assertEqual(regime["count"], expected_count)
            for key in (
                "shuffled_action_detection_auroc",
                "ood_state_detection_auroc",
                "combined_corruption_detection_auroc",
            ):
                self.assertIsNotNone(metrics[key])
                self.assertGreaterEqual(metrics[key], 0.0)
                self.assertLessEqual(metrics[key], 1.0)

    def test_fixed_stop_threshold_is_preserved_without_fitting_quantile(self) -> None:
        batch = self._batch([1, 2])
        fixed_threshold = -0.125
        with patch(
            "worldmodels.diagnostics.select_stop_threshold",
            side_effect=AssertionError("fixed thresholds must not fit a quantile"),
        ):
            regimes = evaluate_uncertainty_regimes(
                self.model,
                [batch],
                "cpu",
                stop_threshold=fixed_threshold,
            )
            latent = evaluate_latent_batches(
                self.model,
                [batch],
                "cpu",
                stop_threshold=fixed_threshold,
            )

        for report in (regimes, latent):
            self.assertEqual(report["stop_threshold"], fixed_threshold)
            self.assertEqual(report["stop_threshold_source"], "fixed_calibration")

    def test_chance_detection_results_are_reported_without_inflation(self) -> None:
        with torch.no_grad():
            self.model.mu_head.weight.zero_()
            self.model.mu_head.bias.zero_()
            self.model.log_var_head.weight.zero_()
            self.model.log_var_head.bias.zero_()
        report = evaluate_uncertainty_regimes(
            self.model,
            [self._batch([1, 2, 3, 4])],
            "cpu",
            seed=53,
        )

        for key in (
            "shuffled_action_detection_auroc",
            "ood_state_detection_auroc",
            "combined_corruption_detection_auroc",
        ):
            self.assertEqual(report[key], 0.5)
        for metrics in report["per_horizon"].values():
            self.assertEqual(metrics["shuffled_action_detection_auroc"], 0.5)
            self.assertEqual(metrics["ood_state_detection_auroc"], 0.5)
            self.assertEqual(metrics["combined_corruption_detection_auroc"], 0.5)


if __name__ == "__main__":
    unittest.main()
