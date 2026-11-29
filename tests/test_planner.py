import unittest
from unittest.mock import patch

import torch
from torch import nn

from worldmodels.config import PlannerConfig
from worldmodels.experiments import apply_stop_threshold, get_preset
from worldmodels.model import Prediction
from worldmodels.planner import AdaptiveCEMPlanner


class ScriptedPredictor(nn.Module):
    def __init__(self, high_horizon: int, base_uncertainty: float) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.projection = nn.Linear(4, 4, bias=False)
        self.high_horizon = high_horizon
        self.base_uncertainty = base_uncertainty
        self.last_horizon = torch.ones(1, dtype=torch.long)

    def forward(
        self,
        z_t: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
        horizon: torch.Tensor,
    ) -> Prediction:
        self.last_horizon = horizon.detach()
        counts = action_mask.sum(dim=1, keepdim=True).clamp_min(1)
        action_signal = (actions * action_mask.unsqueeze(-1)).sum(dim=1) / counts
        delta = action_signal.mean(dim=-1).view(-1, 1, 1)
        mu = z_t + delta + self.anchor + self.projection(z_t)
        return Prediction(
            mu=mu,
            log_var=torch.zeros_like(mu),
            inverse_actions=actions,
        )

    def uncertainty(self, prediction: Prediction, manifold_index=None) -> torch.Tensor:
        high = self.last_horizon == self.high_horizon
        return torch.where(high, 2.0, self.base_uncertainty)


class AdaptiveCEMPlannerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.z_t = torch.zeros(2, 4)
        self.goal = torch.ones(2, 4)

    def make_planner(
        self,
        model: ScriptedPredictor,
        threshold: float,
        allow_downshift: bool = True,
        time_budget_seconds: float | None = None,
    ) -> AdaptiveCEMPlanner:
        config = PlannerConfig(
            candidates=16,
            iterations=2,
            elites=4,
            stop_threshold=threshold,
            min_trusted_steps=2,
            execute_steps=2,
            initial_std=0.2,
            allow_downshift=allow_downshift,
            time_budget_seconds=time_budget_seconds,
        )
        return AdaptiveCEMPlanner(model, action_dim=2, max_horizon=8, config=config)

    def test_branch_truncates_at_last_trusted_macro_step(self) -> None:
        model = ScriptedPredictor(high_horizon=99, base_uncertainty=0.4)
        result = self.make_planner(model, threshold=1.0).plan(self.z_t, self.goal)
        self.assertFalse(result.downshifted)
        self.assertEqual(result.schedule, (8, 4, 2))
        self.assertEqual(result.trusted_steps, 2)
        self.assertEqual(result.trusted_control_steps, 12)
        self.assertEqual(result.actions.shape, (2, 2))
        self.assertEqual(result.forward_passes, 6)
        self.assertEqual(result.candidate_evaluations, 96)

    def test_planner_downshifts_when_coarse_first_step_is_untrusted(self) -> None:
        model = ScriptedPredictor(high_horizon=8, base_uncertainty=0.2)
        result = self.make_planner(model, threshold=0.5).plan(self.z_t, self.goal)
        self.assertTrue(result.downshifted)
        self.assertEqual(result.schedule, (4, 2, 1))
        self.assertEqual(result.trusted_steps, 2)
        self.assertEqual(result.trusted_control_steps, 6)
        self.assertEqual(result.actions.shape, (2, 2))
        self.assertEqual(result.forward_passes, 12)
        self.assertEqual(result.candidate_evaluations, 192)

    def test_planner_measures_predictor_flops_for_each_schedule_pass(self) -> None:
        coarse_planner = self.make_planner(
            ScriptedPredictor(high_horizon=99, base_uncertainty=0.2),
            threshold=0.5,
        )
        coarse_planner.measure_flops = True
        coarse = coarse_planner.plan(self.z_t, self.goal)
        fine_planner = self.make_planner(
            ScriptedPredictor(high_horizon=8, base_uncertainty=0.2),
            threshold=0.5,
        )
        fine_planner.measure_flops = True
        fine = fine_planner.plan(self.z_t, self.goal)
        self.assertGreater(coarse.predictor_flops, 0)
        self.assertEqual(
            fine.predictor_flops // fine.forward_passes,
            coarse.predictor_flops // coarse.forward_passes,
        )
        self.assertEqual(fine.predictor_flops, coarse.predictor_flops * 2)
        self.assertGreaterEqual(coarse.planner_flops, coarse.predictor_flops)
        self.assertGreaterEqual(fine.planner_flops, fine.predictor_flops)
        self.assertGreaterEqual(fine.planner_flops, coarse.planner_flops * 2)

    def test_no_downshift_retains_truncation_while_no_refinement_scores_full_rollout(
        self,
    ) -> None:
        results = {}
        for name in ("adaptive_no_downshift", "adaptive_no_refinement"):
            preset = get_preset(
                name,
                planner_overrides={
                    "candidates": 16,
                    "iterations": 2,
                    "elites": 4,
                    "execute_steps": 2,
                    "initial_std": 0.2,
                },
            )
            planner = AdaptiveCEMPlanner(
                ScriptedPredictor(high_horizon=2, base_uncertainty=0.2),
                action_dim=2,
                max_horizon=8,
                config=apply_stop_threshold(preset, 0.5),
            )
            results[name] = planner.plan(
                self.z_t,
                self.goal,
                generator=torch.Generator().manual_seed(7),
            )
        truncated = results["adaptive_no_downshift"]
        full = results["adaptive_no_refinement"]
        self.assertEqual(truncated.schedule, (8, 4, 2))
        self.assertEqual(full.schedule, (8, 4, 2))
        self.assertEqual(truncated.trusted_steps, 2)
        self.assertEqual(truncated.trusted_control_steps, 12)
        self.assertEqual(full.trusted_steps, 3)
        self.assertEqual(full.trusted_control_steps, 14)
        self.assertEqual(truncated.forward_passes, full.forward_passes)
        self.assertFalse(truncated.downshifted)
        self.assertFalse(full.downshifted)
        self.assertNotAlmostEqual(float(truncated.score), float(full.score), places=6)

    def test_deadline_stops_between_iterations_after_one_complete_pass(self) -> None:
        planner = self.make_planner(
            ScriptedPredictor(high_horizon=99, base_uncertainty=0.2),
            threshold=0.5,
            time_budget_seconds=0.5,
        )
        with patch("worldmodels.planner.time.perf_counter", side_effect=[0.0, 0.2, 0.6]):
            result = planner.plan(self.z_t, self.goal)
        self.assertTrue(result.deadline_limited)
        self.assertEqual(result.iterations_run, 1)
        self.assertEqual(result.forward_passes, 3)
        self.assertEqual(result.candidate_evaluations, 48)

    def test_deadline_skips_fine_refinement_after_coarse_pass(self) -> None:
        planner = self.make_planner(
            ScriptedPredictor(high_horizon=8, base_uncertainty=0.2),
            threshold=0.5,
            time_budget_seconds=0.5,
        )
        with patch(
            "worldmodels.planner.time.perf_counter",
            side_effect=[0.0, 0.2, 0.6, 0.7],
        ):
            result = planner.plan(self.z_t, self.goal)
        self.assertTrue(result.deadline_limited)
        self.assertFalse(result.downshifted)
        self.assertEqual(result.schedule, (8, 4, 2))
        self.assertEqual(result.iterations_run, 1)
        self.assertEqual(result.forward_passes, 3)

    def test_deadline_is_shared_by_coarse_and_fine_passes(self) -> None:
        planner = self.make_planner(
            ScriptedPredictor(high_horizon=8, base_uncertainty=0.2),
            threshold=0.5,
            time_budget_seconds=0.5,
        )
        with patch(
            "worldmodels.planner.time.perf_counter",
            side_effect=[0.0, 0.2, 0.3, 0.4, 0.45, 0.6, 0.7],
        ):
            result = planner.plan(self.z_t, self.goal)
        self.assertTrue(result.downshifted)
        self.assertTrue(result.deadline_limited)
        self.assertEqual(result.schedule, (4, 2, 1))
        self.assertEqual(result.iterations_run, 3)
        self.assertEqual(result.forward_passes, 9)
        self.assertEqual(result.candidate_evaluations, 144)

    def test_invalid_wall_budget_is_rejected(self) -> None:
        for budget in (0.0, -1.0, float("inf"), float("nan"), True):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                self.make_planner(
                    ScriptedPredictor(high_horizon=99, base_uncertainty=0.2),
                    threshold=0.5,
                    time_budget_seconds=budget,
                )

    def test_planner_can_disable_the_second_planning_pass(self) -> None:
        model = ScriptedPredictor(high_horizon=8, base_uncertainty=0.2)
        result = self.make_planner(
            model,
            threshold=0.5,
            allow_downshift=False,
        ).plan(self.z_t, self.goal)
        self.assertFalse(result.downshifted)
        self.assertEqual(result.schedule, (8, 4, 2))
        self.assertEqual(result.forward_passes, 6)
        self.assertEqual(result.candidate_evaluations, 96)


if __name__ == "__main__":
    unittest.main()
