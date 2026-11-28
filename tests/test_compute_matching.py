import unittest

import torch

from worldmodels.compute_matching import (
    PredictorFlopCost,
    allocate_planner_budget,
    audit_paired_sweep,
    calibrate_predictor_flops,
    latent_fingerprint,
)
from worldmodels.config import ModelConfig, PlannerConfig
from worldmodels.model import JumpPredictor


class ComputeMatchingTests(unittest.TestCase):
    def test_budget_allocation_accounts_for_both_adaptive_passes(self) -> None:
        config = PlannerConfig(candidates=8, iterations=3, elites=2)
        cost = PredictorFlopCost(
            batch_one_flops=110,
            batch_two_flops=210,
            intercept=10,
            per_candidate=100,
        )
        allocation = allocate_planner_budget(config, cost, 10_000)
        self.assertEqual(allocation.schedule_passes, 6)
        self.assertLessEqual(allocation.estimated_flops, 10_000)
        self.assertLessEqual(allocation.config.candidates, config.candidates)
        self.assertLessEqual(allocation.config.iterations, config.iterations)
        self.assertLessEqual(allocation.config.elites, allocation.config.candidates)
        self.assertEqual(
            allocation.candidate_evaluations,
            allocation.config.candidates
            * allocation.config.iterations
            * allocation.schedule_passes,
        )

    def test_fixed_schedule_budget_does_not_reserve_a_fine_pass(self) -> None:
        config = PlannerConfig(
            candidates=4,
            iterations=2,
            elites=2,
            stop_threshold=float("inf"),
            min_trusted_steps=0,
        )
        cost = PredictorFlopCost(
            batch_one_flops=110,
            batch_two_flops=210,
            intercept=10,
            per_candidate=100,
        )
        allocation = allocate_planner_budget(config, cost, 1_000)
        self.assertEqual(allocation.schedule_passes, 3)
        self.assertEqual(allocation.config.candidates, 3)
        self.assertEqual(allocation.config.iterations, 1)

    def test_predictor_calibration_is_batch_linear_for_tiny_model(self) -> None:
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
        cost = calibrate_predictor_flops(JumpPredictor(config), config, "cpu")
        self.assertGreater(cost.batch_one_flops, 0)
        self.assertGreater(cost.per_candidate, 0)
        self.assertEqual(
            cost.evaluate(1),
            cost.batch_one_flops,
        )
        self.assertEqual(
            cost.evaluate(2),
            cost.batch_two_flops,
        )

    def test_latent_fingerprints_include_values_and_shapes(self) -> None:
        first = torch.zeros(2, 4)
        self.assertEqual(latent_fingerprint(first), latent_fingerprint(first.clone()))
        self.assertNotEqual(latent_fingerprint(first), latent_fingerprint(first + 1))
        self.assertNotEqual(latent_fingerprint(first), latent_fingerprint(first[0]))

    @staticmethod
    def make_run(
        preset: str,
        predictor_flops: int,
        fingerprint: str = "same",
        trace: list[int] | None = None,
        wall_trace: list[float] | None = None,
    ) -> dict:
        flops_by_plan = [predictor_flops] if trace is None else trace
        seconds_by_plan = [] if wall_trace is None else wall_trace
        return {
            "preset": preset,
            "seed": 0,
            "report": {
                "results": [
                    {
                        "task_id": 1,
                        "episode": 0,
                        "reset_seed": 7,
                        "initial_latent_sha256": fingerprint,
                        "goal_latent_sha256": "goal",
                        "planning_calls": len(flops_by_plan),
                        "planning_seconds": sum(seconds_by_plan),
                        "planning_seconds_by_plan": seconds_by_plan,
                        "predictor_flops": predictor_flops,
                        "predictor_flops_by_plan": flops_by_plan,
                    }
                ]
            },
        }

    def test_paired_audit_accepts_matched_budget_and_marks_wall_time_unmatched(self) -> None:
        report = audit_paired_sweep(
            [self.make_run("a", 900), self.make_run("b", 905)],
            flop_budget=1_000,
            tolerance=0.1,
        )
        self.assertTrue(report["passed"])
        self.assertEqual(report["checked_episode_pairs"], 1)
        self.assertEqual(report["checked_plan_pairs"], 1)
        self.assertFalse(report["wall_clock_matched"])

    def test_paired_audit_rejects_flop_mismatch_and_budget_exceedance(self) -> None:
        mismatch = audit_paired_sweep(
            [self.make_run("a", 900), self.make_run("b", 950)],
            flop_budget=1_000,
            tolerance=0.01,
        )
        self.assertFalse(mismatch["passed"])
        exceeded = audit_paired_sweep(
            [self.make_run("a", 1_100), self.make_run("b", 1_100)],
            flop_budget=1_000,
            tolerance=0.01,
        )
        self.assertFalse(exceeded["passed"])

    def test_paired_audit_validates_wall_budget_and_tolerance(self) -> None:
        runs = [self.make_run("a", 900), self.make_run("b", 900)]
        for budget in (0.0, -1.0, float("inf"), float("nan"), True):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                audit_paired_sweep(
                    runs,
                    flop_budget=1_000,
                    tolerance=0.1,
                    wall_budget=budget,
                )
        for tolerance in (-0.1, float("inf"), float("nan")):
            with self.subTest(tolerance=tolerance), self.assertRaises(ValueError):
                audit_paired_sweep(
                    runs,
                    flop_budget=1_000,
                    tolerance=0.1,
                    wall_budget=0.5,
                    wall_tolerance=tolerance,
                )

    def test_paired_audit_checks_each_plan_instead_of_episode_average(self) -> None:
        report = audit_paired_sweep(
            [
                self.make_run("a", 1_200, trace=[600, 600]),
                self.make_run("b", 1_200, trace=[1_000, 200]),
            ],
            flop_budget=1_000,
            tolerance=0.01,
        )
        self.assertFalse(report["passed"])
        self.assertEqual(report["checked_plan_pairs"], 2)
        self.assertTrue(any("plan 0" in error for error in report["errors"]))

    def test_paired_audit_accepts_matched_wall_budget_and_latencies(self) -> None:
        report = audit_paired_sweep(
            [
                self.make_run(
                    "a", 1_800, trace=[900, 900], wall_trace=[0.50, 0.52]
                ),
                self.make_run(
                    "b", 1_810, trace=[905, 905], wall_trace=[0.51, 0.50]
                ),
            ],
            flop_budget=1_000,
            tolerance=0.1,
            wall_budget=0.6,
            wall_tolerance=0.1,
        )
        self.assertTrue(report["passed"])
        self.assertTrue(report["wall_clock_matched"])
        self.assertEqual(report["checked_wall_plan_pairs"], 2)

    def test_paired_audit_rejects_wall_budget_overrun_and_latency_mismatch(self) -> None:
        exceeded = audit_paired_sweep(
            [
                self.make_run("a", 900, wall_trace=[0.70]),
                self.make_run("b", 900, wall_trace=[0.70]),
            ],
            flop_budget=1_000,
            tolerance=0.1,
            wall_budget=0.6,
            wall_tolerance=0.1,
        )
        self.assertFalse(exceeded["passed"])
        self.assertFalse(exceeded["wall_clock_matched"])
        mismatch = audit_paired_sweep(
            [
                self.make_run("a", 900, wall_trace=[0.50]),
                self.make_run("b", 900, wall_trace=[0.55]),
            ],
            flop_budget=1_000,
            tolerance=0.1,
            wall_budget=0.6,
            wall_tolerance=0.05,
        )
        self.assertFalse(mismatch["passed"])
        self.assertTrue(any("wall time differs" in error for error in mismatch["errors"]))

    def test_paired_audit_rejects_missing_or_inconsistent_wall_trace(self) -> None:
        missing = audit_paired_sweep(
            [self.make_run("a", 900), self.make_run("b", 900, wall_trace=[0.5])],
            flop_budget=1_000,
            tolerance=0.1,
            wall_budget=0.6,
        )
        self.assertFalse(missing["passed"])
        self.assertTrue(any("wall-time evidence" in error for error in missing["errors"]))
        inconsistent = self.make_run("a", 900, wall_trace=[0.5])
        inconsistent["report"]["results"][0]["planning_seconds"] = 0.4
        report = audit_paired_sweep(
            [inconsistent, self.make_run("b", 900, wall_trace=[0.5])],
            flop_budget=1_000,
            tolerance=0.1,
            wall_budget=0.6,
        )
        self.assertFalse(report["passed"])
        self.assertTrue(any("inconsistent aggregate" in error for error in report["errors"]))

    def test_paired_audit_rejects_different_initial_states(self) -> None:
        report = audit_paired_sweep(
            [self.make_run("a", 900), self.make_run("b", 900, "different")],
            flop_budget=1_000,
            tolerance=0.1,
        )
        self.assertFalse(report["passed"])
        self.assertTrue(any("identities" in error for error in report["errors"]))


if __name__ == "__main__":
    unittest.main()
