import unittest

import torch

from worldmodels.compute_matching import (
    COMPUTE_FLOP_BACKEND,
    COMPUTE_PROFILE_VERSION,
    COMPUTE_SCOPE,
    PredictorFlopCost,
    allocate_planner_budget,
    audit_cross_representation_reports,
    audit_paired_sweep,
    calibrate_predictor_flops,
    latent_fingerprint,
    mapping_fingerprint,
    value_fingerprint,
)
from worldmodels.config import ModelConfig, PlannerConfig
from worldmodels.model import JumpPredictor


def _add_decision_cycle_profile(report: dict, *, baseline: bool) -> None:
    planner_flops = 900 if baseline else 800
    predictor_flops = 900 if baseline else 600
    encoder_flops = 0 if baseline else 100
    report.update(
        compute_profile_version=COMPUTE_PROFILE_VERSION,
        compute_scope=COMPUTE_SCOPE,
        compute_flop_backend=COMPUTE_FLOP_BACKEND,
        compute_measurement={
            "planner_flops": (
                "whole_tdmpc2_agent_act"
                if baseline
                else "whole_adaptive_cem_planner"
            ),
            "planner_flops_measured": True,
            "encoder_flops_measured": True,
            "raw_state_encoding_flops": 0 if baseline else None,
            "raw_state_encoding_seconds_measured": baseline,
        },
    )
    row = report["results"][0]
    row.update(
        steps=1,
        planning_calls=1,
        predictor_flops=predictor_flops,
        predictor_flops_by_plan=[predictor_flops],
        planner_flops=planner_flops,
        planner_flops_by_plan=[planner_flops],
        planning_seconds=0.04,
        planning_seconds_by_plan=[0.04],
        reset_encoder_flops=encoder_flops,
        reset_encoder_seconds=0.005,
        encoder_flops=encoder_flops,
        encoder_flops_by_step=[0],
        encoder_seconds=0.01,
        encoder_seconds_by_step=[0.005],
        decision_flops=900,
        decision_flops_by_plan=[900],
        decision_seconds=0.05,
        decision_seconds_by_plan=[0.05],
    )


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

    def test_paired_audit_accepts_matched_budget_and_marks_wall_time_unmatched(
        self,
    ) -> None:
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

    def test_paired_audit_rejects_wall_budget_overrun_and_latency_mismatch(
        self,
    ) -> None:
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

    def test_value_fingerprints_are_deterministic_and_type_sensitive(self) -> None:
        first = {"b": torch.tensor([1, 2]), "a": [True, None]}
        reordered = {"a": [True, None], "b": torch.tensor([1, 2])}
        self.assertEqual(mapping_fingerprint(first), mapping_fingerprint(reordered))
        self.assertEqual(
            value_fingerprint(torch.tensor([1, 2])),
            value_fingerprint(torch.tensor([1, 2])),
        )
        self.assertNotEqual(value_fingerprint(1), value_fingerprint(1.0))
        self.assertNotEqual(
            value_fingerprint(torch.tensor([1, 2])),
            value_fingerprint(torch.tensor([2, 1])),
        )

    @staticmethod
    def make_ogbench_comparison_report(
        *,
        baseline: bool = False,
        initial: str = "a" * 64,
        goal: str = "b" * 64,
        reset_seed: int = 0,
        task_id: int = 1,
    ) -> dict:
        report = {
            "benchmark": "ogbench",
            "env_name": "visual-cube-single-play-v0",
            "seed": 0,
            "episodes": 1,
            "task_ids": [task_id],
            "reset_identity_protocol": (
                "ogbench_privileged_reset_state_and_simulator_goal_targets_with_seeded_numpy_noise"
            ),
            "results": [
                {
                    "task_id": task_id,
                    "episode": 0,
                    "reset_seed": reset_seed,
                    "initial_environment_sha256": initial,
                    "goal_environment_sha256": goal,
                }
            ],
        }
        if baseline:
            report["baseline_id"] = "tdmpc2"
        _add_decision_cycle_profile(report, baseline=baseline)
        return report

    def test_cross_representation_ogbench_identity_audit_does_not_promote_comparison(
        self,
    ) -> None:
        learned = self.make_ogbench_comparison_report()
        baseline = self.make_ogbench_comparison_report(baseline=True)
        report = audit_cross_representation_reports(learned, baseline)
        self.assertTrue(report["passed"])
        self.assertEqual(report["checked_episode_pairs"], 1)
        self.assertEqual(report["checked_initial_identities"], 1)
        self.assertEqual(report["checked_goal_identities"], 1)
        self.assertFalse(report["compute_match_verified"])
        self.assertFalse(report["scientific_comparison_eligible"])
        self.assertTrue(report["compute_profile_verified"])

    def test_cross_representation_compute_audit_requires_both_matched_budgets(
        self,
    ) -> None:
        learned = self.make_ogbench_comparison_report()
        baseline = self.make_ogbench_comparison_report(baseline=True)
        matched = audit_cross_representation_reports(
            learned,
            baseline,
            decision_flop_budget=1_000,
            decision_wall_budget=0.06,
        )
        self.assertTrue(matched["passed"])
        self.assertTrue(matched["compute_profile_verified"])
        self.assertTrue(matched["compute_match_verified"])
        self.assertTrue(matched["scientific_comparison_eligible"])
        self.assertIsNone(matched["comparison_blocker"])
        self.assertEqual(matched["compute_budget_audit"]["checked_decision_plan_pairs"], 2)
        self.assertEqual(
            matched["compute_budget_audit"]["learned_mean_decision_flops_per_plan"],
            900,
        )

        for budgets in (
            {"decision_flop_budget": 1_000},
            {"decision_wall_budget": 0.06},
        ):
            with self.subTest(budgets=budgets):
                incomplete = audit_cross_representation_reports(
                    learned, baseline, **budgets
                )
                self.assertFalse(incomplete["compute_match_verified"])
                self.assertFalse(incomplete["scientific_comparison_eligible"])

    def test_cross_representation_compute_audit_rejects_budget_mismatch(
        self,
    ) -> None:
        learned = self.make_ogbench_comparison_report()
        baseline = self.make_ogbench_comparison_report(baseline=True)
        row = baseline["results"][0]
        row.update(
            predictor_flops=1_800,
            predictor_flops_by_plan=[1_800],
            planner_flops=1_800,
            planner_flops_by_plan=[1_800],
            decision_flops=1_800,
            decision_flops_by_plan=[1_800],
        )
        report = audit_cross_representation_reports(
            learned,
            baseline,
            decision_flop_budget=1_000,
            decision_wall_budget=0.06,
        )
        self.assertTrue(report["passed"])
        self.assertTrue(report["compute_profile_verified"])
        self.assertFalse(report["compute_match_verified"])
        self.assertFalse(report["scientific_comparison_eligible"])
        self.assertTrue(
            any("exceeded the decision-FLOP budget" in error for error in report["errors"])
        )
        self.assertTrue(
            any("not matched" in error for error in report["errors"])
        )

    def test_cross_representation_compute_audit_rejects_incomplete_profile(
        self,
    ) -> None:
        learned = self.make_ogbench_comparison_report()
        baseline = self.make_ogbench_comparison_report(baseline=True)
        baseline["results"][0]["decision_flops_by_plan"] = []
        report = audit_cross_representation_reports(
            learned,
            baseline,
            decision_flop_budget=1_000,
            decision_wall_budget=0.06,
        )
        self.assertFalse(report["compute_profile_verified"])
        self.assertFalse(report["compute_match_verified"])
        self.assertTrue(
            any("decision_flops_by_plan" in error for error in report["errors"])
        )

    def test_cross_representation_compute_audit_validates_budget_arguments(
        self,
    ) -> None:
        learned = self.make_ogbench_comparison_report()
        baseline = self.make_ogbench_comparison_report(baseline=True)
        for budgets in (
            {"decision_flop_budget": 0},
            {"decision_flop_budget": True},
            {"decision_wall_budget": 0.0},
            {"decision_flop_tolerance": -0.1},
            {"decision_wall_tolerance": float("nan")},
        ):
            with self.subTest(budgets=budgets), self.assertRaises(ValueError):
                audit_cross_representation_reports(
                    learned, baseline, **budgets
                )

    def test_cross_representation_ogbench_audit_rejects_identity_mismatches(
        self,
    ) -> None:
        learned = self.make_ogbench_comparison_report()
        for changes in (
            {"initial": "c" * 64},
            {"goal": "c" * 64},
            {"reset_seed": 8},
            {"task_id": 2},
        ):
            with self.subTest(changes=changes):
                baseline = self.make_ogbench_comparison_report(baseline=True, **changes)
                report = audit_cross_representation_reports(learned, baseline)
                self.assertFalse(report["passed"])
                self.assertTrue(report["errors"])

    def test_cross_representation_ogbench_requires_environment_and_sha256_evidence(
        self,
    ) -> None:
        learned = self.make_ogbench_comparison_report()
        for changes in (
            {"env_name": None},
            {"env_name": "   "},
            {"env_name": "visual-not-a-real-environment-play-v0"},
            {"initial": ""},
            {"initial": "A" * 64},
            {"goal": "a" * 63},
        ):
            with self.subTest(changes=changes):
                baseline = self.make_ogbench_comparison_report(baseline=True)
                if "env_name" in changes:
                    baseline.update(changes)
                else:
                    field = {
                        "initial": "initial_environment_sha256",
                        "goal": "goal_environment_sha256",
                    }[next(iter(changes))]
                    baseline["results"][0][field] = next(iter(changes.values()))
                report = audit_cross_representation_reports(learned, baseline)
                self.assertFalse(report["passed"])
                self.assertTrue(report["errors"])

    def test_cross_representation_rejects_incomplete_or_unscheduled_evidence(
        self,
    ) -> None:
        learned = self.make_ogbench_comparison_report()
        baseline = self.make_ogbench_comparison_report(baseline=True)
        cases = (
            ("episodes", 2, "declared 2 episodes"),
            ("episodes", 0, "declared episode count"),
            ("task_ids", [], "canonical task_ids"),
            ("reset_seed", 1, "reset_seed = seed + episode"),
        )
        for field, value, message in cases:
            with self.subTest(field=field, value=value):
                changed = self.make_ogbench_comparison_report(baseline=True)
                if field == "reset_seed":
                    changed["results"][0][field] = value
                else:
                    changed[field] = value
                report = audit_cross_representation_reports(learned, changed)
                self.assertFalse(report["passed"])
                self.assertTrue(any(message in error for error in report["errors"]))

        truncated = self.make_ogbench_comparison_report(baseline=True)
        second_episode = {**truncated["results"][0], "episode": 1, "reset_seed": 1}
        truncated["results"].append(second_episode)
        truncated["episodes"] = 2
        truncated["results"] = truncated["results"][1:]
        truncated["episodes"] = 1
        report = audit_cross_representation_reports(learned, truncated)
        self.assertFalse(report["passed"])
        self.assertTrue(
            any("truncated or has unscheduled" in error for error in report["errors"])
        )

        learned["results"] = []
        report = audit_cross_representation_reports(learned, baseline)
        self.assertFalse(report["passed"])
        self.assertTrue(any("no episode results" in error for error in report["errors"]))

    def test_cross_representation_rejects_contradictory_wrapper_seed(self) -> None:
        for benchmark in ("ogbench", "metaworld"):
            with self.subTest(benchmark=benchmark):
                make_report = (
                    self.make_ogbench_comparison_report
                    if benchmark == "ogbench"
                    else self.make_metaworld_comparison_report
                )
                learned = make_report()
                baseline = make_report(baseline=True)
                learned["seed"] = 1
                report = audit_cross_representation_reports(
                    {"seed": 0, "report": learned}, baseline
                )
                self.assertFalse(report["passed"])
                self.assertIn(
                    "learned sweep wrapper and report seeds disagree",
                    report["errors"],
                )

    @staticmethod
    def make_metaworld_comparison_report(
        *,
        baseline: bool = False,
        initial: str = "d" * 64,
        goal: str | None = "e" * 64,
        provenance: bool = True,
        target_verified: bool = True,
        artifact_version: int = 2,
    ) -> dict:
        report = {
            "benchmark": "metaworld",
            "seed": 0,
            "episodes": 1,
            "tasks": ["reach-v3"],
            "reset_identity_protocol": (
                "metaworld_v3_privileged_simulator_goal_and_goal_observation_provenance"
            ),
            "environment_version_match": "verified",
            "goal_target_protocol": "cached_goal_positions_applied_to_simulator",
            "results": [
                {
                    "task": "reach-v3",
                    "episode": 0,
                    "reset_seed": 0,
                    "initial_observation_sha256": initial,
                    "initial_environment_sha256": initial,
                    "goal_environment_sha256": goal,
                    "goal_observation_sha256": goal,
                    "goal_provenance_verified": provenance,
                    "goal_target_verified": target_verified,
                }
            ],
        }
        if not baseline:
            report["goal_artifact_format_version"] = artifact_version
        if baseline:
            report["baseline_id"] = "tdmpc2"
        _add_decision_cycle_profile(report, baseline=baseline)
        return report

    def test_cross_representation_metaworld_requires_goal_provenance(self) -> None:
        learned = self.make_metaworld_comparison_report(provenance=False)
        baseline = self.make_metaworld_comparison_report(baseline=True)
        report = audit_cross_representation_reports(learned, baseline)
        self.assertFalse(report["passed"])
        self.assertTrue(
            any("raw goal provenance" in error for error in report["errors"])
        )

    def test_cross_representation_metaworld_requires_goal_target_binding(self) -> None:
        learned = self.make_metaworld_comparison_report(target_verified=False)
        baseline = self.make_metaworld_comparison_report(baseline=True)
        report = audit_cross_representation_reports(learned, baseline)
        self.assertFalse(report["passed"])
        self.assertTrue(
            any("simulator target binding" in error for error in report["errors"])
        )

    def test_cross_representation_metaworld_requires_baseline_target_binding(
        self,
    ) -> None:
        learned = self.make_metaworld_comparison_report()
        baseline = self.make_metaworld_comparison_report(
            baseline=True, target_verified=False
        )
        report = audit_cross_representation_reports(learned, baseline)
        self.assertFalse(report["passed"])
        self.assertTrue(
            any("baseline goal lacks simulator target binding" in error for error in report["errors"])
        )

    def test_cross_representation_metaworld_requires_version_two_goal_artifact(
        self,
    ) -> None:
        learned = self.make_metaworld_comparison_report(artifact_version=1)
        baseline = self.make_metaworld_comparison_report(baseline=True)
        report = audit_cross_representation_reports(learned, baseline)
        self.assertFalse(report["passed"])
        self.assertTrue(
            any("format version 2" in error for error in report["errors"])
        )

    def test_cross_representation_rejects_tdmpc2_on_both_sides(self) -> None:
        baseline = self.make_metaworld_comparison_report(baseline=True)
        report = audit_cross_representation_reports(baseline, baseline)
        self.assertFalse(report["passed"])
        self.assertTrue(
            any("must not identify itself as TD-MPC2" in error for error in report["errors"])
        )

    def test_cross_representation_metaworld_accepts_only_verified_full_identity(
        self,
    ) -> None:
        learned = self.make_metaworld_comparison_report()
        baseline = self.make_metaworld_comparison_report(baseline=True)
        self.assertTrue(audit_cross_representation_reports(learned, baseline)["passed"])
        baseline["environment_version_match"] = "unverified"
        baseline["results"][0]["goal_environment_sha256"] = "f" * 64
        report = audit_cross_representation_reports(learned, baseline)
        self.assertFalse(report["passed"])
        self.assertTrue(
            any("environment versions" in error for error in report["errors"])
        )
        self.assertTrue(
            any("mismatched goal_environment_sha256" in error for error in report["errors"])
        )


    def test_cross_representation_metaworld_ignores_unrelated_task_ids(self) -> None:
        learned = self.make_metaworld_comparison_report()
        baseline = self.make_metaworld_comparison_report(baseline=True)
        learned["tasks"] = ["reach-v3"]
        baseline["tasks"] = ["push-v3"]
        for report in (learned, baseline):
            report["results"][0]["task_id"] = 99
            report["results"][0]["task"] = report["tasks"][0]
        result = audit_cross_representation_reports(learned, baseline)
        self.assertFalse(result["passed"])
        self.assertTrue(
            any(
                "task/episode/reset identities do not match" in error
                for error in result["errors"]
            )
        )

    def test_cross_representation_metaworld_rejects_malformed_goal_digest(self) -> None:
        learned = self.make_metaworld_comparison_report()
        baseline = self.make_metaworld_comparison_report(baseline=True)
        baseline["results"][0]["goal_observation_sha256"] = "not-a-sha256"
        report = audit_cross_representation_reports(learned, baseline)
        self.assertFalse(report["passed"])
        self.assertTrue(
            any("non-canonical SHA-256" in error for error in report["errors"])
        )
        learned["results"][0]["goal_observation_sha256"] = "not-a-sha256"
        report = audit_cross_representation_reports(learned, baseline)
        self.assertFalse(report["passed"])
        self.assertTrue(
            any("goal observation lacks a canonical" in error for error in report["errors"])
        )


if __name__ == "__main__":
    unittest.main()
