import unittest

import torch

from worldmodels.evaluation import (
    EpisodeResult,
    StepResult,
    clustered_episode_confidence_intervals,
    evaluate_episode,
    summarize_episodes,
)
from worldmodels.planner import PlanResult


class FakePlanner:
    def plan(self, z_t, goal_z, generator=None) -> PlanResult:
        return PlanResult(
            actions=torch.ones(2, 1),
            schedule=(2,),
            score=torch.tensor(0.0),
            trusted_steps=1,
            trusted_control_steps=2,
            cumulative_uncertainty=0.2,
            uncertainty_trace=(0.2,),
            downshifted=True,
            predictor_flops=128,
            planner_flops=256,
            iterations_run=2,
            deadline_limited=True,
        )


class EvaluationTests(unittest.TestCase):
    def test_successful_episode_stops_on_done(self) -> None:
        initial = torch.zeros(1, 2)
        goal = torch.ones(1, 2)
        state = {"steps": 0}

        def step(action: torch.Tensor) -> StepResult:
            state["steps"] += 1
            done = state["steps"] == 2
            return StepResult(
                latent=initial + action.sum() * state["steps"],
                reward=1.0,
                done=done,
                success=done,
            )

        result = evaluate_episode(FakePlanner(), initial, goal, step, max_steps=10)
        self.assertTrue(result.success)
        self.assertEqual(result.steps, 2)
        self.assertEqual(result.planning_calls, 1)
        self.assertEqual(result.downshifts, 1)
        self.assertEqual(result.predictor_flops, 128)
        self.assertEqual(result.predictor_flops_by_plan, (128,))
        self.assertEqual(result.planner_flops, 256)
        self.assertEqual(result.planner_flops_by_plan, (256,))
        self.assertEqual(result.decision_flops, 256)
        self.assertEqual(result.decision_flops_by_plan, (256,))
        self.assertAlmostEqual(result.decision_seconds, result.planning_seconds)
        self.assertEqual(result.deadline_limited_plans, 1)
        self.assertEqual(len(result.planning_seconds_by_plan), 1)
        self.assertAlmostEqual(
            result.planning_seconds,
            sum(result.planning_seconds_by_plan),
        )
        self.assertGreaterEqual(result.planning_seconds, 0.0)
        self.assertEqual(result.mean_trusted_steps, 1.0)

    def test_decision_cycle_includes_reset_and_step_encoding(self) -> None:
        initial = torch.zeros(1, 2)
        state = {"steps": 0}

        def step(action: torch.Tensor) -> StepResult:
            state["steps"] += 1
            count = state["steps"]
            return StepResult(
                latent=initial,
                reward=0.0,
                done=count == 2,
                success=count == 2,
                encoder_flops=5 if count == 1 else 7,
                encoder_seconds=0.02 if count == 1 else 0.03,
            )

        result = evaluate_episode(
            FakePlanner(),
            initial,
            torch.ones(1, 2),
            step,
            max_steps=10,
            initial_encoder_flops=11,
            initial_encoder_seconds=0.01,
        )
        self.assertEqual(result.reset_encoder_flops, 11)
        self.assertEqual(result.encoder_flops, 23)
        self.assertEqual(result.encoder_flops_by_step, (5, 7))
        self.assertEqual(result.decision_flops, 279)
        self.assertEqual(result.decision_flops_by_plan, (279,))
        self.assertAlmostEqual(result.encoder_seconds, 0.06)
        self.assertAlmostEqual(
            result.decision_seconds, result.planning_seconds + 0.06
        )
        summary = summarize_episodes([result])
        self.assertEqual(summary["decision_flops_per_step"], 279 / 2)
        self.assertAlmostEqual(
            summary["mean_decision_ms"], 1000.0 * result.decision_seconds
        )

    def test_failed_terminal_state_does_not_continue_stepping(self) -> None:
        initial = torch.zeros(1, 2)
        goal = torch.ones(1, 2)
        state = {"steps": 0}

        def step(action: torch.Tensor) -> StepResult:
            state["steps"] += 1
            return StepResult(latent=initial, reward=0.0, done=True, success=False)

        result = evaluate_episode(FakePlanner(), initial, goal, step, max_steps=10)
        self.assertFalse(result.success)
        self.assertEqual(result.steps, 1)
        self.assertEqual(state["steps"], 1)

    def test_summary_aggregates_metrics(self) -> None:
        first = evaluate_episode(
            FakePlanner(),
            torch.zeros(1, 2),
            torch.ones(1, 2),
            lambda action: StepResult(torch.ones(1, 2), 1.0, True, True),
        )
        summary = summarize_episodes([first, first])
        self.assertEqual(summary["success_rate"], 1.0)
        self.assertEqual(summary["mean_steps"], 1.0)
        self.assertEqual(summary["mean_downshifts"], 1.0)
    def test_clustered_confidence_intervals_are_reproducible(self) -> None:
        episodes = [
            EpisodeResult(
                success=success,
                steps=steps,
                total_reward=float(steps),
                planning_seconds=0.01 * steps,
                planning_calls=steps,
                downshifts=0,
                mean_trusted_steps=1.0,
                forward_passes=steps * 2,
                candidate_evaluations=steps * 4,
                predictor_flops=steps * 100,
            )
            for success, steps in ((True, 1), (True, 3), (False, 2), (False, 4))
        ]
        labels = ["task-a", "task-a", "task-b", "task-b"]
        report = clustered_episode_confidence_intervals(
            episodes, labels, n_resamples=64, confidence=0.8, seed=9
        )
        repeated = clustered_episode_confidence_intervals(
            episodes, labels, n_resamples=64, confidence=0.8, seed=9
        )
        self.assertEqual(report, repeated)
        self.assertTrue(report["available"])
        self.assertEqual(report["cluster_count"], 2)
        self.assertIn("success_rate", report["metrics"])
        self.assertIn("mean_planning_ms", report["metrics"])
        self.assertIn("predictor_flops_per_step", report["metrics"])
        for interval in report["metrics"].values():
            self.assertLessEqual(interval["lower"], interval["upper"])

    def test_clustered_confidence_intervals_report_single_cluster_as_unavailable(self) -> None:
        episode = EpisodeResult(
            success=True,
            steps=1,
            total_reward=1.0,
            planning_seconds=0.01,
            planning_calls=1,
            downshifts=0,
            mean_trusted_steps=1.0,
            forward_passes=2,
            candidate_evaluations=4,
            predictor_flops=100,
        )
        report = clustered_episode_confidence_intervals(
            [episode, episode], ["only-task", "only-task"], n_resamples=8
        )
        self.assertFalse(report["available"])
        self.assertEqual(report["cluster_count"], 1)
        self.assertEqual(report["metrics"], {})


if __name__ == "__main__":
    unittest.main()
