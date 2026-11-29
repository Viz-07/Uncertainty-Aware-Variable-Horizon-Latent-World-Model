import hashlib
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from worldmodels.__main__ import (
    run_audit_tdmpc2_comparison,
    run_eval_tdmpc2_metaworld,
    run_eval_tdmpc2_ogbench,
)
from worldmodels.baselines.tdmpc2_eval import (
    RawStateEnvironment,
    evaluate_tdmpc2_metaworld,
    evaluate_tdmpc2_ogbench,
)


class FakeAgent:
    def __init__(self, input_size: int = 4) -> None:
        self.device = torch.device("cpu")
        self.cfg = SimpleNamespace(
            obs="state",
            obs_shape={"state": [input_size]},
            mpc=True,
            multitask=False,
            horizon=3,
            iterations=2,
            num_samples=8,
            num_elites=2,
            num_pi_trajs=1,
            action_dim=2,
            episodic=False,
            min_std=0.05,
            max_std=2.0,
            temperature=0.5,
        )
        self.calls = []

    def act(self, obs, t0=False, eval_mode=False, task=None):
        self.calls.append((obs.clone(), t0, eval_mode, task))
        return torch.tensor([0.25, -0.25])


class FakeFlopAgent(FakeAgent):
    def __init__(self, input_size: int = 4) -> None:
        super().__init__(input_size)
        self.projection = torch.nn.Linear(input_size, 2, bias=False)

    def act(self, obs, t0=False, eval_mode=False, task=None):
        self.calls.append((obs.clone(), t0, eval_mode, task))
        return self.projection(obs)


class FakeOGBenchEnvironment:
    def __init__(self) -> None:
        self.action_space = SimpleNamespace(
            shape=(2,),
            low=np.full(2, -1.0, dtype=np.float32),
            high=np.full(2, 1.0, dtype=np.float32),
        )
        self.reset_calls = []
        self.closed = False

    def reset(self, *, seed, options):
        self.reset_calls.append((seed, options))
        return (
            np.zeros(2, dtype=np.float32),
            {
                "qpos": np.array([seed, 0.0], dtype=np.float32),
                "qvel": np.zeros(2, dtype=np.float32),
                "goal": np.ones(2, dtype=np.float32),
            },
        )

    def step(self, action):
        return np.full(2, 2.0, dtype=np.float32), 1.0, False, False, {"success": True}

    def close(self):
        self.closed = True


class FakeStochasticOGBenchEnvironment(FakeOGBenchEnvironment):
    def __init__(self) -> None:
        super().__init__()
        self.state = np.zeros(2, dtype=np.float32)
        self.history = []
        self.noise_history = []

    def reset(self, *, seed, options):
        self.reset_calls.append((seed, options))
        self.state = np.random.uniform(size=2).astype(np.float32)
        self.history = []
        self.noise_history = []
        return self.state.copy(), {
            "qpos": self.state.copy(),
            "qvel": np.zeros(2, dtype=np.float32),
            "goal": np.random.uniform(size=2).astype(np.float32),
        }

    def step(self, action):
        self.state = self.state + np.asarray(action, dtype=np.float32)
        noise = np.random.normal(size=2).astype(np.float32)
        self.noise_history.append(noise.copy())
        self.state = self.state + noise
        self.history.append(self.state.copy())
        return self.state.copy(), 1.0, False, False, {"success": False}


class FakeMetaWorldEnvironment:
    def __init__(self) -> None:
        self.action_space = SimpleNamespace(
            shape=(2,),
            low=np.full(2, -1.0, dtype=np.float32),
            high=np.full(2, 1.0, dtype=np.float32),
        )
        self.reset_calls = []
        self.step_calls = 0
        self.closed = False
        self._target_pos = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    def reset(self, *, seed, options):
        self.reset_calls.append((seed, options))
        return np.arange(4, dtype=np.float32), {}

    def _get_pos_goal(self):
        return self._target_pos

    def _get_obs(self):
        return np.arange(4, dtype=np.float32)

    def step(self, action):
        self.step_calls += 1
        return (
            np.arange(4, dtype=np.float32),
            1.0,
            False,
            False,
            {"success": self.step_calls >= 2},
        )

    def close(self):
        self.closed = True


def ogbench_comparison_report(
    *,
    baseline=False,
    initial="a" * 64,
    goal="b" * 64,
    task_id=1,
    episode=0,
    reset_seed=5,
):
    report = {
        "benchmark": "ogbench",
        "env_name": "visual-cube-single-play-v0",
        "seed": 5,
        "episodes": 1,
        "task_ids": [task_id],
        "reset_identity_protocol": (
            "ogbench_privileged_reset_state_and_simulator_goal_targets_with_seeded_numpy_noise"
        ),
        "results": [
            {
                "task_id": task_id,
                "episode": episode,
                "reset_seed": reset_seed,
                "initial_environment_sha256": initial,
                "goal_environment_sha256": goal,
            }
        ],
    }
    if baseline:
        report["baseline_id"] = "tdmpc2"
    return report


class TDMPC2EvaluationTests(unittest.TestCase):
    def test_ogbench_raw_goal_concatenation_and_reset_identity(self) -> None:
        agent = FakeAgent(input_size=4)
        env = FakeOGBenchEnvironment()
        report = evaluate_tdmpc2_ogbench(
            agent,
            "visual-cube-single-play-v0",
            provenance={"source_revision": "test"},
            episodes=2,
            max_steps=1,
            seed=5,
            env_factory=lambda *args, **kwargs: env,
            bootstrap_resamples=10,
        )
        self.assertTrue(env.closed)
        self.assertEqual([call[0] for call in env.reset_calls], [5, 6])
        self.assertEqual([call[1] for call in agent.calls], [True, True])
        self.assertTrue(
            torch.equal(agent.calls[0][0], torch.tensor([0.0, 0.0, 1.0, 1.0]))
        )
        self.assertEqual(report["representation_id"], "raw_state_plus_goal")
        self.assertEqual(report["benchmark"], "ogbench")
        self.assertEqual(
            report["reset_identity_protocol"],
            "ogbench_privileged_reset_state_and_simulator_goal_targets_with_seeded_numpy_noise",
        )
        self.assertIsNotNone(report["results"][0]["initial_environment_sha256"])
        self.assertIsNotNone(report["results"][0]["goal_environment_sha256"])
        self.assertEqual(report["compute_scope"], "planner_and_observation_encoding")
        self.assertEqual(
            report["compute_flop_backend"],
            "torch.utils.flop_counter.FlopCounterMode",
        )
        self.assertFalse(report["paired_comparison_eligible"])
        self.assertEqual(
            report["scientific_status"], "engineering_evaluation_not_promoted"
        )
        self.assertEqual(report["summary"]["success_rate"], 1.0)
        self.assertEqual(report["results"][0]["task_id"], 1)
        self.assertEqual(report["results"][0]["reset_seed"], 5)
        self.assertIsNotNone(report["results"][0]["goal_observation_sha256"])
        episode = report["results"][0]
        self.assertEqual(episode["decision_flops"], 0)
        self.assertEqual(episode["decision_flops_by_plan"], (0,))
        self.assertEqual(len(episode["decision_seconds_by_plan"]), 1)
        self.assertAlmostEqual(
            episode["decision_seconds"],
            episode["planning_seconds"] + episode["encoder_seconds"],
        )
        self.assertIn("mean_decision_ms", report["summary"])

    def test_measured_ogbench_profile_counts_whole_agent_act(self) -> None:
        report = evaluate_tdmpc2_ogbench(
            FakeFlopAgent(),
            "visual-cube-single-play-v0",
            provenance={"source_revision": "test"},
            episodes=1,
            max_steps=1,
            seed=5,
            measure_flops=True,
            env_factory=lambda *args, **kwargs: FakeOGBenchEnvironment(),
            bootstrap_resamples=10,
        )
        episode = report["results"][0]
        self.assertEqual(report["compute_profile_version"], "decision-cycle-v1")
        self.assertTrue(report["compute_measurement"]["planner_flops_measured"])
        self.assertTrue(report["compute_measurement"]["encoder_flops_measured"])
        self.assertEqual(episode["planner_flops"], episode["predictor_flops"])
        self.assertGreater(episode["planner_flops"], 0)
        self.assertEqual(episode["planner_flops_by_plan"], (episode["planner_flops"],))
        self.assertEqual(
            episode["decision_flops"],
            episode["planner_flops"] + episode["encoder_flops"],
        )
        self.assertEqual(episode["decision_flops_by_plan"], (episode["decision_flops"],))
        self.assertEqual(
            report["predictor_flops_semantics"],
            "total_agent_act_flops_not_jump_predictor_flops",
        )

    def test_ogbench_episode_rng_scope_covers_stochastic_dynamics(self) -> None:
        def evaluate(environment):
            return evaluate_tdmpc2_ogbench(
                FakeAgent(input_size=4),
                "visual-antmaze-medium-v0",
                provenance={},
                episodes=2,
                max_steps=2,
                seed=5,
                env_factory=lambda *args, **kwargs: environment,
                bootstrap_resamples=10,
            )

        np.random.seed(99)
        numpy_state = np.random.get_state()
        first_environment = FakeStochasticOGBenchEnvironment()
        evaluate(first_environment)
        restored_state = np.random.get_state()
        self.assertEqual(restored_state[0], numpy_state[0])
        np.testing.assert_array_equal(restored_state[1], numpy_state[1])
        self.assertEqual(restored_state[2:], numpy_state[2:])

        np.random.seed(123)
        np.random.random(100)
        second_environment = FakeStochasticOGBenchEnvironment()
        evaluate(second_environment)
        np.testing.assert_array_equal(
            np.asarray(first_environment.history),
            np.asarray(second_environment.history),
        )
        saved_state = np.random.get_state()
        try:
            np.random.seed(6)
            np.random.uniform(size=2)
            np.random.uniform(size=2)
            expected_noise = np.random.normal(size=(2, 2)).astype(np.float32)
        finally:
            np.random.set_state(saved_state)
        np.testing.assert_array_equal(
            np.asarray(first_environment.noise_history), expected_noise
        )

    def test_explicit_episode_indices_control_reported_identity_and_reset_seeds(
        self,
    ) -> None:
        env = FakeOGBenchEnvironment()
        report = evaluate_tdmpc2_ogbench(
            FakeAgent(input_size=4),
            "visual-cube-single-play-v0",
            provenance={},
            episodes=2,
            episode_indices=(1, 3),
            task_ids=(1, 2),
            max_steps=1,
            seed=5,
            env_factory=lambda *args, **kwargs: env,
            bootstrap_resamples=10,
        )
        self.assertEqual([call[0] for call in env.reset_calls], [6, 8])
        self.assertEqual(
            [call[1]["task_id"] for call in env.reset_calls], [2, 2]
        )
        self.assertEqual([row["episode"] for row in report["results"]], [1, 3])
        self.assertEqual([row["task_id"] for row in report["results"]], [2, 2])
        self.assertEqual([row["reset_seed"] for row in report["results"]], [6, 8])
        with self.assertRaisesRegex(ValueError, "cannot contain duplicates"):
            evaluate_tdmpc2_ogbench(
                FakeAgent(input_size=4),
                "visual-cube-single-play-v0",
                provenance={},
                episodes=2,
                episode_indices=(1, 1),
                env_factory=lambda *args, **kwargs: env,
            )

    def test_metaworld_uses_full_goal_observable_state(self) -> None:
        agent = FakeAgent(input_size=4)
        env = FakeMetaWorldEnvironment()
        report = evaluate_tdmpc2_metaworld(
            agent,
            ["reach-v3"],
            provenance={"source_revision": "test"},
            episodes=1,
            max_steps=1,
            seed=7,
            env_factory=lambda *args, **kwargs: env,
            bootstrap_resamples=10,
        )
        self.assertTrue(env.closed)
        self.assertTrue(
            torch.equal(agent.calls[0][0], torch.arange(4, dtype=torch.float32))
        )
        self.assertEqual(report["representation_id"], "raw_state")
        self.assertEqual(report["benchmark"], "metaworld")
        self.assertEqual(
            report["reset_identity_protocol"],
            "metaworld_v3_privileged_simulator_goal_and_goal_observation_provenance",
        )
        self.assertIsNotNone(report["results"][0]["initial_observation_sha256"])
        self.assertIsNotNone(report["results"][0]["initial_environment_sha256"])
        self.assertIsNotNone(report["results"][0]["goal_environment_sha256"])
        self.assertIsNone(report["results"][0]["goal_observation_sha256"])
        self.assertEqual(
            report["reset_protocol"], "gymnasium_mt1_v3_goal_observable_state_vector"
        )
        self.assertEqual(
            report["checkpoint_environment_protocol"],
            "official_hosted_checkpoints_use_v2_goal_observable_per_pinned_upstream",
        )
        self.assertEqual(
            report["environment_version_match"],
            "unverified_v2_checkpoint_v3_evaluation",
        )
        self.assertEqual(env.step_calls, 2)
        self.assertEqual(report["environment_steps_per_action"], 2)
        self.assertEqual(report["results"][0]["total_reward"], 2.0)

    def test_metaworld_applies_shared_cached_goal_positions(self) -> None:
        agent = FakeAgent(input_size=4)
        env = FakeMetaWorldEnvironment()
        report = evaluate_tdmpc2_metaworld(
            agent,
            ["reach-v3"],
            provenance={"source_revision": "test"},
            episodes=1,
            max_steps=1,
            seed=7,
            env_factory=lambda *args, **kwargs: env,
            bootstrap_resamples=10,
            goal_positions={"reach-v3": torch.tensor([[4.0, 5.0, 6.0]])},
        )
        np.testing.assert_array_equal(env._get_pos_goal(), [4.0, 5.0, 6.0])
        self.assertTrue(report["results"][0]["goal_target_verified"])
        self.assertEqual(
            report["goal_target_protocol"],
            "cached_goal_positions_applied_to_simulator",
        )

    def test_single_task_metaworld_and_state_dimensions_are_enforced(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly one"):
            evaluate_tdmpc2_metaworld(
                FakeAgent(),
                ["reach-v3", "push-v3"],
                provenance={},
            )
        env = FakeOGBenchEnvironment()
        with self.assertRaisesRegex(ValueError, "baseline expects"):
            evaluate_tdmpc2_ogbench(
                FakeAgent(input_size=8),
                "visual-cube-single-play-v0",
                provenance={},
                episodes=1,
                env_factory=lambda *args, **kwargs: env,
            )
        self.assertTrue(env.closed)

    def test_eval_cli_records_runtime_and_keeps_scientific_status_unpromoted(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "baseline.pt"
            checkpoint.write_bytes(b"test")
            output = root / "report.json"
            args = Namespace(
                checkpoint=str(checkpoint),
                upstream_root=str(root),
                env="visual-cube-single-play-v0",
                goal_conditioning="concat",
                episodes=1,
                max_steps=1,
                seed=0,
                task_ids=[1],
                measure_flops=True,
                bootstrap_resamples=10,
                bootstrap_confidence=0.95,
                output=str(output),
            )
            baseline_report = {
                "baseline_id": "tdmpc2",
                "scientific_status": "engineering_evaluation_not_promoted",
                "summary": {"success_rate": 0.0},
            }
            with (
                patch(
                    "worldmodels.__main__.load_tdmpc2_agent",
                    return_value=(
                        object(),
                        {"checkpoint_provenance": {"source_revision": "test"}},
                    ),
                ),
                patch(
                    "worldmodels.__main__.evaluate_tdmpc2_ogbench",
                    return_value=baseline_report,
                ) as evaluate,
            ):
                report = run_eval_tdmpc2_ogbench(args)
            self.assertFalse(report["paired_sweep_supported"])
            self.assertEqual(report["runtime"]["checkpoint"], str(checkpoint.resolve()))
            self.assertEqual(evaluate.call_args.kwargs["measure_flops"], True)
            written = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(
                written,
                {key: value for key, value in report.items() if key != "output"},
            )

    def test_metaworld_cli_loads_shared_goal_artifact_before_agent_loading(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "baseline.pt"
            checkpoint.write_bytes(b"test")
            goals = root / "goals.pt"
            torch.save(
                {
                    "format_version": 2,
                    "goal_positions": {"reach-v3": torch.tensor([[4.0, 5.0, 6.0]])},
                },
                goals,
            )
            output = root / "report.json"
            args = Namespace(
                checkpoint=str(checkpoint),
                upstream_root=str(root),
                tasks=["reach-v3"],
                goal_artifact=str(goals),
                episodes=1,
                max_steps=1,
                seed=0,
                measure_flops=False,
                bootstrap_resamples=10,
                bootstrap_confidence=0.95,
                output=str(output),
            )
            baseline_report = {
                "baseline_id": "tdmpc2",
                "scientific_status": "engineering_evaluation_not_promoted",
            }
            args.output = str(goals)
            with patch("worldmodels.__main__.load_tdmpc2_agent") as load:
                with self.assertRaisesRegex(ValueError, "must not overwrite"):
                    run_eval_tdmpc2_metaworld(args)
                load.assert_not_called()
            args.output = str(output)
            with (
                patch(
                    "worldmodels.__main__.load_tdmpc2_agent",
                    return_value=(
                        object(),
                        {"checkpoint_provenance": {"source_revision": "test"}},
                    ),
                ),
                patch(
                    "worldmodels.__main__.evaluate_tdmpc2_metaworld",
                    return_value=baseline_report,
                ) as evaluate,
            ):
                report = run_eval_tdmpc2_metaworld(args)
            torch.testing.assert_close(
                evaluate.call_args.kwargs["goal_positions"]["reach-v3"],
                torch.tensor([[4.0, 5.0, 6.0]]),
            )
            self.assertEqual(report["goal_artifact_format_version"], 2)
            self.assertEqual(report["goal_artifact_identity"]["path"], str(goals))
            self.assertFalse(report["paired_sweep_supported"])
            self.assertEqual(
                json.loads(output.read_text(encoding="utf-8"))["goal_artifact_format_version"],
                2,
            )

    def test_metaworld_cli_rejects_multitask_before_loading_cuda_agent(self) -> None:
        args = Namespace(tasks=["reach-v3", "push-v3"])
        with patch("worldmodels.__main__.load_tdmpc2_agent") as load:
            with self.assertRaisesRegex(ValueError, "exactly one task"):
                run_eval_tdmpc2_metaworld(args)
            load.assert_not_called()

    def test_comparison_audit_cli_selects_sweep_run_without_promoting_result(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            learned_path = root / "learned.json"
            baseline_path = root / "baseline-sweep.json"
            output = root / "audit.json"
            learned_path.write_text(
                json.dumps(
                    {
                        "runs": [
                            {
                                "preset": "adaptive_dual",
                                "seed": 5,
                                "report": ogbench_comparison_report(),
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            baseline_path.write_text(
                json.dumps(
                    {
                        "runs": [
                            {
                                "key": "unfinished",
                                "seed": 5,
                                "report": {"results": []},
                            },
                            {
                                "key": "selected",
                                "seed": 5,
                                "report": ogbench_comparison_report(baseline=True),
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            args = Namespace(
                learned_report=str(learned_path),
                baseline_report=str(baseline_path),
                learned_sweep_key="adaptive_dual:5",
                baseline_sweep_key="selected",
                output=str(output),
            )
            report = run_audit_tdmpc2_comparison(args)
            self.assertTrue(report["reset_goal_audit"]["passed"])
            self.assertFalse(
                report["reset_goal_audit"]["scientific_comparison_eligible"]
            )
            self.assertFalse(report["paired_sweep_supported"])
            self.assertEqual(
                report["learned_report_identity"]["sha256"],
                hashlib.sha256(learned_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                report["baseline_report_identity"]["sha256"],
                hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                json.loads(output.read_text())["baseline_sweep_key"], "selected"
            )

    def test_comparison_audit_merges_baseline_tasks_for_selected_seed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            learned_path = root / "learned.json"
            baseline_path = root / "baseline-sweep.json"
            output = root / "audit.json"
            learned = ogbench_comparison_report()
            learned["results"].append(
                ogbench_comparison_report(
                    task_id=2, episode=1, reset_seed=6
                )["results"][0]
            )
            learned["episodes"] = 2
            learned["task_ids"] = [1, 2]
            learned_path.write_text(json.dumps(learned), encoding="utf-8")
            baseline_path.write_text(
                json.dumps(
                    {
                        "runs": [
                            {
                                "key": "task-1-seed-5",
                                "seed": 5,
                                "report": ogbench_comparison_report(baseline=True),
                            },
                            {
                                "key": "task-2-seed-5",
                                "seed": 5,
                                "report": ogbench_comparison_report(
                                    baseline=True,
                                    task_id=2,
                                    episode=1,
                                    reset_seed=6,
                                ),
                            },
                            {
                                "key": "other-seed",
                                "seed": 6,
                                "report": ogbench_comparison_report(
                                    baseline=True, reset_seed=6
                                ),
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            args = Namespace(
                learned_report=str(learned_path),
                baseline_report=str(baseline_path),
                learned_sweep_key=None,
                baseline_sweep_key="seed-5",
                output=str(output),
            )
            report = run_audit_tdmpc2_comparison(args)
            self.assertTrue(report["reset_goal_audit"]["passed"])
            self.assertEqual(report["reset_goal_audit"]["checked_episode_pairs"], 2)
            self.assertFalse(
                report["reset_goal_audit"]["scientific_comparison_eligible"]
            )

            duplicate = json.loads(baseline_path.read_text(encoding="utf-8"))
            duplicate_run = dict(duplicate["runs"][1])
            duplicate_run["key"] = "duplicate-task-2-seed-5"
            duplicate["runs"].append(duplicate_run)
            baseline_path.write_text(json.dumps(duplicate), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate episodes"):
                run_audit_tdmpc2_comparison(args)

    def test_comparison_audit_rejects_output_input_alias(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            learned_path = root / "learned.json"
            baseline_path = root / "baseline.json"
            learned_path.write_text(
                json.dumps(ogbench_comparison_report()), encoding="utf-8"
            )
            baseline_path.write_text(
                json.dumps(ogbench_comparison_report(baseline=True)),
                encoding="utf-8",
            )
            original = learned_path.read_bytes()
            args = Namespace(
                learned_report=str(learned_path),
                baseline_report=str(baseline_path),
                learned_sweep_key=None,
                baseline_sweep_key=None,
                output=str(learned_path),
            )
            with self.assertRaisesRegex(ValueError, "must not overwrite"):
                run_audit_tdmpc2_comparison(args)
            self.assertEqual(learned_path.read_bytes(), original)

    def test_comparison_merge_rejects_conflicting_nested_seed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            learned_path = root / "learned.json"
            baseline_path = root / "baseline.json"
            output = root / "audit.json"
            learned_path.write_text(
                json.dumps(ogbench_comparison_report()), encoding="utf-8"
            )
            conflicting = ogbench_comparison_report(baseline=True)
            conflicting["seed"] = 6
            baseline_path.write_text(
                json.dumps(
                    {
                        "runs": [
                            {
                                "key": "task-1",
                                "seed": 5,
                                "report": ogbench_comparison_report(baseline=True),
                            },
                            {
                                "key": "task-2",
                                "seed": 5,
                                "report": conflicting,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            args = Namespace(
                learned_report=str(learned_path),
                baseline_report=str(baseline_path),
                learned_sweep_key=None,
                baseline_sweep_key="seed-5",
                output=str(output),
            )
            with self.assertRaisesRegex(ValueError, "conflicting wrapper and report seeds"):
                run_audit_tdmpc2_comparison(args)

    def test_comparison_audit_cli_writes_failure_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            learned_path = root / "learned.json"
            baseline_path = root / "baseline.json"
            output = root / "audit.json"
            learned_path.write_text(
                json.dumps(ogbench_comparison_report()),
                encoding="utf-8",
            )
            baseline_path.write_text(
                json.dumps(
                    ogbench_comparison_report(baseline=True, initial="c" * 64)
                ),
                encoding="utf-8",
            )
            args = Namespace(
                learned_report=str(learned_path),
                baseline_report=str(baseline_path),
                learned_sweep_key=None,
                baseline_sweep_key=None,
                output=str(output),
            )
            with self.assertRaisesRegex(ValueError, "identity audit failed"):
                run_audit_tdmpc2_comparison(args)
            written = json.loads(output.read_text(encoding="utf-8"))
            self.assertFalse(written["reset_goal_audit"]["passed"])
            self.assertTrue(written["reset_goal_audit"]["errors"])

    def test_raw_environment_rejects_out_of_bounds_actions(self) -> None:
        env = FakeMetaWorldEnvironment()
        raw = RawStateEnvironment(
            env,
            expected_model_input_size=4,
            goal_conditioning="none",
        )
        raw.reset(seed=0)
        with self.assertRaisesRegex(ValueError, "exceeds environment bounds"):
            raw.step(torch.tensor([2.0, 0.0]))


if __name__ == "__main__":
    unittest.main()
