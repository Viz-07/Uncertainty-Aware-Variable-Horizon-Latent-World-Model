import argparse
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from worldmodels.__main__ import (
    run_eval_ogbench,
    run_eval_ogbench_curve,
    run_sweep,
)
from worldmodels.benchmarks.ogbench import (
    OGBenchLatentEnvironment,
    evaluate_ogbench,
    ogbench_reset_identity,
    reset_ogbench_environment,
)
from worldmodels.checkpoint import save_checkpoint
from worldmodels.config import ModelConfig
from worldmodels.model import JumpPredictor


class TinyLatentEncoder(nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        values = images.float().mean(dim=(1, 2, 3))
        return values[:, None, None].expand(-1, 2, 4)


class TinyOGBenchEnvironment:
    def __init__(self) -> None:
        self.closed = False
        self.task_ids = []
        self.action_space = SimpleNamespace(
            shape=(2,),
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
        )
        self._data = SimpleNamespace(
            qpos=np.zeros(2, dtype=np.float32),
            mocap_pos=np.zeros((1, 3), dtype=np.float64),
            mocap_quat=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
        )
        self._cube_target_mocap_ids = np.array([0], dtype=np.int64)

    def reset(self, *, seed: int, options: dict) -> tuple[torch.Tensor, dict]:
        self.task_ids.append(options["task_id"])
        observation = torch.zeros(8, 8, 3, dtype=torch.uint8)
        self._data.mocap_pos[0] = [0.0, 0.1 * int(options["task_id"]), 0.02]
        goal_rendered = torch.full(
            (8, 8, 3),
            128 + int(options["task_id"]),
            dtype=torch.uint8,
        )
        return observation, {
            "qpos": np.array([seed, options["task_id"]], dtype=np.float32),
            "qvel": np.zeros(2, dtype=np.float32),
            "goal": np.array([options["task_id"], 1.0], dtype=np.float32),
            "goal_rendered": goal_rendered,
        }

    def step(self, action) -> tuple[torch.Tensor, float, bool, bool, dict]:
        self._data.qpos = self._data.qpos + np.asarray(action, dtype=np.float32)
        observation = torch.zeros(8, 8, 3, dtype=torch.uint8)
        return observation, 1.0, False, False, {"success": True}

    def close(self) -> None:
        self.closed = True


class TinyNoisyGoalEnvironment(TinyOGBenchEnvironment):
    def reset(self, *, seed: int, options: dict) -> tuple[torch.Tensor, dict]:
        observation, info = super().reset(seed=seed, options=options)
        self._data.mocap_pos[0, 1] += seed * 0.001
        info["goal_rendered"] = torch.full(
            (8, 8, 3),
            128 + seed,
            dtype=torch.uint8,
        )
        return observation, info


class TinyNavigationEnvironment:
    def __init__(self, ob_type: str) -> None:
        self.ob_type = ob_type
        self.data = SimpleNamespace(
            qpos=np.zeros(2, dtype=np.float64),
            qvel=np.zeros(2, dtype=np.float64),
        )
        self.cur_goal_xy = np.zeros(2, dtype=np.float64)

    def reset(self, *, seed: int, options: dict) -> tuple[np.ndarray, dict]:
        self.data.qpos = np.random.uniform(size=2)
        self.data.qvel = np.random.uniform(size=2)
        self.cur_goal_xy = np.random.uniform(size=2)
        goal = (
            self.cur_goal_xy.copy()
            if self.ob_type == "states"
            else np.zeros((8, 8, 3), dtype=np.uint8)
        )
        observation = self.data.qpos.copy() if self.ob_type == "states" else goal
        return observation, {"goal": goal}


class TinyStochasticNavigationEnvironment:
    def __init__(self) -> None:
        self.action_space = SimpleNamespace(
            shape=(2,),
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
        )
        self.data = SimpleNamespace(
            qpos=np.zeros(2, dtype=np.float64),
            qvel=np.zeros(2, dtype=np.float64),
        )
        self.cur_goal_xy = np.zeros(2, dtype=np.float64)
        self.history = []
        self.noise_history = []
        self.closed = False

    def reset(self, *, seed: int, options: dict) -> tuple[torch.Tensor, dict]:
        self.data.qpos = np.random.uniform(size=2)
        self.data.qvel = np.random.uniform(size=2)
        self.cur_goal_xy = np.random.uniform(size=2)
        self.history = []
        self.noise_history = []
        observation = torch.zeros(8, 8, 3, dtype=torch.uint8)
        goal_rendered = torch.full(
            (8, 8, 3), int(255 * self.cur_goal_xy[0]), dtype=torch.uint8
        )
        return observation, {
            "goal": self.cur_goal_xy.copy(),
            "goal_rendered": goal_rendered,
        }

    def step(self, action) -> tuple[torch.Tensor, float, bool, bool, dict]:
        self.data.qpos += np.asarray(action, dtype=np.float64)
        noise = np.random.normal(size=2)
        self.noise_history.append(noise.copy())
        self.data.qpos += noise
        self.history.append(self.data.qpos.copy())
        observation = torch.zeros(8, 8, 3, dtype=torch.uint8)
        return observation, 1.0, False, False, {"success": False}

    def close(self) -> None:
        self.closed = True


class OGBenchEvaluationTests(unittest.TestCase):
    def test_closed_loop_evaluation_reports_seeded_task_results(self) -> None:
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
        model = JumpPredictor(config)
        environment = TinyOGBenchEnvironment()
        report = evaluate_ogbench(
            model,
            TinyLatentEncoder(),
            "visual-cube-single-play-v0",
            preset_name="one_step_mpc_5",
            stop_threshold=0.5,
            wall_budget_per_plan=0.1,
            planner_overrides={
                "candidates": 4,
                "iterations": 1,
                "elites": 2,
                "execute_steps": 1,
                "min_trusted_steps": 0,
                "uncertainty_penalty": 0.0,
            },
            episodes=3,
            max_steps=5,
            seed=7,
            task_ids=(0, 1),
            env_factory=lambda name: environment,
            measure_flops=True,
            bootstrap_resamples=32,
        )
        self.assertTrue(environment.closed)
        self.assertEqual(environment.task_ids, [0, 1, 0])
        self.assertEqual(report["summary"]["success_rate"], 1.0)
        self.assertTrue(report["confidence_intervals"]["available"])
        self.assertEqual(report["confidence_intervals"]["cluster_count"], 2)
        self.assertEqual(
            [item["cluster_id"] for item in report["results"]],
            ["task-0", "task-1", "task-0"],
        )
        self.assertEqual(len(report["results"]), 3)
        self.assertEqual([item["reset_seed"] for item in report["results"]], [7, 8, 9])
        self.assertEqual(report["benchmark"], "ogbench")
        self.assertEqual(
            report["reset_identity_protocol"],
            "ogbench_privileged_reset_state_and_simulator_goal_targets_with_seeded_numpy_noise",
        )
        self.assertEqual(
            len({item["initial_environment_sha256"] for item in report["results"]}),
            3,
        )
        self.assertEqual(
            len({item["goal_environment_sha256"] for item in report["results"]}),
            2,
        )
        self.assertEqual(
            len({item["initial_latent_sha256"] for item in report["results"]}), 1
        )
        self.assertEqual(
            len({item["goal_latent_sha256"] for item in report["results"]}), 2
        )
        self.assertEqual(report["summary"]["planning_calls"], 1.0)
        self.assertGreater(report["summary"]["mean_predictor_flops"], 0)
        self.assertGreater(report["summary"]["mean_planner_flops"], 0)
        self.assertGreater(report["summary"]["mean_decision_flops"], 0)
        self.assertTrue(all(item["predictor_flops"] > 0 for item in report["results"]))
        self.assertTrue(
            all(item["planner_flops"] >= item["predictor_flops"] for item in report["results"])
        )
        self.assertTrue(
            all(
                item["decision_flops"]
                == item["planner_flops"] + item["encoder_flops"]
                for item in report["results"]
            )
        )
        self.assertEqual(report["compute_profile_version"], "decision-cycle-v1")
        self.assertEqual(report["compute_scope"], "planner_and_observation_encoding")
        self.assertTrue(
            all(len(item["predictor_flops_by_plan"]) == 1 for item in report["results"])
        )
        self.assertTrue(
            all(len(item["planning_seconds_by_plan"]) == 1 for item in report["results"])
        )
        self.assertEqual(report["planner_config"]["time_budget_seconds"], 0.1)
        self.assertEqual(report["wall_budget_per_plan"], 0.1)
        self.assertEqual(report["planner_config"]["stop_threshold"], None)
        self.assertTrue(report["stop_threshold_is_infinite"])
        self.assertFalse(report["uses_stop_threshold"])
        self.assertFalse(report["stop_threshold_applied"])

    def test_reset_identity_uses_simulator_targets_and_ignores_rendering_and_control(
        self,
    ) -> None:
        environment = TinyOGBenchEnvironment()
        _, first_info = environment.reset(seed=7, options={"task_id": 1})
        first = ogbench_reset_identity(environment, first_info)
        second_info = {
            **first_info,
            "control": np.full(7, 99.0, dtype=np.float64),
            "goal": np.full((8, 8, 3), 255, dtype=np.uint8),
            "goal_rendered": np.full((8, 8, 3), 1, dtype=np.uint8),
        }
        second = ogbench_reset_identity(environment, second_info)
        self.assertEqual(first, second)
        environment._data.mocap_pos[0, 1] += 0.1
        changed_goal = ogbench_reset_identity(environment, second_info)
        self.assertEqual(first[0], changed_goal[0])
        self.assertNotEqual(first[1], changed_goal[1])

    def test_reset_identity_prefers_simulator_state_over_unrelated_info(self) -> None:
        environment = TinyOGBenchEnvironment()
        environment._data.qvel = np.zeros(2, dtype=np.float32)
        first = ogbench_reset_identity(environment, {"success": False})
        environment._data.qpos[0] += 1.0
        changed = ogbench_reset_identity(environment, {"success": False})
        self.assertNotEqual(first[0], changed[0])
        self.assertEqual(first[1], changed[1])

    def test_navigation_identity_seeds_global_noise_and_restores_rng(self) -> None:
        np.random.seed(99)
        numpy_state = np.random.get_state()
        identities = []
        for ob_type in ("states", "pixels"):
            environment = TinyNavigationEnvironment(ob_type)
            _, info = reset_ogbench_environment(
                environment,
                seed=7,
                options={"task_id": 1},
            )
            identities.append(ogbench_reset_identity(environment, info))
        restored_state = np.random.get_state()
        self.assertEqual(restored_state[0], numpy_state[0])
        np.testing.assert_array_equal(restored_state[1], numpy_state[1])
        self.assertEqual(restored_state[2:], numpy_state[2:])
        self.assertEqual(identities[0], identities[1])
        self.assertTrue(all(value is not None for value in identities[0]))

        environment = TinyNavigationEnvironment("states")
        _, info = reset_ogbench_environment(environment, seed=8, options={})
        changed = ogbench_reset_identity(environment, info)
        self.assertNotEqual(identities[0][0], changed[0])
        self.assertNotEqual(identities[0][1], changed[1])

    def test_episode_scoped_numpy_rng_makes_stochastic_steps_reproducible(self) -> None:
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

        model = JumpPredictor(config)

        def evaluate(environment):
            return evaluate_ogbench(
                model,
                TinyLatentEncoder(),
                "visual-antmaze-medium-v0",
                preset_name="one_step_mpc_5",
                planner_overrides={
                    "candidates": 4,
                    "iterations": 1,
                    "elites": 2,
                    "execute_steps": 1,
                    "min_trusted_steps": 0,
                    "uncertainty_penalty": 0.0,
                },
                episodes=2,
                max_steps=2,
                seed=7,
                env_factory=lambda name: environment,
                bootstrap_resamples=10,
            )

        np.random.seed(99)
        numpy_state = np.random.get_state()
        first_environment = TinyStochasticNavigationEnvironment()
        evaluate(first_environment)
        restored_state = np.random.get_state()
        self.assertEqual(restored_state[0], numpy_state[0])
        np.testing.assert_array_equal(restored_state[1], numpy_state[1])
        self.assertEqual(restored_state[2:], numpy_state[2:])

        np.random.seed(123)
        np.random.random(100)
        second_environment = TinyStochasticNavigationEnvironment()
        evaluate(second_environment)
        np.testing.assert_allclose(
            np.asarray(first_environment.history),
            np.asarray(second_environment.history),
            rtol=0.0,
            atol=0.0,
        )
        saved_state = np.random.get_state()
        try:
            np.random.seed(8)
            for _ in range(3):
                np.random.uniform(size=2)
            expected_noise = np.random.normal(size=(2, 2))
        finally:
            np.random.set_state(saved_state)
        np.testing.assert_allclose(
            np.asarray(first_environment.noise_history),
            expected_noise,
            rtol=0.0,
            atol=0.0,
        )

    def test_noisy_task_goals_are_reencoded_for_each_reset(self) -> None:
        environment = OGBenchLatentEnvironment(
            TinyNoisyGoalEnvironment(),
            TinyLatentEncoder(),
        )
        _, first_goal = environment.reset(seed=7, task_id=1)
        first_goal_identity = environment.last_goal_environment_sha256
        _, second_goal = environment.reset(seed=8, task_id=1)
        self.assertNotEqual(
            first_goal_identity, environment.last_goal_environment_sha256
        )
        self.assertFalse(torch.equal(first_goal, second_goal))

    def test_simulator_oracle_reports_exact_rollout_compute(self) -> None:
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
        environment = TinyOGBenchEnvironment()
        report = evaluate_ogbench(
            JumpPredictor(config),
            TinyLatentEncoder(),
            "visual-cube-single-play-v0",
            preset_name="simulator_oracle",
            planner_overrides={
                "candidates": 2,
                "iterations": 1,
                "elites": 2,
                "coarse_schedule": (3,),
                "execute_steps": 1,
            },
            episodes=1,
            max_steps=2,
            env_factory=lambda name: environment,
        )
        self.assertEqual(report["planner_kind"], "exact_simulator_cem")
        self.assertEqual(
            report["oracle_state_restoration"],
            "mujoco_data_python_wrappers_and_rng",
        )
        self.assertEqual(report["summary"]["success_rate"], 1.0)
        self.assertEqual(report["summary"]["mean_simulator_steps"], 2.0)
        self.assertEqual(report["results"][0]["simulator_steps"], 2)
        self.assertEqual(report["results"][0]["simulator_steps_by_plan"], (2,))
        self.assertEqual(report["results"][0]["predictor_flops"], 0)

    def test_manifold_preset_requires_reference_cache(self) -> None:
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
        with self.assertRaisesRegex(ValueError, "requires a reference cache"):
            evaluate_ogbench(
                JumpPredictor(config),
                TinyLatentEncoder(),
                "visual-cube-single-play-v0",
                preset_name="adaptive_dual",
            )

    def test_eval_command_loads_checkpoint_and_writes_report(self) -> None:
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
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "predictor.pt"
            encoder_checkpoint = root / "vjepa.pt"
            pooler_checkpoint = root / "pooler.pt"
            output = root / "report.json"
            save_checkpoint(
                checkpoint,
                JumpPredictor(config),
                metadata={"model_config": config.__dict__},
            )
            encoder_checkpoint.touch()
            pooler_checkpoint.touch()
            args = argparse.Namespace(
                checkpoint=str(checkpoint),
                encoder_checkpoint=str(encoder_checkpoint),
                pooler_checkpoint=str(pooler_checkpoint),
                env="visual-cube-single-play-v0",
                reference_cache=None,
                preset="adaptive_aleatoric",
                output=str(output),
                episodes=1,
                max_steps=2,
                task_ids=[0],
                candidates=4,
                iterations=1,
                elites=2,
                execute_steps=1,
                uncertainty_penalty=0.0,
                min_trusted_steps=0,
                stop_threshold=None,
                wall_budget_per_plan=0.25,
                max_reference_states=8,
                vjepa_model="large",
                vjepa_repo="facebookresearch/vjepa2",
                pooler_heads=2,
                pooler_layers=1,
                encoder_dtype="float32",
                seed=3,
                device="cpu",
            )
            fake_report = {
                "preset": "adaptive_aleatoric",
                "summary": {"success_rate": 1.0},
                "results": [],
            }
            with (
                patch(
                    "worldmodels.vjepa.load_vjepa2_1_latent_encoder",
                    return_value=TinyLatentEncoder(),
                ),
                patch(
                    "worldmodels.benchmarks.ogbench.evaluate_ogbench",
                    return_value=fake_report,
                ) as evaluate,
            ):
                result = run_eval_ogbench(args)
            self.assertEqual(evaluate.call_args.kwargs["wall_budget_per_plan"], 0.25)
            self.assertEqual(result["summary"]["success_rate"], 1.0)
            self.assertTrue(output.is_file())
            self.assertEqual(
                json.loads(output.read_text())["preset"],
                "adaptive_aleatoric",
            )

    def test_horizon_curve_uses_requested_schedules_and_checks_exit_gate(self) -> None:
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
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "predictor.pt"
            save_checkpoint(
                checkpoint,
                JumpPredictor(config),
                metadata={
                    "seed": 3,
                    "split": "train",
                    "model_config": config.__dict__,
                    "data_config": {"horizons": (1,), "max_horizon": 2},
                },
            )
            output = root / "curve.json"
            args = argparse.Namespace(
                checkpoint=str(checkpoint),
                encoder_checkpoint=str(root / "vjepa.pt"),
                pooler_checkpoint=str(root / "pooler.pt"),
                env="visual-cube-single-play-v0",
                reference_cache=None,
                output=str(output),
                episodes=2,
                max_steps=5,
                task_ids=[0],
                lookaheads=[20, 5],
                candidates=4,
                iterations=1,
                elites=2,
                execute_steps=1,
                uncertainty_penalty=0.0,
                min_trusted_steps=0,
                max_reference_states=8,
                vjepa_model="base",
                vjepa_repo="facebookresearch/vjepa2",
                pooler_heads=2,
                pooler_layers=1,
                encoder_dtype="float32",
                seed=3,
                device="cpu",
            )

            Path(args.encoder_checkpoint).touch()
            Path(args.pooler_checkpoint).touch()

            def fake_evaluation(*args, planner_overrides, **kwargs):
                lookahead = len(planner_overrides["coarse_schedule"])
                success_rate = 0.8 if lookahead == 5 else 0.2
                return {
                    "summary": {
                        "success_rate": success_rate,
                        "mean_planning_ms": 1.0,
                        "mean_forward_passes": float(lookahead),
                        "mean_candidate_evaluations": float(
                            lookahead * planner_overrides["candidates"]
                        ),
                    },
                    "results": [],
                }

            with (
                patch(
                    "worldmodels.vjepa.load_vjepa2_1_latent_encoder",
                    return_value=TinyLatentEncoder(),
                ),
                patch(
                    "worldmodels.benchmarks.ogbench.evaluate_ogbench",
                    side_effect=fake_evaluation,
                ) as evaluate,
            ):
                result = run_eval_ogbench_curve(args)
            self.assertEqual(result["lookaheads"], [5, 20])
            self.assertEqual(result["checkpoint_protocol"]["training_horizons"], [1])
            self.assertEqual(result["checkpoint_protocol"]["training_seed"], 3)
            self.assertTrue(result["horizon_collapse_gate"]["passed"])
            self.assertEqual(evaluate.call_count, 2)
            for call, lookahead in zip(evaluate.call_args_list, (5, 20)):
                overrides = call.kwargs["planner_overrides"]
                self.assertEqual(overrides["coarse_schedule"], (1,) * lookahead)
                self.assertEqual(overrides["fine_schedule"], (1,) * lookahead)
                self.assertEqual(overrides["candidates"], 4)
            self.assertTrue(output.is_file())

            save_checkpoint(
                checkpoint,
                JumpPredictor(config),
                metadata={
                    "seed": 3,
                    "split": "train",
                    "model_config": config.__dict__,
                    "data_config": {"horizons": (1, 2), "max_horizon": 2},
                },
            )
            with self.assertRaisesRegex(ValueError, "trained only at k=1"):
                run_eval_ogbench_curve(args)


class SweepCommandTests(unittest.TestCase):
    def make_args(self, root: Path, benchmark: str) -> argparse.Namespace:
        checkpoint = root / "predictor.pt"
        encoder_checkpoint = root / "vjepa.pt"
        pooler_checkpoint = root / "pooler.pt"
        checkpoint.touch()
        encoder_checkpoint.touch()
        pooler_checkpoint.touch()
        goal_file = root / "goals.pt"
        goal_file.touch()
        return argparse.Namespace(
            benchmark=benchmark,
            checkpoint=str(checkpoint),
            encoder_checkpoint=str(encoder_checkpoint),
            pooler_checkpoint=str(pooler_checkpoint),
            env="visual-cube-single-play-v0",
            tasks=["reach-v3"],
            goal_latents=str(goal_file),
            environment_version_match="unverified_metaworld_v3",
            reference_cache=None,
            presets=["adaptive_aleatoric"],
            seeds=[0, 1, 2, 3, 4],
            output=str(root / "sweep.json"),
            episodes=2,
            max_steps=5,
            task_ids=[0],
            candidates=4,
            iterations=1,
            elites=2,
            execute_steps=1,
            uncertainty_penalty=0.0,
            min_trusted_steps=0,
            stop_threshold=None,
            measure_flops=False,
            paired=False,
            bootstrap_resamples=32,
            bootstrap_confidence=0.9,
            flop_budget_per_plan=None,
            flop_tolerance=0.1,
            wall_budget_per_plan=None,
            wall_tolerance=0.1,
            max_reference_states=8,
            vjepa_model="base",
            vjepa_repo="facebookresearch/vjepa2",
            pooler_heads=2,
            pooler_layers=1,
            encoder_dtype="float32",
            device="cpu",
        )

    def test_wall_budget_requires_paired_sweep(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            args = self.make_args(Path(directory), "ogbench")
            args.wall_budget_per_plan = 0.5
            with self.assertRaisesRegex(ValueError, "requires --paired"):
                run_sweep(args)

    def test_paired_sweep_rejects_simulator_oracle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            args = self.make_args(Path(directory), "ogbench")
            args.presets = ["adaptive_dual", "simulator_oracle"]
            args.paired = True
            args.flop_budget_per_plan = 1_000_000
            with self.assertRaisesRegex(ValueError, "separate upper-bound sweep"):
                run_sweep(args)

    def test_ogbench_five_seed_sweep_checkpoints_and_resumes(self) -> None:
        config = ModelConfig(
            latent_tokens=2,
            latent_dim=4,
            action_dim=2,
            max_horizon=2,
            model_dim=8,
            action_heads=2,
            action_layers=1,
            predictor_layers=1,
            manifold_weight=0.0,
        )
        model = JumpPredictor(config)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.make_args(root, "ogbench")
            checkpoint_mapping = {}
            validation_mapping = {}
            for seed in args.seeds:
                checkpoint_path = root / f"predictor-{seed}.pt"
                save_checkpoint(
                    checkpoint_path,
                    JumpPredictor(config),
                    metadata={
                        "seed": seed,
                        "split": "train",
                        "model_config": config.__dict__,
                        "data_config": {"horizons": (1, 2), "max_horizon": 2},
                    },
                )
                checkpoint_mapping[f"adaptive_aleatoric:{seed}"] = str(
                    checkpoint_path
                )
                validation_path = root / f"validation-{seed}.json"
                validation_path.write_text(
                    json.dumps(
                        {
                            "checkpoint_identity": {
                                "sha256": hashlib.sha256(
                                    checkpoint_path.read_bytes()
                                ).hexdigest()
                            },
                            "split": "test",
                            "stop_threshold_source": "fixed_calibration",
                            "calibration": {"gaussian_nll": {"mean": 1.0}},
                            "per_horizon": {
                                "16": {
                                    "mean_cosine": 0.5,
                                    "mean_iterated_cosine": 0.4,
                                    "mean_improvement": 0.1,
                                }
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                validation_mapping[f"adaptive_aleatoric:{seed}"] = str(
                    validation_path
                )
            mapping_path = root / "checkpoints.json"
            mapping_path.write_text(json.dumps(checkpoint_mapping), encoding="utf-8")
            args.checkpoint_map = str(mapping_path)
            validation_mapping_path = root / "validation-reports.json"
            validation_mapping_path.write_text(
                json.dumps(validation_mapping), encoding="utf-8"
            )
            args.validation_report_map = str(validation_mapping_path)

            def fake_evaluation(*call_args, **kwargs):
                seed = kwargs["seed"]
                if seed:
                    saved = json.loads(Path(args.output).read_text())
                    self.assertEqual(len(saved["runs"]), seed)
                return {
                    "preset": kwargs["preset_name"],
                    "summary": {
                        "success_rate": seed / 10.0,
                        "mean_planning_ms": float(seed + 1),
                        "mean_forward_passes": 5.0,
                        "mean_candidate_evaluations": 20.0,
                    },
                    "results": [
                        {
                            "task_id": task_id,
                            "cluster_id": f"task-{task_id}",
                            "episode": episode,
                            "reset_seed": seed + episode,
                            "initial_latent_sha256": "initial",
                            "goal_latent_sha256": "goal",
                            "success": bool(seed % 2),
                            "steps": 1,
                            "total_reward": float(seed),
                            "planning_seconds": 0.001 * (seed + 1),
                            "planning_calls": 1,
                            "downshifts": 0,
                            "mean_trusted_steps": 1.0,
                            "forward_passes": 5,
                            "candidate_evaluations": 20,
                            "predictor_flops": 100,
                            "predictor_flops_by_plan": [100],
                            "planner_flops": 150,
                            "planner_flops_by_plan": [150],
                            "reset_encoder_flops": 10,
                            "reset_encoder_seconds": 0.0001,
                            "encoder_flops": 50,
                            "encoder_flops_by_step": [50],
                            "encoder_seconds": 0.0005,
                            "encoder_seconds_by_step": [0.0005],
                            "decision_flops": 200,
                            "decision_flops_by_plan": [200],
                            "decision_seconds": 0.001 * (seed + 1) + 0.0006,
                            "decision_seconds_by_plan": [
                                0.001 * (seed + 1) + 0.0006
                            ],
                        }
                        for episode, task_id in enumerate((0, 1))
                    ],
                }

            with (
                patch(
                    "worldmodels.__main__._load_evaluation_model",
                    return_value=(config, model, torch.device("cpu")),
                ) as load_model,
                patch(
                    "worldmodels.__main__._load_evaluation_encoder",
                    return_value=TinyLatentEncoder(),
                ) as load_encoder,
                patch(
                    "worldmodels.benchmarks.ogbench.evaluate_ogbench",
                    side_effect=fake_evaluation,
                ) as evaluate,
            ):
                result = run_sweep(args)
                self.assertEqual(evaluate.call_count, 5)
                self.assertEqual(load_model.call_count, 5)
                self.assertEqual(load_encoder.call_count, 5)
                self.assertEqual(
                    [call.kwargs["seed"] for call in evaluate.call_args_list],
                    [0, 1, 2, 3, 4],
                )
                evaluate.reset_mock()
                load_model.reset_mock()
                load_encoder.reset_mock()
                resumed = run_sweep(args)
                evaluate.assert_not_called()
                load_model.assert_not_called()
                load_encoder.assert_not_called()

            self.assertEqual(len(result["runs"]), 5)
            self.assertEqual(
                len({run["checkpoint_identity"]["sha256"] for run in result["runs"]}),
                5,
            )
            self.assertEqual(
                [run["checkpoint_protocol"]["training_seed"] for run in result["runs"]],
                [0, 1, 2, 3, 4],
            )
            self.assertTrue(
                all(
                    run["validation_evidence"]["report"]["split"] == "test"
                    for run in result["runs"]
                )
            )
            self.assertEqual(
                result["runs"][0]["validation_evidence"]["report"]["per_horizon"][
                    "16"
                ]["mean_improvement"],
                0.1,
            )
            self.assertEqual(resumed["summary"], result["summary"])
            metrics = result["summary"]["adaptive_aleatoric"]
            self.assertEqual(metrics["seed_count"], 5)
            self.assertAlmostEqual(metrics["success_rate"]["mean"], 0.2)
            self.assertAlmostEqual(metrics["success_rate"]["std"], 0.02**0.5)
            self.assertIsNotNone(metrics["success_rate"]["confidence_interval"])
            self.assertEqual(
                metrics["success_rate"]["confidence_interval"]["cluster_count"], 5
            )
            self.assertTrue(
                metrics["pooled_episode_confidence_intervals"]["available"]
            )
            self.assertEqual(
                metrics["pooled_episode_confidence_intervals"]["cluster_count"], 2
            )
            self.assertEqual(metrics["mean_forward_passes"]["mean"], 5.0)
            self.assertTrue(
                all(run["evaluation_wall_seconds"] >= 0 for run in result["runs"])
            )
            args.max_steps = 6
            with self.assertRaisesRegex(ValueError, "signature does not match"):
                run_sweep(args)

    def test_paired_sweep_allocates_budgets_and_audits_wall_clock(self) -> None:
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
        with tempfile.TemporaryDirectory() as directory:
            args = self.make_args(Path(directory), "ogbench")
            args.seeds = [0]
            args.presets = [
                "adaptive_dual",
                "adaptive_no_downshift",
                "adaptive_no_refinement",
                "fixed_jump_1",
            ]
            args.stop_threshold = 0.5
            args.paired = True
            args.flop_budget_per_plan = 1_000_000
            args.wall_budget_per_plan = 1.0
            save_checkpoint(
                Path(args.checkpoint),
                JumpPredictor(config),
                metadata={
                    "seed": 0,
                    "split": "train",
                    "model_config": config.__dict__,
                    "data_config": {"horizons": (1, 2), "max_horizon": 2},
                },
            )

            def fake_evaluation(*call_args, **kwargs):
                model = call_args[0]
                model(
                    torch.zeros(1, 2, 4),
                    torch.zeros(1, 2, 2),
                    torch.ones(1, 2, dtype=torch.bool),
                    torch.ones(1, dtype=torch.long),
                )
                return {
                    "preset": kwargs["preset_name"],
                    "summary": {
                        "success_rate": 1.0,
                        "mean_planning_ms": 1.0,
                        "mean_forward_passes": 1.0,
                        "mean_candidate_evaluations": 1.0,
                    },
                    "results": [
                        {
                            "task_id": 0,
                            "episode": episode,
                            "reset_seed": episode,
                            "initial_latent_sha256": "initial",
                            "goal_latent_sha256": "goal",
                            "steps": 1,
                            "planning_calls": 1,
                            "planning_seconds": 0.8,
                            "planning_seconds_by_plan": [0.8],
                            "predictor_flops": 900_000,
                            "predictor_flops_by_plan": [900_000],
                            "planner_flops": 900_000,
                            "planner_flops_by_plan": [900_000],
                            "reset_encoder_flops": 0,
                            "reset_encoder_seconds": 0.0,
                            "encoder_flops": 0,
                            "encoder_flops_by_step": [0],
                            "encoder_seconds": 0.0,
                            "encoder_seconds_by_step": [0.0],
                            "decision_flops": 900_000,
                            "decision_flops_by_plan": [900_000],
                            "decision_seconds": 0.8,
                            "decision_seconds_by_plan": [0.8],
                        }
                        for episode in range(args.episodes)
                    ],
                }

            with (
                patch(
                    "worldmodels.__main__._load_evaluation_model",
                    return_value=(config, JumpPredictor(config), torch.device("cpu")),
                ),
                patch(
                    "worldmodels.__main__._load_evaluation_encoder",
                    return_value=TinyLatentEncoder(),
                ),
                patch(
                    "worldmodels.benchmarks.ogbench.evaluate_ogbench",
                    side_effect=fake_evaluation,
                ) as evaluate,
            ):
                result = run_sweep(args)
                self.assertEqual(evaluate.call_count, 4)
                self.assertTrue(
                    all(
                        call.kwargs["measure_flops"]
                        and call.kwargs["wall_budget_per_plan"] == 1.0
                        for call in evaluate.call_args_list
                    )
                )
                self.assertTrue(
                    all(
                        call.kwargs["planner_overrides"]["candidates"] <= 4
                        and call.kwargs["planner_overrides"]["iterations"] <= 1
                        for call in evaluate.call_args_list
                    )
                )
                evaluate.reset_mock()
                resumed = run_sweep(args)
                evaluate.assert_not_called()

            self.assertTrue(result["compute_match"]["passed"])
            self.assertTrue(result["compute_match"]["wall_clock_matched"])
            self.assertEqual(result["signature"]["wall_budget_per_plan"], 1.0)
            self.assertEqual(
                result["compute_match"]["checked_wall_plan_pairs"],
                (len(args.presets) - 1) * args.episodes,
            )
            self.assertEqual(
                result["compute_match"]["checked_episode_pairs"],
                (len(args.presets) - 1) * args.episodes,
            )
            self.assertEqual(resumed["compute_match"], result["compute_match"])
            self.assertTrue(
                all(run["compute_allocation"] is not None for run in result["runs"])
            )
            allocations = {
                run["preset"]: run["compute_allocation"] for run in result["runs"]
            }
            self.assertTrue(allocations["adaptive_dual"]["stop_threshold_applied"])
            self.assertTrue(allocations["adaptive_no_downshift"]["stop_threshold_applied"])
            self.assertFalse(allocations["adaptive_no_refinement"]["uses_stop_threshold"])
            self.assertFalse(allocations["adaptive_no_refinement"]["stop_threshold_applied"])
            self.assertIsNone(
                allocations["adaptive_no_refinement"]["config"]["stop_threshold"]
            )
            self.assertFalse(allocations["fixed_jump_1"]["stop_threshold_applied"])

    def test_multi_seed_model_ablation_requires_per_seed_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            args = self.make_args(Path(directory), "ogbench")
            args.presets = ["adaptive_no_inverse"]
            with self.assertRaisesRegex(ValueError, "adaptive_no_inverse:0"):
                run_sweep(args)

    def test_model_ablation_rejects_a_checkpoint_with_the_wrong_objective(self) -> None:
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
        with tempfile.TemporaryDirectory() as directory:
            args = self.make_args(Path(directory), "ogbench")
            args.presets = ["adaptive_no_inverse"]
            args.seeds = [0]
            save_checkpoint(
                Path(args.checkpoint),
                JumpPredictor(config),
                metadata={
                    "seed": 0,
                    "split": "train",
                    "model_config": config.__dict__,
                    "data_config": {"horizons": (1, 2), "max_horizon": 2},
                },
            )
            with self.assertRaisesRegex(ValueError, "inverse_dynamics_weight"):
                run_sweep(args)

    def test_metaworld_sweep_dispatches_tasks_and_goal_file(self) -> None:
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
        with tempfile.TemporaryDirectory() as directory:
            args = self.make_args(Path(directory), "metaworld")
            args.environment_version_match = "verified"
            args.seeds = [3]
            args.presets = ["adaptive_dual"]
            save_checkpoint(
                Path(args.checkpoint),
                JumpPredictor(config),
                metadata={
                    "seed": 3,
                    "split": "train",
                    "model_config": config.__dict__,
                    "data_config": {"horizons": (1, 2), "max_horizon": 2},
                },
            )
            args.measure_flops = True
            report = {
                "summary": {
                    "success_rate": 1.0,
                    "mean_planning_ms": 2.0,
                    "mean_forward_passes": 3.0,
                    "mean_candidate_evaluations": 12.0,
                },
                "results": [
                    {
                        "task": "reach-v3",
                        "cluster_id": "reach-v3",
                        "episode": 0,
                        "reset_seed": 3,
                        "success": True,
                        "steps": 1,
                        "total_reward": 1.0,
                        "planning_seconds": 0.002,
                        "planning_seconds_by_plan": [0.002],
                        "planning_calls": 1,
                        "downshifts": 0,
                        "mean_trusted_steps": 1.0,
                        "forward_passes": 3,
                        "candidate_evaluations": 12,
                        "predictor_flops": 100,
                        "predictor_flops_by_plan": [100],
                        "planner_flops": 150,
                        "planner_flops_by_plan": [150],
                        "reset_encoder_flops": 10,
                        "reset_encoder_seconds": 0.0001,
                        "encoder_flops": 50,
                        "encoder_flops_by_step": [40],
                        "encoder_seconds": 0.0005,
                        "encoder_seconds_by_step": [0.0004],
                        "decision_flops": 200,
                        "decision_flops_by_plan": [200],
                        "decision_seconds": 0.0026,
                        "decision_seconds_by_plan": [0.0026],
                    }
                ],
            }

            def fake_metaworld_evaluation(*call_args, **kwargs):
                model = call_args[0]
                model(
                    torch.zeros(1, 2, 4),
                    torch.zeros(1, 2, 2),
                    torch.ones(1, 2, dtype=torch.bool),
                    torch.ones(1, dtype=torch.long),
                )
                return report

            with (
                patch(
                    "worldmodels.__main__._load_evaluation_model",
                    return_value=(
                        config,
                        JumpPredictor(config),
                        torch.device("cpu"),
                    ),
                ),
                patch(
                    "worldmodels.__main__._load_evaluation_encoder",
                    return_value=TinyLatentEncoder(),
                ),
                patch(
                    "worldmodels.benchmarks.metaworld.evaluate_metaworld",
                    side_effect=fake_metaworld_evaluation,
                ) as evaluate,
                patch("worldmodels.benchmarks.ogbench.evaluate_ogbench") as ogbench,
            ):
                result = run_sweep(args)
            ogbench.assert_not_called()
            evaluate.assert_called_once()
            self.assertEqual(evaluate.call_args.args[2], ["reach-v3"])
            self.assertEqual(evaluate.call_args.args[3], args.goal_latents)
            self.assertEqual(evaluate.call_args.kwargs["seed"], 3)
            self.assertEqual(
                evaluate.call_args.kwargs["environment_version_match"], "verified"
            )
            self.assertEqual(result["signature"]["benchmark"], "metaworld")
            self.assertEqual(
                result["signature"]["environment_version_match"], "verified"
            )
            self.assertEqual(result["summary"]["adaptive_dual"]["seed_count"], 1)
            self.assertGreater(result["runs"][0]["total_flops"], 0)
            self.assertEqual(
                result["runs"][0]["flops_per_episode"],
                result["runs"][0]["total_flops"] / args.episodes,
            )
            self.assertGreater(
                result["summary"]["adaptive_dual"]["total_flops"]["mean"],
                0,
            )


if __name__ == "__main__":
    unittest.main()
