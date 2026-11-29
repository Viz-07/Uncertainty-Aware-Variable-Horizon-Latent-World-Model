import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from worldmodels.__main__ import run_eval_metaworld
from worldmodels.benchmarks.metaworld import (
    MetaWorldLatentEnvironment,
    configure_metaworld_seeded_resets,
    evaluate_metaworld,
    metaworld_reset_identity,
)
from worldmodels.checkpoint import save_checkpoint
from worldmodels.config import ModelConfig
from worldmodels.model import JumpPredictor


class TinyLatentEncoder(nn.Module):
    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        values = observations.float().mean()
        batch_size = 1 if observations.ndim == 1 else observations.shape[0]
        return values.expand(batch_size, 2, 4)


class TinyMetaWorldEnvironment:
    def __init__(self) -> None:
        self.closed = False
        self.seeds = []
        self.action_space = SimpleNamespace(
            shape=(2,),
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
        )
        self.data = SimpleNamespace(qpos=np.zeros(2, dtype=np.float32))
        self._target_pos = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    def reset(self, *, seed: int) -> tuple[torch.Tensor, dict]:
        self.seeds.append(seed)
        return torch.zeros(5), {}

    def _get_pos_goal(self) -> np.ndarray:
        return self._target_pos

    def _get_obs(self) -> torch.Tensor:
        return torch.zeros(5)

    def step(self, action) -> tuple[torch.Tensor, float, bool, bool, dict]:
        self.data.qpos = self.data.qpos + np.asarray(action, dtype=np.float32)
        return torch.ones(5), 1.0, False, False, {"success": True}

    def close(self) -> None:
        self.closed = True


class NumpyNoiseMetaWorldEnvironment(TinyMetaWorldEnvironment):
    def reset(self, *, seed: int) -> tuple[torch.Tensor, dict]:
        _observation, info = super().reset(seed=seed)
        self.data.qpos = np.random.random(2).astype(np.float32)
        return torch.full((5,), float(self.data.qpos[0])), info


def tiny_config() -> ModelConfig:
    return ModelConfig(
        latent_tokens=2,
        latent_dim=4,
        action_dim=2,
        max_horizon=2,
        model_dim=8,
        action_heads=2,
        action_layers=1,
        predictor_layers=1,
    )


def encode_goal_observation(observation: torch.Tensor) -> torch.Tensor:
    return TinyLatentEncoder()(observation.unsqueeze(0))[0]


class MetaWorldEvaluationTests(unittest.TestCase):
    def test_reset_configuration_initializes_task_and_unfreezes_reset_sampling(self) -> None:
        unwrapped = TinyMetaWorldEnvironment()
        unwrapped.selected_tasks = []
        unwrapped.set_task = unwrapped.selected_tasks.append
        unwrapped._freeze_rand_vec = True
        wrapper = SimpleNamespace(
            env=unwrapped,
            unwrapped=unwrapped,
            tasks=["door-open-v3", "reach-v3"],
            sample_tasks_on_reset=True,
        )
        environment = SimpleNamespace(env=wrapper, unwrapped=unwrapped)
        configure_metaworld_seeded_resets(environment)
        configure_metaworld_seeded_resets(environment)
        self.assertEqual(unwrapped.selected_tasks, ["door-open-v3"])
        self.assertFalse(wrapper.sample_tasks_on_reset)
        self.assertFalse(unwrapped._freeze_rand_vec)

    def test_seeded_task_cycle_loads_goal_file_and_closes_environments(self) -> None:
        model = JumpPredictor(tiny_config())
        environments = {
            "reach-v3": TinyMetaWorldEnvironment(),
            "push-v3": TinyMetaWorldEnvironment(),
        }
        with tempfile.TemporaryDirectory() as directory:
            goal_file = Path(directory) / "goals.pt"
            torch.save(
                {task: torch.zeros(2, 4) for task in environments},
                goal_file,
            )
            report = evaluate_metaworld(
                model,
                TinyLatentEncoder(),
                tuple(environments),
                goal_file,
                preset_name="one_step_mpc_5",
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
                use_render=False,
                measure_flops=True,
                env_factory=lambda task: environments[task],
                bootstrap_resamples=32,
            )
        self.assertEqual(report["summary"]["success_rate"], 1.0)
        self.assertTrue(report["confidence_intervals"]["available"])
        self.assertEqual(report["confidence_intervals"]["cluster_count"], 2)
        self.assertEqual(
            [result["cluster_id"] for result in report["results"]],
            ["reach-v3", "push-v3", "reach-v3"],
        )
        self.assertEqual(report["summary"]["planning_calls"], 1.0)
        self.assertEqual(
            [result["task"] for result in report["results"]],
            [
                "reach-v3",
                "push-v3",
                "reach-v3",
            ],
        )
        self.assertEqual(environments["reach-v3"].seeds, [7, 9])
        self.assertEqual(environments["push-v3"].seeds, [8])
        self.assertTrue(
            all(environment.closed for environment in environments.values())
        )
        self.assertEqual(report["benchmark"], "metaworld")
        self.assertTrue(
            all(item["initial_observation_sha256"] for item in report["results"])
        )
        self.assertTrue(
            all(item["goal_observation_sha256"] is None for item in report["results"])
        )
        self.assertTrue(
            all(item["goal_provenance_verified"] is False for item in report["results"])
        )
        self.assertTrue(
            all(item["goal_target_verified"] is False for item in report["results"])
        )
        self.assertTrue(report["stop_threshold_is_infinite"])
        self.assertEqual(report["planner_config"]["time_budget_seconds"], 0.1)
        self.assertEqual(report["wall_budget_per_plan"], 0.1)
        self.assertIsNone(report["planner_config"]["stop_threshold"])
        self.assertEqual(report["compute_profile_version"], "decision-cycle-v1")
        self.assertEqual(report["compute_scope"], "planner_and_observation_encoding")
        self.assertEqual(
            report["compute_flop_backend"],
            "torch.utils.flop_counter.FlopCounterMode",
        )
        self.assertTrue(report["compute_measurement"]["planner_flops_measured"])
        self.assertTrue(report["compute_measurement"]["encoder_flops_measured"])
        self.assertGreater(report["summary"]["mean_planner_flops"], 0)
        self.assertGreater(report["summary"]["mean_decision_flops"], 0)
        self.assertGreater(report["summary"]["mean_decision_ms"], 0.0)
        self.assertTrue(
            all(
                item["decision_flops"]
                == item["planner_flops"] + item["encoder_flops"]
                for item in report["results"]
            )
        )
        self.assertTrue(
            all(len(item["decision_flops_by_plan"]) == 1 for item in report["results"])
        )
        self.assertTrue(
            all(len(item["decision_seconds_by_plan"]) == 1 for item in report["results"])
        )

    def test_episode_numpy_rng_is_seeded_and_restored(self) -> None:
        def evaluate() -> dict:
            return evaluate_metaworld(
                JumpPredictor(tiny_config()),
                TinyLatentEncoder(),
                ["reach-v3"],
                {"reach-v3": torch.zeros(2, 4)},
                preset_name="one_step_mpc_5",
                planner_overrides={
                    "candidates": 4,
                    "iterations": 1,
                    "elites": 2,
                    "execute_steps": 1,
                    "min_trusted_steps": 0,
                    "uncertainty_penalty": 0.0,
                },
                episodes=1,
                max_steps=1,
                seed=7,
                use_render=False,
                env_factory=lambda task: NumpyNoiseMetaWorldEnvironment(),
                bootstrap_resamples=16,
            )

        np.random.seed(123)
        before = np.random.get_state()
        first = evaluate()
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        np.random.seed(456)
        second = evaluate()
        self.assertEqual(
            first["results"][0]["initial_environment_sha256"],
            second["results"][0]["initial_environment_sha256"],
        )

    def test_simulator_oracle_uses_each_task_environment(self) -> None:
        environments = {
            "reach-v3": TinyMetaWorldEnvironment(),
            "push-v3": TinyMetaWorldEnvironment(),
        }
        report = evaluate_metaworld(
            JumpPredictor(tiny_config()),
            TinyLatentEncoder(),
            tuple(environments),
            {task: torch.zeros(2, 4) for task in environments},
            preset_name="simulator_oracle",
            planner_overrides={
                "candidates": 2,
                "iterations": 1,
                "elites": 2,
                "coarse_schedule": (3,),
                "execute_steps": 1,
            },
            episodes=2,
            max_steps=2,
            use_render=False,
            env_factory=lambda task: environments[task],
        )
        self.assertEqual(report["planner_kind"], "exact_simulator_cem")
        self.assertEqual(report["summary"]["success_rate"], 1.0)
        self.assertEqual(report["summary"]["mean_simulator_steps"], 2.0)
        self.assertTrue(all(environment.closed for environment in environments.values()))
        self.assertEqual(
            [result["simulator_steps_by_plan"] for result in report["results"]],
            [(2,), (2,)],
        )

    def test_stacked_goal_latents_select_one_goal_per_task_episode(self) -> None:
        model = JumpPredictor(tiny_config())
        report = evaluate_metaworld(
            model,
            TinyLatentEncoder(),
            ["reach-v3"],
            {"reach-v3": torch.zeros(2, 2, 4)},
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
            use_render=False,
            env_factory=lambda task: TinyMetaWorldEnvironment(),
        )
        self.assertEqual(len(report["results"]), 2)
        self.assertFalse(report["confidence_intervals"]["available"])
        self.assertEqual(report["confidence_intervals"]["cluster_count"], 1)

    def test_goal_artifact_binds_each_planned_latent_to_its_raw_observation(self) -> None:
        observations = torch.stack(
            (
                torch.zeros(8, 8, 3, dtype=torch.uint8),
                torch.full((8, 8, 3), 255, dtype=torch.uint8),
            )
        )
        latents = torch.stack(
            [encode_goal_observation(observation) for observation in observations]
        )
        artifact = {
            "format_version": 2,
            "latents": {"reach-v3": latents},
            "observations": {"reach-v3": observations},
            "goal_positions": {
                "reach-v3": torch.tensor(
                    [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
                    dtype=torch.float32,
                )
            },
        }
        report = evaluate_metaworld(
            JumpPredictor(tiny_config()),
            TinyLatentEncoder(),
            ["reach-v3"],
            artifact,
            goal_encoder=encode_goal_observation,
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
            use_render=False,
            env_factory=lambda task: TinyMetaWorldEnvironment(),
            environment_version_match="verified",
        )
        self.assertEqual(report["environment_version_match"], "verified")
        self.assertEqual(report["goal_artifact_format_version"], 2)
        self.assertTrue(
            all(item["goal_provenance_verified"] for item in report["results"])
        )
        self.assertTrue(
            all(item["goal_target_verified"] for item in report["results"])
        )
        self.assertTrue(
            all(item["goal_observation_sha256"] for item in report["results"])
        )
        self.assertTrue(
            all(item["goal_environment_sha256"] for item in report["results"])
        )
        self.assertNotEqual(
            report["results"][0]["goal_latent_sha256"],
            report["results"][1]["goal_latent_sha256"],
        )

        artifact["latents"]["reach-v3"][1] = torch.zeros(2, 4)
        with self.assertRaisesRegex(ValueError, "does not exactly match"):
            evaluate_metaworld(
                JumpPredictor(tiny_config()),
                TinyLatentEncoder(),
                ["reach-v3"],
                artifact,
                goal_encoder=encode_goal_observation,
                preset_name="one_step_mpc_5",
                episodes=2,
                max_steps=1,
                use_render=False,
                env_factory=lambda task: TinyMetaWorldEnvironment(),
            )

    def test_goal_artifact_applies_cached_target_to_simulator(self) -> None:
        observation = torch.zeros(8, 8, 3, dtype=torch.uint8)
        artifact = {
            "format_version": 2,
            "latents": {
                "reach-v3": encode_goal_observation(observation).unsqueeze(0)
            },
            "observations": {"reach-v3": observation.unsqueeze(0)},
            "goal_positions": {"reach-v3": torch.tensor([[4.0, 5.0, 6.0]])},
        }
        environment = TinyMetaWorldEnvironment()
        report = evaluate_metaworld(
            JumpPredictor(tiny_config()),
            TinyLatentEncoder(),
            ["reach-v3"],
            artifact,
            goal_encoder=encode_goal_observation,
            preset_name="one_step_mpc_5",
            episodes=1,
            max_steps=1,
            use_render=False,
            env_factory=lambda task: environment,
        )
        np.testing.assert_array_equal(environment._get_pos_goal(), [4.0, 5.0, 6.0])
        self.assertTrue(report["results"][0]["goal_target_verified"])
        self.assertTrue(report["results"][0]["goal_provenance_verified"])

    def test_manifold_preset_requires_reference_cache(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires a reference cache"):
            evaluate_metaworld(
                JumpPredictor(tiny_config()),
                TinyLatentEncoder(),
                ["reach-v3"],
                {"reach-v3": torch.zeros(2, 4)},
                preset_name="adaptive_dual",
            )

    def test_goal_latents_must_cover_tasks_and_match_model_shape(self) -> None:
        model = JumpPredictor(tiny_config())
        with self.assertRaisesRegex(ValueError, "missing goal latents"):
            evaluate_metaworld(
                model,
                TinyLatentEncoder(),
                ["reach-v3"],
                {},
                preset_name="one_step_mpc_5",
            )
        with self.assertRaisesRegex(ValueError, "must have shape"):
            evaluate_metaworld(
                model,
                TinyLatentEncoder(),
                ["reach-v3"],
                {"reach-v3": torch.zeros(2, 3)},
                preset_name="one_step_mpc_5",
            )

    def test_reset_identity_includes_full_precision_observation_and_simulator_state(
        self,
    ) -> None:
        observation = np.array([1.0, 2.0], dtype=np.float64)
        environment = SimpleNamespace(
            data=SimpleNamespace(
                qpos=np.array([3.0, 4.0], dtype=np.float64),
                qvel=np.array([5.0, 6.0], dtype=np.float64),
            ),
            _get_pos_goal=lambda: np.array([7.0, 8.0], dtype=np.float64),
        )
        initial_hash, goal_hash = metaworld_reset_identity(environment, observation)
        changed_qvel = SimpleNamespace(
            data=SimpleNamespace(
                qpos=environment.data.qpos,
                qvel=np.array([5.0, np.nextafter(6.0, np.inf)], dtype=np.float64),
            ),
            _get_pos_goal=environment._get_pos_goal,
        )
        self.assertNotEqual(
            initial_hash,
            metaworld_reset_identity(changed_qvel, observation)[0],
        )
        environment.data.qpos = environment.data.qpos + 1e-12
        self.assertNotEqual(
            initial_hash,
            metaworld_reset_identity(environment, observation)[0],
        )
        self.assertEqual(
            goal_hash,
            metaworld_reset_identity(environment, observation)[1],
        )
        changed_observation = observation.copy()
        changed_observation[0] = np.nextafter(changed_observation[0], np.inf)
        self.assertNotEqual(
            initial_hash,
            metaworld_reset_identity(environment, changed_observation)[0],
        )

    def test_reset_moves_goal_to_observation_device_and_dtype(self) -> None:
        adapter = MetaWorldLatentEnvironment(
            TinyMetaWorldEnvironment(),
            TinyLatentEncoder(),
            use_render=False,
        )
        initial, goal = adapter.reset(
            seed=1,
            goal_latent=torch.zeros(2, 4, dtype=torch.float64),
        )
        self.assertEqual(goal.device, initial.device)
        self.assertEqual(goal.dtype, initial.dtype)
        self.assertIsNotNone(adapter.last_initial_observation_sha256)
        self.assertIsNone(adapter.last_goal_observation_sha256)
        self.assertFalse(adapter.last_goal_provenance_verified)
        adapter.close()

    def test_raw_goal_observation_alone_does_not_verify_unrelated_latent(self) -> None:
        adapter = MetaWorldLatentEnvironment(
            TinyMetaWorldEnvironment(),
            TinyLatentEncoder(),
            use_render=False,
        )
        adapter.reset(
            seed=1,
            goal_latent=torch.zeros(2, 4),
            goal_observation=torch.ones(5),
        )
        self.assertIsNotNone(adapter.last_initial_observation_sha256)
        self.assertIsNotNone(adapter.last_goal_observation_sha256)
        self.assertFalse(adapter.last_goal_provenance_verified)
        adapter.close()

    def test_goal_observation_encoder_verifies_planned_latent(self) -> None:
        goal_observation = torch.ones(5)
        goal_latent = encode_goal_observation(goal_observation)
        adapter = MetaWorldLatentEnvironment(
            TinyMetaWorldEnvironment(),
            TinyLatentEncoder(),
            use_render=False,
        )
        initial, goal = adapter.reset(
            seed=1,
            goal_latent=goal_latent,
            goal_observation=goal_observation,
            goal_position=torch.tensor([1.0, 2.0, 3.0]),
            goal_encoder=encode_goal_observation,
        )
        self.assertTrue(adapter.last_goal_provenance_verified)
        self.assertTrue(adapter.last_goal_target_verified)
        self.assertTrue(torch.equal(goal, goal_latent.to(initial)))
        adapter.close()

    def test_mismatched_goal_latent_and_observation_fail_closed(self) -> None:
        encoder = TinyLatentEncoder()
        adapter = MetaWorldLatentEnvironment(
            TinyMetaWorldEnvironment(),
            encoder,
            use_render=False,
        )
        with self.assertRaisesRegex(ValueError, "does not exactly match"):
            adapter.reset(
                seed=1,
                goal_latent=torch.zeros(2, 4),
                goal_observation=torch.ones(5),
                goal_encoder=encode_goal_observation,
            )
        adapter.close()

    def test_eval_command_loads_checkpoint_and_writes_report(self) -> None:
        config = tiny_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "predictor.pt"
            encoder_checkpoint = root / "vjepa.pt"
            pooler_checkpoint = root / "pooler.pt"
            goal_file = root / "goals.pt"
            output = root / "report.json"
            save_checkpoint(
                checkpoint,
                JumpPredictor(config),
                metadata={"model_config": config.__dict__},
            )
            encoder_checkpoint.touch()
            pooler_checkpoint.touch()
            torch.save({"reach-v3": torch.zeros(2, 4)}, goal_file)
            args = argparse.Namespace(
                checkpoint=str(checkpoint),
                encoder_checkpoint=str(encoder_checkpoint),
                pooler_checkpoint=str(pooler_checkpoint),
                tasks=["reach-v3"],
                goal_latents=str(goal_file),
                reference_cache=None,
                preset="adaptive_aleatoric",
                output=str(output),
                episodes=1,
                max_steps=2,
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
                environment_version_match="verified",
            )
            fake_report = {
                "preset": "adaptive_aleatoric",
                "environment_version_match": "verified",
                "summary": {"success_rate": 1.0},
                "results": [],
            }
            with (
                patch(
                    "worldmodels.vjepa.load_vjepa2_1_latent_encoder",
                    return_value=TinyLatentEncoder(),
                ),
                patch(
                    "worldmodels.benchmarks.metaworld.evaluate_metaworld",
                    return_value=fake_report,
                ) as evaluate,
            ):
                result = run_eval_metaworld(args)
            self.assertEqual(evaluate.call_args.kwargs["wall_budget_per_plan"], 0.25)
            self.assertEqual(
                evaluate.call_args.kwargs["environment_version_match"], "verified"
            )
            self.assertEqual(result["summary"]["success_rate"], 1.0)
            self.assertTrue(output.is_file())
            report = json.loads(output.read_text())
            self.assertEqual(report["preset"], "adaptive_aleatoric")
            self.assertEqual(report["goal_latents"], str(goal_file.resolve()))
            self.assertEqual(report["environment_version_match"], "verified")


if __name__ == "__main__":
    unittest.main()
