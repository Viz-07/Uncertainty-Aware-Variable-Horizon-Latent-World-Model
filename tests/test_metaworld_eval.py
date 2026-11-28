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
    evaluate_metaworld,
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

    def reset(self, *, seed: int) -> tuple[torch.Tensor, dict]:
        self.seeds.append(seed)
        return torch.zeros(5), {}

    def step(self, action) -> tuple[torch.Tensor, float, bool, bool, dict]:
        self.data.qpos = self.data.qpos + np.asarray(action, dtype=np.float32)
        return torch.ones(5), 1.0, False, False, {"success": True}

    def close(self) -> None:
        self.closed = True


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


class MetaWorldEvaluationTests(unittest.TestCase):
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
        self.assertEqual([result["task"] for result in report["results"]], [
            "reach-v3",
            "push-v3",
            "reach-v3",
        ])
        self.assertEqual(environments["reach-v3"].seeds, [7, 9])
        self.assertEqual(environments["push-v3"].seeds, [8])
        self.assertTrue(all(environment.closed for environment in environments.values()))
        self.assertTrue(report["stop_threshold_is_infinite"])
        self.assertEqual(report["planner_config"]["time_budget_seconds"], 0.1)
        self.assertEqual(report["wall_budget_per_plan"], 0.1)
        self.assertIsNone(report["planner_config"]["stop_threshold"])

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
                    "worldmodels.benchmarks.metaworld.evaluate_metaworld",
                    return_value=fake_report,
                ) as evaluate,
            ):
                result = run_eval_metaworld(args)
            self.assertEqual(evaluate.call_args.kwargs["wall_budget_per_plan"], 0.25)
            self.assertEqual(result["summary"]["success_rate"], 1.0)
            self.assertTrue(output.is_file())
            report = json.loads(output.read_text())
            self.assertEqual(report["preset"], "adaptive_aleatoric")
            self.assertEqual(report["goal_latents"], str(goal_file.resolve()))


if __name__ == "__main__":
    unittest.main()
