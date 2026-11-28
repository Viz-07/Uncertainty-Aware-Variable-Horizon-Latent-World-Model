import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from worldmodels.__main__ import run_eval_tdmpc2_metaworld, run_eval_tdmpc2_ogbench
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
        return np.zeros(2, dtype=np.float32), {"goal": np.ones(2, dtype=np.float32)}

    def step(self, action):
        return np.full(2, 2.0, dtype=np.float32), 1.0, False, False, {"success": True}

    def close(self):
        self.closed = True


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

    def reset(self, *, seed, options):
        self.reset_calls.append((seed, options))
        return np.arange(4, dtype=np.float32), {}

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
        self.assertEqual(report["compute_scope"], "tdmpc2_encode_and_mpc_agent_act")
        self.assertFalse(report["paired_comparison_eligible"])
        self.assertEqual(
            report["scientific_status"], "engineering_evaluation_not_promoted"
        )
        self.assertEqual(report["summary"]["success_rate"], 1.0)
        self.assertEqual(report["results"][0]["task_id"], 1)
        self.assertEqual(report["results"][0]["reset_seed"], 5)
        self.assertIsNotNone(report["results"][0]["goal_observation_sha256"])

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

    def test_metaworld_cli_rejects_multitask_before_loading_cuda_agent(self) -> None:
        args = Namespace(tasks=["reach-v3", "push-v3"])
        with patch("worldmodels.__main__.load_tdmpc2_agent") as load:
            with self.assertRaisesRegex(ValueError, "exactly one task"):
                run_eval_tdmpc2_metaworld(args)
            load.assert_not_called()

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
