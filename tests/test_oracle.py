import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from worldmodels.config import PlannerConfig
from worldmodels.evaluation import evaluate_episode
from worldmodels.oracle import ExactSimulatorCEMPlanner, SimulatorCheckpoint


class FakeSimulator:
    def __init__(self, *, fail: bool = False) -> None:
        self.action_space = SimpleNamespace(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
        )
        self.data = SimpleNamespace(qpos=np.zeros(2, dtype=np.float32))
        self.position = np.zeros(2, dtype=np.float32)
        self.counter = 0
        self.fail = fail

    def step(self, action):
        self.counter += 1
        self.position = self.position + np.asarray(action, dtype=np.float32)
        self.data.qpos = self.position.copy()
        if self.fail and self.counter == 2:
            raise RuntimeError("candidate failed")
        distance = float(np.abs(self.position[0] - 1.0).sum())
        return self.position.copy(), -distance, False, False, {}


class FakeWrapper:
    def __init__(self, env: FakeSimulator) -> None:
        self.env = env
        self.action_space = env.action_space
        self.elapsed_steps = 0

    def step(self, action):
        self.elapsed_steps += 1
        return self.env.step(action)


def oracle_config(**overrides):
    options = {
        "candidates": 4,
        "iterations": 2,
        "elites": 2,
        "coarse_schedule": (3,),
        "fine_schedule": (3,),
        "execute_steps": 2,
        "initial_std": 0.5,
        "min_std": 0.02,
    }
    options.update(overrides)
    return PlannerConfig(**options)


class SimulatorCheckpointTests(unittest.TestCase):
    def test_restores_simulator_wrapper_and_rng_state(self) -> None:
        core = FakeSimulator()
        env = FakeWrapper(core)
        env.step(np.array([0.2, -0.1], dtype=np.float32))
        checkpoint = SimulatorCheckpoint.capture(env)
        expected_qpos = core.data.qpos.copy()
        expected_counter = core.counter
        expected_elapsed = env.elapsed_steps
        python_state = np.random.get_state()
        first = env.step(np.array([0.3, 0.4], dtype=np.float32))
        np.random.random(3)
        checkpoint.restore()
        np.testing.assert_array_equal(core.data.qpos, expected_qpos)
        self.assertEqual(core.counter, expected_counter)
        self.assertEqual(env.elapsed_steps, expected_elapsed)
        current_python_state = np.random.get_state()
        self.assertEqual(current_python_state[0], python_state[0])
        np.testing.assert_array_equal(current_python_state[1], python_state[1])
        self.assertEqual(current_python_state[2:], python_state[2:])
        second = env.step(np.array([0.3, 0.4], dtype=np.float32))
        np.testing.assert_array_equal(first[0], second[0])
        self.assertEqual(first[1], second[1])

    def test_requires_simulator_data(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires a MuJoCo data state"):
            SimulatorCheckpoint.capture(
                FakeWrapper(SimpleNamespace(action_space=SimpleNamespace()))
            )


class ExactSimulatorCEMTests(unittest.TestCase):
    def test_candidate_rollouts_do_not_change_live_state(self) -> None:
        core = FakeSimulator()
        env = FakeWrapper(core)
        env.step(np.array([0.2, 0.1], dtype=np.float32))
        expected = core.data.qpos.copy()
        expected_counter = core.counter
        expected_elapsed = env.elapsed_steps
        planner = ExactSimulatorCEMPlanner(env, 2, oracle_config(), seed=3)
        result = planner.plan(torch.zeros(1, 2), torch.ones(1, 2))
        np.testing.assert_array_equal(core.data.qpos, expected)
        self.assertEqual(core.counter, expected_counter)
        self.assertEqual(env.elapsed_steps, expected_elapsed)
        self.assertEqual(result.candidate_evaluations, 8)
        self.assertEqual(result.simulator_steps, 24)
        self.assertEqual(result.predictor_flops, 0)
        self.assertEqual(result.iterations_run, 2)
        self.assertEqual(tuple(result.actions.shape), (2, 2))
        self.assertTrue(torch.all(result.actions >= -1.0))
        self.assertTrue(torch.all(result.actions <= 1.0))

    def test_rollout_failure_still_restores_live_state(self) -> None:
        core = FakeSimulator(fail=True)
        env = FakeWrapper(core)
        expected = core.data.qpos.copy()
        expected_counter = core.counter
        planner = ExactSimulatorCEMPlanner(env, 2, oracle_config(), seed=3)
        with self.assertRaisesRegex(RuntimeError, "candidate failed"):
            planner.plan(torch.zeros(1, 2), torch.ones(1, 2))
        np.testing.assert_array_equal(core.data.qpos, expected)
        self.assertEqual(core.counter, expected_counter)
        self.assertEqual(env.elapsed_steps, 0)

    def test_deadline_stops_between_candidates(self) -> None:
        env = FakeWrapper(FakeSimulator())
        planner = ExactSimulatorCEMPlanner(
            env,
            2,
            oracle_config(time_budget_seconds=0.01),
            seed=3,
        )
        clock = iter(range(100))
        with patch("worldmodels.oracle.time.perf_counter", side_effect=lambda: float(next(clock))):
            result = planner.plan(torch.zeros(1, 2), torch.ones(1, 2))
        self.assertEqual(result.candidate_evaluations, 1)
        self.assertEqual(result.iterations_run, 1)
        self.assertTrue(result.deadline_limited)
        self.assertEqual(env.elapsed_steps, 0)

    def test_evaluation_records_simulator_compute(self) -> None:
        env = FakeWrapper(FakeSimulator())
        planner = ExactSimulatorCEMPlanner(
            env, 2, oracle_config(iterations=1, execute_steps=1), seed=3
        )

        def step(action):
            _observation, reward, terminated, truncated, info = env.step(
                action.detach().cpu().numpy()
            )
            return SimpleNamespace(
                latent=torch.zeros(1, 2),
                reward=reward,
                done=terminated or truncated,
                success=bool(info.get("success", False)),
            )

        result = evaluate_episode(
            planner,
            torch.zeros(1, 2),
            torch.ones(1, 2),
            step,
            max_steps=2,
        )
        self.assertEqual(result.planning_calls, 2)
        self.assertEqual(result.simulator_steps, 24)
        self.assertEqual(result.simulator_steps_by_plan, (12, 12))
        self.assertEqual(result.predictor_flops_by_plan, (0, 0))

    def test_rejects_invalid_action_bounds(self) -> None:
        env = FakeWrapper(FakeSimulator())
        env.env.action_space.high[0] = -1.0
        with self.assertRaisesRegex(ValueError, "finite ordered action bounds"):
            ExactSimulatorCEMPlanner(env, 2, oracle_config())


if __name__ == "__main__":
    unittest.main()
