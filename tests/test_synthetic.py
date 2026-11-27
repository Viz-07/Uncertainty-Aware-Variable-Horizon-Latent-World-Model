import unittest

import torch

from worldmodels.synthetic import SyntheticEnvironmentConfig, SyntheticLatentEnvironment


class SyntheticEnvironmentTests(unittest.TestCase):
    def test_reset_is_deterministic(self) -> None:
        config = SyntheticEnvironmentConfig(seed=4)
        first = SyntheticLatentEnvironment(config)
        second = SyntheticLatentEnvironment(config)
        first_state, first_goal = first.reset(seed=9)
        second_state, second_goal = second.reset(seed=9)
        self.assertTrue(torch.equal(first_state, second_state))
        self.assertTrue(torch.equal(first_goal, second_goal))

    def test_step_returns_latent_and_terminal_result(self) -> None:
        environment = SyntheticLatentEnvironment(
            SyntheticEnvironmentConfig(goal_tolerance=1e9)
        )
        environment.reset(seed=2)
        result = environment.step(torch.zeros(3))
        self.assertEqual(result.latent.shape, (4, 8))
        self.assertTrue(result.done)
        self.assertTrue(result.success)
        self.assertTrue(torch.isfinite(torch.tensor(result.reward)))


if __name__ == "__main__":
    unittest.main()
