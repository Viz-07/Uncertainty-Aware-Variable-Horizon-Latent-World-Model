import tempfile
import unittest
from pathlib import Path

import torch

from worldmodels.cache import load_trajectory_cache, save_trajectory_cache
from worldmodels.data import Trajectory


class TrajectoryCacheTests(unittest.TestCase):
    def test_sharded_round_trip(self) -> None:
        trajectories = [
            Trajectory(
                latents=torch.randn(12, 3, 5),
                actions=torch.randn(12, 2),
                valids=torch.arange(12) < 10,
                goals=torch.randn(3, 5),
            )
            for _ in range(5)
        ]
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            manifest = save_trajectory_cache(trajectories, cache_dir, shard_size=2)
            self.assertEqual(manifest.num_shards, 3)
            self.assertEqual(manifest.num_trajectories, 5)
            self.assertEqual(manifest.dtype, "torch.float16")
            self.assertFalse(list(cache_dir.glob("*.tmp")))

            restored = load_trajectory_cache(cache_dir)
            self.assertEqual(len(restored), len(trajectories))
            for expected, actual in zip(trajectories, restored):
                self.assertTrue(torch.allclose(expected.latents, actual.latents, atol=1e-3))
                self.assertTrue(torch.equal(expected.actions, actual.actions))
                self.assertTrue(torch.equal(expected.valids, actual.valids))
                self.assertTrue(torch.allclose(expected.goals, actual.goals, atol=1e-3))
            payload = torch.load(
                cache_dir / "shard_00000.pt",
                map_location="cpu",
                weights_only=True,
            )
            self.assertEqual(payload[0]["latents"].dtype, torch.float16)
            self.assertEqual(
                payload[0]["latents"].numel() * payload[0]["latents"].element_size(),
                trajectories[0].latents.numel() * trajectories[0].latents.element_size() // 2,
            )
            self.assertEqual(payload[0]["goals"].dtype, torch.float16)
            self.assertEqual(payload[0]["actions"].dtype, torch.float32)

            with self.assertRaises(FileExistsError):
                save_trajectory_cache(trajectories, cache_dir, shard_size=2)

    def test_resume_appends_without_rewriting_completed_shards(self) -> None:
        trajectories = [
            Trajectory(
                latents=torch.full((3, 2, 4), float(index)),
                actions=torch.full((3, 1), float(index)),
            )
            for index in range(5)
        ]
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            first = save_trajectory_cache(
                trajectories[:2], cache_dir, shard_size=2
            )
            self.assertEqual(first.num_trajectories, 2)
            completed = (cache_dir / "shard_00000.pt").read_bytes()
            resumed = save_trajectory_cache(
                trajectories[2:], cache_dir, shard_size=2, resume=True
            )
            self.assertEqual(resumed.num_trajectories, 5)
            self.assertEqual(resumed.num_shards, 3)
            self.assertEqual((cache_dir / "shard_00000.pt").read_bytes(), completed)
            self.assertEqual(
                [trajectory.actions[0, 0].item() for trajectory in load_trajectory_cache(cache_dir)],
                [0.0, 1.0, 2.0, 3.0, 4.0],
            )
            unchanged = save_trajectory_cache([], cache_dir, shard_size=2, resume=True)
            self.assertEqual(unchanged, resumed)
            with self.assertRaisesRegex(ValueError, "dtype"):
                save_trajectory_cache(
                    [],
                    cache_dir,
                    shard_size=2,
                    latent_dtype=torch.float32,
                    resume=True,
                )

    def test_float32_storage_and_dtype_validation(self) -> None:
        trajectory = Trajectory(
            latents=torch.randn(4, 2, 3),
            actions=torch.randn(4, 1),
        )
        with tempfile.TemporaryDirectory() as directory:
            manifest = save_trajectory_cache(
                [trajectory],
                Path(directory) / "cache",
                latent_dtype=torch.float32,
            )
            self.assertEqual(manifest.dtype, "torch.float32")
            restored = load_trajectory_cache(Path(directory) / "cache")
            self.assertTrue(torch.equal(trajectory.latents, restored[0].latents))
            with self.assertRaisesRegex(ValueError, "floating-point"):
                save_trajectory_cache(
                    [trajectory],
                    Path(directory) / "invalid",
                    latent_dtype=torch.int64,
                )


if __name__ == "__main__":
    unittest.main()
