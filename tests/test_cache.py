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
            self.assertEqual(len(manifest.trajectory_ids), len(trajectories))
            self.assertEqual(len(manifest.splits), len(trajectories))
            self.assertEqual(len(manifest.cluster_ids), len(trajectories))
            for index, (expected, actual) in enumerate(zip(trajectories, restored)):
                self.assertTrue(
                    torch.equal(expected.latents.to(torch.float16), actual.latents)
                )
                self.assertTrue(torch.equal(expected.actions, actual.actions))
                self.assertTrue(torch.equal(expected.valids, actual.valids))
                self.assertTrue(
                    torch.equal(expected.goals.to(torch.float16), actual.goals)
                )
                self.assertEqual(actual.trajectory_id, manifest.trajectory_ids[index])
                self.assertEqual(actual.split, manifest.splits[index])
                self.assertEqual(actual.cluster_id, manifest.cluster_ids[index])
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

    def test_cache_clones_views_before_serialization(self) -> None:
        parent_latents = torch.randn(100, 2, 4)
        parent_actions = torch.randn(100, 1)
        parent_valids = torch.ones(100, dtype=torch.bool)
        parent_goals = torch.randn(100, 4)
        trajectory = Trajectory(
            latents=parent_latents[20:30],
            actions=parent_actions[20:30],
            valids=parent_valids[20:30],
            goals=parent_goals[20:22],
        )
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            save_trajectory_cache(
                [trajectory],
                cache_dir,
                latent_dtype=torch.float32,
            )
            payload = torch.load(
                cache_dir / "shard_00000.pt",
                map_location="cpu",
                weights_only=True,
            )[0]
            for name in ("latents", "actions", "valids", "goals"):
                tensor = payload[name]
                self.assertEqual(
                    tensor.untyped_storage().nbytes(),
                    tensor.numel() * tensor.element_size(),
                )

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

    def test_split_assignment_is_deterministic_and_order_independent(self) -> None:
        trajectories = [
            Trajectory(
                latents=torch.full((4, 1, 2), float(index)),
                actions=torch.full((4, 1), float(index)),
                trajectory_id=f"official-{index}",
                cluster_id="cube-single",
            )
            for index in range(40)
        ]
        with tempfile.TemporaryDirectory() as directory:
            first = save_trajectory_cache(
                trajectories,
                Path(directory) / "first",
                shard_size=8,
                calibration_fraction=0.25,
                split_seed=17,
            )
            second = save_trajectory_cache(
                reversed(trajectories),
                Path(directory) / "second",
                shard_size=8,
                calibration_fraction=0.25,
                split_seed=17,
            )
            first_assignment = dict(zip(first.trajectory_ids, first.splits))
            second_assignment = dict(zip(second.trajectory_ids, second.splits))
            self.assertEqual(first_assignment, second_assignment)
            self.assertEqual(set(first_assignment.values()), {"train", "calibration"})
            self.assertEqual(first.cluster_ids, ("cube-single",) * 40)
            self.assertEqual(first.calibration_fraction, 0.25)
            self.assertEqual(first.split_seed, 17)

    def test_explicit_test_split_is_preserved(self) -> None:
        trajectory = Trajectory(
            latents=torch.zeros(4, 1, 2),
            actions=torch.zeros(4, 1),
            trajectory_id="official-validation-0",
            split="test",
            cluster_id="cube-single-validation",
        )
        with tempfile.TemporaryDirectory() as directory:
            manifest = save_trajectory_cache(
                [trajectory],
                Path(directory) / "cache",
                split="train",
                calibration_fraction=0.5,
            )
            self.assertEqual(manifest.splits, ("test",))
            self.assertEqual(load_trajectory_cache(Path(directory) / "cache")[0].split, "test")

    def test_resume_preserves_metadata_and_rejects_duplicates(self) -> None:
        trajectories = [
            Trajectory(
                latents=torch.full((3, 1, 2), float(index)),
                actions=torch.full((3, 1), float(index)),
                trajectory_id=f"trajectory-{index}",
            )
            for index in range(3)
        ]
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            save_trajectory_cache(trajectories[:1], cache_dir, shard_size=2)
            resumed = save_trajectory_cache(
                trajectories[1:],
                cache_dir,
                shard_size=2,
                resume=True,
            )
            self.assertEqual(resumed.trajectory_ids, tuple(f"trajectory-{i}" for i in range(3)))
            with self.assertRaisesRegex(ValueError, "duplicate trajectory_id"):
                save_trajectory_cache(
                    trajectories[:1],
                    cache_dir,
                    shard_size=2,
                    resume=True,
                )
            with self.assertRaisesRegex(ValueError, "split settings"):
                save_trajectory_cache(
                    [],
                    cache_dir,
                    shard_size=2,
                    resume=True,
                    split_seed=1,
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
