import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from worldmodels.cache import save_trajectory_cache
from worldmodels.config import DataConfig
from worldmodels.data import (
    LatentTrajectoryDataset,
    ShardedLatentDataset,
    Trajectory,
    synthetic_trajectories,
)


class LatentTrajectoryDatasetTests(unittest.TestCase):
    def test_sampler_never_crosses_invalid_boundaries(self) -> None:
        length = 8
        latents = torch.arange(length, dtype=torch.float32).view(length, 1, 1)
        latents = latents.expand(length, 2, 3).clone()
        actions = torch.arange(length, dtype=torch.float32).view(length, 1)
        actions = actions.expand(length, 2).clone()
        valids = torch.tensor([True, True, True, False, True, True, True, True])
        latents[~valids] = float("nan")
        actions[~valids] = float("nan")
        trajectory = Trajectory(latents=latents, actions=actions, valids=valids)
        dataset = LatentTrajectoryDataset(
            [trajectory],
            DataConfig(horizons=(1, 2, 4), max_horizon=4),
        )

        for index in range(len(dataset)):
            sample = dataset[index]
            self.assertTrue(torch.isfinite(sample["z_t"]).all())
            self.assertTrue(torch.isfinite(sample["z_target"]).all())
            self.assertTrue(torch.isfinite(sample["actions"]).all())
            horizon = int(sample["horizon"])
            start = int(sample["z_t"][0, 0])
            self.assertEqual(int(sample["z_target"][0, 0]), start + horizon)
            self.assertEqual(int(sample["action_mask"].sum()), horizon)
            expected = torch.arange(start, start + horizon, dtype=torch.float32)
            self.assertTrue(torch.equal(sample["actions"][:horizon, 0], expected))

    def test_synthetic_generator_is_deterministic(self) -> None:
        first = synthetic_trajectories(num_trajectories=2, trajectory_length=10, seed=7)
        second = synthetic_trajectories(num_trajectories=2, trajectory_length=10, seed=7)
        for left, right in zip(first, second):
            self.assertTrue(torch.equal(left.latents, right.latents))
            self.assertTrue(torch.equal(left.actions, right.actions))


class ShardedLatentDatasetTests(unittest.TestCase):
    def _trajectories(self, count: int = 3) -> list[Trajectory]:
        trajectories = []
        for trajectory_index in range(count):
            values = torch.arange(6, dtype=torch.float32) + 100 * trajectory_index
            trajectories.append(
                Trajectory(
                    latents=values.view(6, 1, 1).expand(6, 2, 3),
                    actions=values.view(6, 1).expand(6, 2),
                )
            )
        return trajectories

    def test_streams_boundary_safe_windows_from_shards(self) -> None:
        config = DataConfig(horizons=(1, 2, 4), max_horizon=4)
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            save_trajectory_cache(self._trajectories(), cache_dir, shard_size=2)
            dataset = ShardedLatentDataset(cache_dir, config, shuffle=False)
            samples = list(dataset)
            self.assertEqual(len(samples), 15)
            self.assertEqual(dataset.manifest.num_shards, 2)
            for sample in samples:
                start = int(sample["z_t"][0, 0]) % 100
                horizon = int(sample["horizon"])
                self.assertIn(horizon, (1, 2, 4))
                self.assertEqual(int(sample["z_target"][0, 0]) % 100, start + horizon)
                self.assertEqual(int(sample["action_mask"].sum()), horizon)
                self.assertEqual(sample["actions"].shape, (4, 2))

    def test_never_samples_across_invalid_boundaries(self) -> None:
        values = torch.arange(8, dtype=torch.float32)
        trajectory = Trajectory(
            latents=values.view(8, 1, 1).expand(8, 2, 3),
            actions=values.view(8, 1).expand(8, 2),
            valids=torch.tensor([True, True, True, False, True, True, True, True]),
        )
        trajectory.latents[3] = float("nan")
        trajectory.actions[3] = float("nan")
        config = DataConfig(horizons=(1, 2, 4), max_horizon=4)
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            save_trajectory_cache([trajectory], cache_dir)
            samples = list(ShardedLatentDataset(cache_dir, config, shuffle=False))
            self.assertEqual(len(samples), 5)
            for sample in samples:
                self.assertTrue(torch.isfinite(sample["z_t"]).all())
                self.assertTrue(torch.isfinite(sample["z_target"]).all())
                self.assertTrue(torch.isfinite(sample["actions"]).all())

    def test_distributed_ranks_receive_disjoint_shards(self) -> None:
        config = DataConfig(horizons=(1,), max_horizon=1)
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            save_trajectory_cache(self._trajectories(4), cache_dir, shard_size=1)
            rank_zero = list(
                ShardedLatentDataset(
                    cache_dir, config, rank=0, world_size=2, shuffle=False
                )
            )
            rank_one = list(
                ShardedLatentDataset(
                    cache_dir, config, rank=1, world_size=2, shuffle=False
                )
            )
            self.assertEqual(len(rank_zero), 10)
            self.assertEqual(len(rank_one), 10)
            zero_starts = {int(sample["z_t"][0, 0]) // 100 for sample in rank_zero}
            one_starts = {int(sample["z_t"][0, 0]) // 100 for sample in rank_one}
            self.assertEqual(zero_starts, {0, 2})
            self.assertEqual(one_starts, {1, 3})
            self.assertTrue(zero_starts.isdisjoint(one_starts))

    def test_shuffled_distributed_ranks_remain_disjoint_and_complete(self) -> None:
        config = DataConfig(horizons=(1,), max_horizon=1)
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            save_trajectory_cache(self._trajectories(4), cache_dir, shard_size=1)
            rank_zero = list(
                ShardedLatentDataset(cache_dir, config, rank=0, world_size=2, seed=5)
            )
            rank_one = list(
                ShardedLatentDataset(cache_dir, config, rank=1, world_size=2, seed=5)
            )
            zero_starts = {int(sample["z_t"][0, 0]) // 100 for sample in rank_zero}
            one_starts = {int(sample["z_t"][0, 0]) // 100 for sample in rank_one}
            self.assertEqual(len(zero_starts), 2)
            self.assertEqual(len(one_starts), 2)
            self.assertTrue(zero_starts.isdisjoint(one_starts))
            self.assertEqual(zero_starts | one_starts, {0, 1, 2, 3})

    def test_dataloader_workers_partition_the_cache(self) -> None:
        config = DataConfig(horizons=(1, 2, 4), max_horizon=4)
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            save_trajectory_cache(self._trajectories(), cache_dir, shard_size=2)
            dataset = ShardedLatentDataset(cache_dir, config, shuffle=False)
            loader = DataLoader(dataset, batch_size=4, num_workers=2)
            batches = list(loader)
            self.assertEqual(sum(len(batch["z_t"]) for batch in batches), 15)
            self.assertTrue(all(batch["z_t"].shape[1:] == (2, 3) for batch in batches))

    def test_split_filters_are_disjoint_and_preserve_identity(self) -> None:
        trajectories = self._trajectories(6)
        expected_ids: dict[str, set[str]] = {"train": set(), "calibration": set(), "test": set()}
        for index, trajectory in enumerate(trajectories):
            trajectory.trajectory_id = f"trajectory-{index}"
            trajectory.split = ("train", "calibration", "test")[index % 3]
            trajectory.cluster_id = f"cluster-{index % 2}"
            expected_ids[trajectory.split].add(trajectory.trajectory_id)
        config = DataConfig(horizons=(1,), max_horizon=1)
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            save_trajectory_cache(trajectories, cache_dir, shard_size=2)
            observed_ids: dict[str, set[str]] = {}
            for split, expected_split_ids in expected_ids.items():
                samples = list(
                    ShardedLatentDataset(cache_dir, config, shuffle=False, split=split)
                )
                self.assertTrue(samples)
                self.assertTrue(all(sample["split"] == split for sample in samples))
                observed_ids[split] = {sample["trajectory_id"] for sample in samples}
                self.assertEqual(observed_ids[split], expected_split_ids)
                self.assertTrue(
                    all(sample["cluster_id"].startswith("cluster-") for sample in samples)
                )
            self.assertTrue(
                observed_ids["train"].isdisjoint(observed_ids["calibration"])
            )
            self.assertTrue(observed_ids["train"].isdisjoint(observed_ids["test"]))
            self.assertTrue(
                observed_ids["calibration"].isdisjoint(observed_ids["test"])
            )

    def test_sampling_is_reproducible_for_same_seed(self) -> None:
        config = DataConfig(horizons=(1, 2, 4), max_horizon=4)
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            save_trajectory_cache(self._trajectories(), cache_dir, shard_size=2)
            first = list(ShardedLatentDataset(cache_dir, config, seed=9, shuffle=True))
            second = list(ShardedLatentDataset(cache_dir, config, seed=9, shuffle=True))
            self.assertEqual(len(first), len(second))
            for left, right in zip(first, second):
                self.assertTrue(torch.equal(left["z_t"], right["z_t"]))
                self.assertTrue(torch.equal(left["z_target"], right["z_target"]))
                self.assertTrue(torch.equal(left["actions"], right["actions"]))


if __name__ == "__main__":
    unittest.main()
