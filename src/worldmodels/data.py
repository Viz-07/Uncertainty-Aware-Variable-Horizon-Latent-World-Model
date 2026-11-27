from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from .config import DataConfig


@dataclass
class Trajectory:
    latents: Tensor
    actions: Tensor
    valids: Tensor | None = None
    goals: Tensor | None = None
    trajectory_id: str = ""
    split: str = ""
    cluster_id: str = ""

    def __post_init__(self) -> None:
        self.latents = torch.as_tensor(self.latents, dtype=torch.float32)
        self.actions = torch.as_tensor(self.actions, dtype=torch.float32)
        if self.latents.ndim != 3:
            raise ValueError("latents must have shape [T, N, D]")
        if self.actions.ndim != 2:
            raise ValueError("actions must have shape [T, A]")
        if self.actions.shape[0] != self.latents.shape[0]:
            raise ValueError("latents and actions must have the same length")
        if self.valids is None:
            self.valids = torch.ones(self.latents.shape[0], dtype=torch.bool)
        else:
            self.valids = torch.as_tensor(self.valids, dtype=torch.bool)
            if self.valids.shape != (self.latents.shape[0],):
                raise ValueError("valids must have shape [T]")
        if self.goals is not None:
            self.goals = torch.as_tensor(self.goals, dtype=torch.float32)
            if self.goals.shape != self.latents.shape[1:]:
                raise ValueError("goals must have shape [N, D]")
        if not isinstance(self.trajectory_id, str) or not isinstance(self.cluster_id, str):
            raise TypeError("trajectory_id and cluster_id must be strings")
        if self.split not in ("", "train", "calibration", "test"):
            raise ValueError("split must be train, calibration, test, or empty")


def _valid_run_lengths(valids: Tensor) -> list[int]:
    run_lengths = [0] * valids.shape[0]
    for start in range(valids.shape[0] - 1, -1, -1):
        if valids[start]:
            next_length = run_lengths[start + 1] if start + 1 < len(run_lengths) else 0
            run_lengths[start] = next_length + 1
    return run_lengths


def _trajectory_starts(
    trajectory: Trajectory,
    data_config: DataConfig,
) -> list[tuple[int, int]]:
    starts = []
    for start, remaining in enumerate(_valid_run_lengths(trajectory.valids)):
        max_horizon = min(data_config.max_horizon, remaining - 1)
        allowed = [k for k in data_config.horizons if k <= max_horizon]
        if allowed:
            starts.append((start, max(allowed)))
    return starts


def _sample_window(
    trajectory: Trajectory,
    start: int,
    max_horizon: int,
    data_config: DataConfig,
    seed: int,
) -> dict[str, Tensor]:
    allowed = [k for k in data_config.horizons if k <= max_horizon]
    generator = torch.Generator().manual_seed(seed)
    choice = int(torch.randint(len(allowed), (1,), generator=generator).item())
    horizon = allowed[choice]
    action_chunk = torch.zeros(
        data_config.max_horizon,
        trajectory.actions.shape[-1],
        dtype=torch.float32,
    )
    action_mask = torch.zeros(data_config.max_horizon, dtype=torch.bool)
    action_chunk[:horizon] = trajectory.actions[start : start + horizon]
    action_mask[:horizon] = True
    goal = trajectory.goals
    if goal is None:
        goal = trajectory.latents[-1]
    return {
        "z_t": trajectory.latents[start],
        "z_target": trajectory.latents[start + horizon],
        "actions": action_chunk,
        "action_mask": action_mask,
        "horizon": torch.tensor(horizon, dtype=torch.long),
        "goal_z": goal,
        "trajectory_id": trajectory.trajectory_id,
        "split": trajectory.split,
        "cluster_id": trajectory.cluster_id,
    }


class LatentTrajectoryDataset(Dataset):
    def __init__(
        self,
        trajectories: Iterable[Trajectory],
        data_config: DataConfig,
        seed: int = 0,
    ) -> None:
        self.trajectories = list(trajectories)
        self.data_config = data_config
        self.seed = seed
        self.action_dim = self.trajectories[0].actions.shape[-1]
        self.latent_tokens = self.trajectories[0].latents.shape[-2]
        self.latent_dim = self.trajectories[0].latents.shape[-1]
        self._starts: list[tuple[int, int, int]] = []
        for trajectory_index, trajectory in enumerate(self.trajectories):
            if trajectory.actions.shape[-1] != self.action_dim:
                raise ValueError("all trajectories must have the same action dimension")
            if trajectory.latents.shape[1:] != (self.latent_tokens, self.latent_dim):
                raise ValueError("all trajectories must have the same latent shape")
            for start, max_horizon in _trajectory_starts(trajectory, data_config):
                self._starts.append((trajectory_index, start, max_horizon))
        if not self._starts:
            raise ValueError("no valid trajectory windows satisfy the configured horizons")

    def __len__(self) -> int:
        return len(self._starts)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        trajectory_index, start, max_horizon = self._starts[index]
        trajectory = self.trajectories[trajectory_index]
        return _sample_window(
            trajectory,
            start,
            max_horizon,
            self.data_config,
            self.seed + index,
        )


class ShardedLatentDataset(IterableDataset):
    def __init__(
        self,
        cache_dir: str | Path,
        data_config: DataConfig,
        seed: int = 0,
        shuffle: bool = True,
        rank: int = 0,
        world_size: int = 1,
        split: str | None = None,
    ) -> None:
        from .cache import load_cache_manifest

        if world_size < 1 or rank < 0 or rank >= world_size:
            raise ValueError("world_size must be positive and rank must be in [0, world_size)")
        if split not in (None, "train", "calibration", "test"):
            raise ValueError("split must be train, calibration, test, or None")
        self.cache_dir = Path(cache_dir)
        self.data_config = data_config
        self.seed = seed
        self.shuffle = shuffle
        self.rank = rank
        self.world_size = world_size
        self.split = split
        self.manifest = load_cache_manifest(self.cache_dir)
        if split is not None and (
            self.manifest.version < 2
            or len(self.manifest.splits) != self.manifest.num_trajectories
        ):
            raise ValueError("split filtering requires cache trajectory metadata")
        self._epoch = 0

    def __iter__(self) -> Iterator[dict[str, Tensor]]:
        from .cache import iter_trajectory_shards

        worker_info = get_worker_info()
        worker_id = 0 if worker_info is None else worker_info.id
        num_workers = 1 if worker_info is None else worker_info.num_workers
        if worker_info is None:
            epoch = self._epoch
            self._epoch += 1
        else:
            epoch = worker_info.seed
        global_worker = self.rank * num_workers + worker_id
        total_workers = self.world_size * num_workers
        generator = torch.Generator().manual_seed(self.seed + epoch)
        shard_order = (
            torch.randperm(self.manifest.num_shards, generator=generator).tolist()
            if self.shuffle
            else list(range(self.manifest.num_shards))
        )
        selected_shards = shard_order[global_worker::total_workers]
        for shard_index in selected_shards:
            trajectories = next(
                iter_trajectory_shards(self.cache_dir, [shard_index])
            )
            samples = []
            for trajectory_index, trajectory in enumerate(trajectories):
                if self.split is not None and trajectory.split != self.split:
                    continue
                for start, max_horizon in _trajectory_starts(
                    trajectory, self.data_config
                ):
                    samples.append((trajectory_index, start, max_horizon))
            if not samples:
                continue
            if self.shuffle:
                order = torch.randperm(len(samples), generator=generator).tolist()
                samples = [samples[index] for index in order]
            for sample_index, (trajectory_index, start, max_horizon) in enumerate(samples):
                sample_seed = (
                    self.seed
                    + epoch * 1_000_000_007
                    + shard_index * 1_000_003
                    + sample_index
                ) % (2**63 - 1)
                yield _sample_window(
                    trajectories[trajectory_index],
                    start,
                    max_horizon,
                    self.data_config,
                    sample_seed,
                )


def synthetic_trajectories(
    num_trajectories: int = 64,
    trajectory_length: int = 64,
    latent_tokens: int = 4,
    latent_dim: int = 8,
    action_dim: int = 3,
    seed: int = 0,
    noise_std: float = 0.01,
) -> list[Trajectory]:
    generator = torch.Generator().manual_seed(seed)
    basis = torch.randn(latent_tokens, latent_dim, generator=generator)
    basis = basis / basis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    token_bias = 0.1 * torch.randn(latent_tokens, latent_dim, generator=generator)
    control = torch.randn(action_dim, latent_dim, generator=generator) / action_dim**0.5
    trajectories: list[Trajectory] = []

    for trajectory_index in range(num_trajectories):
        state = torch.randn(latent_dim, generator=generator)
        actions = torch.randn(trajectory_length, action_dim, generator=generator)
        latents = []
        for action in actions:
            state = 0.92 * state + 0.45 * torch.tanh(action) @ control
            if noise_std:
                state = state + noise_std * torch.randn(latent_dim, generator=generator)
            latents.append(state.unsqueeze(0) * basis + token_bias)
        latent_tensor = torch.stack(latents)
        trajectories.append(
            Trajectory(
                latents=latent_tensor,
                actions=actions,
                goals=latent_tensor[-1],
                trajectory_id=f"synthetic-{seed}-{trajectory_index}",
                split="train",
                cluster_id=f"synthetic-{seed}",
            )
        )
    return trajectories
