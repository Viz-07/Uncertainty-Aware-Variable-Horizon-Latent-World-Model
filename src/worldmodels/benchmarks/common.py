from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from ..cache import CacheManifest, save_trajectory_cache
from ..compute_matching import profile_torch_call
from ..data import Trajectory
from ..evaluation import StepResult

BatchEncoder = Callable[[Any], Tensor]
SingleEncoder = Callable[[Any], Tensor]


@contextmanager
def numpy_rng_scope(seed: int | None) -> Iterator[None]:
    numpy_state = np.random.get_state()
    try:
        if seed is not None:
            np.random.seed(seed)
        yield
    finally:
        np.random.set_state(numpy_state)


def _encoder_device(encoder: BatchEncoder) -> torch.device | None:
    if isinstance(encoder, nn.Module):
        parameter = next(encoder.parameters(), None)
        if parameter is not None:
            return parameter.device
    return None


def encode_observations(
    observations: Any,
    encoder: BatchEncoder,
    batch_size: int = 64,
) -> Tensor:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if isinstance(observations, (list, tuple)):
        if not observations:
            raise ValueError("observations cannot be empty")
        values = torch.stack([torch.as_tensor(item) for item in observations])
    else:
        values = torch.as_tensor(observations)
    if values.shape[0] == 0:
        raise ValueError("observations cannot be empty")
    device = _encoder_device(encoder)
    was_training = encoder.training if isinstance(encoder, nn.Module) else None
    if isinstance(encoder, nn.Module):
        encoder.eval()
    encoded_batches = []
    try:
        with torch.inference_mode():
            for start in range(0, values.shape[0], batch_size):
                batch = values[start : start + batch_size]
                if device is not None:
                    batch = batch.to(device)
                encoded = encoder(batch)
                if not isinstance(encoded, Tensor) or encoded.ndim != 3:
                    raise ValueError("encoder must return a tensor with shape [B, N, D]")
                if encoded.shape[0] != batch.shape[0]:
                    raise ValueError("encoder changed the batch dimension")
                encoded_batches.append(encoded.detach().cpu())
    finally:
        if isinstance(encoder, nn.Module):
            encoder.train(was_training)
    return torch.cat(encoded_batches, dim=0)


def rgb_batch_encoder(encoder: SingleEncoder) -> BatchEncoder:
    def encode(observations: Tensor) -> Tensor:
        if observations.ndim != 4 or observations.shape[-1] != 3:
            raise ValueError("RGB observations must have shape [B, H, W, 3]")
        device = _encoder_device(encoder)
        if device is not None:
            observations = observations.to(device)
        images = observations
        if images.dtype == torch.uint8:
            images = images.float().div(255.0)
        else:
            images = images.float()
        images = images.permute(0, 3, 1, 2)
        return encoder(images)

    return encode


def rgb_observation_encoder(encoder: SingleEncoder) -> SingleEncoder:
    batch_encoder = rgb_batch_encoder(encoder)

    def encode(observation: Any) -> Tensor:
        values = torch.as_tensor(observation)
        if values.ndim != 3:
            raise ValueError("RGB observation must have shape [H, W, 3]")
        latent = batch_encoder(values.unsqueeze(0))
        _validate_latent(latent, expected_batch=1)
        return latent[0]

    return encode


def state_observation_encoder(encoder: SingleEncoder) -> SingleEncoder:
    def encode(observation: Any) -> Tensor:
        values = torch.as_tensor(observation, dtype=torch.float32)
        device = _encoder_device(encoder)
        if device is not None:
            values = values.to(device)
        latent = encoder(values)
        _validate_latent(latent, expected_batch=1)
        return latent[0]

    return encode


def _validate_latent(latent: Any, expected_batch: int) -> None:
    if not isinstance(latent, Tensor) or latent.ndim != 3:
        raise ValueError("encoder must return a tensor with shape [B, N, D]")
    if latent.shape[0] != expected_batch or latent.shape[1] < 1 or latent.shape[2] < 1:
        raise ValueError("encoder returned an invalid latent shape")


def _episode_ranges(
    terminals: Sequence[bool],
    valids: Sequence[bool] | None,
) -> Iterator[tuple[int, int]]:
    if valids is None:
        start = 0
        for index, terminal in enumerate(terminals):
            if terminal:
                yield start, index + 1
                start = index + 1
        if start < len(terminals):
            yield start, len(terminals)
        return

    start = 0
    while start < len(terminals):
        if not valids[start]:
            if not terminals[start]:
                raise ValueError("invalid compact observation is not marked terminal")
            start += 1
            continue
        stop = start
        while stop < len(terminals) and not terminals[stop]:
            if not valids[stop]:
                raise ValueError("compact episode contains an invalid interior observation")
            stop += 1
        if stop == len(terminals):
            yield start, stop
            return
        if (
            stop + 1 >= len(terminals)
            or valids[stop + 1]
            or not terminals[stop + 1]
        ):
            raise ValueError("compact terminal transition is missing its next observation")
        yield start, stop + 2
        start = stop + 2


def transition_dataset_episode_ranges(
    dataset: Mapping[str, Any],
) -> Iterator[tuple[int, int]]:
    terminals = torch.as_tensor(dataset["terminals"]).bool().tolist()
    valids = None
    if "next_observations" not in dataset:
        if "valids" not in dataset:
            raise ValueError("compact datasets must provide valids")
        valids = torch.as_tensor(dataset["valids"]).bool().tolist()
        if len(valids) != len(terminals):
            raise ValueError("valids must align with dataset transitions")
    return _episode_ranges(terminals, valids)


def iter_transition_dataset_trajectories(
    dataset: Mapping[str, Any],
    encoder: BatchEncoder,
    *,
    goal_observations: Sequence[Any] | None = None,
    goal_encoder: BatchEncoder | None = None,
    batch_size: int = 64,
    max_trajectories: int | None = None,
    skip_trajectories: int = 0,
    trajectory_id_prefix: str = "episode",
    split: str = "",
    cluster_id: str = "",
) -> Iterator[Trajectory]:
    observations = torch.as_tensor(dataset["observations"])
    actions = torch.as_tensor(dataset["actions"], dtype=torch.float32)
    terminals = torch.as_tensor(dataset["terminals"]).bool().tolist()
    if observations.ndim < 2 or actions.ndim != 2:
        raise ValueError("dataset observations and actions have invalid shapes")
    if actions.shape[0] != len(terminals) or observations.shape[0] != len(terminals):
        raise ValueError("dataset arrays must have matching leading dimensions")
    if not terminals:
        raise ValueError("dataset cannot be empty")
    if max_trajectories is not None and max_trajectories < 1:
        raise ValueError("max-trajectories must be positive")
    if skip_trajectories < 0:
        raise ValueError("skip-trajectories must be nonnegative")
    if goal_observations is not None and goal_encoder is None:
        raise ValueError("goal_encoder is required when goal_observations are provided")
    if goal_observations is not None and len(goal_observations) != len(terminals):
        raise ValueError("goal_observations must align with dataset transitions")

    compact = "next_observations" not in dataset
    next_observations = None if compact else torch.as_tensor(dataset["next_observations"])
    if next_observations is not None and next_observations.shape[0] != len(terminals):
        raise ValueError("next_observations must align with dataset transitions")
    valids = None
    if compact:
        if "valids" not in dataset:
            raise ValueError("compact datasets must provide valids")
        valids = torch.as_tensor(dataset["valids"]).bool().tolist()
        if len(valids) != len(terminals):
            raise ValueError("valids must align with dataset transitions")

    produced = False
    episode_ranges = _episode_ranges(terminals, valids)
    episode_ranges = islice(episode_ranges, skip_trajectories, max_trajectories)
    for start, stop in episode_ranges:
        latents = encode_observations(observations[start:stop], encoder, batch_size)
        if next_observations is not None:
            terminal_latent = encode_observations(
                next_observations[stop - 1 : stop], encoder, batch_size
            )
            latents = torch.cat((latents, terminal_latent), dim=0)
        goal = None
        if goal_observations is not None and goal_encoder is not None:
            goal = encode_observations(
                [goal_observations[start]], goal_encoder, batch_size
            )[0]
        episode_actions = actions[start:stop]
        if next_observations is not None:
            episode_actions = torch.cat(
                (episode_actions, torch.zeros_like(episode_actions[-1:])), dim=0
            )
        produced = True
        yield Trajectory(
            latents=latents,
            actions=episode_actions,
            valids=torch.ones(latents.shape[0], dtype=torch.bool),
            goals=goal,
            trajectory_id=f"{trajectory_id_prefix}-{start:08d}-{stop:08d}",
            split=split,
            cluster_id=cluster_id,
        )
    if not produced and skip_trajectories == 0:
        raise ValueError("dataset contains no usable episodes")


def transition_dataset_trajectories(
    dataset: Mapping[str, Any],
    encoder: BatchEncoder,
    *,
    goal_observations: Sequence[Any] | None = None,
    goal_encoder: BatchEncoder | None = None,
    batch_size: int = 64,
    max_trajectories: int | None = None,
    skip_trajectories: int = 0,
    trajectory_id_prefix: str = "episode",
    split: str = "",
    cluster_id: str = "",
) -> list[Trajectory]:
    return list(
        iter_transition_dataset_trajectories(
            dataset,
            encoder,
            goal_observations=goal_observations,
            goal_encoder=goal_encoder,
            batch_size=batch_size,
            max_trajectories=max_trajectories,
            skip_trajectories=skip_trajectories,
            trajectory_id_prefix=trajectory_id_prefix,
            split=split,
            cluster_id=cluster_id,
        )
    )


def build_transition_dataset_cache(
    dataset: Mapping[str, Any],
    encoder: BatchEncoder,
    cache_dir: str | Path,
    *,
    goal_observations: Sequence[Any] | None = None,
    goal_encoder: BatchEncoder | None = None,
    batch_size: int = 64,
    shard_size: int = 64,
    latent_dtype: torch.dtype = torch.float16,
    max_trajectories: int | None = None,
    skip_trajectories: int = 0,
    resume: bool = False,
    trajectory_id_prefix: str = "episode",
    split: str = "train",
    cluster_id: str = "",
    calibration_fraction: float = 0.0,
    split_seed: int = 0,
) -> CacheManifest:
    return save_trajectory_cache(
        iter_transition_dataset_trajectories(
            dataset,
            encoder,
            goal_observations=goal_observations,
            goal_encoder=goal_encoder,
            batch_size=batch_size,
            max_trajectories=max_trajectories,
            skip_trajectories=skip_trajectories,
            trajectory_id_prefix=trajectory_id_prefix,
            split="" if calibration_fraction > 0.0 else split,
            cluster_id=cluster_id,
        ),
        cache_dir,
        shard_size=shard_size,
        latent_dtype=latent_dtype,
        resume=resume,
        split=split,
        calibration_fraction=calibration_fraction,
        split_seed=split_seed,
    )


class GymnasiumLatentEnvironment:
    def __init__(
        self,
        env: Any,
        encoder: SingleEncoder,
        stop_on_success: bool = True,
        measure_flops: bool = False,
    ) -> None:
        self.env = env
        self.encoder = encoder
        self.stop_on_success = stop_on_success
        self.measure_flops = measure_flops
        self.last_encoder_flops = 0
        self.last_encoder_seconds = 0.0
        self.encoder_flops_total = 0
        self.encoder_seconds_total = 0.0

    def _encode_latent(self, observation: Any) -> Tensor:
        latent = self.encoder(observation)
        if not isinstance(latent, Tensor) or latent.ndim != 2:
            raise ValueError("encoder must return a single latent with shape [N, D]")
        return latent.detach()

    def _record_encoding(self, flops: int, seconds: float) -> None:
        self.last_encoder_flops = flops
        self.last_encoder_seconds = seconds
        self.encoder_flops_total += flops
        self.encoder_seconds_total += seconds

    def _encode(self, observation: Any) -> Tensor:
        latent, profile = profile_torch_call(
            lambda: self._encode_latent(observation),
            measure_flops=self.measure_flops,
        )
        self._record_encoding(profile.flops, profile.seconds)
        return latent

    def step(self, action: Tensor) -> StepResult:
        if not isinstance(action, Tensor) or action.ndim != 1:
            raise ValueError("action must be a one-dimensional tensor")
        observation, reward, terminated, truncated, info = self.env.step(
            action.detach().cpu().numpy()
        )
        if "success" not in info:
            raise ValueError("environment info must contain success")
        success = bool(info["success"])
        done = bool(terminated or truncated or (self.stop_on_success and success))
        return StepResult(
            latent=self._encode(observation),
            reward=float(reward),
            done=done,
            success=success,
            encoder_flops=self.last_encoder_flops,
            encoder_seconds=self.last_encoder_seconds,
        )

    def close(self) -> None:
        self.env.close()
