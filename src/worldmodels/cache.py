from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .data import Trajectory


@dataclass(frozen=True)
class CacheManifest:
    version: int
    num_shards: int
    num_trajectories: int
    latent_tokens: int
    latent_dim: int
    action_dim: int
    dtype: str


def _trajectory_payload(
    trajectory: Trajectory,
    latent_dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    return {
        "latents": trajectory.latents.detach().cpu().to(latent_dtype),
        "actions": trajectory.actions.detach().cpu(),
        "valids": trajectory.valids.detach().cpu(),
        "goals": (
            None
            if trajectory.goals is None
            else trajectory.goals.detach().cpu().to(latent_dtype)
        ),
    }


def _write_manifest(cache_path: Path, manifest: CacheManifest) -> None:
    manifest_path = cache_path / "manifest.json"
    temporary_path = cache_path / "manifest.json.tmp"
    temporary_path.write_text(json.dumps(asdict(manifest), indent=2), encoding="utf-8")
    temporary_path.replace(manifest_path)


def save_trajectory_cache(
    trajectories: Iterable[Trajectory],
    cache_dir: str | Path,
    shard_size: int = 64,
    latent_dtype: torch.dtype = torch.float16,
    *,
    resume: bool = False,
) -> CacheManifest:
    if shard_size < 1:
        raise ValueError("shard_size must be positive")
    if latent_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("latent_dtype must be a floating-point torch dtype")
    cache_path = Path(cache_dir)
    existing_manifest = None
    if cache_path.exists() and any(cache_path.iterdir()):
        if not resume:
            raise FileExistsError(f"cache directory is not empty: {cache_path}")
        existing_manifest = _read_manifest(cache_path)
        if existing_manifest.dtype != str(latent_dtype):
            raise ValueError("resume latent dtype does not match the existing cache")
        for shard_index in range(existing_manifest.num_shards):
            if not (cache_path / f"shard_{shard_index:05d}.pt").is_file():
                raise ValueError("existing cache is missing a shard")
    cache_path.mkdir(parents=True, exist_ok=True)

    shard: list[dict[str, torch.Tensor | None]] = []
    shard_index = existing_manifest.num_shards if existing_manifest is not None else 0
    trajectory_count = (
        existing_manifest.num_trajectories if existing_manifest is not None else 0
    )
    latent_shape: tuple[int, int] | None = None
    action_dim: int | None = None
    if existing_manifest is not None:
        latent_shape = (existing_manifest.latent_tokens, existing_manifest.latent_dim)
        action_dim = existing_manifest.action_dim

    for trajectory in trajectories:
        current_latent_shape = tuple(trajectory.latents.shape[1:])
        if latent_shape is None:
            latent_shape = current_latent_shape
            action_dim = trajectory.actions.shape[-1]
        elif current_latent_shape != latent_shape or trajectory.actions.shape[-1] != action_dim:
            raise ValueError("all cached trajectories must have matching latent and action shapes")
        shard.append(_trajectory_payload(trajectory, latent_dtype))
        trajectory_count += 1
        if len(shard) == shard_size:
            _write_shard(cache_path, shard_index, shard)
            shard_index += 1
            shard = []
            _write_manifest(
                cache_path,
                CacheManifest(
                    version=1,
                    num_shards=shard_index,
                    num_trajectories=trajectory_count,
                    latent_tokens=latent_shape[0],
                    latent_dim=latent_shape[1],
                    action_dim=action_dim,
                    dtype=str(latent_dtype),
                ),
            )

    if shard:
        _write_shard(cache_path, shard_index, shard)
        shard_index += 1
    if trajectory_count == 0 or latent_shape is None or action_dim is None:
        raise ValueError("cannot create an empty trajectory cache")
    if existing_manifest is None or shard:
        _write_manifest(
            cache_path,
            CacheManifest(
                version=1,
                num_shards=shard_index,
                num_trajectories=trajectory_count,
                latent_tokens=latent_shape[0],
                latent_dim=latent_shape[1],
                action_dim=action_dim,
                dtype=str(latent_dtype),
            ),
        )
    return _read_manifest(cache_path)


def _write_shard(
    cache_path: Path,
    shard_index: int,
    shard: list[dict[str, torch.Tensor | None]],
) -> None:
    final_path = cache_path / f"shard_{shard_index:05d}.pt"
    temporary_path = cache_path / f"shard_{shard_index:05d}.pt.tmp"
    torch.save(shard, temporary_path)
    temporary_path.replace(final_path)


def _read_manifest(cache_dir: str | Path) -> CacheManifest:
    manifest_path = Path(cache_dir) / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    manifest = CacheManifest(**payload)
    if manifest.version != 1:
        raise ValueError(f"unsupported cache version: {manifest.version}")
    return manifest


def load_cache_manifest(cache_dir: str | Path) -> CacheManifest:
    return _read_manifest(cache_dir)


def iter_trajectory_shards(
    cache_dir: str | Path,
    shard_indices: Iterable[int] | None = None,
) -> Iterator[list[Trajectory]]:
    manifest = _read_manifest(cache_dir)
    indices = range(manifest.num_shards) if shard_indices is None else shard_indices
    for shard_index in indices:
        if shard_index < 0 or shard_index >= manifest.num_shards:
            raise ValueError(f"cache shard index out of range: {shard_index}")
        shard_path = Path(cache_dir) / f"shard_{shard_index:05d}.pt"
        payload = torch.load(shard_path, map_location="cpu", weights_only=True)
        trajectories = [
            Trajectory(
                latents=item["latents"],
                actions=item["actions"],
                valids=item["valids"],
                goals=item["goals"],
            )
            for item in payload
        ]
        yield trajectories


def load_trajectory_cache(cache_dir: str | Path) -> list[Trajectory]:
    return [trajectory for shard in iter_trajectory_shards(cache_dir) for trajectory in shard]
