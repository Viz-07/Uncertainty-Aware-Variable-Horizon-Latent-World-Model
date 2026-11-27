from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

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
    shard_size: int = 64
    trajectory_ids: tuple[str, ...] = ()
    splits: tuple[str, ...] = ()
    cluster_ids: tuple[str, ...] = ()
    default_split: str = "train"
    calibration_fraction: float = 0.0
    split_seed: int = 0


def _update_tensor_digest(digest: Any, tensor: torch.Tensor) -> None:
    array = tensor.detach().cpu().contiguous().numpy()
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.dtype.str.encode("ascii"))
    view = memoryview(array).cast("B")
    for start in range(0, len(view), 8 * 1024 * 1024):
        digest.update(view[start : start + 8 * 1024 * 1024])


def _trajectory_id(trajectory: Trajectory) -> str:
    digest = hashlib.sha256()
    for name, tensor in (
        ("latents", trajectory.latents),
        ("actions", trajectory.actions),
        ("valids", trajectory.valids),
        ("goals", trajectory.goals),
    ):
        if tensor is None:
            continue
        digest.update(name.encode("ascii"))
        _update_tensor_digest(digest, tensor)
    return f"trajectory-{digest.hexdigest()[:32]}"


def resolve_trajectory_split(
    trajectory_id: str,
    default_split: str,
    calibration_fraction: float,
    split_seed: int,
) -> str:
    if default_split not in ("train", "calibration", "test"):
        raise ValueError("default split must be train, calibration, or test")
    if not 0.0 <= calibration_fraction <= 1.0:
        raise ValueError("calibration_fraction must be in [0, 1]")
    if default_split == "train" and calibration_fraction > 0.0:
        digest = hashlib.sha256(f"{split_seed}:{trajectory_id}".encode("ascii"))
        bucket = int.from_bytes(digest.digest()[:8], "big") / 2**64
        if bucket < calibration_fraction:
            return "calibration"
    return default_split


def _resolve_metadata(
    trajectory: Trajectory,
    default_split: str,
    calibration_fraction: float,
    split_seed: int,
) -> tuple[str, str, str]:
    trajectory_id = trajectory.trajectory_id or _trajectory_id(trajectory)
    cluster_id = trajectory.cluster_id or trajectory_id
    split = trajectory.split or resolve_trajectory_split(
        trajectory_id,
        default_split,
        calibration_fraction,
        split_seed,
    )
    return trajectory_id, split, cluster_id


def _trajectory_payload(
    trajectory: Trajectory,
    latent_dtype: torch.dtype,
    trajectory_id: str,
    split: str,
    cluster_id: str,
) -> dict[str, object]:
    return {
        "latents": trajectory.latents.detach().cpu().to(latent_dtype).clone(),
        "actions": trajectory.actions.detach().cpu().clone(),
        "valids": trajectory.valids.detach().cpu().clone(),
        "goals": (
            None
            if trajectory.goals is None
            else trajectory.goals.detach().cpu().to(latent_dtype).clone()
        ),
        "trajectory_id": trajectory_id,
        "split": split,
        "cluster_id": cluster_id,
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
    split: str = "train",
    calibration_fraction: float = 0.0,
    split_seed: int = 0,
) -> CacheManifest:
    if shard_size < 1:
        raise ValueError("shard_size must be positive")
    if latent_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("latent_dtype must be a floating-point torch dtype")
    if split not in ("train", "calibration", "test"):
        raise ValueError("split must be train, calibration, or test")
    if not 0.0 <= calibration_fraction <= 1.0:
        raise ValueError("calibration_fraction must be in [0, 1]")
    cache_path = Path(cache_dir)
    existing_manifest = None
    if cache_path.exists() and any(cache_path.iterdir()):
        if not resume:
            raise FileExistsError(f"cache directory is not empty: {cache_path}")
        existing_manifest = _read_manifest(cache_path)
        if existing_manifest.version < 2:
            raise ValueError("cannot resume a cache without trajectory metadata")
        if existing_manifest.dtype != str(latent_dtype):
            raise ValueError("resume latent dtype does not match the existing cache")
        if existing_manifest.shard_size != shard_size:
            raise ValueError("resume shard size does not match the existing cache")
        if (
            existing_manifest.default_split != split
            or existing_manifest.calibration_fraction != calibration_fraction
            or existing_manifest.split_seed != split_seed
        ):
            raise ValueError("resume split settings do not match the existing cache")
        for shard_index in range(existing_manifest.num_shards):
            if not (cache_path / f"shard_{shard_index:05d}.pt").is_file():
                raise ValueError("existing cache is missing a shard")
    cache_path.mkdir(parents=True, exist_ok=True)

    shard: list[dict[str, object]] = []
    shard_index = existing_manifest.num_shards if existing_manifest is not None else 0
    trajectory_count = (
        existing_manifest.num_trajectories if existing_manifest is not None else 0
    )
    trajectory_ids = list(existing_manifest.trajectory_ids) if existing_manifest else []
    splits = list(existing_manifest.splits) if existing_manifest else []
    cluster_ids = list(existing_manifest.cluster_ids) if existing_manifest else []
    known_ids = set(trajectory_ids)
    latent_shape: tuple[int, int] | None = None
    action_dim: int | None = None
    if existing_manifest is not None:
        latent_shape = (existing_manifest.latent_tokens, existing_manifest.latent_dim)
        action_dim = existing_manifest.action_dim

    def current_manifest() -> CacheManifest:
        return CacheManifest(
            version=2,
            num_shards=shard_index,
            num_trajectories=trajectory_count,
            latent_tokens=latent_shape[0],
            latent_dim=latent_shape[1],
            action_dim=action_dim,
            dtype=str(latent_dtype),
            shard_size=shard_size,
            trajectory_ids=tuple(trajectory_ids),
            splits=tuple(splits),
            cluster_ids=tuple(cluster_ids),
            default_split=split,
            calibration_fraction=calibration_fraction,
            split_seed=split_seed,
        )

    for trajectory in trajectories:
        current_latent_shape = tuple(trajectory.latents.shape[1:])
        if latent_shape is None:
            latent_shape = current_latent_shape
            action_dim = trajectory.actions.shape[-1]
        elif current_latent_shape != latent_shape or trajectory.actions.shape[-1] != action_dim:
            raise ValueError("all cached trajectories must have matching latent and action shapes")
        trajectory_id, trajectory_split, cluster_id = _resolve_metadata(
            trajectory,
            split,
            calibration_fraction,
            split_seed,
        )
        if trajectory_id in known_ids:
            raise ValueError(f"duplicate trajectory_id in cache: {trajectory_id}")
        known_ids.add(trajectory_id)
        trajectory_ids.append(trajectory_id)
        splits.append(trajectory_split)
        cluster_ids.append(cluster_id)
        shard.append(
            _trajectory_payload(
                trajectory,
                latent_dtype,
                trajectory_id,
                trajectory_split,
                cluster_id,
            )
        )
        trajectory_count += 1
        if len(shard) == shard_size:
            _write_shard(cache_path, shard_index, shard)
            shard_index += 1
            shard = []
            _write_manifest(cache_path, current_manifest())

    if shard:
        _write_shard(cache_path, shard_index, shard)
        shard_index += 1
    if trajectory_count == 0 or latent_shape is None or action_dim is None:
        raise ValueError("cannot create an empty trajectory cache")
    if existing_manifest is None or shard:
        _write_manifest(cache_path, current_manifest())
    return _read_manifest(cache_path)


def _write_shard(
    cache_path: Path,
    shard_index: int,
    shard: list[dict[str, object]],
) -> None:
    final_path = cache_path / f"shard_{shard_index:05d}.pt"
    temporary_path = cache_path / f"shard_{shard_index:05d}.pt.tmp"
    torch.save(shard, temporary_path)
    temporary_path.replace(final_path)


def _read_manifest(cache_dir: str | Path) -> CacheManifest:
    manifest_path = Path(cache_dir) / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    for field in ("trajectory_ids", "splits", "cluster_ids"):
        if field in payload:
            payload[field] = tuple(payload[field])
    manifest = CacheManifest(**payload)
    if manifest.version not in (1, 2):
        raise ValueError(f"unsupported cache version: {manifest.version}")
    if manifest.version == 2:
        metadata_length = len(manifest.trajectory_ids)
        if metadata_length != manifest.num_trajectories:
            raise ValueError("cache trajectory ID count does not match manifest")
        if len(manifest.splits) != metadata_length or len(manifest.cluster_ids) != metadata_length:
            raise ValueError("cache trajectory metadata is incomplete")
        if len(set(manifest.trajectory_ids)) != metadata_length:
            raise ValueError("cache trajectory IDs must be unique")
        if any(split not in ("train", "calibration", "test") for split in manifest.splits):
            raise ValueError("cache manifest contains an invalid split")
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
                trajectory_id=item.get("trajectory_id", ""),
                split=item.get("split", ""),
                cluster_id=item.get("cluster_id", ""),
            )
            for item in payload
        ]
        yield trajectories


def load_trajectory_cache(cache_dir: str | Path) -> list[Trajectory]:
    return [trajectory for shard in iter_trajectory_shards(cache_dir) for trajectory in shard]
