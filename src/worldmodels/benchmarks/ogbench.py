from __future__ import annotations

import json
import math
import shutil
import urllib.request
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from ..cache import CacheManifest
from ..compute_matching import (
    COMPUTE_FLOP_BACKEND,
    COMPUTE_PROFILE_VERSION,
    COMPUTE_SCOPE,
    latent_fingerprint,
    mapping_fingerprint,
    value_fingerprint,
)
from ..data import Trajectory
from ..evaluation import (
    clustered_episode_confidence_intervals,
    evaluate_episode,
    summarize_episodes,
)
from ..experiments import apply_stop_threshold, get_preset
from ..model import JumpPredictor
from ..oracle import ExactSimulatorCEMPlanner
from ..planner import AdaptiveCEMPlanner
from ..uncertainty import fit_manifold_index_from_cache
from .common import (
    GymnasiumLatentEnvironment,
    build_transition_dataset_cache,
    iter_transition_dataset_trajectories,
    numpy_rng_scope,
    rgb_batch_encoder,
    rgb_observation_encoder,
)

OGBENCH_DATASET_URL = "https://rail.eecs.berkeley.edu/datasets/ogbench"
OGBENCH_RESET_IDENTITY_PROTOCOL = (
    "ogbench_privileged_reset_state_and_simulator_goal_targets_with_seeded_numpy_noise"
)


def reset_ogbench_environment(
    env: Any,
    *,
    seed: int | None,
    options: Mapping[str, Any] | None = None,
    manage_numpy_rng: bool = True,
) -> tuple[Any, Mapping[str, Any]]:
    if manage_numpy_rng:
        with numpy_rng_scope(seed):
            return env.reset(seed=seed, options=options)
    return env.reset(seed=seed, options=options)


def make_ogbench_env(env_name: str, **kwargs: Any) -> Any:
    try:
        from ogbench import make_env_and_datasets as ogbench_make
    except ImportError as error:
        raise ImportError("OGBench support requires the optional 'ogbench' package") from error
    return ogbench_make(env_name, env_only=True, **kwargs)


def _base_environment(env: Any) -> Any:
    seen: set[int] = set()
    while hasattr(env, "env"):
        if id(env) in seen:
            raise ValueError("environment wrapper chain contains a cycle")
        seen.add(id(env))
        env = env.env
    return env


def _privileged_goal_state(env: Any, info: Mapping[str, Any]) -> Any:
    import numpy as np

    base = _base_environment(env)
    data = getattr(base, "_data", None)
    if data is None:
        data = getattr(base, "data", None)
    target_ids = getattr(base, "_cube_target_mocap_ids", None)
    goal_parts: dict[str, Any] = {}
    if data is not None and target_ids is not None:
        indices = np.asarray(target_ids, dtype=np.int64)
        goal_parts["target_positions"] = np.asarray(data.mocap_pos)[indices]
        goal_parts["target_quaternions"] = np.asarray(data.mocap_quat)[indices]
    for name in (
        "_target_button_states",
        "_target_drawer_pos",
        "_target_window_pos",
        "cur_goal_xy",
    ):
        value = getattr(base, name, None)
        if value is not None:
            goal_parts[name] = value
    if goal_parts:
        return goal_parts
    goal = info.get("goal")
    if goal is not None and np.asarray(goal).ndim == 1:
        return {"goal_state": goal}
    return None


def ogbench_reset_identity(
    env: Any,
    info: Mapping[str, Any],
) -> tuple[str | None, str | None]:
    base = _base_environment(env)
    environment_info = {
        key: value
        for key, value in info.items()
        if key not in {"goal", "goal_rendered", "control"}
    }
    data = getattr(base, "_data", None)
    if data is None:
        data = getattr(base, "data", None)
    qpos = getattr(data, "qpos", None) if data is not None else None
    qvel = getattr(data, "qvel", None) if data is not None else None
    if qpos is not None and qvel is not None:
        initial_identity = mapping_fingerprint({"qpos": qpos, "qvel": qvel})
    elif environment_info:
        initial_identity = mapping_fingerprint(environment_info)
    else:
        initial_identity = None
    goal_state = _privileged_goal_state(env, info)
    goal_identity = value_fingerprint(goal_state) if goal_state is not None else None
    return initial_identity, goal_identity


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary_path.replace(path)


def _read_ogbench_array_specs(source_path: str | Path) -> dict[str, dict[str, Any]]:
    import numpy as np

    source = Path(source_path)
    allowed = {"observations", "actions", "terminals", "qpos", "qvel", "button_states"}
    specs: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(source) as archive:
        for member in archive.infolist():
            key = member.filename.removesuffix(".npy")
            if key not in allowed or member.is_dir():
                continue
            with archive.open(member) as reader:
                version = np.lib.format.read_magic(reader)
                if version == (1, 0):
                    shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(reader)
                elif version == (2, 0):
                    shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(reader)
                else:
                    raise ValueError(f"unsupported NPY format version: {version}")
                data_offset = reader.tell()
            specs[key] = {
                "shape": list(shape),
                "fortran_order": fortran_order,
                "dtype": dtype.str,
                "crc32": member.CRC,
                "data_offset": data_offset,
            }
    missing = {"observations", "actions", "terminals"} - set(specs)
    if missing:
        raise ValueError(f"OGBench NPZ is missing required arrays: {sorted(missing)}")
    return specs


def validate_ogbench_npz(source_path: str | Path) -> dict[str, Any]:
    source = Path(source_path)
    with zipfile.ZipFile(source) as archive:
        corrupt_member = archive.testzip()
        if corrupt_member is not None:
            raise zipfile.BadZipFile(f"CRC validation failed for {corrupt_member}")
    specs = _read_ogbench_array_specs(source)
    lengths = {spec["shape"][0] for spec in specs.values() if spec["shape"]}
    if len(lengths) > 1:
        raise ValueError("OGBench NPZ arrays must have matching leading dimensions")
    return {
        "source": str(source.resolve()),
        "source_bytes": source.stat().st_size,
        "arrays": specs,
        "complete": True,
    }


def download_ogbench_dataset(
    dataset_name: str,
    dataset_dir: str | Path,
) -> dict[str, Path]:
    if not dataset_name or Path(dataset_name).name != dataset_name:
        raise ValueError("dataset-name must be a single OGBench dataset identifier")
    directory = Path(dataset_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for split in ("train", "validation"):
        suffix = "" if split == "train" else "-val"
        final_path = directory / f"{dataset_name}{suffix}.npz"
        partial_path = final_path.with_suffix(final_path.suffix + ".partial")
        if not final_path.is_file():
            if partial_path.is_file():
                try:
                    validate_ogbench_npz(partial_path)
                except (zipfile.BadZipFile, ValueError):
                    pass
                else:
                    partial_path.replace(final_path)
            if not final_path.is_file():
                downloaded = partial_path.stat().st_size if partial_path.exists() else 0
                request = urllib.request.Request(
                    f"{OGBENCH_DATASET_URL}/{final_path.name}",
                    headers={"Range": f"bytes={downloaded}-"} if downloaded else {},
                )
                with urllib.request.urlopen(request) as response:
                    if downloaded and getattr(response, "status", 200) != 206:
                        downloaded = 0
                    mode = "ab" if downloaded else "wb"
                    with partial_path.open(mode) as output:
                        shutil.copyfileobj(response, output, length=8 * 1024 * 1024)
                validate_ogbench_npz(partial_path)
                partial_path.replace(final_path)
        paths[split] = final_path
    return paths


def convert_ogbench_npz_to_memmap(
    source_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    import numpy as np

    source = Path(source_path)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    source_stat = source.stat()
    specs = _read_ogbench_array_specs(source)
    metadata_path = directory / "dataset.json"
    metadata: dict[str, Any] = {
        "source": str(source.resolve()),
        "source_bytes": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "arrays": {},
        "complete": False,
    }
    if metadata_path.is_file():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            previous.get("source") == metadata["source"]
            and previous.get("source_bytes") == metadata["source_bytes"]
            and previous.get("source_mtime_ns") == metadata["source_mtime_ns"]
            and isinstance(previous.get("arrays"), dict)
        ):
            metadata = previous
    for key, spec in specs.items():
        final_path = directory / f"{key}.npy"
        if metadata["arrays"].get(key) == spec and final_path.is_file():
            continue
        temporary_path = final_path.with_suffix(".npy.partial")
        with (
            zipfile.ZipFile(source) as archive,
            archive.open(f"{key}.npy") as reader,
        ):
            reader.seek(spec["data_offset"])
            target = np.lib.format.open_memmap(
                temporary_path,
                mode="w+",
                dtype=np.dtype(spec["dtype"]),
                shape=tuple(spec["shape"]),
                fortran_order=spec["fortran_order"],
            )
            with temporary_path.open("r+b") as output:
                output.seek(target.offset)
                shutil.copyfileobj(reader, output, length=1024 * 1024)
            target.flush()
            del target
        temporary_path.replace(final_path)
        metadata["arrays"][key] = spec
        metadata["complete"] = False
        _write_json_atomic(metadata_path, metadata)
    metadata["complete"] = True
    _write_json_atomic(metadata_path, metadata)
    return metadata


def prepare_ogbench_dataset(
    dataset_name: str,
    dataset_dir: str | Path,
    memmap_dir: str | Path,
) -> dict[str, Any]:
    sources = download_ogbench_dataset(dataset_name, dataset_dir)
    conversions = {
        split: convert_ogbench_npz_to_memmap(
            source,
            Path(memmap_dir)
            / (dataset_name if split == "train" else f"{dataset_name}-val"),
        )
        for split, source in sources.items()
    }
    return {
        "dataset": dataset_name,
        "sources": {split: str(path.resolve()) for split, path in sources.items()},
        "memmaps": {
            split: str(
                (
                    Path(memmap_dir)
                    / (dataset_name if split == "train" else f"{dataset_name}-val")
                ).resolve()
            )
            for split in sources
        },
        "conversions": conversions,
    }


def load_ogbench_memmap_dataset(
    dataset_dir: str | Path,
    *,
    add_info: bool = False,
) -> Mapping[str, Any]:
    import numpy as np

    directory = Path(dataset_dir)

    def load_array(name: str, *, required: bool = True) -> Any:
        path = directory / f"{name}.npy"
        if not path.exists():
            if required:
                raise FileNotFoundError(f"missing memory-mapped dataset array: {path}")
            return None
        return np.load(path, mmap_mode="r", allow_pickle=False)

    observations = load_array("observations")
    actions = load_array("actions")
    original_terminals = load_array("terminals")
    if observations.ndim != 4 or actions.ndim != 2:
        raise ValueError("memory-mapped OGBench arrays have invalid shapes")
    length = original_terminals.shape[0]
    if (
        original_terminals.ndim != 1
        or observations.shape[0] != length
        or actions.shape[0] != length
    ):
        raise ValueError(
            "memory-mapped OGBench arrays must have matching leading dimensions"
        )
    terminals = np.empty(length, dtype=np.float32)
    terminals[:-1] = original_terminals[1:]
    terminals[-1] = 1.0
    terminals = np.minimum(original_terminals + terminals, 1.0)
    dataset: dict[str, Any] = {
        "observations": observations,
        "actions": actions,
        "terminals": terminals,
        "valids": np.logical_not(original_terminals),
    }
    if add_info:
        for name in ("qpos", "qvel", "button_states"):
            values = load_array(name, required=False)
            if values is not None:
                if values.shape[0] != length:
                    raise ValueError(f"{name} must align with memory-mapped OGBench transitions")
                dataset[name] = values
    return dataset


def make_env_and_datasets(
    env_name: str,
    *,
    compact_dataset: bool = True,
    **kwargs: Any,
) -> tuple[Any, Mapping[str, Any], Mapping[str, Any]]:
    try:
        from ogbench import make_env_and_datasets as ogbench_make
    except ImportError as error:
        raise ImportError("OGBench support requires the optional 'ogbench' package") from error
    return ogbench_make(
        env_name,
        compact_dataset=compact_dataset,
        **kwargs,
    )


def iter_ogbench_dataset_trajectories(
    dataset: Mapping[str, Any],
    encoder: Callable[[Tensor], Tensor],
    *,
    goal_observations: Sequence[Any] | None = None,
    goal_encoder: Callable[[Tensor], Tensor] | None = None,
    batch_size: int = 64,
    max_trajectories: int | None = None,
    skip_trajectories: int = 0,
) -> Iterator[Trajectory]:
    return iter_transition_dataset_trajectories(
        dataset,
        rgb_batch_encoder(encoder),
        goal_observations=goal_observations,
        goal_encoder=None if goal_encoder is None else rgb_batch_encoder(goal_encoder),
        batch_size=batch_size,
        max_trajectories=max_trajectories,
        skip_trajectories=skip_trajectories,
    )


def ogbench_dataset_trajectories(
    dataset: Mapping[str, Any],
    encoder: Callable[[Tensor], Tensor],
    *,
    goal_observations: Sequence[Any] | None = None,
    goal_encoder: Callable[[Tensor], Tensor] | None = None,
    batch_size: int = 64,
    max_trajectories: int | None = None,
    skip_trajectories: int = 0,
) -> list[Trajectory]:
    return list(
        iter_ogbench_dataset_trajectories(
            dataset,
            encoder,
            goal_observations=goal_observations,
            goal_encoder=goal_encoder,
            batch_size=batch_size,
            max_trajectories=max_trajectories,
            skip_trajectories=skip_trajectories,
        )
    )


def build_ogbench_latent_cache(
    dataset: Mapping[str, Any],
    encoder: Callable[[Tensor], Tensor],
    cache_dir: str | Path,
    *,
    goal_observations: Sequence[Any] | None = None,
    goal_encoder: Callable[[Tensor], Tensor] | None = None,
    batch_size: int = 64,
    shard_size: int = 64,
    latent_dtype: torch.dtype = torch.float16,
    max_trajectories: int | None = None,
    skip_trajectories: int = 0,
    resume: bool = False,
    trajectory_id_prefix: str = "ogbench",
    split: str = "train",
    cluster_id: str = "",
    calibration_fraction: float = 0.0,
    split_seed: int = 0,
) -> CacheManifest:
    return build_transition_dataset_cache(
        dataset,
        rgb_batch_encoder(encoder),
        cache_dir,
        goal_observations=goal_observations,
        goal_encoder=None if goal_encoder is None else rgb_batch_encoder(goal_encoder),
        batch_size=batch_size,
        shard_size=shard_size,
        latent_dtype=latent_dtype,
        max_trajectories=max_trajectories,
        skip_trajectories=skip_trajectories,
        resume=resume,
        trajectory_id_prefix=trajectory_id_prefix,
        split=split,
        cluster_id=cluster_id,
        calibration_fraction=calibration_fraction,
        split_seed=split_seed,
    )


class OGBenchLatentEnvironment(GymnasiumLatentEnvironment):
    def __init__(
        self,
        env: Any,
        encoder: Callable[[Tensor], Tensor],
        render_goal: bool = True,
        stop_on_success: bool = True,
        measure_flops: bool = False,
    ) -> None:
        super().__init__(
            env,
            rgb_observation_encoder(encoder),
            stop_on_success=stop_on_success,
            measure_flops=measure_flops,
        )
        self.render_goal = render_goal
        self.last_initial_environment_sha256: str | None = None
        self.last_goal_environment_sha256: str | None = None

    def reset(
        self,
        seed: int | None = None,
        task_id: int = 0,
        goal_latent: Tensor | None = None,
        manage_numpy_rng: bool = True,
    ) -> tuple[Tensor, Tensor]:
        observation, info = reset_ogbench_environment(
            self.env,
            seed=seed,
            options={"task_id": task_id, "render_goal": self.render_goal},
            manage_numpy_rng=manage_numpy_rng,
        )
        (
            self.last_initial_environment_sha256,
            self.last_goal_environment_sha256,
        ) = ogbench_reset_identity(self.env, info)
        goal_state = info.get("goal")
        initial_latent = self._encode(observation)
        if goal_latent is not None:
            goal = torch.as_tensor(goal_latent)
        else:
            goal_observation = info.get("goal_rendered")
            if goal_observation is None:
                goal_observation = goal_state
            if goal_observation is None:
                raise ValueError("OGBench reset info must contain a goal observation")
            goal = self._encode(goal_observation)
        if goal.shape != initial_latent.shape:
            raise ValueError("goal latent must match the observation latent shape")
        return initial_latent, goal


def evaluate_ogbench(
    model: JumpPredictor,
    encoder: Callable[[Tensor], Tensor],
    env_name: str,
    *,
    reference_cache: str | Path | None = None,
    preset_name: str = "adaptive_dual",
    planner_overrides: dict[str, Any] | None = None,
    stop_threshold: float | None = None,
    episodes: int = 10,
    max_steps: int = 50,
    seed: int = 0,
    device: str | torch.device = "cpu",
    task_ids: Sequence[int] = (1,),
    episode_indices: Sequence[int] | None = None,
    max_reference_states: int = 10_000,
    env_factory: Callable[..., Any] | None = None,
    measure_flops: bool = False,
    bootstrap_resamples: int = 1000,
    bootstrap_confidence: float = 0.95,
    wall_budget_per_plan: float | None = None,
) -> dict[str, Any]:
    if episodes < 1 or max_steps < 1:
        raise ValueError("episodes and max-steps must be positive")
    if not task_ids:
        raise ValueError("at least one OGBench task id is required")
    if episode_indices is None:
        episode_indices = tuple(range(episodes))
    else:
        episode_indices = tuple(int(index) for index in episode_indices)
        if len(episode_indices) != episodes:
            raise ValueError("episode-indices must contain exactly episodes entries")
        if len(set(episode_indices)) != episodes:
            raise ValueError("episode-indices must be unique")
    preset = get_preset(preset_name, planner_overrides=planner_overrides)
    if preset.use_manifold and reference_cache is None:
        raise ValueError("this preset requires a reference cache for manifold drift")
    planner_config = apply_stop_threshold(preset, stop_threshold)
    if wall_budget_per_plan is not None:
        planner_config = replace(
            planner_config,
            time_budget_seconds=wall_budget_per_plan,
        )
    model.to(device)
    manifold_index = (
        fit_manifold_index_from_cache(
            reference_cache,
            max_reference_states=max_reference_states,
            seed=seed,
            device=device,
            split="train",
        )
        if preset.use_manifold
        else None
    )
    env = (env_factory or make_ogbench_env)(env_name)
    planner = (
        ExactSimulatorCEMPlanner(
            env,
            action_dim=int(env.action_space.shape[0]),
            config=planner_config,
            seed=seed + 1000,
        )
        if preset.name == "simulator_oracle"
        else AdaptiveCEMPlanner(
            model,
            action_dim=model.config.action_dim,
            max_horizon=model.config.max_horizon,
            config=planner_config,
            manifold_index=manifold_index,
            measure_flops=measure_flops,
        )
    )
    latent_environment = OGBenchLatentEnvironment(
        env,
        encoder,
        measure_flops=measure_flops,
    )
    generator = torch.Generator(device=device).manual_seed(seed + 1000)
    results = []
    episode_results = []
    episode_clusters: list[str] = []
    try:
        for episode_index in episode_indices:
            task_id = task_ids[episode_index % len(task_ids)]
            with numpy_rng_scope(seed + episode_index):
                encoder_flops_before_reset = latent_environment.encoder_flops_total
                encoder_seconds_before_reset = latent_environment.encoder_seconds_total
                initial_latent, goal_latent = latent_environment.reset(
                    seed=seed + episode_index,
                    task_id=task_id,
                    manage_numpy_rng=False,
                )
                episode_result = evaluate_episode(
                    planner,
                    initial_latent,
                    goal_latent,
                    latent_environment.step,
                    max_steps=max_steps,
                    generator=generator,
                    initial_encoder_flops=(
                        latent_environment.encoder_flops_total
                        - encoder_flops_before_reset
                    ),
                    initial_encoder_seconds=(
                        latent_environment.encoder_seconds_total
                        - encoder_seconds_before_reset
                    ),
                )
            episode_results.append(episode_result)
            episode_clusters.append(f"task-{task_id}")
            results.append(
                {
                    "task_id": task_id,
                    "cluster_id": f"task-{task_id}",
                    "episode": episode_index,
                    "reset_seed": seed + episode_index,
                    "initial_latent_sha256": latent_fingerprint(initial_latent),
                    "goal_latent_sha256": latent_fingerprint(goal_latent),
                    "initial_environment_sha256": (
                        latent_environment.last_initial_environment_sha256
                    ),
                    "goal_environment_sha256": (
                        latent_environment.last_goal_environment_sha256
                    ),
                    **asdict(episode_result),
                }
            )
    finally:
        latent_environment.close()
    planner_report = asdict(planner_config)
    infinite_threshold = math.isinf(planner_config.stop_threshold)
    if infinite_threshold:
        planner_report["stop_threshold"] = None
    return {
        "benchmark": "ogbench",
        "env_name": env_name,
        "preset": preset_name,
        "planner_kind": (
            "exact_simulator_cem" if preset.name == "simulator_oracle" else "learned_cem"
        ),
        "oracle_state_restoration": (
            "mujoco_data_python_wrappers_and_rng"
            if preset.name == "simulator_oracle"
            else None
        ),
        "use_manifold": preset.use_manifold,
        "uses_stop_threshold": preset.uses_stop_threshold,
        "stop_threshold_applied": preset.uses_stop_threshold
        and stop_threshold is not None,
        "planner_config": planner_report,
        "stop_threshold_is_infinite": infinite_threshold,
        "wall_budget_per_plan": wall_budget_per_plan,
        "compute_profile_version": COMPUTE_PROFILE_VERSION,
        "compute_scope": COMPUTE_SCOPE,
        "compute_flop_backend": COMPUTE_FLOP_BACKEND,
        "compute_measurement": {
            "planner_flops": "whole_adaptive_cem_planner",
            "planner_flops_measured": measure_flops,
            "encoder_flops_measured": measure_flops,
            "decision_flops": "whole_planner_flops_plus_reset_and_step_observation_encoding",
            "decision_seconds": (
                "planner_latency_plus_reset_and_step_observation_encoding_latency"
            ),
            "excluded": "environment_step_render_and_simulator_wall_time",
        },
        "episodes": episodes,
        "max_steps": max_steps,
        "seed": seed,
        "task_ids": list(task_ids),
        "reset_identity_protocol": OGBENCH_RESET_IDENTITY_PROTOCOL,
        "reference_cache": (
            str(Path(reference_cache).resolve()) if reference_cache is not None else None
        ),
        "summary": summarize_episodes(episode_results),
        "confidence_intervals": clustered_episode_confidence_intervals(
            episode_results,
            episode_clusters,
            n_resamples=bootstrap_resamples,
            confidence=bootstrap_confidence,
            seed=seed,
        ),
        "results": results,
    }
