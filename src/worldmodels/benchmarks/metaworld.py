from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, replace
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from ..cache import CacheManifest, load_cache_manifest, save_trajectory_cache
from ..compute_matching import (
    COMPUTE_FLOP_BACKEND,
    COMPUTE_PROFILE_VERSION,
    COMPUTE_SCOPE,
    latent_fingerprint,
    profile_torch_call,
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
    encode_observations,
    iter_transition_dataset_trajectories,
    numpy_rng_scope,
    rgb_batch_encoder,
    rgb_observation_encoder,
    state_observation_encoder,
)

METAWORLD_TRAIN13: tuple[str, ...] = (
    "assembly-v3",
    "button-press-topdown-v3",
    "coffee-button-v3",
    "dial-turn-v3",
    "door-close-v3",
    "door-open-v3",
    "drawer-close-v3",
    "drawer-open-v3",
    "faucet-open-v3",
    "handle-press-v3",
    "pick-place-v3",
    "plate-slide-v3",
    "reach-v3",
)
METAWORLD_HELDOUT3: tuple[str, ...] = (
    "window-open-v3",
    "handle-pull-v3",
    "push-v3",
)
METAWORLD_CUSTOM16: tuple[str, ...] = METAWORLD_TRAIN13 + METAWORLD_HELDOUT3
METAWORLD_DIAGNOSTIC4: tuple[str, ...] = (
    "door-open-v3",
    "door-close-v3",
    "drawer-open-v3",
    "drawer-close-v3",
)


def _gym() -> Any:
    try:
        gym = import_module("gymnasium")
        import_module("metaworld")
    except ImportError as error:
        raise ImportError(
            "Meta-World support requires 'gymnasium' and the optional 'metaworld' package"
        ) from error
    return gym


def make_metaworld_env(
    task_name: str,
    *,
    seed: int | None = None,
    **kwargs: Any,
) -> Any:
    options = {
        "render_mode": "rgb_array",
        "terminate_on_success": True,
    }
    options.update(kwargs)
    return _gym().make(
        "Meta-World/MT1",
        env_name=task_name,
        seed=seed,
        **options,
    )


def make_metaworld_task_envs(
    task_names: Sequence[str],
    *,
    seed: int | None = None,
    **kwargs: Any,
) -> list[Any]:
    return [
        make_metaworld_env(task_name, seed=None if seed is None else seed + index, **kwargs)
        for index, task_name in enumerate(task_names)
    ]


def make_metaworld_mt10_env(**kwargs: Any) -> Any:
    options = {
        "render_mode": "rgb_array",
        "terminate_on_success": True,
    }
    options.update(kwargs)
    return _gym().make("Meta-World/MT10", **options)


def _validate_custom16(task_names: Sequence[str]) -> tuple[str, ...]:
    names = tuple(task_names)
    if len(names) != 16 or len(set(names)) != 16:
        raise ValueError("a custom Meta-World 16-task suite requires 16 unique tasks")
    if any(not name.endswith("-v3") for name in names):
        raise ValueError("Meta-World task names must use the V3 API and end in '-v3'")
    return names


def make_metaworld_custom16_envs(
    task_names: Sequence[str],
    *,
    seed: int | None = None,
    **kwargs: Any,
) -> list[Any]:
    names = _validate_custom16(task_names)
    return make_metaworld_task_envs(names, seed=seed, **kwargs)


def make_metaworld_custom16_vector_env(
    task_names: Sequence[str],
    *,
    seed: int | None = None,
    **kwargs: Any,
) -> Any:
    names = _validate_custom16(task_names)
    options = {
        "use_one_hot": True,
        "render_mode": "rgb_array",
        "terminate_on_success": True,
    }
    options.update(kwargs)
    return _gym().make(
        "Meta-World/custom-mt-envs",
        envs_list=list(names),
        seed=seed,
        **options,
    )


def make_metaworld_policy(task_name: str) -> Any:
    try:
        from metaworld.policies import ENV_POLICY_MAP
    except ImportError as error:
        raise ImportError(
            "Meta-World expert data generation requires the optional 'metaworld' package"
        ) from error
    if task_name not in ENV_POLICY_MAP:
        raise ValueError(f"no official Meta-World expert policy for task '{task_name}'")
    return ENV_POLICY_MAP[task_name]()


def _resize_render(frame: Any, image_size: int) -> np.ndarray:
    values = np.ascontiguousarray(frame)
    if values.ndim != 3 or values.shape[-1] != 3:
        raise ValueError("Meta-World render() must return an RGB image")
    if values.shape[0] != image_size or values.shape[1] != image_size:
        images = torch.from_numpy(values).permute(2, 0, 1).unsqueeze(0).float()
        images = torch.nn.functional.interpolate(
            images,
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        values = images[0].permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).numpy()
    return values


def collect_metaworld_expert_episode(
    env: Any,
    policy: Any,
    *,
    seed: int,
    max_steps: int = 200,
    image_size: int = 256,
) -> dict[str, Any]:
    if max_steps < 1 or image_size < 1:
        raise ValueError("max-steps and image-size must be positive")
    observation, _ = env.reset(seed=seed)
    frame = env.render()
    if frame is None:
        raise ValueError("Meta-World render() returned no image; use render_mode='rgb_array'")
    frames = [_resize_render(frame, image_size)]
    state_observations = [np.asarray(observation, dtype=np.float32)]
    actions = []
    rewards = []
    successes = []
    success = False
    for _ in range(max_steps):
        action = np.asarray(policy.get_action(observation), dtype=np.float32)
        observation, reward, terminated, truncated, info = env.step(action)
        actions.append(action)
        rewards.append(float(reward))
        success = bool(info.get("success", False))
        successes.append(success)
        state_observations.append(np.asarray(observation, dtype=np.float32))
        frame = env.render()
        if frame is None:
            raise ValueError(
                "Meta-World render() returned no image; use render_mode='rgb_array'"
            )
        frames.append(_resize_render(frame, image_size))
        if terminated or truncated or success:
            break
    return {
        "observations": np.stack(frames),
        "state_observations": np.stack(state_observations),
        "actions": np.asarray(actions, dtype=np.float32).reshape(-1, np.asarray(actions).shape[-1]),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "successes": np.asarray(successes, dtype=bool),
        "success": np.asarray(success),
        "seed": np.asarray(seed),
    }


def generate_metaworld_expert_data(
    task_names: Sequence[str],
    output_dir: str | Path,
    *,
    episodes_per_task: int = 50,
    max_steps: int = 200,
    image_size: int = 256,
    seed: int = 0,
    max_attempts: int = 5,
    env_factory: Callable[..., Any] | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    if episodes_per_task < 1 or max_attempts < 1:
        raise ValueError("episodes-per-task and max-attempts must be positive")
    tasks = tuple(task_names)
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("at least one unique Meta-World task is required")
    root = Path(output_dir)
    index_path = root / "index.json"
    index: list[dict[str, Any]] = []
    completed: set[tuple[str, int]] = set()
    if root.exists() and any(root.iterdir()):
        if not resume:
            raise FileExistsError(f"Meta-World data directory is not empty: {root}")
        if index_path.is_file():
            index = json.loads(index_path.read_text(encoding="utf-8"))
        for item in index:
            key = (item["task"], int(item["episode"]))
            if key in completed or not bool(item["success"]):
                raise ValueError("existing Meta-World index contains invalid episodes")
            if not (root / item["path"]).is_file():
                raise ValueError("existing Meta-World index references a missing episode")
            completed.add(key)
    root.mkdir(parents=True, exist_ok=True)
    factory = env_factory or make_metaworld_env
    for task in tasks:
        task_dir = root / task
        task_dir.mkdir(exist_ok=True)
        policy = make_metaworld_policy(task)
        for episode_index in range(episodes_per_task):
            if (task, episode_index) in completed:
                continue
            payload = None
            actual_seed = seed + episode_index
            for attempt in range(max_attempts):
                actual_seed = seed + episode_index + attempt * 1_000_000
                env = factory(task, seed=actual_seed)
                try:
                    candidate = collect_metaworld_expert_episode(
                        env,
                        policy,
                        seed=actual_seed,
                        max_steps=max_steps,
                        image_size=image_size,
                    )
                finally:
                    env.close()
                payload = candidate
                if bool(candidate["success"]):
                    break
            if payload is None or not bool(payload["success"]):
                raise RuntimeError(
                    f"failed to collect a successful Meta-World episode for task {task}"
                )
            relative_path = Path(task) / f"episode_{episode_index:04d}.npz"
            destination = root / relative_path
            temporary = destination.with_suffix(".npz.tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, **payload)
            temporary.replace(destination)
            index.append(
                {
                    "task": task,
                    "episode": episode_index,
                    "path": str(relative_path),
                    "seed": actual_seed,
                    "steps": int(payload["actions"].shape[0]),
                    "success": bool(payload["success"]),
                }
            )
            completed.add((task, episode_index))
            index_path = root / "index.json"
            temporary_index = index_path.with_suffix(".json.tmp")
            temporary_index.write_text(json.dumps(index, indent=2), encoding="utf-8")
            temporary_index.replace(index_path)
    return {
        "tasks": list(tasks),
        "episodes_per_task": episodes_per_task,
        "episodes": len(index),
        "successful_episodes": sum(item["success"] for item in index),
        "max_steps": max_steps,
        "image_size": image_size,
        "seed": seed,
        "resume": resume,
        "index": str((root / "index.json").resolve()),
    }


def iter_metaworld_raw_trajectories(
    raw_dir: str | Path,
    encoder: Callable[[Tensor], Tensor],
    task_names: Sequence[str],
    *,
    batch_size: int = 64,
    max_episodes_per_task: int | None = None,
    skip_trajectories: int = 0,
    split: str = "",
) -> Iterator[Trajectory]:
    if max_episodes_per_task is not None and max_episodes_per_task < 1:
        raise ValueError("max-episodes-per-task must be positive")
    if skip_trajectories < 0:
        raise ValueError("skip-trajectories must be nonnegative")
    root = Path(raw_dir)
    batch_encoder = rgb_batch_encoder(encoder)
    for task in task_names:
        task_dir = root / task
        if not task_dir.is_dir():
            raise FileNotFoundError(f"missing Meta-World raw task directory: {task_dir}")
        paths = sorted(task_dir.glob("episode_*.npz"))
        if max_episodes_per_task is not None:
            paths = paths[:max_episodes_per_task]
        for path in paths:
            with np.load(path, allow_pickle=False) as payload:
                if not bool(payload["success"]):
                    continue
                if skip_trajectories:
                    skip_trajectories -= 1
                    continue
                observations = payload["observations"]
                actions = torch.as_tensor(payload["actions"], dtype=torch.float32)
            latents = encode_observations(observations, batch_encoder, batch_size)
            goal = encode_observations(observations[-1:], batch_encoder, batch_size)[0]
            actions = torch.cat((actions, torch.zeros_like(actions[-1:])), dim=0)
            yield Trajectory(
                latents=latents,
                actions=actions,
                valids=torch.ones(latents.shape[0], dtype=torch.bool),
                goals=goal,
                trajectory_id=f"{task}-{path.stem}",
                split=split,
                cluster_id=task,
            )


def build_metaworld_raw_latent_cache(
    raw_dir: str | Path,
    encoder: Callable[[Tensor], Tensor],
    cache_dir: str | Path,
    task_names: Sequence[str],
    *,
    batch_size: int = 64,
    shard_size: int = 64,
    max_episodes_per_task: int | None = None,
    latent_dtype: torch.dtype = torch.float16,
    skip_trajectories: int = 0,
    resume: bool = False,
    split: str = "train",
    calibration_fraction: float = 0.0,
    split_seed: int = 0,
) -> CacheManifest:
    cache_path = Path(cache_dir)
    if resume and cache_path.exists() and any(cache_path.iterdir()):
        skip_trajectories = max(
            skip_trajectories,
            load_cache_manifest(cache_path).num_trajectories,
        )
    return save_trajectory_cache(
        iter_metaworld_raw_trajectories(
            raw_dir,
            encoder,
            task_names,
            batch_size=batch_size,
            max_episodes_per_task=max_episodes_per_task,
            skip_trajectories=skip_trajectories,
            split=split,
        ),
        cache_path,
        shard_size=shard_size,
        latent_dtype=latent_dtype,
        resume=resume,
        split=split,
        calibration_fraction=calibration_fraction,
        split_seed=split_seed,
    )


def configure_metaworld_seeded_resets(env: Any) -> None:
    wrapper = env
    while wrapper is not None:
        if getattr(wrapper, "sample_tasks_on_reset", False):
            tasks = getattr(wrapper, "tasks", None)
            if not isinstance(tasks, Sequence) or not tasks:
                raise ValueError("Meta-World task selection has no available tasks")
            wrapper.unwrapped.set_task(tasks[0])
            wrapper.sample_tasks_on_reset = False
        wrapper = getattr(wrapper, "env", None)
    unwrapped = getattr(env, "unwrapped", env)
    if hasattr(unwrapped, "_freeze_rand_vec"):
        # V3 freezes a construction-time vector before Gymnasium applies reset seeds.
        unwrapped._freeze_rand_vec = False


def _metaworld_goal_position(env: Any) -> Tensor | None:
    unwrapped = getattr(env, "unwrapped", env)
    goal_position = getattr(unwrapped, "_get_pos_goal", None)
    if not callable(goal_position):
        return None
    return torch.as_tensor(goal_position()).detach().cpu()


def set_metaworld_goal_position(
    env: Any, observation: Any, goal_position: Any
) -> Any:
    unwrapped = getattr(env, "unwrapped", env)
    expected = torch.as_tensor(goal_position).detach().cpu()
    current = _metaworld_goal_position(env)
    if current is None:
        raise ValueError("Meta-World simulator goal target is unavailable")
    if expected.shape != current.shape:
        raise ValueError("goal_position has an invalid shape")
    if torch.allclose(
        expected.to(torch.float64),
        current.to(torch.float64),
        rtol=0.0,
        atol=1e-6,
    ):
        return observation
    if not hasattr(unwrapped, "_target_pos"):
        raise ValueError(
            "goal_position does not match simulator goal target and cannot be set"
        )
    target = expected.numpy().astype(np.float64, copy=True)
    unwrapped._target_pos = target
    model = getattr(unwrapped, "model", None)
    data = getattr(unwrapped, "data", None)
    if model is not None and data is not None:
        try:
            model.site("goal").pos = target
        except (KeyError, ValueError) as error:
            raise ValueError("Meta-World simulator has no goal site") from error
        if hasattr(unwrapped, "maxReachDist") and hasattr(unwrapped, "init_tcp"):
            unwrapped.maxReachDist = np.linalg.norm(
                np.asarray(unwrapped.init_tcp) - target
            )
        from mujoco import mj_forward

        mj_forward(model, data)
    get_observation = getattr(unwrapped, "_get_obs", None)
    if not callable(get_observation):
        raise TypeError("Meta-World simulator cannot refresh its goal observation")
    observation = get_observation()
    verified = _metaworld_goal_position(env)
    if verified is None or not torch.allclose(
        expected.to(torch.float64),
        verified.to(torch.float64),
        rtol=0.0,
        atol=1e-6,
    ):
        raise ValueError("goal_position does not match simulator goal target")
    return observation


def metaworld_reset_identity(
    env: Any, observation: Any
) -> tuple[str, str | None]:
    unwrapped = getattr(env, "unwrapped", env)
    identity = {"observation": torch.as_tensor(observation).detach().cpu()}
    simulator_data = getattr(unwrapped, "data", None)
    for field in ("qpos", "qvel"):
        value = getattr(simulator_data, field, None)
        if value is not None:
            identity[field] = torch.as_tensor(value).detach().cpu()
    goal_position = _metaworld_goal_position(env)
    goal_identity = (
        value_fingerprint(goal_position) if goal_position is not None else None
    )
    return value_fingerprint(identity), goal_identity


def build_metaworld_goal_artifact(
    raw_dir: str | Path,
    encoder: Callable[[Tensor], Tensor],
    task_names: Sequence[str],
    *,
    batch_size: int = 64,
    max_episodes_per_task: int | None = None,
) -> dict[str, Any]:
    if max_episodes_per_task is not None and max_episodes_per_task < 1:
        raise ValueError("max-episodes-per-task must be positive")
    root = Path(raw_dir)
    batch_encoder = rgb_batch_encoder(encoder)
    latents: dict[str, Tensor] = {}
    observations: dict[str, Tensor] = {}
    goal_positions: dict[str, Tensor] = {}
    for task in task_names:
        frames = []
        positions = []
        paths = sorted((root / task).glob("episode_*.npz"))
        if max_episodes_per_task is not None:
            paths = paths[:max_episodes_per_task]
        for path in paths:
            with np.load(path, allow_pickle=False) as payload:
                if bool(payload["success"]):
                    if "state_observations" not in payload:
                        raise ValueError(
                            f"Meta-World episode {path} lacks state observations"
                        )
                    state_observation = np.asarray(payload["state_observations"][-1])
                    if state_observation.ndim != 1 or state_observation.shape[0] < 3:
                        raise ValueError(
                            f"Meta-World episode {path} has an invalid goal state"
                        )
                    frames.append(payload["observations"][-1])
                    positions.append(state_observation[-3:])
        if not frames:
            raise ValueError(f"no successful goal episodes for Meta-World task {task}")
        stacked = np.stack(frames)
        observations[task] = torch.from_numpy(stacked)
        goal_positions[task] = torch.from_numpy(np.stack(positions))
        latents[task] = encode_observations(stacked, batch_encoder, batch_size)
    return {
        "format_version": 2,
        "latents": latents,
        "observations": observations,
        "goal_positions": goal_positions,
    }


def build_metaworld_goal_latents(
    raw_dir: str | Path,
    encoder: Callable[[Tensor], Tensor],
    task_names: Sequence[str],
    *,
    batch_size: int = 64,
    max_episodes_per_task: int | None = None,
) -> dict[str, Tensor]:
    return build_metaworld_goal_artifact(
        raw_dir,
        encoder,
        task_names,
        batch_size=batch_size,
        max_episodes_per_task=max_episodes_per_task,
    )["latents"]


def iter_metaworld_dataset_trajectories(
    dataset: Mapping[str, Any],
    encoder: Callable[[Tensor], Tensor],
    *,
    goal_observations: Sequence[Any] | None = None,
    goal_encoder: Callable[[Tensor], Tensor] | None = None,
    batch_size: int = 64,
) -> Iterator[Trajectory]:
    return iter_transition_dataset_trajectories(
        dataset,
        encoder,
        goal_observations=goal_observations,
        goal_encoder=goal_encoder,
        batch_size=batch_size,
    )


def metaworld_dataset_trajectories(
    dataset: Mapping[str, Any],
    encoder: Callable[[Tensor], Tensor],
    *,
    goal_observations: Sequence[Any] | None = None,
    goal_encoder: Callable[[Tensor], Tensor] | None = None,
    batch_size: int = 64,
) -> list[Trajectory]:
    return list(
        iter_metaworld_dataset_trajectories(
            dataset,
            encoder,
            goal_observations=goal_observations,
            goal_encoder=goal_encoder,
            batch_size=batch_size,
        )
    )


def build_metaworld_latent_cache(
    dataset: Mapping[str, Any],
    encoder: Callable[[Tensor], Tensor],
    cache_dir: str | Path,
    *,
    goal_observations: Sequence[Any] | None = None,
    goal_encoder: Callable[[Tensor], Tensor] | None = None,
    batch_size: int = 64,
    shard_size: int = 64,
    latent_dtype: torch.dtype = torch.float16,
) -> CacheManifest:
    return build_transition_dataset_cache(
        dataset,
        encoder,
        cache_dir,
        goal_observations=goal_observations,
        goal_encoder=goal_encoder,
        batch_size=batch_size,
        shard_size=shard_size,
        latent_dtype=latent_dtype,
    )


class MetaWorldLatentEnvironment(GymnasiumLatentEnvironment):
    def __init__(
        self,
        env: Any,
        encoder: Callable[[Any], Tensor],
        use_render: bool = True,
        stop_on_success: bool = True,
        latent_dtype: torch.dtype | None = None,
        measure_flops: bool = False,
    ) -> None:
        observation_encoder = (
            rgb_observation_encoder(encoder)
            if use_render
            else state_observation_encoder(encoder)
        )
        super().__init__(
            env,
            observation_encoder,
            stop_on_success=stop_on_success,
            measure_flops=measure_flops,
        )
        configure_metaworld_seeded_resets(env)
        self.use_render = use_render
        self.latent_dtype = latent_dtype
        self.last_initial_observation_sha256: str | None = None
        self.last_goal_observation_sha256: str | None = None
        self.last_initial_environment_sha256: str | None = None
        self.last_goal_environment_sha256: str | None = None
        self.last_goal_target_verified = False
        self.last_goal_provenance_verified = False

    def _encode_latent(self, observation: Any) -> Tensor:
        if not self.use_render:
            latent = super()._encode_latent(observation)
        else:
            frame = self.env.render()
            if frame is None:
                raise ValueError("Meta-World render() returned no image; use render_mode='rgb_array'")
            latent = super()._encode_latent(np.asarray(frame).copy())
        return latent if self.latent_dtype is None else latent.to(self.latent_dtype)

    def reset(
        self,
        seed: int | None = None,
        goal_latent: Tensor | None = None,
        goal_observation: Any = None,
        goal_encoder: Callable[[Any], Tensor] | None = None,
        goal_position: Any = None,
    ) -> tuple[Tensor, Tensor]:
        observation, _ = self.env.reset(seed=seed)
        self.last_goal_target_verified = False
        if goal_position is not None:
            observation = set_metaworld_goal_position(
                self.env, observation, goal_position
            )
            self.last_goal_target_verified = True
        (
            self.last_initial_environment_sha256,
            self.last_goal_environment_sha256,
        ) = metaworld_reset_identity(self.env, observation)
        self.last_initial_observation_sha256 = (
            self.last_initial_environment_sha256
        )
        self.last_goal_observation_sha256 = (
            value_fingerprint(goal_observation)
            if goal_observation is not None
            else None
        )
        self.last_goal_provenance_verified = False
        initial_latent = self._encode(observation)
        latent_provenance_verified = False
        if goal_latent is None:
            if goal_observation is None or goal_encoder is None:
                raise ValueError(
                    "Meta-World has no generic goal-image API; provide goal_latent or "
                    "goal_observation with goal_encoder"
                )
            goal, goal_profile = profile_torch_call(
                lambda: goal_encoder(goal_observation),
                measure_flops=self.measure_flops,
            )
            self._record_encoding(goal_profile.flops, goal_profile.seconds)
            latent_provenance_verified = True
        else:
            goal = torch.as_tensor(goal_latent)
            if goal_observation is not None and goal_encoder is not None:
                encoded_goal, goal_profile = profile_torch_call(
                    lambda: goal_encoder(goal_observation),
                    measure_flops=self.measure_flops,
                )
                self._record_encoding(goal_profile.flops, goal_profile.seconds)
                if not isinstance(encoded_goal, Tensor) or not torch.equal(
                    goal.detach().cpu(), encoded_goal.detach().cpu()
                ):
                    raise ValueError(
                        "goal_latent does not exactly match goal_observation"
                    )
                latent_provenance_verified = True
        self.last_goal_provenance_verified = (
            latent_provenance_verified and self.last_goal_target_verified
        )
        if not isinstance(goal, Tensor) or goal.ndim != 2:
            raise ValueError("goal encoder must return a latent with shape [N, D]")
        if goal.shape != initial_latent.shape:
            raise ValueError("goal latent must match the observation latent shape")
        return initial_latent, goal.detach().to(
            device=initial_latent.device,
            dtype=initial_latent.dtype,
        )


def evaluate_metaworld(
    model: JumpPredictor,
    encoder: Callable[[Tensor], Tensor],
    task_names: Sequence[str],
    goal_latents: Mapping[str, Tensor] | Sequence[Tensor] | str | Path,
    *,
    goal_encoder: Callable[[Any], Tensor] | None = None,
    reference_cache: str | Path | None = None,
    preset_name: str = "adaptive_dual",
    planner_overrides: dict[str, Any] | None = None,
    stop_threshold: float | None = None,
    episodes: int = 10,
    max_steps: int = 50,
    seed: int = 0,
    device: str | torch.device = "cpu",
    max_reference_states: int = 10_000,
    use_render: bool = True,
    stop_on_success: bool = True,
    env_factory: Callable[..., Any] | None = None,
    measure_flops: bool = False,
    bootstrap_resamples: int = 1000,
    bootstrap_confidence: float = 0.95,
    wall_budget_per_plan: float | None = None,
    episode_indices: Sequence[int] | None = None,
    environment_version_match: str = "unverified_metaworld_v3",
) -> dict[str, Any]:
    if episodes < 1 or max_steps < 1:
        raise ValueError("episodes and max-steps must be positive")
    tasks = tuple(task_names)
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("at least one unique Meta-World task is required")
    if environment_version_match not in {
        "verified",
        "unverified_metaworld_v3",
    }:
        raise ValueError("unsupported Meta-World environment version status")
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

    goal_source: Any = goal_latents
    if isinstance(goal_latents, (str, Path)):
        goal_source = torch.load(
            goal_latents,
            map_location="cpu",
            weights_only=True,
        )
    goal_observations: Mapping[str, Any] | None = None
    goal_positions: Mapping[str, Any] | None = None
    goal_artifact_format_version: int | None = None
    if (
        isinstance(goal_source, Mapping)
        and goal_source.get("format_version") in {1, 2}
        and isinstance(goal_source.get("latents"), Mapping)
        and isinstance(goal_source.get("observations"), Mapping)
    ):
        goal_artifact_format_version = int(goal_source["format_version"])
        observations_source = goal_source["observations"]
        missing_observations = [task for task in tasks if task not in observations_source]
        if missing_observations:
            raise ValueError(
                "missing goal observations for tasks: "
                + ", ".join(missing_observations)
            )
        goal_observations = {
            task: torch.as_tensor(observations_source[task]).detach().cpu()
            for task in tasks
        }
        if goal_artifact_format_version == 2:
            positions_source = goal_source.get("goal_positions")
            if not isinstance(positions_source, Mapping):
                raise ValueError(
                    "version-2 Meta-World goal artifacts require goal_positions"
                )
            missing_positions = [task for task in tasks if task not in positions_source]
            if missing_positions:
                raise ValueError(
                    "missing goal positions for tasks: " + ", ".join(missing_positions)
                )
            goal_positions = {
                task: torch.as_tensor(positions_source[task]).detach().cpu()
                for task in tasks
            }
        goal_source = goal_source["latents"]
    if isinstance(goal_source, Mapping):
        missing = [task for task in tasks if task not in goal_source]
        if missing:
            raise ValueError(f"missing goal latents for tasks: {', '.join(missing)}")
        goals = {task: torch.as_tensor(goal_source[task]).detach().cpu() for task in tasks}
    elif isinstance(goal_source, Sequence) and not isinstance(goal_source, Tensor):
        if goal_observations is not None:
            raise TypeError("goal observations require a task-mapped goal artifact")
        if len(goal_source) != len(tasks):
            raise ValueError("goal latents must align with the Meta-World task list")
        goals = {
            task: torch.as_tensor(goal).detach().cpu()
            for task, goal in zip(tasks, goal_source, strict=True)
        }
    else:
        raise TypeError("goal latents must be a task mapping, aligned sequence, or file")
    expected_shape = (model.config.latent_tokens, model.config.latent_dim)
    for task, goal in goals.items():
        if tuple(goal.shape) == expected_shape:
            if goal_observations is not None and goal_observations[task].ndim != 3:
                raise ValueError(
                    f"goal observations for {task} must have shape [H, W, C] "
                    "when the latent is unbatched"
                )
            if goal_positions is not None and goal_positions[task].shape != (3,):
                raise ValueError(
                    f"goal positions for {task} must have shape [3] "
                    "when the latent is unbatched"
                )
            continue
        if goal.ndim != 3 or tuple(goal.shape[1:]) != expected_shape:
            raise ValueError(
                f"goal latent for {task} must have shape {expected_shape} or "
                f"[episodes, {expected_shape[0]}, {expected_shape[1]}], got {tuple(goal.shape)}"
            )
        if goal_observations is not None and (
            goal_observations[task].ndim != 4
            or goal_observations[task].shape[0] != goal.shape[0]
        ):
            raise ValueError(
                f"goal observations for {task} must align with the latent episodes"
            )
        if goal_positions is not None and (
            goal_positions[task].ndim != 2
            or goal_positions[task].shape != (goal.shape[0], 3)
        ):
            raise ValueError(
                f"goal positions for {task} must have shape [episodes, 3]"
            )
    if goal_observations is not None and goal_encoder is None:
        if not use_render:
            raise ValueError(
                "goal_encoder is required to verify image goal artifacts with "
                "state observations"
            )
        batch_encoder = rgb_batch_encoder(encoder)

        def goal_encoder(observation: Any) -> Tensor:
            frame = np.asarray(observation)
            return encode_observations(
                frame[None], batch_encoder, batch_size=1
            )[0]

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
    planner = (
        None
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
    factory = env_factory or make_metaworld_env
    latent_environments: dict[str, MetaWorldLatentEnvironment] = {}
    oracle_planners: dict[str, ExactSimulatorCEMPlanner] = {}
    generator = torch.Generator(device=device).manual_seed(seed + 1000)
    results = []
    episode_results = []
    episode_clusters: list[str] = []
    try:
        for task in tasks:
            latent_environments[task] = MetaWorldLatentEnvironment(
                factory(task),
                encoder,
                use_render=use_render,
                stop_on_success=stop_on_success,
                latent_dtype=next(model.parameters()).dtype,
                measure_flops=measure_flops,
            )
            if preset.name == "simulator_oracle":
                oracle_planners[task] = ExactSimulatorCEMPlanner(
                    latent_environments[task].env,
                    action_dim=int(latent_environments[task].env.action_space.shape[0]),
                    config=planner_config,
                    seed=seed + 1000,
                )
        for episode_index in episode_indices:
            task = tasks[episode_index % len(tasks)]
            latent_environment = latent_environments[task]
            task_goals = goals[task]
            goal_index = episode_index // len(tasks)
            goal_observation = None
            goal_position = None
            if task_goals.ndim == 3:
                if goal_index >= task_goals.shape[0]:
                    raise ValueError(f"not enough goal episodes for Meta-World task {task}")
                goal_latent = task_goals[goal_index]
                if goal_observations is not None:
                    goal_observation = goal_observations[task][goal_index]
                if goal_positions is not None:
                    goal_position = goal_positions[task][goal_index]
            else:
                goal_latent = task_goals
                if goal_observations is not None:
                    goal_observation = goal_observations[task]
                if goal_positions is not None:
                    goal_position = goal_positions[task]
            reset_seed = seed + episode_index
            with numpy_rng_scope(reset_seed):
                encoder_flops_before_reset = latent_environment.encoder_flops_total
                encoder_seconds_before_reset = latent_environment.encoder_seconds_total
                initial_latent, goal_latent = latent_environment.reset(
                    seed=reset_seed,
                    goal_latent=goal_latent,
                    goal_observation=goal_observation,
                    goal_position=goal_position,
                    goal_encoder=goal_encoder,
                )
                episode_planner = (
                    oracle_planners[task] if planner is None else planner
                )
                episode_result = evaluate_episode(
                    episode_planner,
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
            episode_clusters.append(task)
            results.append(
                {
                    "task": task,
                    "cluster_id": task,
                    "episode": episode_index,
                    "reset_seed": reset_seed,
                    "initial_latent_sha256": latent_fingerprint(initial_latent),
                    "goal_latent_sha256": latent_fingerprint(goal_latent),
                    "initial_observation_sha256": (
                        latent_environment.last_initial_observation_sha256
                    ),
                    "initial_environment_sha256": (
                        latent_environment.last_initial_environment_sha256
                    ),
                    "goal_environment_sha256": (
                        latent_environment.last_goal_environment_sha256
                    ),
                    "goal_observation_sha256": (
                        latent_environment.last_goal_observation_sha256
                    ),
                    "goal_provenance_verified": (
                        latent_environment.last_goal_provenance_verified
                    ),
                    "goal_target_verified": (
                        latent_environment.last_goal_target_verified
                    ),
                    **asdict(episode_result),
                }
            )
    finally:
        for latent_environment in latent_environments.values():
            latent_environment.close()
    planner_report = asdict(planner_config)
    infinite_threshold = math.isinf(planner_config.stop_threshold)
    if infinite_threshold:
        planner_report["stop_threshold"] = None
    return {
        "benchmark": "metaworld",
        "tasks": list(tasks),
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
        "use_render": use_render,
        "stop_on_success": stop_on_success,
        "reset_identity_protocol": (
            "metaworld_v3_privileged_simulator_goal_and_goal_observation_provenance"
        ),
        "environment_version_match": environment_version_match,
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
            "encoding_latency_includes_render": use_render,
            "excluded": "environment_step_and_simulator_wall_time",
        },
        "episodes": episodes,
        "max_steps": max_steps,
        "seed": seed,
        "goal_latents": (
            str(Path(goal_latents).resolve())
            if isinstance(goal_latents, (str, Path))
            else None
        ),
        "goal_artifact_format_version": goal_artifact_format_version,
        "goal_target_protocol": (
            "cached_goal_positions_applied_to_simulator"
            if goal_positions is not None
            else "native_random_reset_goal"
        ),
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
