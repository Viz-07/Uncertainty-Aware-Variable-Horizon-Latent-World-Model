from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from ..benchmarks.common import numpy_rng_scope
from ..benchmarks.metaworld import (
    configure_metaworld_seeded_resets,
    metaworld_reset_identity,
)
from ..benchmarks.ogbench import (
    OGBENCH_RESET_IDENTITY_PROTOCOL,
    ogbench_reset_identity,
    reset_ogbench_environment,
)
from ..compute_matching import (
    COMPUTE_FLOP_BACKEND,
    COMPUTE_PROFILE_VERSION,
    COMPUTE_SCOPE,
    latent_fingerprint,
    profile_torch_call,
    value_fingerprint,
)
from ..evaluation import (
    StepResult,
    clustered_episode_confidence_intervals,
    evaluate_episode,
    summarize_episodes,
)
from .tdmpc2 import TDMPC2AdapterConfig, TDMPC2Planner


def _observation_state(observation: Any) -> Any:
    if isinstance(observation, Mapping):
        for key in ("observation", "state"):
            if key in observation:
                return observation[key]
        raise ValueError("goal-conditioned observation mapping has no state entry")
    return observation


def _mapping_goal(observation: Any, info: Mapping[str, Any]) -> Any:
    if "goal" in info:
        return info["goal"]
    if isinstance(observation, Mapping) and "goal" in observation:
        return observation["goal"]
    return None


def _state_tensor(value: Any) -> Tensor:
    return torch.as_tensor(np.asarray(value), dtype=torch.float32)


def _shape_size(shape: Any) -> int:
    if isinstance(shape, int):
        if shape < 1:
            raise ValueError("observation dimensions must be positive")
        return shape
    if not isinstance(shape, Sequence) or not shape:
        raise ValueError("observation shape must be a nonempty sequence")
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1
        for value in shape
    ):
        raise ValueError("observation dimensions must be positive integers")
    return math.prod(shape)


def _expected_model_input_size(agent: Any) -> int:
    cfg = agent.cfg
    if getattr(cfg, "obs", None) != "state":
        raise ValueError("TD-MPC2 evaluation requires a state-observation agent")
    obs_shape = getattr(cfg, "obs_shape", None)
    if not isinstance(obs_shape, Mapping) or "state" not in obs_shape:
        raise ValueError("TD-MPC2 agent config must define obs_shape['state']")
    return _shape_size(obs_shape["state"])


class RawStateEnvironment:
    def __init__(
        self,
        env: Any,
        *,
        expected_model_input_size: int,
        goal_conditioning: str,
        stop_on_success: bool = True,
        action_repeat: int = 1,
        seed_numpy_reset: bool = False,
        measure_flops: bool = False,
    ) -> None:
        self.env = env
        self.expected_model_input_size = expected_model_input_size
        self.goal_conditioning = goal_conditioning
        self.stop_on_success = stop_on_success
        self.action_repeat = action_repeat
        self.seed_numpy_reset = seed_numpy_reset
        self.measure_flops = measure_flops
        self.action_dim = int(env.action_space.shape[0])
        self.action_low = np.asarray(env.action_space.low, dtype=np.float32)
        self.action_high = np.asarray(env.action_space.high, dtype=np.float32)
        self.last_initial_environment_sha256: str | None = None
        self.last_goal_environment_sha256: str | None = None
        self.last_goal_target_verified = False
        self.last_encoder_flops = 0
        self.last_encoder_seconds = 0.0
        self.last_reset_encoder_flops = 0
        self.last_reset_encoder_seconds = 0.0
        if self.action_low.shape != (self.action_dim,) or self.action_high.shape != (
            self.action_dim,
        ):
            raise ValueError("environment action bounds have an invalid shape")
        if (
            not np.isfinite(self.action_low).all()
            or not np.isfinite(self.action_high).all()
        ):
            raise ValueError("environment action bounds must be finite")
        if np.any(self.action_low >= self.action_high):
            raise ValueError("environment action bounds must be ordered")
        if goal_conditioning not in {"none", "concat"}:
            raise ValueError("goal_conditioning must be 'none' or 'concat'")
        if (
            isinstance(action_repeat, bool)
            or not isinstance(action_repeat, int)
            or action_repeat < 1
        ):
            raise ValueError("action_repeat must be a positive integer")
        if goal_conditioning == "concat" and expected_model_input_size % 2:
            raise ValueError(
                "concatenated state goals require an even model input size"
            )

    def _validate_state(self, state: Tensor) -> None:
        expected = (
            self.expected_model_input_size // 2
            if self.goal_conditioning == "concat"
            else self.expected_model_input_size
        )
        if state.numel() != expected:
            raise ValueError(
                f"environment state has {state.numel()} values; baseline expects {expected}"
            )
        if not torch.isfinite(state).all():
            raise ValueError("environment returned a non-finite state")

    def reset(
        self,
        *,
        seed: int,
        options: Mapping[str, Any] | None = None,
        manage_numpy_rng: bool = True,
        goal_position: Any = None,
    ) -> tuple[Tensor, Tensor | None]:
        self.last_goal_target_verified = False
        self.last_reset_encoder_flops = 0
        self.last_reset_encoder_seconds = 0.0
        if self.seed_numpy_reset:
            observation, info = reset_ogbench_environment(
                self.env,
                seed=seed,
                options=options,
                manage_numpy_rng=manage_numpy_rng,
            )
        else:
            observation, info = self.env.reset(seed=seed, options=options)
        if goal_position is not None:
            from ..benchmarks.metaworld import set_metaworld_goal_position

            observation = set_metaworld_goal_position(
                self.env, observation, goal_position
            )
            self.last_goal_target_verified = True
        state, state_profile = profile_torch_call(
            lambda: _state_tensor(_observation_state(observation)),
            measure_flops=self.measure_flops,
        )
        self.last_reset_encoder_flops += state_profile.flops
        self.last_reset_encoder_seconds += state_profile.seconds
        self._validate_state(state)
        goal_position = getattr(
            getattr(self.env, "unwrapped", self.env), "_get_pos_goal", None
        )
        if callable(goal_position):
            (
                self.last_initial_environment_sha256,
                self.last_goal_environment_sha256,
            ) = metaworld_reset_identity(self.env, observation)
        elif self.seed_numpy_reset:
            (
                self.last_initial_environment_sha256,
                self.last_goal_environment_sha256,
            ) = ogbench_reset_identity(self.env, info)
        else:
            self.last_initial_environment_sha256 = None
            self.last_goal_environment_sha256 = None
        goal_value = _mapping_goal(observation, info)
        if self.goal_conditioning == "concat" and goal_value is None:
            raise ValueError("OGBench reset did not provide a goal state")
        if goal_value is None:
            goal = None
        else:
            goal, goal_profile = profile_torch_call(
                lambda: _state_tensor(goal_value),
                measure_flops=self.measure_flops,
            )
            self.last_reset_encoder_flops += goal_profile.flops
            self.last_reset_encoder_seconds += goal_profile.seconds
            if self.goal_conditioning == "concat":
                self._validate_state(goal)
            elif not torch.isfinite(goal).all() or goal.numel() != state.numel():
                raise ValueError("environment goal state is invalid")
        return state, goal

    def step(self, action: Tensor) -> StepResult:
        values = (
            torch.as_tensor(action)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )
        if values.shape != (self.action_dim,):
            raise ValueError("TD-MPC2 action has an invalid shape")
        if not np.isfinite(values).all():
            raise ValueError("TD-MPC2 action is non-finite")
        if np.any(values < self.action_low - 1e-6) or np.any(
            values > self.action_high + 1e-6
        ):
            raise ValueError("TD-MPC2 action exceeds environment bounds")
        values = np.clip(values, self.action_low, self.action_high)
        total_reward = 0.0
        success = False
        terminated = False
        truncated = False
        for _ in range(self.action_repeat):
            observation, reward, terminated, truncated, info = self.env.step(values)
            total_reward += float(reward)
            success = success or bool(info.get("success", False))
            if terminated or truncated or (self.stop_on_success and success):
                break
        state, state_profile = profile_torch_call(
            lambda: _state_tensor(_observation_state(observation)),
            measure_flops=self.measure_flops,
        )
        self.last_encoder_flops = state_profile.flops
        self.last_encoder_seconds = state_profile.seconds
        self._validate_state(state)
        done = bool(terminated or truncated or (self.stop_on_success and success))
        return StepResult(
            latent=state,
            reward=total_reward,
            done=done,
            success=success,
            encoder_flops=state_profile.flops,
            encoder_seconds=state_profile.seconds,
        )

    def close(self) -> None:
        self.env.close()


def load_tdmpc2_goal_positions(
    path: str | Path,
) -> tuple[dict[str, Tensor], dict[str, object]]:
    artifact_path = Path(path)
    artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
    if not isinstance(artifact, dict) or artifact.get("format_version") != 2:
        raise ValueError("TD-MPC2 Meta-World goal artifact must have format_version=2")
    positions = artifact.get("goal_positions")
    if not isinstance(positions, Mapping):
        raise TypeError("version-2 goal artifact requires goal_positions")
    stat = artifact_path.stat()
    digest = hashlib.sha256()
    with artifact_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return (
        {
            str(task): torch.as_tensor(value).detach().cpu()
            for task, value in positions.items()
        },
        {
            "kind": "file",
            "path": str(artifact_path.resolve()),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": digest.hexdigest(),
        },
    )


def _planner_config(agent: Any, adapter: TDMPC2AdapterConfig) -> dict[str, Any]:
    cfg = agent.cfg
    return {
        "mpc": bool(cfg.mpc),
        "horizon": int(cfg.horizon),
        "iterations": int(cfg.iterations),
        "num_samples": int(cfg.num_samples),
        "num_elites": int(cfg.num_elites),
        "num_pi_trajs": int(cfg.num_pi_trajs),
        "min_std": float(cfg.min_std),
        "max_std": float(cfg.max_std),
        "temperature": float(cfg.temperature),
        "eval_mode": True,
        "goal_conditioning": adapter.goal_conditioning,
        "seed": adapter.seed,
    }


def _baseline_report_fields(
    agent: Any,
    provenance: Mapping[str, Any],
    adapter: TDMPC2AdapterConfig,
    measure_flops: bool,
) -> dict[str, Any]:
    return {
        "baseline_id": "tdmpc2",
        "method_family": "external_baseline",
        "comparison_role": "strong_baseline",
        "planner_kind": "td_mpc2_mpc",
        "representation_id": (
            "raw_state_plus_goal"
            if adapter.goal_conditioning == "concat"
            else "raw_state"
        ),
        "is_adaptive_planner_ablation": False,
        "compute_profile_version": COMPUTE_PROFILE_VERSION,
        "compute_scope": COMPUTE_SCOPE,
        "compute_flop_backend": COMPUTE_FLOP_BACKEND,
        "predictor_flops_semantics": ("total_agent_act_flops_not_jump_predictor_flops"),
        "predictor_flops_measured": measure_flops,
        "compute_measurement": {
            "planner_flops": "whole_tdmpc2_agent_act",
            "planner_flops_measured": measure_flops,
            "encoder_flops_measured": measure_flops,
            "raw_state_encoding_flops": 0,
            "raw_state_encoding_seconds_measured": True,
            "decision_flops": "whole_agent_act_flops_plus_reset_and_step_raw_state_conversion_flops",
            "decision_seconds": (
                "agent_act_latency_plus_reset_and_step_raw_state_conversion_latency"
            ),
            "excluded": "environment_step_and_simulator_wall_time",
        },
        "plan_score_available": False,
        "paired_comparison_eligible": False,
        "paired_comparison_blocker": (
            "unified end-to-end compute profile and matched-budget verification "
            "are required before paired scientific comparison"
        ),
        "baseline_config": _planner_config(agent, adapter),
        "checkpoint_provenance": dict(provenance),
        "scientific_status": "engineering_evaluation_not_promoted",
    }


def _evaluate_raw_episodes(
    planner: TDMPC2Planner,
    environment: RawStateEnvironment,
    *,
    episode_specs: Sequence[tuple[str, str, Mapping[str, Any] | None]],
    episodes: int,
    episode_indices: Sequence[int] | None,
    max_steps: int,
    seed: int,
    bootstrap_resamples: int,
    bootstrap_confidence: float,
    goal_positions: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[Any], list[str], dict[str, Any], dict[str, Any]]:
    if episodes < 1 or max_steps < 1:
        raise ValueError("episodes and max-steps must be positive")
    if episode_indices is None:
        indices = tuple(range(episodes))
    else:
        indices = tuple(episode_indices)
        if len(indices) != episodes:
            raise ValueError("episode-indices must match the requested episode count")
        if any(
            isinstance(index, bool) or not isinstance(index, int) or index < 0
            for index in indices
        ):
            raise ValueError("episode-indices must be nonnegative integers")
        if len(set(indices)) != len(indices):
            raise ValueError("episode-indices cannot contain duplicates")
    results: list[dict[str, Any]] = []
    episode_results = []
    clusters: list[str] = []
    for episode_index in indices:
        task_key, task_label, options = episode_specs[
            episode_index % len(episode_specs)
        ]
        planner.reset(seed_offset=episode_index)
        reset_seed = seed + episode_index
        goal_position = None
        if goal_positions is not None:
            if task_key not in goal_positions:
                raise ValueError(f"missing TD-MPC2 goal positions for task {task_key}")
            task_positions = torch.as_tensor(goal_positions[task_key])
            if tuple(task_positions.shape) == (3,):
                goal_position = task_positions
            elif (
                task_positions.ndim == 2
                and tuple(task_positions.shape[1:]) == (3,)
                and episode_index // len(episode_specs) < task_positions.shape[0]
            ):
                goal_position = task_positions[episode_index // len(episode_specs)]
            else:
                raise ValueError(
                    f"TD-MPC2 goal positions for {task_key} must have shape [3] "
                    f"or [episodes, 3] covering episode {episode_index}"
                )
        rng_scope = (
            numpy_rng_scope(reset_seed)
            if environment.seed_numpy_reset
            else nullcontext()
        )
        with rng_scope:
            initial_state, goal_state = environment.reset(
                seed=reset_seed,
                options=options,
                manage_numpy_rng=False,
                goal_position=goal_position,
            )
            episode_result = evaluate_episode(
                planner,
                initial_state,
                goal_state if goal_state is not None else initial_state,
                environment.step,
                max_steps=max_steps,
                initial_encoder_flops=environment.last_reset_encoder_flops,
                initial_encoder_seconds=environment.last_reset_encoder_seconds,
            )
        episode_results.append(episode_result)
        clusters.append(task_label)
        results.append(
            {
                "task_id": int(task_key) if task_key.isdigit() else None,
                "task": None if task_key.isdigit() else task_key,
                "cluster_id": task_label,
                "episode": episode_index,
                "reset_seed": reset_seed,
                "initial_observation_sha256": value_fingerprint(initial_state),
                "goal_observation_sha256": (
                    latent_fingerprint(goal_state) if goal_state is not None else None
                ),
                "initial_environment_sha256": (
                    environment.last_initial_environment_sha256
                ),
                "goal_environment_sha256": environment.last_goal_environment_sha256,
                "goal_target_verified": environment.last_goal_target_verified,
                **asdict(episode_result),
            }
        )
    summary = summarize_episodes(episode_results)
    intervals = clustered_episode_confidence_intervals(
        episode_results,
        clusters,
        n_resamples=bootstrap_resamples,
        confidence=bootstrap_confidence,
        seed=seed,
    )
    return results, episode_results, clusters, summary, intervals


def evaluate_tdmpc2_ogbench(
    agent: Any,
    env_name: str,
    *,
    provenance: Mapping[str, Any],
    goal_conditioning: str = "concat",
    episodes: int = 10,
    max_steps: int = 50,
    seed: int = 0,
    task_ids: Sequence[int] = (1,),
    episode_indices: Sequence[int] | None = None,
    stop_on_success: bool = True,
    measure_flops: bool = False,
    bootstrap_resamples: int = 1000,
    bootstrap_confidence: float = 0.95,
    env_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    if not task_ids:
        raise ValueError("at least one OGBench task id is required")
    if any(
        isinstance(task_id, bool) or not isinstance(task_id, int) or task_id < 0
        for task_id in task_ids
    ):
        raise ValueError("OGBench task ids must be nonnegative integers")
    adapter = TDMPC2AdapterConfig(
        goal_conditioning=goal_conditioning,
        measure_flops=measure_flops,
        seed=seed + 1000,
    )
    planner = TDMPC2Planner(agent, adapter)
    env = (env_factory or _make_ogbench_env)(env_name, ob_type="states")
    environment = RawStateEnvironment(
        env,
        expected_model_input_size=_expected_model_input_size(agent),
        goal_conditioning=goal_conditioning,
        stop_on_success=stop_on_success,
        seed_numpy_reset=True,
        measure_flops=measure_flops,
    )
    specs = [
        (str(task_id), f"task-{task_id}", {"task_id": task_id, "render_goal": False})
        for task_id in task_ids
    ]
    try:
        results, _, _, summary, intervals = _evaluate_raw_episodes(
            planner,
            environment,
            episode_specs=specs,
            episodes=episodes,
            episode_indices=episode_indices,
            max_steps=max_steps,
            seed=seed,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_confidence=bootstrap_confidence,
        )
    finally:
        environment.close()
    report = _baseline_report_fields(agent, provenance, adapter, measure_flops)
    report["baseline_config"] = _planner_config(agent, adapter)
    report["predictor_flops_backend"] = planner.last_predictor_flops_backend
    report.update(
        {
            "benchmark": "ogbench",
            "env_name": env_name,
            "episodes": episodes,
            "max_steps": max_steps,
            "seed": seed,
            "task_ids": list(task_ids),
            "stop_on_success": stop_on_success,
            "environment_steps_per_action": environment.action_repeat,
            "reset_protocol": "official_ogbench_state_observation_and_info_goal",
            "reset_identity_protocol": OGBENCH_RESET_IDENTITY_PROTOCOL,
            "summary": summary,
            "confidence_intervals": intervals,
            "results": results,
        }
    )
    return report


def evaluate_tdmpc2_metaworld(
    agent: Any,
    task_names: Sequence[str],
    *,
    provenance: Mapping[str, Any],
    episodes: int = 10,
    max_steps: int = 50,
    seed: int = 0,
    episode_indices: Sequence[int] | None = None,
    stop_on_success: bool = True,
    measure_flops: bool = False,
    bootstrap_resamples: int = 1000,
    bootstrap_confidence: float = 0.95,
    env_factory: Callable[..., Any] | None = None,
    goal_positions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    tasks = tuple(task_names)
    if len(tasks) != 1 or not tasks[0]:
        raise ValueError(
            "single-task TD-MPC2 checkpoints require exactly one Meta-World task"
        )
    adapter = TDMPC2AdapterConfig(
        goal_conditioning="none",
        measure_flops=measure_flops,
        seed=seed + 1000,
    )
    planner = TDMPC2Planner(agent, adapter)
    env = (env_factory or _make_metaworld_env)(tasks[0])
    configure_metaworld_seeded_resets(env)
    environment = RawStateEnvironment(
        env,
        expected_model_input_size=_expected_model_input_size(agent),
        goal_conditioning="none",
        stop_on_success=stop_on_success,
        action_repeat=2,
        seed_numpy_reset=True,
    )
    specs = [(tasks[0], tasks[0], None)]
    try:
        results, _, _, summary, intervals = _evaluate_raw_episodes(
            planner,
            environment,
            episode_specs=specs,
            episodes=episodes,
            episode_indices=episode_indices,
            max_steps=max_steps,
            seed=seed,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_confidence=bootstrap_confidence,
            goal_positions=goal_positions,
        )
    finally:
        environment.close()
    report = _baseline_report_fields(agent, provenance, adapter, measure_flops)
    report["baseline_config"] = _planner_config(agent, adapter)
    report["predictor_flops_backend"] = planner.last_predictor_flops_backend
    checkpoint_environment_version = provenance.get("environment_version")
    environment_version_match = (
        "verified"
        if checkpoint_environment_version in {"gymnasium_v3", "metaworld_v3"}
        else "unverified_v2_checkpoint_v3_evaluation"
    )
    report.update(
        {
            "benchmark": "metaworld",
            "tasks": list(tasks),
            "episodes": episodes,
            "max_steps": max_steps,
            "seed": seed,
            "stop_on_success": stop_on_success,
            "environment_steps_per_action": environment.action_repeat,
            "reset_protocol": "gymnasium_mt1_v3_goal_observable_state_vector",
            "goal_target_protocol": (
                "cached_goal_positions_applied_to_simulator"
                if goal_positions is not None
                else "native_random_reset_goal"
            ),
            "reset_identity_protocol": (
                "metaworld_v3_privileged_simulator_goal_and_goal_observation_provenance"
            ),
            "checkpoint_environment_protocol": (
                provenance.get(
                    "environment_protocol",
                    "official_hosted_checkpoints_use_v2_goal_observable_per_pinned_upstream",
                )
            ),
            "environment_version_match": environment_version_match,
            "summary": summary,
            "confidence_intervals": intervals,
            "results": results,
        }
    )
    return report


def _make_ogbench_env(env_name: str, **kwargs: Any) -> Any:
    from ..benchmarks.ogbench import make_ogbench_env

    return make_ogbench_env(env_name, **kwargs)


def _make_metaworld_env(task_name: str, **kwargs: Any) -> Any:
    from ..benchmarks.metaworld import make_metaworld_env

    return make_metaworld_env(task_name, **kwargs)
