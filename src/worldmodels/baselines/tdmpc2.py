from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import math
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from ..planner import PlanResult

OFFICIAL_TDMPC2_REVISION = "332f19e4aba4bffe2dc736f45ea7f7bdc585903a"
TDMPC2_BASELINE_ID = "tdmpc2"


@dataclass(frozen=True)
class BaselineSpec:
    baseline_id: str
    method_family: str
    comparison_role: str
    planner_kind: str
    source_url: str
    source_revision: str
    is_adaptive_planner_ablation: bool = False


_BASELINES = {
    TDMPC2_BASELINE_ID: BaselineSpec(
        baseline_id=TDMPC2_BASELINE_ID,
        method_family="external_baseline",
        comparison_role="strong_baseline",
        planner_kind="td_mpc2_mpc",
        source_url="https://github.com/nicklashansen/tdmpc2",
        source_revision=OFFICIAL_TDMPC2_REVISION,
    ),
}


def list_baselines() -> tuple[str, ...]:
    return tuple(sorted(_BASELINES))


def get_baseline(baseline_id: str) -> BaselineSpec:
    try:
        return _BASELINES[baseline_id]
    except KeyError as error:
        raise ValueError(f"unknown baseline: {baseline_id}") from error


@dataclass(frozen=True)
class TDMPC2AdapterConfig:
    goal_conditioning: str = "none"
    measure_flops: bool = False
    seed: int = 0
    task: int | None = None

    def __post_init__(self) -> None:
        if self.goal_conditioning not in {"none", "concat"}:
            raise ValueError("goal_conditioning must be 'none' or 'concat'")
        if self.task is not None and self.task < 0:
            raise ValueError("task must be nonnegative")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _validate_json_config(config: dict[str, Any]) -> None:
    required_positive_ints = (
        "action_dim",
        "horizon",
        "iterations",
        "num_samples",
        "num_elites",
        "num_pi_trajs",
        "latent_dim",
    )
    for key in required_positive_ints:
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"TD-MPC2 config field {key!r} must be a positive integer")
    if config["num_elites"] > config["num_samples"]:
        raise ValueError("TD-MPC2 num_elites cannot exceed num_samples")
    if config["num_pi_trajs"] > config["num_samples"]:
        raise ValueError("TD-MPC2 num_pi_trajs cannot exceed num_samples")
    if not isinstance(config.get("mpc"), bool):
        raise TypeError("TD-MPC2 config field 'mpc' must be boolean")
    if not isinstance(config.get("multitask"), bool):
        raise TypeError("TD-MPC2 config field 'multitask' must be boolean")
    if config["multitask"] and not isinstance(config.get("tasks"), list):
        raise TypeError("multitask TD-MPC2 configs must include a tasks list")
    for key in ("min_std", "max_std", "temperature"):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"TD-MPC2 config field {key!r} must be numeric")
        if not math.isfinite(float(value)):
            raise ValueError(f"TD-MPC2 config field {key!r} must be finite")
    if config["min_std"] < 0 or config["max_std"] <= 0:
        raise ValueError("TD-MPC2 std bounds must be nonnegative and positive")
    if config["min_std"] > config["max_std"]:
        raise ValueError("TD-MPC2 min_std cannot exceed max_std")
    try:
        json.dumps(config, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("TD-MPC2 config must contain only JSON values") from error


def _state_dict_from_upstream(payload: Any) -> dict[str, Tensor]:
    if not isinstance(payload, dict):
        raise TypeError("official TD-MPC2 checkpoint must contain a dictionary")
    state = payload.get("model", payload.get("model_state_dict", payload))
    if not isinstance(state, dict) or not state:
        raise ValueError("official TD-MPC2 checkpoint does not contain model weights")
    if any(
        not isinstance(key, str) or not isinstance(value, Tensor)
        for key, value in state.items()
    ):
        raise ValueError("TD-MPC2 model state must map string keys to tensors")
    return state


def import_tdmpc2_checkpoint(
    source_checkpoint: str | Path,
    source_config: str | Path,
    output: str | Path,
    *,
    source_revision: str = OFFICIAL_TDMPC2_REVISION,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    source_path = Path(source_checkpoint)
    config_path = Path(source_config)
    output_path = Path(output)
    if output_path.resolve() == source_path.resolve():
        raise ValueError("output checkpoint must not overwrite the source checkpoint")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", source_revision):
        raise ValueError("source_revision must be a full 40-character Git SHA")
    try:
        upstream = torch.load(source_path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(
            "source checkpoint could not be loaded with weights_only=True; "
            "convert trusted pickled checkpoints in an isolated process first"
        ) from error
    state = _state_dict_from_upstream(upstream)
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("source config must be a readable JSON object") from error
    if not isinstance(config, dict):
        raise TypeError("source config must be a JSON object")
    _validate_json_config(config)
    extra_metadata = dict(metadata or {})
    try:
        json.dumps(extra_metadata, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("checkpoint metadata must contain only JSON values") from error
    revision = source_revision.lower()
    payload: dict[str, Any] = {
        "format_version": 1,
        "method_kind": TDMPC2_BASELINE_ID,
        "model_state_dict": state,
        "config": config,
        "metadata": {
            **extra_metadata,
            "baseline_id": TDMPC2_BASELINE_ID,
            "source_url": _BASELINES[TDMPC2_BASELINE_ID].source_url,
            "source_revision": revision,
            "matches_pinned_official_revision": revision == OFFICIAL_TDMPC2_REVISION,
            "source_checkpoint_sha256": _sha256_file(source_path),
            "source_config_sha256": _sha256_file(config_path),
            "weights_only_import": True,
            "comparison_role": "strong_baseline",
            "is_adaptive_planner_ablation": False,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        torch.save(payload, temporary_path)
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return payload["metadata"]


def load_tdmpc2_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    if not isinstance(payload, dict) or payload.get("format_version") != 1:
        raise ValueError("unsupported TD-MPC2 baseline checkpoint format")
    if payload.get("method_kind") != TDMPC2_BASELINE_ID:
        raise ValueError("checkpoint is not a TD-MPC2 baseline checkpoint")
    _state_dict_from_upstream(payload)
    config = payload.get("config")
    if not isinstance(config, dict):
        raise TypeError("TD-MPC2 baseline checkpoint is missing its config")
    _validate_json_config(config)
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        raise TypeError("TD-MPC2 baseline checkpoint is missing provenance metadata")
    if metadata.get("baseline_id") != TDMPC2_BASELINE_ID:
        raise ValueError("TD-MPC2 baseline checkpoint has invalid provenance")
    return payload


def load_tdmpc2_agent(
    checkpoint: str | Path,
    upstream_root: str | Path,
) -> tuple[Any, dict[str, Any]]:
    root = Path(upstream_root).resolve()
    if not (root / "tdmpc2" / "tdmpc2.py").is_file():
        raise ValueError("upstream-root must contain the official tdmpc2 package")
    revision = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if revision != OFFICIAL_TDMPC2_REVISION:
        raise ValueError(
            "TD-MPC2 upstream checkout does not match the pinned official revision"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("the official TD-MPC2 agent requires CUDA")
    payload = load_tdmpc2_checkpoint(checkpoint, device="cuda:0")
    metadata = payload["metadata"]
    if metadata.get("source_revision") != OFFICIAL_TDMPC2_REVISION:
        raise ValueError("baseline checkpoint was not imported from the pinned source")
    config = payload["config"]
    if config.get("obs") != "state":
        raise ValueError(
            "this baseline execution path supports state observations only"
        )
    if (
        not isinstance(config.get("obs_shape"), dict)
        or "state" not in config["obs_shape"]
    ):
        raise ValueError("TD-MPC2 state configs must define obs_shape['state']")
    if config.get("multitask"):
        raise ValueError("multitask TD-MPC2 evaluation requires a task-indexed adapter")
    try:
        from omegaconf import OmegaConf

        sys.path.insert(0, str(root / "tdmpc2"))
        from tdmpc2 import TDMPC2
    except ImportError as error:
        raise ImportError(
            "TD-MPC2 execution requires the pinned upstream checkout and its "
            "omegaconf/tensordict dependencies"
        ) from error
    cfg = OmegaConf.create(config)
    cfg.compile = False
    agent = TDMPC2(cfg)
    agent.load({"model": payload["model_state_dict"]})
    agent.eval()
    return agent, {
        "upstream_root": str(root),
        "upstream_revision": revision,
        "checkpoint_provenance": metadata,
        "device": "cuda:0",
        "compile_override": False,
        "weights_only_checkpoint_load": True,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "omegaconf_version": _package_version("omegaconf"),
        "tensordict_version": _package_version("tensordict"),
    }


class TDMPC2Planner:
    def __init__(
        self,
        agent: Any,
        config: TDMPC2AdapterConfig | None = None,
    ) -> None:
        self.agent = agent
        self.config = config or TDMPC2AdapterConfig()
        cfg = agent.cfg
        if not isinstance(getattr(cfg, "mpc", None), bool):
            raise TypeError("TD-MPC2 agent config must define boolean mpc")
        for key in (
            "horizon",
            "iterations",
            "num_samples",
            "num_elites",
            "num_pi_trajs",
            "action_dim",
        ):
            value = getattr(cfg, key, None)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(
                    f"TD-MPC2 agent config field {key!r} must be a positive integer"
                )
        if cfg.num_elites > cfg.num_samples or cfg.num_pi_trajs > cfg.num_samples:
            raise ValueError("TD-MPC2 agent candidate counts are inconsistent")
        if self.config.task is not None and not getattr(cfg, "multitask", False):
            raise ValueError("task conditioning requires a multitask TD-MPC2 agent")
        if getattr(cfg, "multitask", False) and self.config.task is None:
            raise ValueError("multitask TD-MPC2 agents require an explicit task index")
        self.device = torch.device(agent.device)
        self.last_predictor_flops_backend = "not_measured"
        self.reset()

    def reset(self, seed_offset: int = 0) -> None:
        if seed_offset < 0:
            raise ValueError("seed_offset must be nonnegative")
        self._plan_index = 0
        self._seed_offset = seed_offset
        previous_mean = getattr(self.agent, "_prev_mean", None)
        if isinstance(previous_mean, Tensor):
            previous_mean.zero_()

    def _observation(self, z_t: Tensor, goal_z: Tensor) -> Tensor:
        if self.config.goal_conditioning == "none":
            return z_t
        if z_t.ndim == 0 or goal_z.ndim == 0:
            raise ValueError(
                "goal-conditioned observations must have at least one dimension"
            )
        if z_t.ndim == 1 and z_t.shape != goal_z.shape:
            raise ValueError(
                "goal-conditioned state observation and goal shapes must match"
            )
        if z_t.shape[1:] != goal_z.shape[1:]:
            raise ValueError(
                "goal-conditioned observation and goal shapes must match after dim 0"
            )
        return torch.cat((z_t, goal_z), dim=0)

    def _forward_passes(self) -> int:
        cfg = self.agent.cfg
        if not cfg.mpc:
            return 2
        per_iteration = (
            2 * cfg.horizon + 2 + int(getattr(cfg, "episodic", False)) * cfg.horizon
        )
        policy_prior = 2 * cfg.horizon - 1 if cfg.num_pi_trajs > 0 else 0
        return 1 + policy_prior + cfg.iterations * per_iteration

    def _act_with_flops(
        self,
        observation: Tensor,
        *,
        t0: bool,
        task: int | None,
    ) -> tuple[Tensor, int, str]:
        if "with_flops" in inspect.signature(torch.profiler.profile).parameters:
            from torch.profiler import ProfilerActivity, profile

            activities = [ProfilerActivity.CPU]
            if observation.device.type == "cuda":
                activities.append(ProfilerActivity.CUDA)
            with profile(
                activities=activities,
                record_shapes=True,
                with_flops=True,
                with_modules=False,
            ) as profiler:
                action = self.agent.act(
                    observation,
                    t0=t0,
                    eval_mode=True,
                    task=task,
                )
            flops = sum(event.flops for event in profiler.key_averages())
            return action, int(flops), "torch_profiler_with_flops"

        from torch.utils.flop_counter import FlopCounterMode

        with FlopCounterMode(display=False) as counter:
            action = self.agent.act(
                observation,
                t0=t0,
                eval_mode=True,
                task=task,
            )
        return action, int(counter.get_total_flops()), "flop_counter_mode"

    @torch.no_grad()
    def plan(
        self,
        z_t: Tensor,
        goal_z: Tensor,
        generator: torch.Generator | None = None,
    ) -> PlanResult:
        del generator
        observation = self._observation(z_t, goal_z)
        devices = [] if self.device.type == "cpu" else [self.device]
        with torch.random.fork_rng(devices=devices):
            seed = self.config.seed + self._seed_offset + self._plan_index
            torch.default_generator.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.default_generators[self.device.index].manual_seed(seed)
            started = time.perf_counter()
            if self.config.measure_flops:
                raw_action, predictor_flops, self.last_predictor_flops_backend = (
                    self._act_with_flops(
                        observation,
                        t0=self._plan_index == 0,
                        task=self.config.task,
                    )
                )
            else:
                raw_action = self.agent.act(
                    observation,
                    t0=self._plan_index == 0,
                    eval_mode=True,
                    task=self.config.task,
                )
                predictor_flops = 0
                self.last_predictor_flops_backend = "not_measured"
            planning_seconds = time.perf_counter() - started
        self._plan_index += 1
        action = torch.as_tensor(raw_action).detach().cpu()
        if action.ndim == 1:
            action = action.unsqueeze(0)
        if action.ndim != 2 or action.shape[1] != self.agent.cfg.action_dim:
            raise ValueError("TD-MPC2 agent returned an action with an invalid shape")
        if not torch.isfinite(action).all():
            raise ValueError("TD-MPC2 agent returned a non-finite action")
        cfg = self.agent.cfg
        self.last_planning_seconds = planning_seconds
        return PlanResult(
            actions=action,
            schedule=(cfg.horizon,),
            score=torch.tensor(float("nan")),
            trusted_steps=0,
            trusted_control_steps=0,
            cumulative_uncertainty=0.0,
            uncertainty_trace=(),
            downshifted=False,
            forward_passes=self._forward_passes(),
            candidate_evaluations=cfg.num_samples * cfg.iterations if cfg.mpc else 0,
            predictor_flops=predictor_flops,
            iterations_run=cfg.iterations if cfg.mpc else 0,
            deadline_limited=False,
            simulator_steps=0,
        )
