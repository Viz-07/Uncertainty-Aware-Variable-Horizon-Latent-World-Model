from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .config import PlannerConfig
from .planner import PlanResult

_DATA_KEYS = ("_data", "data")
_STATIC_KEYS = {
    "_model",
    "model",
    "_mjcf_model",
    "_renderer",
    "mujoco_renderer",
    "_passive_viewer_handle",
    "_cube_geoms_list",
    "_cube_target_geoms_list",
    "_arm_jnts",
    "_arm_acts",
    "_gripper_jnts",
    "_gripper_acts",
}


@dataclass(frozen=True)
class _ObjectState:
    owner: Any
    values: dict[str, Any]
    references: dict[str, Any]
    child: Any | None


class SimulatorCheckpoint:
    def __init__(
        self,
        objects: tuple[_ObjectState, ...],
        data_owner: Any,
        data_key: str,
        data: Any,
        python_rng: Any,
        numpy_rng: Any,
    ) -> None:
        self._objects = objects
        self._data_owner = data_owner
        self._data_key = data_key
        self._data = data
        self._python_rng = python_rng
        self._numpy_rng = numpy_rng

    @classmethod
    def capture(cls, env: Any) -> SimulatorCheckpoint:
        objects: list[_ObjectState] = []
        current = env
        seen: set[int] = set()
        while True:
            if id(current) in seen:
                raise ValueError("environment wrapper chain contains a cycle")
            seen.add(id(current))
            values: dict[str, Any] = {}
            references: dict[str, Any] = {}
            child = current.__dict__.get("env")
            for key, value in current.__dict__.items():
                if key == "env" or key in _DATA_KEYS:
                    continue
                if key in _STATIC_KEYS:
                    references[key] = value
                    continue
                try:
                    values[key] = copy.deepcopy(value)
                except (TypeError, NotImplementedError) as error:
                    raise ValueError(
                        f"cannot checkpoint mutable environment state {key!r} "
                        f"on {type(current).__name__}"
                    ) from error
            objects.append(_ObjectState(current, values, references, child))
            if child is None:
                break
            current = child

        data_owner = None
        data_key = ""
        data = None
        for state in objects:
            for key in _DATA_KEYS:
                if key in state.owner.__dict__:
                    if data_owner is not None:
                        raise ValueError("environment wrapper chain has multiple simulator states")
                    data_owner = state.owner
                    data_key = key
                    data = copy.deepcopy(state.owner.__dict__[key])
        if data_owner is None:
            raise ValueError("exact simulator planning requires a MuJoCo data state")
        return cls(
            tuple(objects),
            data_owner,
            data_key,
            data,
            random.getstate(),
            np.random.get_state(),
        )

    def restore(self) -> None:
        for state in self._objects:
            owner = state.owner
            owner.__dict__.clear()
            owner.__dict__.update(state.references)
            owner.__dict__.update(copy.deepcopy(state.values))
            if state.child is not None:
                owner.__dict__["env"] = state.child
        setattr(self._data_owner, self._data_key, copy.deepcopy(self._data))
        random.setstate(self._python_rng)
        np.random.set_state(self._numpy_rng)


class ExactSimulatorCEMPlanner:
    def __init__(
        self,
        env: Any,
        action_dim: int,
        config: PlannerConfig,
        *,
        seed: int = 0,
    ) -> None:
        if action_dim < 1:
            raise ValueError("action-dim must be positive")
        if len(config.coarse_schedule) != 1 or config.coarse_schedule[0] < 1:
            raise ValueError("simulator oracle requires one positive coarse horizon")
        if config.candidates < 1 or config.iterations < 1 or config.elites < 1:
            raise ValueError("candidates, iterations, and elites must be positive")
        if config.elites > config.candidates:
            raise ValueError("elites cannot exceed candidates")
        if config.execute_steps < 1:
            raise ValueError("execute-steps must be positive")
        if config.initial_std <= 0 or not math.isfinite(config.initial_std):
            raise ValueError("initial-std must be positive and finite")
        if config.min_std < 0 or not math.isfinite(config.min_std):
            raise ValueError("min-std must be nonnegative and finite")
        if config.min_std > config.initial_std:
            raise ValueError("min-std cannot exceed initial-std")
        budget = config.time_budget_seconds
        if budget is not None and (
            isinstance(budget, bool) or not 0.0 < budget < float("inf")
        ):
            raise ValueError("time-budget-seconds must be positive and finite")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
            raise ValueError("seed must be a non-negative signed 64-bit integer")
        self.env = env
        self.action_dim = action_dim
        self.config = config
        self.horizon = config.coarse_schedule[0]
        self.seed = seed
        self._plans = 0
        low = np.asarray(env.action_space.low, dtype=np.float32)
        high = np.asarray(env.action_space.high, dtype=np.float32)
        if low.shape != (action_dim,) or high.shape != (action_dim,):
            raise ValueError("environment action bounds do not match action-dim")
        if not np.isfinite(low).all() or not np.isfinite(high).all() or np.any(low >= high):
            raise ValueError("simulator oracle requires finite ordered action bounds")
        self.action_low = torch.from_numpy(low)
        self.action_high = torch.from_numpy(high)

    def _rollout(self, actions: Tensor) -> tuple[float, int]:
        discounted_return = 0.0
        discount = 1.0
        success = False
        steps = 0
        for action in actions:
            _, reward, terminated, truncated, info = self.env.step(
                action.detach().cpu().numpy()
            )
            reward = float(reward)
            if not math.isfinite(reward):
                raise ValueError("simulator returned a non-finite reward")
            discounted_return += discount * reward
            discount *= 0.99
            steps += 1
            success = success or bool(info.get("success", False))
            if terminated or truncated or success:
                break
        return discounted_return, steps

    @torch.no_grad()
    def plan(
        self,
        z_t: Tensor,
        goal_z: Tensor,
        generator: torch.Generator | None = None,
    ) -> PlanResult:
        del z_t, goal_z
        if generator is not None and generator.device.type != "cpu":
            generator = None
        if generator is None:
            generator = torch.Generator(device="cpu").manual_seed(
                self.seed + self._plans
            )
        self._plans += 1
        checkpoint = SimulatorCheckpoint.capture(self.env)
        deadline = (
            None
            if self.config.time_budget_seconds is None
            else time.perf_counter() + self.config.time_budget_seconds
        )
        mean = torch.zeros(self.horizon, self.action_dim)
        std = torch.full_like(mean, self.config.initial_std)
        best_actions: Tensor | None = None
        best_score = float("inf")
        iterations_run = 0
        candidate_evaluations = 0
        simulator_steps = 0
        deadline_limited = False
        try:
            for _ in range(self.config.iterations):
                if (
                    deadline is not None
                    and candidate_evaluations > 0
                    and time.perf_counter() >= deadline
                ):
                    deadline_limited = True
                    break
                iterations_run += 1
                samples = mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(
                    self.config.candidates,
                    self.horizon,
                    self.action_dim,
                    generator=generator,
                )
                samples = torch.maximum(
                    torch.minimum(samples, self.action_high), self.action_low
                )
                scores: list[float] = []
                evaluated_indices: list[int] = []
                for index, sample in enumerate(samples):
                    if (
                        deadline is not None
                        and evaluated_indices
                        and time.perf_counter() >= deadline
                    ):
                        deadline_limited = True
                        break
                    checkpoint.restore()
                    try:
                        score, steps = self._rollout(sample)
                    finally:
                        checkpoint.restore()
                    scores.append(-score)
                    evaluated_indices.append(index)
                    candidate_evaluations += 1
                    simulator_steps += steps
                    if scores[-1] < best_score:
                        best_score = scores[-1]
                        best_actions = sample.detach().clone()
                if not evaluated_indices:
                    raise RuntimeError("simulator CEM requires at least one candidate")
                score_tensor = torch.tensor(scores, dtype=torch.float32)
                elite_count = min(self.config.elites, len(evaluated_indices))
                elite_indices = torch.topk(score_tensor, elite_count).indices
                elite_samples = samples[evaluated_indices][elite_indices]
                mean = elite_samples.mean(dim=0)
                std = elite_samples.std(dim=0, unbiased=False).clamp_min(
                    self.config.min_std
                )
                if deadline is not None and time.perf_counter() >= deadline:
                    deadline_limited = True
            if best_actions is None:
                raise RuntimeError("simulator CEM requires at least one iteration")
            return PlanResult(
                actions=best_actions[: self.config.execute_steps].detach().cpu(),
                schedule=(self.horizon,),
                score=torch.tensor(best_score),
                trusted_steps=0,
                trusted_control_steps=0,
                cumulative_uncertainty=0.0,
                uncertainty_trace=(),
                downshifted=False,
                forward_passes=0,
                candidate_evaluations=candidate_evaluations,
                predictor_flops=0,
                iterations_run=iterations_run,
                deadline_limited=deadline_limited,
                simulator_steps=simulator_steps,
            )
        finally:
            checkpoint.restore()
