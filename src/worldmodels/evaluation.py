from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from statistics import mean

import torch
from torch import Tensor

from .planner import AdaptiveCEMPlanner


@dataclass(frozen=True)
class StepResult:
    latent: Tensor
    reward: float
    done: bool
    success: bool


@dataclass(frozen=True)
class EpisodeResult:
    success: bool
    steps: int
    total_reward: float
    planning_seconds: float
    planning_calls: int
    downshifts: int
    mean_trusted_steps: float
    forward_passes: int = 0
    candidate_evaluations: int = 0
    predictor_flops: int = 0
    predictor_flops_by_plan: tuple[int, ...] = ()


StepFunction = Callable[[Tensor], StepResult]


def evaluate_episode(
    planner: AdaptiveCEMPlanner,
    initial_latent: Tensor,
    goal_latent: Tensor,
    step_function: StepFunction,
    max_steps: int = 50,
    generator: torch.Generator | None = None,
) -> EpisodeResult:
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    current_latent = initial_latent
    steps = 0
    total_reward = 0.0
    planning_seconds = 0.0
    planning_calls = 0
    downshifts = 0
    forward_passes = 0
    candidate_evaluations = 0
    predictor_flops = 0
    predictor_flops_by_plan: list[int] = []
    trusted_steps: list[int] = []
    success = False
    finished = False

    while steps < max_steps:
        started = time.perf_counter()
        plan = planner.plan(current_latent, goal_latent, generator=generator)
        planning_seconds += time.perf_counter() - started
        planning_calls += 1
        downshifts += int(plan.downshifted)
        forward_passes += plan.forward_passes
        candidate_evaluations += plan.candidate_evaluations
        predictor_flops += plan.predictor_flops
        predictor_flops_by_plan.append(plan.predictor_flops)
        trusted_steps.append(plan.trusted_steps)

        for action in plan.actions:
            step = step_function(action)
            current_latent = step.latent
            total_reward += step.reward
            steps += 1
            if step.done:
                success = step.success
                finished = True
                break
        if finished:
            break

    return EpisodeResult(
        success=success,
        steps=steps,
        total_reward=total_reward,
        planning_seconds=planning_seconds,
        planning_calls=planning_calls,
        downshifts=downshifts,
        mean_trusted_steps=mean(trusted_steps) if trusted_steps else 0.0,
        forward_passes=forward_passes,
        candidate_evaluations=candidate_evaluations,
        predictor_flops=predictor_flops,
        predictor_flops_by_plan=tuple(predictor_flops_by_plan),
    )


def summarize_episodes(episodes: Iterable[EpisodeResult]) -> dict[str, float]:
    results = list(episodes)
    if not results:
        raise ValueError("at least one episode result is required")
    count = len(results)
    return {
        "success_rate": sum(result.success for result in results) / count,
        "mean_steps": mean(result.steps for result in results),
        "mean_reward": mean(result.total_reward for result in results),
        "mean_planning_ms": (
            1000.0
            * sum(result.planning_seconds for result in results)
            / sum(result.planning_calls for result in results)
        ),
        "planning_calls": mean(result.planning_calls for result in results),
        "mean_downshifts": mean(result.downshifts for result in results),
        "mean_trusted_steps": mean(result.mean_trusted_steps for result in results),
        "mean_forward_passes": mean(result.forward_passes for result in results),
        "mean_candidate_evaluations": mean(
            result.candidate_evaluations for result in results
        ),
        "mean_predictor_flops": mean(result.predictor_flops for result in results),
        "predictor_flops_per_step": (
            sum(result.predictor_flops for result in results)
            / sum(result.steps for result in results)
        ),
    }
