from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from statistics import mean

import torch
from torch import Tensor

from .calibration import cluster_bootstrap_ci
from .planner import PlannerProtocol


@dataclass(frozen=True)
class StepResult:
    latent: Tensor
    reward: float
    done: bool
    success: bool
    encoder_flops: int = 0
    encoder_seconds: float = 0.0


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
    planner_flops: int = 0
    planner_flops_by_plan: tuple[int, ...] = ()
    planning_seconds_by_plan: tuple[float, ...] = ()
    deadline_limited_plans: int = 0
    simulator_steps: int = 0
    simulator_steps_by_plan: tuple[int, ...] = ()
    reset_encoder_flops: int = 0
    reset_encoder_seconds: float = 0.0
    encoder_flops: int = 0
    encoder_flops_by_step: tuple[int, ...] = ()
    encoder_seconds: float = 0.0
    encoder_seconds_by_step: tuple[float, ...] = ()
    decision_flops: int = 0
    decision_flops_by_plan: tuple[int, ...] = ()
    decision_seconds: float = 0.0
    decision_seconds_by_plan: tuple[float, ...] = ()


StepFunction = Callable[[Tensor], StepResult]


def evaluate_episode(
    planner: PlannerProtocol,
    initial_latent: Tensor,
    goal_latent: Tensor,
    step_function: StepFunction,
    max_steps: int = 50,
    generator: torch.Generator | None = None,
    *,
    initial_encoder_flops: int = 0,
    initial_encoder_seconds: float = 0.0,
) -> EpisodeResult:
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if (
        isinstance(initial_encoder_flops, bool)
        or not isinstance(initial_encoder_flops, int)
        or initial_encoder_flops < 0
    ):
        raise ValueError("initial_encoder_flops must be a nonnegative integer")
    if (
        not math.isfinite(initial_encoder_seconds)
        or initial_encoder_seconds < 0
    ):
        raise ValueError("initial_encoder_seconds must be nonnegative and finite")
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
    planner_flops = 0
    planner_flops_by_plan: list[int] = []
    planning_seconds_by_plan: list[float] = []
    deadline_limited_plans = 0
    simulator_steps = 0
    simulator_steps_by_plan: list[int] = []
    reset_encoder_flops = initial_encoder_flops
    reset_encoder_seconds = initial_encoder_seconds
    encoder_flops = initial_encoder_flops
    encoder_flops_by_step: list[int] = []
    encoder_seconds = initial_encoder_seconds
    encoder_seconds_by_step: list[float] = []
    decision_flops = 0
    decision_flops_by_plan: list[int] = []
    decision_seconds = 0.0
    decision_seconds_by_plan: list[float] = []
    trusted_steps: list[int] = []
    success = False
    finished = False

    while steps < max_steps:
        started = time.perf_counter()
        plan = planner.plan(current_latent, goal_latent, generator=generator)
        elapsed = time.perf_counter() - started
        if len(plan.actions) < 1:
            raise ValueError("planner must return at least one action")
        planning_seconds += elapsed
        planning_calls += 1
        planning_seconds_by_plan.append(elapsed)
        deadline_limited_plans += int(plan.deadline_limited)
        downshifts += int(plan.downshifted)
        forward_passes += plan.forward_passes
        candidate_evaluations += plan.candidate_evaluations
        predictor_flops += plan.predictor_flops
        predictor_flops_by_plan.append(plan.predictor_flops)
        planner_flops += getattr(plan, "planner_flops", 0)
        planner_flops_by_plan.append(getattr(plan, "planner_flops", 0))
        simulator_steps += plan.simulator_steps
        simulator_steps_by_plan.append(plan.simulator_steps)
        trusted_steps.append(plan.trusted_steps)
        cycle_encoder_flops = reset_encoder_flops if planning_calls == 1 else 0
        cycle_encoder_seconds = reset_encoder_seconds if planning_calls == 1 else 0.0

        for action in plan.actions:
            step = step_function(action)
            step_encoder_flops = getattr(step, "encoder_flops", 0)
            step_encoder_seconds = getattr(step, "encoder_seconds", 0.0)
            if (
                isinstance(step_encoder_flops, bool)
                or not isinstance(step_encoder_flops, int)
                or step_encoder_flops < 0
            ):
                raise ValueError("step encoder_flops must be a nonnegative integer")
            if (
                not math.isfinite(step_encoder_seconds)
                or step_encoder_seconds < 0
            ):
                raise ValueError("step encoder_seconds must be nonnegative and finite")
            current_latent = step.latent
            total_reward += step.reward
            steps += 1
            encoder_flops += step_encoder_flops
            encoder_flops_by_step.append(step_encoder_flops)
            encoder_seconds += step_encoder_seconds
            encoder_seconds_by_step.append(step_encoder_seconds)
            cycle_encoder_flops += step_encoder_flops
            cycle_encoder_seconds += step_encoder_seconds
            if step.done:
                success = step.success
                finished = True
                break
        cycle_flops = getattr(plan, "planner_flops", 0) + cycle_encoder_flops
        cycle_seconds = elapsed + cycle_encoder_seconds
        decision_flops += cycle_flops
        decision_flops_by_plan.append(cycle_flops)
        decision_seconds += cycle_seconds
        decision_seconds_by_plan.append(cycle_seconds)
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
        planner_flops=planner_flops,
        planner_flops_by_plan=tuple(planner_flops_by_plan),
        planning_seconds_by_plan=tuple(planning_seconds_by_plan),
        deadline_limited_plans=deadline_limited_plans,
        simulator_steps=simulator_steps,
        simulator_steps_by_plan=tuple(simulator_steps_by_plan),
        reset_encoder_flops=reset_encoder_flops,
        reset_encoder_seconds=reset_encoder_seconds,
        encoder_flops=encoder_flops,
        encoder_flops_by_step=tuple(encoder_flops_by_step),
        encoder_seconds=encoder_seconds,
        encoder_seconds_by_step=tuple(encoder_seconds_by_step),
        decision_flops=decision_flops,
        decision_flops_by_plan=tuple(decision_flops_by_plan),
        decision_seconds=decision_seconds,
        decision_seconds_by_plan=tuple(decision_seconds_by_plan),
    )


_EPISODE_METRIC_NAMES = (
    "success",
    "steps",
    "total_reward",
    "planning_seconds",
    "planning_calls",
    "downshifts",
    "mean_trusted_steps",
    "forward_passes",
    "candidate_evaluations",
    "predictor_flops",
    "planner_flops",
    "simulator_steps",
    "reset_encoder_flops",
    "reset_encoder_seconds",
    "encoder_flops",
    "encoder_seconds",
    "decision_flops",
    "decision_seconds",
)
_EPISODE_METRIC_INDEX = {
    name: index for index, name in enumerate(_EPISODE_METRIC_NAMES)
}


def _episode_metric_rows(episodes: Iterable[EpisodeResult]) -> Tensor:
    results = list(episodes)
    if not results:
        raise ValueError("at least one episode result is required")
    return torch.tensor(
        [
            [
                float(result.success),
                float(result.steps),
                float(result.total_reward),
                float(result.planning_seconds),
                float(result.planning_calls),
                float(result.downshifts),
                float(result.mean_trusted_steps),
                float(result.forward_passes),
                float(result.candidate_evaluations),
                float(result.predictor_flops),
                float(result.planner_flops),
                float(result.simulator_steps),
                float(result.reset_encoder_flops),
                float(result.reset_encoder_seconds),
                float(result.encoder_flops),
                float(result.encoder_seconds),
                float(result.decision_flops),
                float(result.decision_seconds),
            ]
            for result in results
        ],
        dtype=torch.float64,
    )


def _episode_column(rows: Tensor, name: str) -> Tensor:
    return rows[:, _EPISODE_METRIC_INDEX[name]]


def _summarize_episode_rows(rows: Tensor) -> dict[str, float]:
    count = rows.shape[0]
    planning_calls = _episode_column(rows, "planning_calls").sum()
    steps = _episode_column(rows, "steps").sum()
    predictor_flops = _episode_column(rows, "predictor_flops").sum()
    planner_flops = _episode_column(rows, "planner_flops").sum()
    simulator_steps = _episode_column(rows, "simulator_steps").sum()
    reset_encoder_flops = _episode_column(rows, "reset_encoder_flops").sum()
    reset_encoder_seconds = _episode_column(rows, "reset_encoder_seconds").sum()
    encoder_flops = _episode_column(rows, "encoder_flops").sum()
    encoder_seconds = _episode_column(rows, "encoder_seconds").sum()
    decision_flops = _episode_column(rows, "decision_flops").sum()
    decision_seconds = _episode_column(rows, "decision_seconds").sum()
    return {
        "success_rate": float(_episode_column(rows, "success").mean()),
        "mean_steps": float(_episode_column(rows, "steps").mean()),
        "mean_reward": float(_episode_column(rows, "total_reward").mean()),
        "mean_planning_ms": float(
            1000.0 * _episode_column(rows, "planning_seconds").sum() / planning_calls
        ),
        "planning_calls": float(planning_calls / count),
        "mean_downshifts": float(_episode_column(rows, "downshifts").mean()),
        "mean_trusted_steps": float(
            _episode_column(rows, "mean_trusted_steps").mean()
        ),
        "mean_forward_passes": float(_episode_column(rows, "forward_passes").mean()),
        "mean_candidate_evaluations": float(
            _episode_column(rows, "candidate_evaluations").mean()
        ),
        "mean_predictor_flops": float(predictor_flops / count),
        "predictor_flops_per_step": float(predictor_flops / steps),
        "mean_planner_flops": float(planner_flops / count),
        "planner_flops_per_step": float(planner_flops / steps),
        "mean_simulator_steps": float(simulator_steps / count),
        "simulator_steps_per_step": float(simulator_steps / steps),
        "mean_reset_encoder_flops": float(reset_encoder_flops / count),
        "mean_reset_encoder_seconds": float(reset_encoder_seconds / count),
        "mean_encoder_flops": float(encoder_flops / count),
        "encoder_flops_per_step": float(encoder_flops / steps),
        "mean_encoder_seconds": float(encoder_seconds / count),
        "encoder_seconds_per_step": float(encoder_seconds / steps),
        "mean_decision_flops": float(decision_flops / count),
        "decision_flops_per_step": float(decision_flops / steps),
        "mean_decision_ms": float(1000.0 * decision_seconds / planning_calls),
        "decision_seconds_per_step": float(decision_seconds / steps),
    }


def summarize_episodes(episodes: Iterable[EpisodeResult]) -> dict[str, float]:
    return _summarize_episode_rows(_episode_metric_rows(episodes))


def clustered_episode_confidence_intervals(
    episodes: Iterable[EpisodeResult],
    cluster_labels: Sequence[object] | Tensor,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, object]:
    results = list(episodes)
    rows = _episode_metric_rows(results)
    if isinstance(cluster_labels, Tensor):
        labels = cluster_labels.detach().cpu()
    else:
        if len(cluster_labels) != len(results):
            raise ValueError("cluster labels must align with episodes")
        label_strings = [str(label) for label in cluster_labels]
        unique_labels = sorted(set(label_strings))
        label_codes = {label: index for index, label in enumerate(unique_labels)}
        labels = torch.tensor(
            [label_codes[label] for label in label_strings], dtype=torch.long
        )
    if labels.ndim != 1 or labels.shape[0] != rows.shape[0]:
        raise ValueError("cluster labels must be one-dimensional and align with episodes")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer")
    if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between zero and one")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError("seed must be a non-negative signed 64-bit integer")

    cluster_count = int(torch.unique(labels).numel())
    metadata = {
        "method": "percentile_cluster_bootstrap",
        "cluster_count": cluster_count,
        "resamples": n_resamples,
        "confidence": confidence,
        "seed": seed,
    }
    if cluster_count < 2:
        return {
            **metadata,
            "available": False,
            "reason": "at least two clusters are required",
            "metrics": {},
        }

    metric_names = tuple(_summarize_episode_rows(rows))
    intervals = {}
    for metric in metric_names:
        interval = cluster_bootstrap_ci(
            rows,
            labels,
            lambda sample, name=metric: _summarize_episode_rows(sample)[name],
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed,
        )
        intervals[metric] = {"lower": float(interval[0]), "upper": float(interval[1])}
    return {**metadata, "available": True, "metrics": intervals}
