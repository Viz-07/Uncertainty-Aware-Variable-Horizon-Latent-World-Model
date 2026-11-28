from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import Tensor, nn

from .config import PlannerConfig


@dataclass(frozen=True)
class PredictorFlopCost:
    batch_one_flops: int
    batch_two_flops: int
    intercept: int
    per_candidate: int

    def evaluate(self, candidates: int) -> int:
        if candidates < 1:
            raise ValueError("candidates must be positive")
        return self.intercept + self.per_candidate * candidates


@dataclass(frozen=True)
class PlannerAllocation:
    config: PlannerConfig
    estimated_flops: int
    candidate_evaluations: int
    schedule_passes: int


def latent_fingerprint(latent: Tensor) -> str:
    value = latent.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(str(tuple(value.shape)).encode("ascii"))
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def calibrate_predictor_flops(
    model: nn.Module,
    model_config: Any,
    device: str | torch.device,
) -> PredictorFlopCost:
    from torch.utils.flop_counter import FlopCounterMode

    parameter = next(model.parameters())
    torch_device = torch.device(device)
    was_training = model.training
    model.to(torch_device)
    model.eval()

    def measure(batch_size: int) -> int:
        z_t = torch.zeros(
            batch_size,
            model_config.latent_tokens,
            model_config.latent_dim,
            device=torch_device,
            dtype=parameter.dtype,
        )
        actions = torch.zeros(
            batch_size,
            model_config.max_horizon,
            model_config.action_dim,
            device=torch_device,
            dtype=parameter.dtype,
        )
        action_mask = torch.ones(
            batch_size,
            model_config.max_horizon,
            device=torch_device,
            dtype=torch.bool,
        )
        horizon = torch.ones(batch_size, device=torch_device, dtype=torch.long)
        with torch.inference_mode(), FlopCounterMode(display=False) as counter:
            model(z_t, actions, action_mask, horizon)
        return int(counter.get_total_flops())

    try:
        with torch.no_grad():
            batch_one = measure(1)
            batch_two = measure(2)
    finally:
        model.train(was_training)
    if batch_one < 1 or batch_two <= batch_one:
        raise ValueError("predictor FLOP calibration requires positive batch-linear cost")
    per_candidate = batch_two - batch_one
    return PredictorFlopCost(
        batch_one_flops=batch_one,
        batch_two_flops=batch_two,
        intercept=2 * batch_one - batch_two,
        per_candidate=per_candidate,
    )


def allocate_planner_budget(
    config: PlannerConfig,
    cost: PredictorFlopCost,
    flop_budget: int,
) -> PlannerAllocation:
    if flop_budget < 1:
        raise ValueError("flop-budget-per-plan must be positive")
    can_downshift = (
        config.allow_downshift
        and config.min_trusted_steps > 0
        and math.isfinite(config.stop_threshold)
    )
    schedule_passes = len(config.coarse_schedule) + (
        len(config.fine_schedule) if can_downshift else 0
    )
    best: tuple[tuple[int, int, int], PlannerConfig, int, int] | None = None
    for candidates in range(2, config.candidates + 1):
        evaluation_flops = cost.evaluate(candidates)
        for iterations in range(1, config.iterations + 1):
            estimated_flops = schedule_passes * iterations * evaluation_flops
            if estimated_flops > flop_budget:
                continue
            candidate_evaluations = candidates * iterations * schedule_passes
            rank = (estimated_flops, candidates, iterations)
            if best is None or rank > best[0]:
                allocated = replace(
                    config,
                    candidates=candidates,
                    iterations=iterations,
                    elites=min(config.elites, candidates),
                )
                best = (rank, allocated, estimated_flops, candidate_evaluations)
    if best is None:
        raise ValueError(
            "FLOP budget is too small for one CEM candidate and iteration across "
            f"{schedule_passes} schedule passes"
        )
    _, allocated, estimated_flops, candidate_evaluations = best
    return PlannerAllocation(
        config=allocated,
        estimated_flops=estimated_flops,
        candidate_evaluations=candidate_evaluations,
        schedule_passes=schedule_passes,
    )


def _episode_pair_key(result: dict[str, Any]) -> tuple[Any, ...]:
    required = (
        "episode",
        "reset_seed",
        "initial_latent_sha256",
        "goal_latent_sha256",
    )
    missing = [field for field in required if field not in result]
    if missing:
        raise ValueError(f"paired episode is missing identity fields: {missing}")
    task = result.get("task", result.get("task_id"))
    return (
        task,
        result["episode"],
        result["reset_seed"],
        result["initial_latent_sha256"],
        result["goal_latent_sha256"],
    )


def audit_paired_sweep(
    runs: list[dict[str, Any]],
    *,
    flop_budget: int,
    tolerance: float,
    wall_budget: float | None = None,
    wall_tolerance: float = 0.1,
) -> dict[str, Any]:
    if len(runs) < 2:
        raise ValueError("paired sweeps require at least two completed preset runs")
    if tolerance < 0:
        raise ValueError("FLOP tolerance cannot be negative")
    if wall_budget is not None and (
        isinstance(wall_budget, bool)
        or not math.isfinite(wall_budget)
        or wall_budget <= 0
    ):
        raise ValueError("wall budget must be positive and finite")
    if wall_tolerance < 0 or not math.isfinite(wall_tolerance):
        raise ValueError("wall-clock tolerance must be nonnegative and finite")
    errors: list[str] = []
    max_relative_difference = 0.0
    max_budget_ratio = 0.0
    checked_episode_pairs = 0
    checked_plan_pairs = 0
    checked_wall_plan_pairs = 0
    max_wall_relative_difference = 0.0
    max_wall_budget_ratio = 0.0
    wall_errors: list[str] = []
    seeds = sorted({int(run["seed"]) for run in runs})
    for seed in seeds:
        selected = [run for run in runs if int(run["seed"]) == seed]
        reference = selected[0]
        reference_results = {
            _episode_pair_key(result): result for result in reference["report"]["results"]
        }
        for run in selected[1:]:
            results = {
                _episode_pair_key(result): result for result in run["report"]["results"]
            }
            if set(results) != set(reference_results):
                errors.append(
                    f"seed {seed}: {run['preset']} episode identities do not match "
                    f"{reference['preset']}"
                )
                continue
            for key, result in results.items():
                paired = reference_results[key]
                checked_episode_pairs += 1
                traces: dict[str, list[int]] = {}
                for item, preset in (
                    (result, run["preset"]),
                    (paired, reference["preset"]),
                ):
                    calls = int(item["planning_calls"])
                    trace = [int(value) for value in item.get("predictor_flops_by_plan", ())]
                    if calls < 1 or len(trace) != calls:
                        errors.append(
                            f"seed {seed}: {preset} episode {key[1]} has invalid "
                            "per-plan FLOP evidence"
                        )
                        continue
                    if sum(trace) != int(item["predictor_flops"]):
                        errors.append(
                            f"seed {seed}: {preset} episode {key[1]} has inconsistent "
                            "aggregate predictor FLOPs"
                        )
                        continue
                    traces[preset] = trace
                    for achieved in trace:
                        budget_ratio = achieved / flop_budget
                        max_budget_ratio = max(max_budget_ratio, budget_ratio)
                        if budget_ratio > 1.0 + tolerance:
                            errors.append(
                                f"seed {seed}: {preset} episode {key[1]} exceeded "
                                "its per-plan FLOP budget"
                            )
                if len(traces) != 2:
                    continue
                left = traces[run["preset"]]
                right = traces[reference["preset"]]
                if len(left) != len(right):
                    errors.append(
                        f"seed {seed}: episode {key[1]} planning-call counts differ "
                        f"between {reference['preset']} and {run['preset']}"
                    )
                    continue
                for plan_index, (left_flops, right_flops) in enumerate(zip(left, right)):
                    checked_plan_pairs += 1
                    relative_difference = abs(left_flops - right_flops) / max(
                        left_flops,
                        right_flops,
                        1,
                    )
                    max_relative_difference = max(
                        max_relative_difference,
                        relative_difference,
                    )
                    if relative_difference > tolerance:
                        errors.append(
                            f"seed {seed}: episode {key[1]} plan {plan_index} predictor "
                            f"FLOPs differ by {relative_difference:.3f} between "
                            f"{reference['preset']} and {run['preset']}"
                        )
                if wall_budget is not None:
                    wall_traces: dict[str, list[float]] = {}
                    for item, preset in (
                        (result, run["preset"]),
                        (paired, reference["preset"]),
                    ):
                        calls = int(item["planning_calls"])
                        trace = [
                            float(value)
                            for value in item.get("planning_seconds_by_plan", ())
                        ]
                        if calls < 1 or len(trace) != calls:
                            wall_errors.append(
                                f"seed {seed}: {preset} episode {key[1]} has invalid "
                                "per-plan wall-time evidence"
                            )
                            continue
                        if any(not math.isfinite(value) or value < 0 for value in trace):
                            wall_errors.append(
                                f"seed {seed}: {preset} episode {key[1]} has invalid "
                                "planning durations"
                            )
                            continue
                        if not math.isclose(
                            sum(trace),
                            float(item["planning_seconds"]),
                            rel_tol=1e-6,
                            abs_tol=1e-9,
                        ):
                            wall_errors.append(
                                f"seed {seed}: {preset} episode {key[1]} has inconsistent "
                                "aggregate planning time"
                            )
                            continue
                        wall_traces[preset] = trace
                        for achieved in trace:
                            budget_ratio = achieved / wall_budget
                            max_wall_budget_ratio = max(
                                max_wall_budget_ratio,
                                budget_ratio,
                            )
                            if budget_ratio > 1.0 + wall_tolerance:
                                wall_errors.append(
                                    f"seed {seed}: {preset} episode {key[1]} exceeded "
                                    "its per-plan wall-time budget"
                                )
                    if len(wall_traces) == 2:
                        left = wall_traces[run["preset"]]
                        right = wall_traces[reference["preset"]]
                        for plan_index, (left_seconds, right_seconds) in enumerate(
                            zip(left, right)
                        ):
                            checked_wall_plan_pairs += 1
                            relative_difference = abs(
                                left_seconds - right_seconds
                            ) / max(left_seconds, right_seconds, 1e-12)
                            max_wall_relative_difference = max(
                                max_wall_relative_difference,
                                relative_difference,
                            )
                            if relative_difference > wall_tolerance:
                                wall_errors.append(
                                    f"seed {seed}: episode {key[1]} plan {plan_index} "
                                    f"wall time differs by {relative_difference:.3f} "
                                    f"between {reference['preset']} and {run['preset']}"
                                )
    errors.extend(wall_errors)
    wall_clock_matched = (
        wall_budget is not None
        and checked_wall_plan_pairs > 0
        and not errors
    )
    return {
        "passed": not errors,
        "flop_budget_per_plan": flop_budget,
        "tolerance": tolerance,
        "checked_episode_pairs": checked_episode_pairs,
        "checked_plan_pairs": checked_plan_pairs,
        "checked_wall_plan_pairs": checked_wall_plan_pairs,
        "max_relative_difference": max_relative_difference,
        "max_budget_ratio": max_budget_ratio,
        "wall_clock_matched": wall_clock_matched,
        "wall_budget_per_plan": wall_budget,
        "wall_tolerance": wall_tolerance,
        "max_wall_relative_difference": max_wall_relative_difference,
        "max_wall_budget_ratio": max_wall_budget_ratio,
        "wall_clock_note": (
            "Wall time is unmatched because no deadline-based CEM calibration is applied; "
            "FLOP-counter overhead is included in measured wall time."
            if wall_budget is None
            else "Deadline-based per-plan wall budgets applied and paired latencies audited."
        ),
        "errors": errors,
    }
