from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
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


def value_fingerprint(value: Any) -> str:
    digest = hashlib.sha256()

    def update(item: Any) -> None:
        if isinstance(item, Mapping):
            keys = list(item)
            if any(not isinstance(key, str) for key in keys):
                raise ValueError("fingerprinted mappings require string keys")
            digest.update(b"mapping")
            digest.update(len(keys).to_bytes(8, "big"))
            for key in sorted(keys):
                encoded_key = key.encode("utf-8")
                digest.update(len(encoded_key).to_bytes(8, "big"))
                digest.update(encoded_key)
                update(item[key])
            return
        if isinstance(item, (list, tuple)):
            digest.update(type(item).__name__.encode("ascii"))
            digest.update(len(item).to_bytes(8, "big"))
            for nested_value in item:
                update(nested_value)
            return
        if item is None or isinstance(item, (str, bytes, bool, int, float)):
            encoded = f"{type(item).__name__}:{item!r}".encode()
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
            return
        tensor = torch.as_tensor(item).detach().cpu().contiguous()
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())

    update(value)
    return digest.hexdigest()


def mapping_fingerprint(values: Mapping[str, Any]) -> str:
    return value_fingerprint(values)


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


def _comparison_payload(report: Mapping[str, Any]) -> Mapping[str, Any]:
    nested = report.get("report")
    if nested is not None:
        if not isinstance(nested, Mapping):
            raise ValueError("comparison run report must be an object")
        return nested
    return report


def _comparison_episode_key(
    row: Mapping[str, Any], benchmark: str
) -> tuple[Any, ...]:
    if "episode" not in row or "reset_seed" not in row:
        raise ValueError("comparison episode is missing episode or reset_seed")
    if benchmark == "ogbench":
        if row.get("task_id") is None:
            raise ValueError("OGBench comparison episode is missing task_id")
        task = ("task_id", int(row["task_id"]))
    elif benchmark == "metaworld":
        if row.get("task") is None:
            raise ValueError("Meta-World comparison episode is missing task")
        task = ("task", str(row["task"]))
    else:
        raise ValueError("comparison benchmark must be ogbench or metaworld")
    return task, int(row["episode"]), int(row["reset_seed"])


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _is_canonical_ogbench_environment(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    return re.fullmatch(
        r"visual-(?:"
        r"cube-(?:single|double|triple|quadruple)-play"
        r"|scene-play"
        r"|puzzle-(?:3x3|4x4|4x5|4x6)-play"
        r"|(?:antmaze|humanoidmaze)-"
        r"(?:(?:medium|large)(?:-stitch)?|giant|teleport)-navigate"
        r")-v0",
        value,
    ) is not None


def _validate_comparison_schedule(
    report: Mapping[str, Any],
    rows: list[Mapping[str, Any]],
    *,
    seed: Any,
    benchmark: str,
    label: str,
    errors: list[str],
) -> None:
    declared_episodes = report.get("episodes")
    if (
        isinstance(declared_episodes, bool)
        or not isinstance(declared_episodes, int)
        or declared_episodes < 1
    ):
        errors.append(f"{label} report has no valid declared episode count")
    elif declared_episodes != len(rows):
        errors.append(
            f"{label} declared {declared_episodes} episodes but contains {len(rows)}"
        )

    order_field = "task_ids" if benchmark == "ogbench" else "tasks"
    task_order = report.get(order_field)
    valid_task_order = isinstance(task_order, list) and bool(task_order)
    if valid_task_order:
        if benchmark == "ogbench":
            valid_task_order = all(
                isinstance(task, int)
                and not isinstance(task, bool)
                and 1 <= task <= 5
                for task in task_order
            )
        else:
            valid_task_order = all(
                isinstance(task, str) and bool(task) for task in task_order
            )
        if valid_task_order:
            valid_task_order = len(set(task_order)) == len(task_order)
    if not valid_task_order:
        errors.append(f"{label} report has no canonical {order_field} schedule")
        return

    if seed is None:
        return
    if isinstance(seed, bool) or not isinstance(seed, int):
        errors.append(f"{label} report has a non-integer evaluation seed")
        return
    expected_indices = set(range(len(rows)))
    observed_indices: set[int] = set()
    for row in rows:
        episode_value = row.get("episode")
        if isinstance(episode_value, bool) or not isinstance(episode_value, int):
            errors.append(f"{label} report has a non-integer episode index")
            continue
        episode = episode_value
        observed_indices.add(episode)
        if row.get("reset_seed") != seed + episode:
            errors.append(
                f"{label} episode {episode} does not use reset_seed = seed + episode"
            )
        expected_task = task_order[episode % len(task_order)]
        actual_task = row.get("task_id") if benchmark == "ogbench" else row.get("task")
        if actual_task != expected_task:
            errors.append(
                f"{label} episode {episode} violates the declared global task cycle"
            )
    if observed_indices != expected_indices:
        errors.append(f"{label} report is truncated or has unscheduled episode indices")


def audit_cross_representation_reports(
    learned_report: Mapping[str, Any],
    baseline_report: Mapping[str, Any],
) -> dict[str, Any]:
    learned = _comparison_payload(learned_report)
    baseline = _comparison_payload(baseline_report)
    errors: list[str] = []
    if baseline.get("baseline_id") != "tdmpc2":
        errors.append("baseline report is not TD-MPC2")
    if learned.get("baseline_id") is not None or learned_report.get("baseline_id") is not None:
        errors.append("learned report must not identify itself as TD-MPC2")
    benchmark = baseline.get("benchmark", baseline_report.get("benchmark"))
    if benchmark not in {"ogbench", "metaworld"}:
        errors.append("baseline benchmark must be ogbench or metaworld")
    if learned.get("benchmark", learned_report.get("benchmark")) != benchmark:
        errors.append("learned and baseline benchmark identities do not match")

    learned_seed = learned_report.get("seed")
    learned_nested_seed = learned.get("seed")
    if (
        learned_seed is not None
        and learned_nested_seed is not None
        and learned_seed != learned_nested_seed
    ):
        errors.append("learned sweep wrapper and report seeds disagree")
    if learned_seed is None:
        learned_seed = learned_nested_seed
    baseline_seed = baseline_report.get("seed")
    baseline_nested_seed = baseline.get("seed")
    if (
        baseline_seed is not None
        and baseline_nested_seed is not None
        and baseline_seed != baseline_nested_seed
    ):
        errors.append("baseline sweep wrapper and report seeds disagree")
    if baseline_seed is None:
        baseline_seed = baseline_nested_seed
    if learned_seed is None or baseline_seed is None or learned_seed != baseline_seed:
        errors.append("learned and baseline evaluation seeds do not match")

    learned_results = learned.get("results")
    baseline_results = baseline.get("results")
    if not isinstance(learned_results, list) or not learned_results:
        errors.append("learned report has no episode results")
        learned_results = []
    if not isinstance(baseline_results, list) or not baseline_results:
        errors.append("baseline report has no episode results")
        baseline_results = []
    if any(not isinstance(row, Mapping) for row in learned_results + baseline_results):
        raise ValueError("comparison episode results must be objects")
    _validate_comparison_schedule(
        learned,
        learned_results,
        seed=learned_seed,
        benchmark=benchmark,
        label="learned",
        errors=errors,
    )
    _validate_comparison_schedule(
        baseline,
        baseline_results,
        seed=baseline_seed,
        benchmark=benchmark,
        label="baseline",
        errors=errors,
    )

    try:
        learned_rows = {
            _comparison_episode_key(row, benchmark): row for row in learned_results
        }
        baseline_rows = {
            _comparison_episode_key(row, benchmark): row for row in baseline_results
        }
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid comparison episode identity: {error}") from error
    if len(learned_rows) != len(learned_results) or len(baseline_rows) != len(
        baseline_results
    ):
        errors.append("comparison reports contain duplicate episode identities")
    if set(learned_rows) != set(baseline_rows):
        errors.append("learned and baseline task/episode/reset identities do not match")

    if benchmark == "ogbench":
        protocol = "ogbench_privileged_reset_state_and_simulator_goal_targets_with_seeded_numpy_noise"
        if learned.get("reset_identity_protocol") != protocol:
            errors.append(
                "learned OGBench reset identity protocol is missing or invalid"
            )
        if baseline.get("reset_identity_protocol") != protocol:
            errors.append(
                "baseline OGBench reset identity protocol is missing or invalid"
            )
        learned_env_name = learned.get("env_name")
        baseline_env_name = baseline.get("env_name")
        if not _is_canonical_ogbench_environment(
            learned_env_name
        ) or not _is_canonical_ogbench_environment(baseline_env_name):
            errors.append("OGBench environment names are missing or non-canonical")
        elif learned_env_name != baseline_env_name:
            errors.append("learned and baseline OGBench environment names do not match")
        identity_fields = ("initial_environment_sha256", "goal_environment_sha256")
    elif benchmark == "metaworld":
        protocol = "metaworld_v3_privileged_simulator_goal_and_goal_observation_provenance"
        if learned.get("reset_identity_protocol") != protocol:
            errors.append(
                "learned Meta-World reset identity protocol is missing or invalid"
            )
        if learned.get("goal_artifact_format_version") != 2:
            errors.append(
                "learned Meta-World goal artifact must be format version 2"
            )
        if baseline.get("reset_identity_protocol") != protocol:
            errors.append(
                "baseline Meta-World reset identity protocol is missing or invalid"
            )
        for label, report in (("learned", learned), ("baseline", baseline)):
            if report.get("environment_version_match") != "verified":
                errors.append(
                    f"{label} Meta-World checkpoint/evaluation environment versions "
                    "are unverified"
                )
            if report.get("goal_target_protocol") != (
                "cached_goal_positions_applied_to_simulator"
            ):
                errors.append(
                    f"{label} Meta-World report does not apply cached goal targets"
                )
        identity_fields = (
            "initial_environment_sha256",
            "goal_environment_sha256",
        )
    else:
        identity_fields = ()

    checked_episode_pairs = 0
    checked_initial_identities = 0
    checked_goal_identities = 0
    for key in sorted(set(learned_rows) & set(baseline_rows), key=repr):
        learned_row = learned_rows[key]
        baseline_row = baseline_rows[key]
        checked_episode_pairs += 1
        for field in identity_fields:
            learned_value = learned_row.get(field)
            baseline_value = baseline_row.get(field)
            if learned_value is None or baseline_value is None:
                errors.append(
                    f"episode {key[1]} is missing {field} in one of the reports"
                )
            elif not _is_sha256(learned_value) or not _is_sha256(baseline_value):
                errors.append(
                    f"episode {key[1]} has a non-canonical SHA-256 {field}"
                )
            elif learned_value != baseline_value:
                errors.append(f"episode {key[1]} has mismatched {field}")
            else:
                if field.startswith("initial_"):
                    checked_initial_identities += 1
                else:
                    checked_goal_identities += 1
        if benchmark == "metaworld":
            if learned_row.get("goal_provenance_verified") is not True:
                errors.append(
                    f"episode {key[1]} learned goal latent lacks raw goal provenance"
                )
            if learned_row.get("goal_target_verified") is not True:
                errors.append(
                    f"episode {key[1]} learned goal latent lacks simulator target binding"
                )
            if baseline_row.get("goal_target_verified") is not True:
                errors.append(
                    f"episode {key[1]} baseline goal lacks simulator target binding"
                )
            learned_goal_observation = learned_row.get("goal_observation_sha256")
            if not _is_sha256(learned_goal_observation):
                errors.append(
                    f"episode {key[1]} learned goal observation lacks a canonical "
                    "SHA-256 identity"
                )
            baseline_goal_observation = baseline_row.get("goal_observation_sha256")
            if baseline_goal_observation is not None and not _is_sha256(
                baseline_goal_observation
            ):
                errors.append(
                    f"episode {key[1]} baseline goal observation has a non-canonical "
                    "SHA-256 identity"
                )

    passed = not errors and checked_episode_pairs > 0
    return {
        "passed": passed,
        "benchmark": benchmark,
        "seed": learned_seed if learned_seed == baseline_seed else None,
        "checked_episode_pairs": checked_episode_pairs,
        "checked_initial_identities": checked_initial_identities,
        "checked_goal_identities": checked_goal_identities,
        "reset_goal_audit_passed": passed,
        "compute_match_verified": False,
        "scientific_comparison_eligible": False,
        "comparison_blocker": (
            "unified end-to-end compute profile and matched-budget audit are still required"
        ),
        "errors": errors,
    }
