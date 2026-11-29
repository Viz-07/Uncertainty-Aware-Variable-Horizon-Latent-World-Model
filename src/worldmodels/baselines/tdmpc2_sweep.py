from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch

from ..calibration import cluster_bootstrap_ci
from ..evaluation import (
    EpisodeResult,
    clustered_episode_confidence_intervals,
)
from .tdmpc2 import (
    OFFICIAL_TDMPC2_REVISION,
    load_tdmpc2_agent,
    load_tdmpc2_checkpoint,
)
from .tdmpc2_eval import (
    evaluate_tdmpc2_metaworld,
    evaluate_tdmpc2_ogbench,
    load_tdmpc2_goal_positions,
)

TDMPC2_SWEEP_FORMAT_VERSION = 2


@dataclass(frozen=True)
class TDMPC2SweepAssignment:
    key: str
    benchmark: str
    task: str
    cluster_id: str
    seed: int
    checkpoint: str
    checkpoint_identity: dict[str, object]
    checkpoint_protocol: dict[str, object]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_identity(path: str | Path, *, kind: str) -> dict[str, object]:
    artifact = Path(path)
    stat = artifact.stat()
    return {
        "kind": kind,
        "path": str(artifact.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": _sha256_file(artifact),
    }


def _write_json_report(report: dict[str, object], output: str | Path) -> None:
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(
            {key: value for key, value in report.items() if key != "output"},
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    temporary_path.replace(output_path)
    report["output"] = str(output_path.resolve())


def _normalize_seeds(seeds: Sequence[int]) -> tuple[int, ...]:
    normalized = tuple(dict.fromkeys(seeds))
    if not normalized:
        raise ValueError("seeds cannot be empty")
    if any(
        isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
        for seed in normalized
    ):
        raise ValueError("seeds must be nonnegative integers")
    return normalized


def _checkpoint_protocol(payload: Mapping[str, Any], seed: int) -> dict[str, object]:
    metadata = payload["metadata"]
    if metadata.get("source_revision") != OFFICIAL_TDMPC2_REVISION:
        raise ValueError(
            "sweep checkpoints must come from the pinned official TD-MPC2 revision"
        )
    if metadata.get("weights_only_import") is not True:
        raise ValueError("sweep checkpoints must certify weights-only import")
    if metadata.get("comparison_role") != "strong_baseline":
        raise ValueError(
            "TD-MPC2 sweep checkpoints must retain the strong-baseline role"
        )
    config = payload["config"]
    if config.get("obs") != "state":
        raise ValueError("TD-MPC2 sweeps currently support state observations only")
    if config.get("multitask"):
        raise ValueError("TD-MPC2 sweeps currently require single-task checkpoints")
    training_seed = metadata.get("training_seed")
    if training_seed is not None:
        if isinstance(training_seed, bool) or not isinstance(training_seed, int):
            raise TypeError("checkpoint training_seed must be an integer when provided")
        if training_seed != seed:
            raise ValueError("checkpoint training seed must match its evaluation seed")
    return {
        "source_revision": metadata["source_revision"],
        "weights_only_import": True,
        "training_seed": training_seed,
        "obs": config["obs"],
        "multitask": False,
        "action_dim": config["action_dim"],
        "horizon": config["horizon"],
        "mpc": config["mpc"],
    }


def resolve_tdmpc2_sweep_assignments(
    checkpoint_map: str | Path,
    *,
    benchmark: str,
    env_name: str | None,
    tasks: Sequence[str],
    task_ids: Sequence[int],
    seeds: Sequence[int],
) -> tuple[TDMPC2SweepAssignment, ...]:
    if benchmark not in {"ogbench", "metaworld"}:
        raise ValueError("benchmark must be ogbench or metaworld")
    normalized_seeds = _normalize_seeds(seeds)
    if benchmark == "ogbench":
        if not env_name or not task_ids:
            raise ValueError("env and task-ids are required for OGBench")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in task_ids
        ):
            raise ValueError("OGBench task ids must be nonnegative integers")
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("OGBench task ids cannot contain duplicates")
        task_specs = [
            (
                f"ogbench:{env_name}:task-{task_id}:seed-{{seed}}",
                str(task_id),
                f"task-{task_id}",
            )
            for task_id in task_ids
        ]
    else:
        normalized_tasks = tuple(dict.fromkeys(tasks))
        if not normalized_tasks or any(not task for task in normalized_tasks):
            raise ValueError("tasks cannot be empty")
        task_specs = [
            (f"metaworld:{task}:seed-{{seed}}", task, task) for task in normalized_tasks
        ]
    mapping_path = Path(checkpoint_map)
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("checkpoint-map must be a nonempty JSON object")
    if any(
        not isinstance(key, str) or not isinstance(value, str) or not value
        for key, value in mapping.items()
    ):
        raise ValueError("checkpoint-map must map string keys to nonempty paths")
    expected_keys = {
        template.format(seed=seed)
        for template, _, _ in task_specs
        for seed in normalized_seeds
    }
    unknown = set(mapping) - expected_keys
    missing = expected_keys - set(mapping)
    if unknown or missing:
        raise ValueError(
            "checkpoint-map keys must exactly match requested task/seed runs; "
            f"unknown={sorted(unknown)}, missing={sorted(missing)}"
        )
    assignments: list[TDMPC2SweepAssignment] = []
    identities_by_task: dict[str, dict[int, str]] = {}
    identity_tasks: dict[str, str] = {}
    for template, task, cluster_id in task_specs:
        identities_by_task[cluster_id] = {}
        for seed in normalized_seeds:
            key = template.format(seed=seed)
            checkpoint = Path(mapping[key])
            if not checkpoint.is_absolute():
                checkpoint = mapping_path.parent / checkpoint
            checkpoint = checkpoint.resolve()
            if not checkpoint.is_file():
                raise ValueError(f"checkpoint-map path does not exist: {checkpoint}")
            identity = _artifact_identity(checkpoint, kind="tdmpc2_baseline_checkpoint")
            digest = str(identity["sha256"])
            previous_task = identity_tasks.get(digest)
            if previous_task is not None and previous_task != cluster_id:
                raise ValueError(
                    "a single-task TD-MPC2 checkpoint cannot be shared across tasks"
                )
            identity_tasks[digest] = cluster_id
            identities_by_task[cluster_id][seed] = digest
            assignments.append(
                TDMPC2SweepAssignment(
                    key=key,
                    benchmark=benchmark,
                    task=task,
                    cluster_id=cluster_id,
                    seed=seed,
                    checkpoint=str(checkpoint),
                    checkpoint_identity=identity,
                    checkpoint_protocol={},
                )
            )
    for cluster_id, identities in identities_by_task.items():
        if len(set(identities.values())) != len(identities):
            raise ValueError(
                f"each evaluation seed for {cluster_id} requires a distinct trained checkpoint"
            )
    validated = []
    for assignment in assignments:
        payload = load_tdmpc2_checkpoint(assignment.checkpoint, device="cpu")
        validated.append(
            replace(
                assignment,
                checkpoint_protocol=_checkpoint_protocol(payload, assignment.seed),
            )
        )
    return tuple(validated)


def _episode_from_row(row: Mapping[str, Any]) -> EpisodeResult:
    required = {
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
    }
    if not required.issubset(row):
        raise ValueError("baseline sweep episode is missing required metrics")
    return EpisodeResult(
        success=bool(row["success"]),
        steps=int(row["steps"]),
        total_reward=float(row["total_reward"]),
        planning_seconds=float(row["planning_seconds"]),
        planning_calls=int(row["planning_calls"]),
        downshifts=int(row["downshifts"]),
        mean_trusted_steps=float(row["mean_trusted_steps"]),
        forward_passes=int(row["forward_passes"]),
        candidate_evaluations=int(row["candidate_evaluations"]),
        predictor_flops=int(row["predictor_flops"]),
        predictor_flops_by_plan=tuple(
            int(value) for value in row.get("predictor_flops_by_plan", ())
        ),
        planner_flops=int(row.get("planner_flops", 0)),
        planner_flops_by_plan=tuple(
            int(value) for value in row.get("planner_flops_by_plan", ())
        ),
        planning_seconds_by_plan=tuple(
            float(value) for value in row.get("planning_seconds_by_plan", ())
        ),
        deadline_limited_plans=int(row.get("deadline_limited_plans", 0)),
        simulator_steps=int(row.get("simulator_steps", 0)),
        simulator_steps_by_plan=tuple(
            int(value) for value in row.get("simulator_steps_by_plan", ())
        ),
        reset_encoder_flops=int(row.get("reset_encoder_flops", 0)),
        reset_encoder_seconds=float(row.get("reset_encoder_seconds", 0.0)),
        encoder_flops=int(row.get("encoder_flops", 0)),
        encoder_flops_by_step=tuple(
            int(value) for value in row.get("encoder_flops_by_step", ())
        ),
        encoder_seconds=float(row.get("encoder_seconds", 0.0)),
        encoder_seconds_by_step=tuple(
            float(value) for value in row.get("encoder_seconds_by_step", ())
        ),
        decision_flops=int(row.get("decision_flops", 0)),
        decision_flops_by_plan=tuple(
            int(value) for value in row.get("decision_flops_by_plan", ())
        ),
        decision_seconds=float(row.get("decision_seconds", 0.0)),
        decision_seconds_by_plan=tuple(
            float(value) for value in row.get("decision_seconds_by_plan", ())
        ),
    )


def _seed_confidence_interval(
    values: Sequence[float],
    *,
    n_resamples: int,
    confidence: float,
) -> dict[str, object] | None:
    if len(values) < 2:
        return None
    interval = cluster_bootstrap_ci(
        torch.tensor(values, dtype=torch.float64),
        torch.arange(len(values), dtype=torch.long),
        lambda sample: sample.mean(),
        n_resamples=n_resamples,
        confidence=confidence,
        seed=0,
    )
    return {
        "lower": float(interval[0]),
        "upper": float(interval[1]),
        "method": "percentile_seed_cluster_bootstrap",
        "cluster_count": len(values),
        "resamples": n_resamples,
        "confidence": confidence,
        "seed": 0,
    }


def summarize_tdmpc2_sweep_runs(
    runs: Sequence[Mapping[str, Any]],
    *,
    bootstrap_resamples: int,
    bootstrap_confidence: float,
) -> dict[str, object]:
    task_summary: dict[str, object] = {}
    all_episodes: list[EpisodeResult] = []
    all_clusters: list[str] = []
    metric_names = (
        "success_rate",
        "mean_steps",
        "mean_reward",
        "mean_planning_ms",
        "planning_calls",
        "mean_downshifts",
        "mean_trusted_steps",
        "mean_forward_passes",
        "mean_candidate_evaluations",
        "mean_predictor_flops",
        "predictor_flops_per_step",
        "mean_planner_flops",
        "planner_flops_per_step",
        "mean_simulator_steps",
        "simulator_steps_per_step",
        "mean_reset_encoder_flops",
        "mean_reset_encoder_seconds",
        "mean_encoder_flops",
        "encoder_flops_per_step",
        "mean_encoder_seconds",
        "encoder_seconds_per_step",
        "mean_decision_flops",
        "decision_flops_per_step",
        "mean_decision_ms",
        "decision_seconds_per_step",
    )
    for task in sorted({str(run["task"]) for run in runs}):
        selected = [run for run in runs if str(run["task"]) == task]
        metrics: dict[str, object] = {"seed_count": len(selected)}
        for metric in (*metric_names, "evaluation_wall_seconds"):
            values = [
                float(
                    run[metric]
                    if metric == "evaluation_wall_seconds"
                    else run["summary"][metric]
                )
                for run in selected
            ]
            average = sum(values) / len(values)
            variance = sum((value - average) ** 2 for value in values) / len(values)
            metrics[metric] = {
                "mean": average,
                "std": math.sqrt(variance),
                "measured_seed_count": len(values),
                "confidence_interval": _seed_confidence_interval(
                    values,
                    n_resamples=bootstrap_resamples,
                    confidence=bootstrap_confidence,
                ),
            }
        episodes: list[EpisodeResult] = []
        clusters: list[str] = []
        for run in selected:
            for row in run["report"]["results"]:
                episodes.append(_episode_from_row(row))
                clusters.append(str(run["cluster_id"]))
                all_episodes.append(episodes[-1])
                all_clusters.append(str(run["cluster_id"]))
        metrics["pooled_episode_confidence_intervals"] = (
            clustered_episode_confidence_intervals(
                episodes,
                clusters,
                n_resamples=bootstrap_resamples,
                confidence=bootstrap_confidence,
                seed=0,
            )
            if episodes
            else {
                "available": False,
                "reason": "no episode results are available",
                "metrics": {},
            }
        )
        task_summary[task] = metrics
    overall = (
        clustered_episode_confidence_intervals(
            all_episodes,
            all_clusters,
            n_resamples=bootstrap_resamples,
            confidence=bootstrap_confidence,
            seed=0,
        )
        if all_episodes
        else {
            "available": False,
            "reason": "no episode results are available",
            "metrics": {},
        }
    )
    overall["method"] = "percentile_task_cluster_bootstrap_across_tasks_and_seeds"
    return {
        "tasks": task_summary,
        "overall_pooled_episode_confidence_intervals": overall,
    }


def _sweep_episode_indices(
    assignments: Sequence[TDMPC2SweepAssignment],
    assignment: TDMPC2SweepAssignment,
    episodes: int,
) -> tuple[int, ...]:
    task_order = tuple(
        dict.fromkeys(
            candidate.task
            for candidate in assignments
            if candidate.seed == assignment.seed
        )
    )
    position = task_order.index(assignment.task)
    return tuple(position + index * len(task_order) for index in range(episodes))


def _validate_existing_report(
    report: Mapping[str, Any],
    *,
    signature: Mapping[str, Any],
    assignments: Sequence[TDMPC2SweepAssignment],
) -> list[dict[str, Any]]:
    if report.get("format_version") == 1:
        raise ValueError(
            "legacy TD-MPC2 sweeps use local task episode indices and must be "
            "re-evaluated with the global task-cycle schedule"
        )
    if report.get("format_version") != TDMPC2_SWEEP_FORMAT_VERSION:
        raise ValueError("existing TD-MPC2 sweep has an unsupported format")
    expected_fields = {
        "baseline_id": "tdmpc2",
        "method_family": "external_baseline",
        "comparison_role": "strong_baseline",
        "paired_sweep_supported": False,
        "paired_comparison_eligible": False,
        "compute_matching_status": "not_implemented_for_cross_representation_baseline",
        "scientific_status": "engineering_evaluation_not_promoted",
    }
    for field, expected in expected_fields.items():
        if report.get(field) != expected:
            raise ValueError(f"existing TD-MPC2 sweep has invalid {field}")
    if report.get("signature") != dict(signature):
        raise ValueError(
            "existing TD-MPC2 sweep signature does not match the requested run"
        )
    runs = report.get("runs")
    if not isinstance(runs, list) or any(not isinstance(run, dict) for run in runs):
        raise ValueError("existing TD-MPC2 sweep runs are malformed")
    expected = {assignment.key: assignment for assignment in assignments}
    completed: set[str] = set()
    for run in runs:
        key = run.get("key")
        if key not in expected or key in completed:
            raise ValueError(
                "existing TD-MPC2 sweep contains unknown or duplicate runs"
            )
        assignment = expected[key]
        if run.get("checkpoint_identity") != assignment.checkpoint_identity:
            raise ValueError(f"resumed run checkpoint identity does not match {key}")
        if run.get("checkpoint_protocol") != assignment.checkpoint_protocol:
            raise ValueError(f"resumed run checkpoint protocol does not match {key}")
        for field in ("benchmark", "task", "cluster_id", "seed"):
            if run.get(field) != getattr(assignment, field):
                raise ValueError(f"resumed run {field} does not match {key}")
        nested_report = run.get("report")
        if not isinstance(nested_report, dict):
            raise TypeError(f"resumed run {key} report must be an object")
        if not isinstance(nested_report.get("results"), list):
            raise TypeError(f"resumed run {key} episode results must be a list")
        if not nested_report["results"]:
            raise ValueError(f"resumed run {key} has no episode results")
        expected_indices = _sweep_episode_indices(
            assignments, assignment, int(signature["episodes"])
        )
        actual_indices = [row.get("episode") for row in nested_report["results"]]
        actual_reset_seeds = [row.get("reset_seed") for row in nested_report["results"]]
        if actual_indices != list(expected_indices) or actual_reset_seeds != [
            assignment.seed + index for index in expected_indices
        ]:
            raise ValueError(
                f"resumed run {key} does not match the global task episode schedule"
            )
        if (
            nested_report.get("scientific_status")
            != "engineering_evaluation_not_promoted"
        ):
            raise ValueError(f"resumed run {key} has invalid scientific status")
        if run.get("scientific_status") != "engineering_evaluation_not_promoted":
            raise ValueError(
                "resumed TD-MPC2 runs must remain engineering-only evidence"
            )
        if signature.get("goal_artifact") is not None:
            if nested_report.get("goal_artifact_format_version") != 2:
                raise ValueError(f"resumed run {key} lacks goal artifact provenance")
            if nested_report.get("goal_artifact_identity") != signature["goal_artifact"]:
                raise ValueError(f"resumed run {key} goal artifact identity mismatch")
            if (
                nested_report.get("goal_target_protocol")
                != "cached_goal_positions_applied_to_simulator"
                or any(
                    row.get("goal_target_verified") is not True
                    for row in nested_report["results"]
                )
            ):
                raise ValueError(f"resumed run {key} lacks verified simulator goals")
        completed.add(key)
    return runs


def run_tdmpc2_sweep(args: Any) -> dict[str, object]:
    benchmark = args.benchmark
    if args.max_steps is None:
        args.max_steps = 100 if benchmark == "metaworld" else 50
    if args.episodes < 1 or args.max_steps < 1:
        raise ValueError("episodes and max-steps must be positive")
    if (
        isinstance(args.bootstrap_resamples, bool)
        or not isinstance(args.bootstrap_resamples, int)
        or args.bootstrap_resamples < 1
    ):
        raise ValueError("bootstrap-resamples must be a positive integer")
    if (
        not math.isfinite(args.bootstrap_confidence)
        or not 0.0 < args.bootstrap_confidence < 1.0
    ):
        raise ValueError("bootstrap-confidence must be strictly between zero and one")
    assignments = resolve_tdmpc2_sweep_assignments(
        args.checkpoint_map,
        benchmark=benchmark,
        env_name=getattr(args, "env", None),
        tasks=getattr(args, "tasks", ()),
        task_ids=getattr(args, "task_ids", ()),
        seeds=args.seeds,
    )
    output_path = Path(args.output)
    protected_paths = {Path(args.checkpoint_map).resolve()} | {
        Path(assignment.checkpoint).resolve() for assignment in assignments
    }
    goal_positions = None
    goal_artifact_identity = None
    goal_artifact_path = getattr(args, "goal_artifact", None)
    if goal_artifact_path is not None:
        if benchmark != "metaworld":
            raise ValueError("goal-artifact is supported only for Meta-World sweeps")
        goal_positions, goal_artifact_identity = load_tdmpc2_goal_positions(
            goal_artifact_path
        )
        missing = [
            assignment.task
            for assignment in assignments
            if assignment.task not in goal_positions
        ]
        if missing:
            raise ValueError(
                "missing goal positions for tasks: " + ", ".join(sorted(set(missing)))
            )
        protected_paths.add(Path(goal_artifact_path).resolve())
    if output_path.resolve() in protected_paths:
        raise ValueError(
            "sweep output must not overwrite its checkpoint map, checkpoints, or goal artifact"
        )
    signature = {
        "benchmark": benchmark,
        "checkpoint_map": _artifact_identity(
            args.checkpoint_map, kind="tdmpc2_checkpoint_map"
        ),
        "upstream_root": str(Path(args.upstream_root).resolve()),
        "upstream_revision": OFFICIAL_TDMPC2_REVISION,
        "checkpoint_assignments": {
            assignment.key: assignment.checkpoint_identity for assignment in assignments
        },
        "env": getattr(args, "env", None),
        "tasks": list(getattr(args, "tasks", ())),
        "task_ids": list(getattr(args, "task_ids", ())),
        "seeds": list(_normalize_seeds(args.seeds)),
        "episodes": args.episodes,
        "max_steps": args.max_steps,
        "goal_conditioning": (
            args.goal_conditioning if benchmark == "ogbench" else "none"
        ),
        "goal_artifact": goal_artifact_identity,
        "stop_on_success": args.stop_on_success,
        "measure_flops": args.measure_flops,
        "bootstrap_resamples": args.bootstrap_resamples,
        "bootstrap_confidence": args.bootstrap_confidence,
    }
    if output_path.is_file():
        if not args.resume:
            raise ValueError(
                "output already exists; pass --resume to continue this sweep"
            )
        report = json.loads(output_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            raise ValueError("existing TD-MPC2 sweep must be a JSON object")
        runs = _validate_existing_report(
            report, signature=signature, assignments=assignments
        )
    else:
        report = {
            "format_version": TDMPC2_SWEEP_FORMAT_VERSION,
            "signature": signature,
            "runs": [],
            "baseline_id": "tdmpc2",
            "method_family": "external_baseline",
            "comparison_role": "strong_baseline",
            "paired_sweep_supported": False,
            "paired_comparison_eligible": False,
            "compute_matching_status": "not_implemented_for_cross_representation_baseline",
            "scientific_status": "engineering_evaluation_not_promoted",
        }
        runs = report["runs"]
    completed = {str(run["key"]) for run in runs}
    for assignment in assignments:
        if assignment.key in completed:
            continue
        started = time.perf_counter()
        episode_indices = _sweep_episode_indices(
            assignments, assignment, args.episodes
        )
        agent, runtime = load_tdmpc2_agent(assignment.checkpoint, args.upstream_root)
        runtime["checkpoint"] = assignment.checkpoint
        runtime["checkpoint_identity"] = assignment.checkpoint_identity
        load_seconds = time.perf_counter() - started
        try:
            if benchmark == "ogbench":
                evaluation = evaluate_tdmpc2_ogbench(
                    agent,
                    args.env,
                    provenance=runtime["checkpoint_provenance"],
                    goal_conditioning=args.goal_conditioning,
                    episodes=args.episodes,
                    max_steps=args.max_steps,
                    seed=assignment.seed,
                    episode_indices=episode_indices,
                    task_ids=[int(assignment.task)],
                    stop_on_success=args.stop_on_success,
                    measure_flops=args.measure_flops,
                    bootstrap_resamples=args.bootstrap_resamples,
                    bootstrap_confidence=args.bootstrap_confidence,
                )
            else:
                evaluation = evaluate_tdmpc2_metaworld(
                    agent,
                    [assignment.task],
                    provenance=runtime["checkpoint_provenance"],
                    episodes=args.episodes,
                    max_steps=args.max_steps,
                    seed=assignment.seed,
                    episode_indices=episode_indices,
                    stop_on_success=args.stop_on_success,
                    measure_flops=args.measure_flops,
                    bootstrap_resamples=args.bootstrap_resamples,
                    bootstrap_confidence=args.bootstrap_confidence,
                    goal_positions=(
                        {assignment.task: goal_positions[assignment.task]}
                        if goal_positions is not None
                        else None
                    ),
                )
        finally:
            del agent
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        evaluation["runtime"] = runtime
        evaluation["goal_artifact_format_version"] = (
            2 if goal_artifact_identity is not None else None
        )
        evaluation["goal_artifact_identity"] = goal_artifact_identity
        total_steps = sum(int(row["steps"]) for row in evaluation["results"])
        total_flops = sum(int(row["predictor_flops"]) for row in evaluation["results"])
        runs.append(
            {
                "key": assignment.key,
                "benchmark": benchmark,
                "task": assignment.task,
                "cluster_id": assignment.cluster_id,
                "seed": assignment.seed,
                "checkpoint": assignment.checkpoint,
                "checkpoint_identity": assignment.checkpoint_identity,
                "checkpoint_protocol": assignment.checkpoint_protocol,
                "model_load_seconds": load_seconds,
                "evaluation_wall_seconds": time.perf_counter() - started - load_seconds,
                "total_flops": total_flops if args.measure_flops else None,
                "flops_per_episode": (
                    total_flops / args.episodes if args.measure_flops else None
                ),
                "flops_per_step": (
                    total_flops / total_steps
                    if args.measure_flops and total_steps
                    else None
                ),
                "summary": evaluation["summary"],
                "report": evaluation,
                "scientific_status": "engineering_evaluation_not_promoted",
            }
        )
        report["summary"] = summarize_tdmpc2_sweep_runs(
            runs,
            bootstrap_resamples=args.bootstrap_resamples,
            bootstrap_confidence=args.bootstrap_confidence,
        )
        _write_json_report(report, output_path)
    if len(runs) != len(assignments):
        raise ValueError("TD-MPC2 sweep is incomplete")
    report["summary"] = summarize_tdmpc2_sweep_runs(
        runs,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_confidence=args.bootstrap_confidence,
    )
    _write_json_report(report, output_path)
    return report
