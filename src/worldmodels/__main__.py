from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .baselines import (
    OFFICIAL_TDMPC2_REVISION,
    evaluate_tdmpc2_metaworld,
    evaluate_tdmpc2_ogbench,
    import_tdmpc2_checkpoint,
    load_tdmpc2_agent,
    load_tdmpc2_goal_positions,
    run_tdmpc2_sweep,
)
from .cache import load_cache_manifest
from .calibration import cluster_bootstrap_ci
from .checkpoint import load_checkpoint, save_checkpoint
from .config import DataConfig, ModelConfig, PlannerConfig, TrainingConfig, set_seed
from .data import (
    LatentTrajectoryDataset,
    ShardedLatentDataset,
    synthetic_trajectories,
)
from .diagnostics import evaluate_latent_batches, evaluate_uncertainty_regimes
from .evaluation import (
    EpisodeResult,
    clustered_episode_confidence_intervals,
    evaluate_episode,
    summarize_episodes,
)
from .model import JumpPredictor
from .planner import AdaptiveCEMPlanner
from .synthetic import SyntheticEnvironmentConfig, SyntheticLatentEnvironment
from .training import train_steps
from .uncertainty import ManifoldIndex, fit_manifold_index_from_cache


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    return device


def run_smoke(args: argparse.Namespace) -> dict[str, object]:
    if args.steps < 1 or args.episodes < 1 or args.episode_steps < 1:
        raise ValueError("steps, episodes, and episode-steps must be positive")
    set_seed(args.seed)
    device = torch.device(args.device)
    model_config = ModelConfig(
        latent_tokens=4,
        latent_dim=8,
        action_dim=3,
        max_horizon=8,
        model_dim=32,
        action_heads=4,
        action_layers=1,
        predictor_layers=1,
    )
    data_config = DataConfig(horizons=(1, 2, 4, 8), max_horizon=8)
    training_config = TrainingConfig(batch_size=16, variance_warmup_steps=5)
    planner_config = PlannerConfig(
        candidates=64,
        iterations=3,
        elites=8,
        stop_threshold=1.25,
        uncertainty_penalty=0.05,
    )

    train_trajectories = synthetic_trajectories(
        num_trajectories=32,
        trajectory_length=40,
        latent_tokens=model_config.latent_tokens,
        latent_dim=model_config.latent_dim,
        action_dim=model_config.action_dim,
        seed=args.seed,
    )
    validation_trajectories = synthetic_trajectories(
        num_trajectories=8,
        trajectory_length=40,
        latent_tokens=model_config.latent_tokens,
        latent_dim=model_config.latent_dim,
        action_dim=model_config.action_dim,
        seed=args.seed + 1000,
    )
    train_dataset = LatentTrajectoryDataset(
        train_trajectories,
        data_config,
        seed=args.seed,
    )
    validation_dataset = LatentTrajectoryDataset(
        validation_trajectories,
        data_config,
        seed=args.seed + 1000,
    )
    loader = DataLoader(train_dataset, batch_size=training_config.batch_size, shuffle=True)
    model = JumpPredictor(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
    )
    metrics = train_steps(
        model,
        loader,
        optimizer,
        training_config,
        device,
        num_steps=args.steps,
    )

    reference_latents = torch.stack(
        [trajectory.latents for trajectory in validation_trajectories]
    ).reshape(-1, model_config.latent_tokens, model_config.latent_dim).to(device)
    manifold_index = ManifoldIndex(max_reference_states=256).fit(reference_latents)
    planner = AdaptiveCEMPlanner(
        model,
        action_dim=model_config.action_dim,
        max_horizon=model_config.max_horizon,
        config=planner_config,
        manifold_index=manifold_index,
    )
    example = validation_dataset[0]
    generator = torch.Generator(device=device).manual_seed(args.seed + 2000)
    result = planner.plan(
        example["z_t"].to(device),
        example["goal_z"].to(device),
        generator=generator,
    )

    environment = SyntheticLatentEnvironment(
        SyntheticEnvironmentConfig(
            latent_tokens=model_config.latent_tokens,
            latent_dim=model_config.latent_dim,
            action_dim=model_config.action_dim,
            seed=args.seed + 3000,
        )
    )
    episode_results = []
    for episode_index in range(args.episodes):
        initial_latent, goal_latent = environment.reset(
            seed=args.seed + 3000 + episode_index
        )
        episode_results.append(
            evaluate_episode(
                planner,
                initial_latent.to(device),
                goal_latent.to(device),
                environment.step,
                max_steps=args.episode_steps,
                generator=generator,
            )
        )
    evaluation = summarize_episodes(episode_results)

    if args.output:
        save_checkpoint(
            args.output,
            model,
            optimizer,
            metadata={
                "model_config": model_config.__dict__,
                "smoke_metrics": metrics,
            },
        )

    return {
        "device": str(device),
        "parameters": model.count_parameters(),
        "train_steps": args.steps,
        "metrics": metrics,
        "plan": {
            "schedule": result.schedule,
            "downshifted": result.downshifted,
            "trusted_steps": result.trusted_steps,
            "trusted_control_steps": result.trusted_control_steps,
            "cumulative_uncertainty": result.cumulative_uncertainty,
            "uncertainty_trace": result.uncertainty_trace,
            "score": float(result.score),
            "executed_actions": result.actions.shape[0],
            "forward_passes": result.forward_passes,
            "candidate_evaluations": result.candidate_evaluations,
        },
        "evaluation": evaluation,
        "checkpoint": args.output,
    }


def run_train_pooler(args: argparse.Namespace) -> dict[str, object]:
    from .benchmarks.ogbench import load_ogbench_memmap_dataset
    from .encoder import CrossAttentionPooler
    from .representation import train_action_supervised_pooler
    from .vjepa import load_vjepa2_1_backbone

    if args.steps < 1 or args.batch_size < 1:
        raise ValueError("steps and batch-size must be positive")
    if args.max_trajectories is not None and args.max_trajectories < 1:
        raise ValueError("max-trajectories must be positive")
    if getattr(args, "skip_trajectories", 0) < 0:
        raise ValueError("skip-trajectories must be nonnegative")
    if not 0.0 <= args.calibration_fraction <= 1.0:
        raise ValueError("calibration-fraction must be in [0, 1]")
    random_output = Path(args.random_output)
    supervised_output = Path(args.output)
    if random_output.resolve() == supervised_output.resolve():
        raise ValueError("random and supervised pooler outputs must be different")
    dtype_name = args.encoder_dtype.removeprefix("torch.")
    encoder_dtypes = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype_name not in encoder_dtypes:
        raise ValueError("encoder-dtype must be float16, bfloat16, or float32")
    encoder_dtype = encoder_dtypes[dtype_name]
    set_seed(args.seed)
    device = _resolve_device(args.device)
    dataset_root = Path(args.dataset_dir) / args.env
    dataset = load_ogbench_memmap_dataset(dataset_root)
    backbone = load_vjepa2_1_backbone(
        args.vjepa_model,
        checkpoint=args.encoder_checkpoint,
        repo_or_dir=args.vjepa_repo,
        device=device,
        dtype=encoder_dtype,
    )
    pooler = CrossAttentionPooler(
        latent_tokens=args.latent_tokens,
        model_dim=args.latent_dim,
        heads=args.pooler_heads,
        layers=args.pooler_layers,
        input_dim=backbone.embed_dim,
    ).to(device=device, dtype=encoder_dtype)
    pooler_metadata = {
        "latent_tokens": args.latent_tokens,
        "latent_dim": args.latent_dim,
        "pooler_heads": args.pooler_heads,
        "pooler_layers": args.pooler_layers,
        "input_dim": backbone.embed_dim,
        "dtype": str(encoder_dtype),
        "initialization": "random",
        "seed": args.seed,
    }
    save_checkpoint(random_output, pooler, metadata=pooler_metadata)
    metrics = train_action_supervised_pooler(
        backbone,
        pooler,
        dataset,
        trajectory_id_prefix=f"{args.env}-train",
        calibration_fraction=args.calibration_fraction,
        split_seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        grad_clip=args.grad_clip,
        seed=args.seed,
        device=device,
        max_trajectories=args.max_trajectories,
        skip_trajectories=args.skip_trajectories,
        inverse_pair_weight=getattr(args, "inverse_pair_weight", 0.25),
        inverse_delta_weight=getattr(args, "inverse_delta_weight", 1.0),
        forward_weight=getattr(args, "forward_weight", 0.5),
        variance_weight=getattr(args, "pooler_variance_weight", 4.0),
        covariance_weight=getattr(args, "pooler_covariance_weight", 8.0),
    )
    supervised_metadata = {
        **pooler_metadata,
        "initialization": "action_supervised",
        "random_pooler_checkpoint": str(random_output.resolve()),
        "random_pooler_identity": _sweep_artifact_identity(random_output),
        "encoder_checkpoint": str(Path(args.encoder_checkpoint).resolve()),
        "encoder_checkpoint_identity": _sweep_artifact_identity(args.encoder_checkpoint),
        "dataset_metadata": str((dataset_root / "dataset.json").resolve()),
        "dataset_identity": _sweep_artifact_identity(dataset_root / "dataset.json"),
        "env": args.env,
        "max_trajectories": args.max_trajectories,
        "skip_trajectories": getattr(args, "skip_trajectories", 0),
        "training": metrics,
    }
    save_checkpoint(supervised_output, pooler, metadata=supervised_metadata)
    report = {
        "device": str(device),
        "env": args.env,
        "random_pooler": str(random_output.resolve()),
        "random_pooler_identity": _sweep_artifact_identity(random_output),
        "supervised_pooler": str(supervised_output.resolve()),
        "supervised_pooler_identity": _sweep_artifact_identity(supervised_output),
        "encoder_checkpoint_identity": _sweep_artifact_identity(args.encoder_checkpoint),
        "dataset_identity": _sweep_artifact_identity(dataset_root / "dataset.json"),
        "metrics": metrics,
    }
    _write_json_report(report, args.report)
    return report


def run_representation_diagnostics(args: argparse.Namespace) -> dict[str, object]:
    from .representation import evaluate_representation_cache

    if args.projection_dim < 1 or args.max_train_transitions < 1:
        raise ValueError("projection-dim and max-train-transitions must be positive")
    if args.max_eval_transitions < 1 or args.ranking_batch_size < 2:
        raise ValueError("max-eval-transitions must be positive and ranking-batch-size at least two")
    if args.ridge <= 0.0:
        raise ValueError("ridge must be positive")
    if not 0.0 <= args.calibration_fraction < 1.0:
        raise ValueError("calibration-fraction must be in [0, 1)")
    if any(value <= 0.0 for value in args.ridge_grid):
        raise ValueError("ridge-grid values must be positive")
    device = _resolve_device(args.device)
    report = evaluate_representation_cache(
        args.cache,
        split=args.split,
        train_cache=args.train_cache,
        seed=args.seed,
        projection_dim=args.projection_dim,
        ridge=args.ridge,
        ridge_grid=args.ridge_grid,
        calibration_fraction=args.calibration_fraction,
        max_train_transitions=args.max_train_transitions,
        max_eval_transitions=args.max_eval_transitions,
        ranking_batch_size=args.ranking_batch_size,
        device=device,
    )
    report["cache_identity"] = _sweep_artifact_identity(args.cache)
    report["train_cache_identity"] = _sweep_artifact_identity(args.train_cache or args.cache)
    _write_json_report(report, args.output)
    return report


def run_representation_ceiling(args: argparse.Namespace) -> dict[str, object]:
    from .benchmarks.ogbench import load_ogbench_memmap_dataset
    from .representation import evaluate_backbone_ceiling
    from .vjepa import load_vjepa2_1_backbone

    if args.max_trajectories < 2 or args.trajectory_limit < 2:
        raise ValueError("ceiling probe requires at least two episodes per split")
    if args.skip_trajectories < 0:
        raise ValueError("skip-trajectories must be nonnegative")
    if args.batch_size < 1 or not args.seeds:
        raise ValueError("batch-size and seeds must be positive")
    dtype_name = args.encoder_dtype.removeprefix("torch.")
    encoder_dtypes = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype_name not in encoder_dtypes:
        raise ValueError("encoder-dtype must be float16, bfloat16, or float32")
    set_seed(args.seeds[0])
    device = _resolve_device(args.device)
    dataset_root = Path(args.dataset_dir) / args.env
    train_dataset = load_ogbench_memmap_dataset(dataset_root)
    validation_dataset = load_ogbench_memmap_dataset(
        Path(args.dataset_dir) / f"{args.env}-val"
    )
    backbone = load_vjepa2_1_backbone(
        args.vjepa_model,
        checkpoint=args.encoder_checkpoint,
        repo_or_dir=args.vjepa_repo,
        device=device,
        dtype=encoder_dtypes[dtype_name],
    )
    report = evaluate_backbone_ceiling(
        backbone,
        train_dataset,
        validation_dataset,
        trajectory_id_prefix=f"{args.env}-train",
        calibration_fraction=args.calibration_fraction,
        split_seed=args.seed,
        seeds=args.seeds,
        max_trajectories=args.max_trajectories,
        skip_trajectories=args.skip_trajectories,
        trajectory_limit=args.trajectory_limit,
        batch_size=args.batch_size,
        ridge_grid=args.ridge_grid,
        device=device,
    )
    report["env"] = args.env
    report["encoder_checkpoint_identity"] = _sweep_artifact_identity(
        args.encoder_checkpoint
    )
    report["dataset_identity"] = _sweep_artifact_identity(
        dataset_root / "dataset.json"
    )
    _write_json_report(report, args.output)
    return report


def run_train(args: argparse.Namespace) -> dict[str, object]:
    if args.steps < 1 or args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("steps and batch-size must be positive; num-workers nonnegative")
    if not args.horizons or min(args.horizons) < 1:
        raise ValueError("horizons must contain positive integers")
    if not 0.0 < args.beta_nll <= 1.0:
        raise ValueError("beta-nll must be in (0, 1]")
    if not math.isfinite(args.min_log_var) or not math.isfinite(args.max_log_var):
        raise ValueError("log-variance bounds must be finite")
    if args.min_log_var >= args.max_log_var:
        raise ValueError("min-log-var must be smaller than max-log-var")
    if args.ensemble_size < 1:
        raise ValueError("ensemble-size must be positive")
    if args.deterministic and args.ensemble_size > 1:
        raise ValueError("deterministic and ensemble predictors are mutually exclusive")
    auxiliary_weights = (
        args.cosine_weight,
        args.inverse_dynamics_weight,
        args.manifold_weight,
        getattr(args, "action_contrast_weight", 0.0),
    )
    if not all(math.isfinite(weight) for weight in auxiliary_weights) or min(
        auxiliary_weights
    ) < 0:
        raise ValueError("auxiliary loss weights must be finite and non-negative")
    action_contrast_margin = getattr(args, "action_contrast_margin", 0.1)
    if not math.isfinite(action_contrast_margin) or action_contrast_margin < 0:
        raise ValueError("action-contrast-margin must be finite and non-negative")
    if args.split != "train":
        raise ValueError("predictor fitting may only use the train split")
    horizons = tuple(sorted(set(args.horizons)))
    max_horizon = horizons[-1]
    cache_path = Path(args.cache)
    manifest = load_cache_manifest(cache_path)
    set_seed(args.seed)
    device = _resolve_device(args.device)

    model_config = ModelConfig(
        latent_tokens=manifest.latent_tokens,
        latent_dim=manifest.latent_dim,
        action_dim=manifest.action_dim,
        max_horizon=max_horizon,
        model_dim=args.model_dim,
        action_heads=args.action_heads,
        action_layers=args.action_layers,
        predictor_layers=args.predictor_layers,
        dropout=args.dropout,
        min_log_var=args.min_log_var,
        max_log_var=args.max_log_var,
        beta_nll=args.beta_nll,
        cosine_weight=args.cosine_weight,
        inverse_dynamics_weight=args.inverse_dynamics_weight,
        manifold_weight=args.manifold_weight,
        action_contrast_weight=getattr(args, "action_contrast_weight", 0.0),
        action_contrast_margin=action_contrast_margin,
        deterministic=args.deterministic,
        ensemble_size=args.ensemble_size,
    )
    data_config = DataConfig(horizons=horizons, max_horizon=max_horizon)
    training_config = TrainingConfig(
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        variance_warmup_steps=args.variance_warmup_steps,
        grad_clip=args.grad_clip,
    )
    dataset = ShardedLatentDataset(
        cache_path,
        data_config,
        seed=args.seed,
        shuffle=True,
        split=args.split,
    )
    loader = DataLoader(
        dataset,
        batch_size=training_config.batch_size,
        num_workers=args.num_workers,
    )
    model = JumpPredictor(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
    )
    metrics = train_steps(
        model,
        loader,
        optimizer,
        training_config,
        device,
        num_steps=args.steps,
        action_contrast_seed=args.seed + 17,
    )
    if args.deterministic:
        loss_protocol = "deterministic_mse"
    elif args.ensemble_size > 1:
        loss_protocol = "ensemble_beta_weighted_gaussian_nll"
    else:
        loss_protocol = "beta_weighted_gaussian_nll"
    if model_config.action_contrast_weight > 0 and not model_config.deterministic:
        loss_protocol += "+action_contrastive_margin"
    metadata = {
        "seed": args.seed,
        "device": str(device),
        "train_steps": args.steps,
        "cache_path": str(cache_path.resolve()),
        "cache_identity": _sweep_artifact_identity(cache_path),
        "cache_manifest": asdict(manifest),
        "split": args.split,
        "split_trajectory_counts": {
            name: manifest.splits.count(name)
            for name in ("train", "calibration", "test")
        },
        "loss_protocol": loss_protocol,
        "model_config": asdict(model_config),
        "data_config": asdict(data_config),
        "training_config": asdict(training_config),
        "num_workers": args.num_workers,
        "torch_version": str(torch.__version__),
        "metrics": metrics,
    }
    save_checkpoint(args.output, model, optimizer, metadata=metadata)
    return {
        "device": str(device),
        "parameters": model.count_parameters(),
        "train_steps": args.steps,
        "horizons": horizons,
        "cache_trajectories": manifest.num_trajectories,
        "cache_shards": manifest.num_shards,
        "metrics": metrics,
        "checkpoint": args.output,
        "checkpoint_identity": _sweep_artifact_identity(args.output),
        "split": args.split,
        "split_trajectory_counts": {
            name: manifest.splits.count(name)
            for name in ("train", "calibration", "test")
        },
    }


def run_import_tdmpc2_checkpoint(args: argparse.Namespace) -> dict[str, object]:
    metadata = import_tdmpc2_checkpoint(
        args.source_checkpoint,
        args.source_config,
        args.output,
        source_revision=args.source_revision,
        metadata={"import_command": "import-tdmpc2-checkpoint"},
    )
    report: dict[str, object] = {
        "baseline_id": "tdmpc2",
        "method_kind": "external_baseline",
        "comparison_role": "strong_baseline",
        "is_adaptive_planner_ablation": False,
        "checkpoint": str(Path(args.output).resolve()),
        "checkpoint_identity": _sweep_artifact_identity(args.output),
        "provenance": metadata,
        "scientific_status": "checkpoint_import_only_not_a_benchmark_result",
    }
    _write_json_report(report, args.report)
    return report


def _load_tdmpc2_runtime(args: argparse.Namespace) -> tuple[Any, dict[str, Any]]:
    agent, runtime = load_tdmpc2_agent(args.checkpoint, args.upstream_root)
    runtime["checkpoint"] = str(Path(args.checkpoint).resolve())
    runtime["checkpoint_identity"] = _sweep_artifact_identity(args.checkpoint)
    return agent, runtime


def _release_tdmpc2_runtime(agent: Any) -> None:
    del agent
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_eval_tdmpc2_ogbench(args: argparse.Namespace) -> dict[str, object]:
    if args.episodes < 1 or args.max_steps < 1:
        raise ValueError("episodes and max-steps must be positive")
    agent, runtime = _load_tdmpc2_runtime(args)
    try:
        report = evaluate_tdmpc2_ogbench(
            agent,
            args.env,
            provenance=runtime["checkpoint_provenance"],
            goal_conditioning=args.goal_conditioning,
            episodes=args.episodes,
            max_steps=args.max_steps,
            seed=args.seed,
            task_ids=args.task_ids,
            measure_flops=args.measure_flops,
            bootstrap_resamples=args.bootstrap_resamples,
            bootstrap_confidence=args.bootstrap_confidence,
        )
    finally:
        _release_tdmpc2_runtime(agent)
    report["runtime"] = runtime
    report["baseline_source_url"] = "https://github.com/nicklashansen/tdmpc2"
    report["paired_sweep_supported"] = False
    _write_json_report(report, args.output)
    return report


def _load_tdmpc2_goal_positions(
    path: str | Path | None, tasks: Sequence[str]
) -> tuple[dict[str, Any] | None, dict[str, object] | None]:
    if path is None:
        return None, None
    loaded_positions, identity = load_tdmpc2_goal_positions(path)
    missing = [task for task in tasks if task not in loaded_positions]
    if missing:
        raise ValueError("missing goal positions for tasks: " + ", ".join(missing))
    return {task: loaded_positions[task] for task in tasks}, identity


def run_eval_tdmpc2_metaworld(args: argparse.Namespace) -> dict[str, object]:
    if len(args.tasks) != 1:
        raise ValueError("--tasks requires exactly one task for a single-task checkpoint")
    if args.episodes < 1 or args.max_steps < 1:
        raise ValueError("episodes and max-steps must be positive")
    goal_positions, goal_identity = _load_tdmpc2_goal_positions(
        getattr(args, "goal_artifact", None), args.tasks
    )
    goal_artifact_path = getattr(args, "goal_artifact", None)
    if (
        goal_artifact_path is not None
        and args.output is not None
        and Path(goal_artifact_path).resolve() == Path(args.output).resolve()
    ):
        raise ValueError("evaluation output must not overwrite the goal artifact")
    agent, runtime = _load_tdmpc2_runtime(args)
    try:
        report = evaluate_tdmpc2_metaworld(
            agent,
            args.tasks,
            provenance=runtime["checkpoint_provenance"],
            episodes=args.episodes,
            max_steps=args.max_steps,
            seed=args.seed,
            measure_flops=args.measure_flops,
            bootstrap_resamples=args.bootstrap_resamples,
            bootstrap_confidence=args.bootstrap_confidence,
            goal_positions=goal_positions,
        )
    finally:
        _release_tdmpc2_runtime(agent)
    report["runtime"] = runtime
    report["baseline_source_url"] = "https://github.com/nicklashansen/tdmpc2"
    report["paired_sweep_supported"] = False
    report["goal_artifact_format_version"] = 2 if goal_identity is not None else None
    report["goal_artifact_identity"] = goal_identity
    _write_json_report(report, args.output)
    return report


def _merge_comparison_runs(runs: list[Mapping[str, Any]]) -> dict[str, Any]:
    reports: list[Mapping[str, Any]] = []
    seeds: set[Any] = set()
    run_keys: set[Any] = set()
    episode_keys: set[tuple[Any, Any, Any]] = set()
    for run in runs:
        key = run.get("key")
        if key is not None:
            if key in run_keys:
                raise ValueError(f"comparison sweep contains duplicate run key {key!r}")
            run_keys.add(key)
        nested = run.get("report")
        if not isinstance(nested, dict) or not isinstance(nested.get("results"), list):
            raise TypeError("selected sweep run has no completed evaluation report")
        if not nested["results"]:
            raise ValueError("selected sweep run has no episode results")
        wrapper_seed = run.get("seed")
        nested_seed = nested.get("seed")
        if (
            wrapper_seed is not None
            and nested_seed is not None
            and wrapper_seed != nested_seed
        ):
            raise ValueError("selected sweep run has conflicting wrapper and report seeds")
        seed = wrapper_seed if wrapper_seed is not None else nested_seed
        if seed is None:
            raise ValueError("selected sweep run is missing its evaluation seed")
        seeds.add(seed)
        reports.append(nested)
    if len(seeds) != 1:
        raise ValueError("merged comparison runs must share exactly one evaluation seed")
    seed = next(iter(seeds))
    merged = dict(reports[0])
    identity_fields = (
        "benchmark",
        "env_name",
        "reset_identity_protocol",
        "environment_version_match",
    )
    merged_results: list[Any] = []
    for nested in reports:
        if nested.get("baseline_id") != "tdmpc2":
            raise ValueError("merged comparison runs must all be TD-MPC2 reports")
        for field in identity_fields:
            if field in merged and nested.get(field) != merged[field]:
                raise ValueError(
                    f"merged comparison runs disagree on {field}"
                )
        for row in nested["results"]:
            if not isinstance(row, Mapping):
                raise TypeError("comparison episode results must be objects")
            task = row.get("task_id") if row.get("task_id") is not None else row.get("task")
            episode = row.get("episode")
            reset_seed = row.get("reset_seed")
            if task is None or episode is None or reset_seed is None:
                raise ValueError("comparison episode is missing its identity")
            episode_key = (task, episode, reset_seed)
            if episode_key in episode_keys:
                raise ValueError("merged comparison reports contain duplicate episodes")
            episode_keys.add(episode_key)
            merged_results.append(row)
    merged["seed"] = seed
    merged["results"] = merged_results
    merged["episodes"] = len(merged_results)
    first_episode: dict[Any, int] = {}
    for row in merged_results:
        task = row.get("task_id") if row.get("task_id") is not None else row.get("task")
        episode = int(row["episode"])
        if task not in first_episode or episode < first_episode[task]:
            first_episode[task] = episode
    task_order = sorted(first_episode, key=first_episode.__getitem__)
    if all(row.get("task_id") is not None for row in merged_results):
        merged["task_ids"] = task_order
    else:
        merged["tasks"] = task_order
    return {"seed": seed, "report": merged}


def _load_comparison_report_snapshot(
    path: str | Path,
) -> tuple[Mapping[str, Any], dict[str, object]]:
    artifact = Path(path)
    before = artifact.stat()
    raw = artifact.read_bytes()
    after = artifact.stat()
    identity_fields = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    )
    after_fields = (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    )
    if identity_fields != after_fields:
        raise ValueError("comparison report changed while it was being read")
    payload = json.loads(raw)
    if not isinstance(payload, Mapping):
        raise TypeError("comparison report must be a JSON object")
    return payload, {
        "kind": "file",
        "path": str(artifact.resolve()),
        "size": len(raw),
        "mtime_ns": before.st_mtime_ns,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _select_comparison_report(
    payload: Mapping[str, Any],
    sweep_key: str | None,
    *,
    merge_runs: bool = False,
) -> dict[str, Any]:
    if isinstance(payload.get("results"), list):
        if sweep_key is not None:
            raise ValueError(
                "sweep key was supplied for a standalone comparison report"
            )
        return payload
    runs = payload.get("runs")
    if not isinstance(runs, list):
        raise TypeError(
            "comparison input must be a standalone report or a sweep report"
        )
    if sweep_key is None:
        eligible = [
            run
            for run in runs
            if isinstance(run, Mapping)
            and isinstance(run.get("report"), dict)
            and isinstance(run["report"].get("results"), list)
            and run["report"]["results"]
        ]
        if len(eligible) == 1:
            run = eligible[0]
        elif merge_runs and len(eligible) > 1:
            return _merge_comparison_runs(eligible)
        else:
            raise ValueError("sweep key is required unless exactly one run is complete")
    else:
        matches = []
        for run in runs:
            if not isinstance(run, Mapping):
                continue
            selectors = {run.get("key")}
            if run.get("preset") is not None and run.get("seed") is not None:
                preset = str(run["preset"])
                seed = int(run["seed"])
                selectors.update(
                    {
                        f"{preset}:{seed}",
                        f"{preset}/seed-{seed}",
                    }
                )
            if merge_runs and run.get("seed") is not None:
                selectors.add(f"seed-{run['seed']}")
            if sweep_key in selectors:
                matches.append(run)
        if not matches:
            raise ValueError(
                f"sweep key {sweep_key!r} did not identify any runs"
            )
        if len(matches) == 1:
            run = matches[0]
        elif merge_runs:
            return _merge_comparison_runs(matches)
        else:
            raise ValueError(
                f"sweep key {sweep_key!r} did not identify exactly one run"
            )
    nested = run.get("report")
    if not isinstance(nested, dict) or not isinstance(nested.get("results"), list):
        raise TypeError("selected sweep run has no completed evaluation report")
    return {"seed": run.get("seed"), "report": nested}


def run_audit_tdmpc2_comparison(args: argparse.Namespace) -> dict[str, object]:
    from .compute_matching import audit_cross_representation_reports

    output_path = Path(args.output).resolve()
    input_paths = (
        Path(args.learned_report).resolve(),
        Path(args.baseline_report).resolve(),
    )
    if output_path in input_paths:
        raise ValueError("audit output must not overwrite an input report")
    learned_payload, learned_identity = _load_comparison_report_snapshot(
        args.learned_report
    )
    baseline_payload, baseline_identity = _load_comparison_report_snapshot(
        args.baseline_report
    )
    learned = _select_comparison_report(
        learned_payload, args.learned_sweep_key
    )
    baseline = _select_comparison_report(
        baseline_payload, args.baseline_sweep_key, merge_runs=True
    )
    audit = audit_cross_representation_reports(
        learned,
        baseline,
        decision_flop_budget=getattr(args, "decision_flop_budget_per_plan", None),
        decision_flop_tolerance=getattr(args, "decision_flop_tolerance", 0.1),
        decision_wall_budget=getattr(
            args, "decision_wall_budget_seconds_per_plan", None
        ),
        decision_wall_tolerance=getattr(args, "decision_wall_tolerance", 0.1),
    )
    compute_requested = (
        getattr(args, "decision_flop_budget_per_plan", None) is not None
        or getattr(args, "decision_wall_budget_seconds_per_plan", None) is not None
    )
    report: dict[str, object] = {
        "baseline_id": "tdmpc2",
        "audit_type": "cross_representation_reset_goal_and_decision_cycle_compute",
        "learned_report": str(Path(args.learned_report).resolve()),
        "baseline_report": str(Path(args.baseline_report).resolve()),
        "learned_report_identity": learned_identity,
        "baseline_report_identity": baseline_identity,
        "learned_sweep_key": args.learned_sweep_key,
        "baseline_sweep_key": args.baseline_sweep_key,
        "reset_goal_audit": audit,
        "paired_sweep_supported": False,
        "scientific_status": (
            "eligible_compute_matched_comparison"
            if audit["scientific_comparison_eligible"]
            else (
                "compute_audit_failed_not_a_scientific_comparison"
                if compute_requested
                else "identity_audit_only_not_a_scientific_comparison"
            )
        ),
    }
    _write_json_report(report, args.output)
    if not audit["passed"]:
        raise ValueError(
            "cross-representation identity audit failed: "
            + "; ".join(audit["errors"][:5])
        )
    if compute_requested and not audit["compute_match_verified"]:
        raise ValueError(
            "cross-representation compute audit failed: "
            + "; ".join(audit["errors"][:5])
        )
    return report


def run_validate(args: argparse.Namespace) -> dict[str, object]:
    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("batch-size must be positive; num-workers nonnegative")
    if args.split not in ("train", "calibration", "test"):
        raise ValueError("split must be train, calibration, or test")
    if args.stop_threshold is not None and (
        not math.isfinite(args.stop_threshold) or args.stop_threshold < 0.0
    ):
        raise ValueError("stop-threshold must be finite and nonnegative")
    if args.ood_noise_std < 0.0 or getattr(args, "action_noise_std", 1.0) < 0.0:
        raise ValueError("noise standard deviations must be nonnegative")
    if args.stop_threshold is None and args.split != "calibration":
        raise ValueError("--stop-threshold is required outside the calibration split")
    set_seed(args.seed)
    device = _resolve_device(args.device)
    payload = load_checkpoint(args.checkpoint)
    metadata = payload.get("metadata", {})
    if "model_config" not in metadata or "data_config" not in metadata:
        raise ValueError("checkpoint metadata must include model_config and data_config")
    model_config = ModelConfig(**metadata["model_config"])
    data_config = DataConfig(**metadata["data_config"])
    if data_config.max_horizon != model_config.max_horizon:
        raise ValueError("checkpoint data and model max horizons do not match")
    if any(horizon > model_config.max_horizon for horizon in data_config.horizons):
        raise ValueError("checkpoint contains horizons above the model max horizon")
    manifest = load_cache_manifest(args.cache)
    if (
        manifest.latent_tokens != model_config.latent_tokens
        or manifest.latent_dim != model_config.latent_dim
        or manifest.action_dim != model_config.action_dim
    ):
        raise ValueError("validation cache dimensions do not match the checkpoint")

    model = JumpPredictor(model_config).to(device)
    load_checkpoint(args.checkpoint, model=model, device=device)
    manifold_index = None
    if args.reference_cache:
        reference_manifest = load_cache_manifest(args.reference_cache)
        if (
            reference_manifest.latent_tokens != model_config.latent_tokens
            or reference_manifest.latent_dim != model_config.latent_dim
        ):
            raise ValueError("reference cache latent dimensions do not match the checkpoint")
        manifold_index = fit_manifold_index_from_cache(
            args.reference_cache,
            max_reference_states=args.max_reference_states,
            chunk_size=args.reference_chunk_size,
            seed=args.seed,
            device=device,
            split="train",
        )
    dataset = ShardedLatentDataset(
        args.cache,
        data_config,
        seed=args.seed,
        shuffle=False,
        split=args.split,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    metrics = evaluate_latent_batches(
        model,
        loader,
        device,
        manifold_index=manifold_index,
        compare_iterated=args.compare_iterated,
        divergence_quantile=args.divergence_quantile,
        threshold_quantile=args.threshold_quantile,
        stop_threshold=args.stop_threshold,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_confidence=args.bootstrap_confidence,
        seed=args.seed,
    )
    if args.stop_threshold is None:
        metrics["stop_threshold_source"] = "calibration_split_fit"
    report: dict[str, object] = {
        **metrics,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_identity": _sweep_artifact_identity(args.checkpoint),
        "checkpoint_metadata": metadata,
        "cache_path": str(Path(args.cache).resolve()),
        "cache_identity": _sweep_artifact_identity(args.cache),
        "cache_manifest": asdict(manifest),
        "split": args.split,
        "split_trajectory_counts": {
            name: manifest.splits.count(name)
            for name in ("train", "calibration", "test")
        },
        "reference_cache": (
            str(Path(args.reference_cache).resolve()) if args.reference_cache else None
        ),
        "use_manifold": manifold_index is not None,
        "threshold_quantile": args.threshold_quantile,
        "divergence_quantile": args.divergence_quantile,
    }
    if getattr(args, "robustness", False):
        robustness_dataset = ShardedLatentDataset(
            args.cache,
            data_config,
            seed=args.seed,
            shuffle=False,
            split=args.split,
        )
        robustness_loader = DataLoader(
            robustness_dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        report["uncertainty_regimes"] = evaluate_uncertainty_regimes(
            model,
            robustness_loader,
            device,
            manifold_index=manifold_index,
            ood_noise_std=args.ood_noise_std,
            action_noise_std=getattr(args, "action_noise_std", 1.0),
            threshold_quantile=args.threshold_quantile,
            stop_threshold=args.stop_threshold,
            seed=args.seed,
        )
        if args.stop_threshold is None:
            report["uncertainty_regimes"]["stop_threshold_source"] = (
                "calibration_split_fit"
            )
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
        temporary_path.write_text(
            json.dumps(report, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        temporary_path.replace(output_path)
        report["output"] = str(output_path.resolve())
    return report


def run_prepare_ogbench(args: argparse.Namespace) -> dict[str, object]:
    from .benchmarks.ogbench import make_ogbench_env, prepare_ogbench_dataset

    set_seed(args.seed)
    report = prepare_ogbench_dataset(args.env, args.dataset_dir, args.memmap_dir)
    if args.check_env:
        env = make_ogbench_env(args.env)
        try:
            observation, info = env.reset(seed=args.seed)
            next_observation, reward, terminated, truncated, step_info = env.step(
                env.action_space.sample()
            )
            report["environment_check"] = {
                "observation_shape": list(torch.as_tensor(observation).shape),
                "next_observation_shape": list(torch.as_tensor(next_observation).shape),
                "action_shape": list(env.action_space.shape),
                "has_goal_observation": "goal" in info,
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "success": bool(step_info.get("success", False)),
            }
        finally:
            env.close()
    _write_json_report(report, args.output)
    return report


def run_cache_ogbench(args: argparse.Namespace) -> dict[str, object]:
    from .benchmarks.ogbench import (
        build_ogbench_latent_cache,
        load_ogbench_memmap_dataset,
        make_env_and_datasets,
    )
    from .encoder import CrossAttentionPooler, PatchLatentEncoder
    from .vjepa import load_vjepa2_1_backbone

    if args.batch_size < 1 or args.shard_size < 1:
        raise ValueError("batch-size and shard-size must be positive")
    if args.max_trajectories is not None and args.max_trajectories < 1:
        raise ValueError("max-trajectories must be positive")
    if getattr(args, "skip_trajectories", 0) < 0:
        raise ValueError("skip-trajectories must be nonnegative")
    if args.use_memmap_dataset and args.dataset_dir is None:
        raise ValueError("--dataset-dir is required with --use-memmap-dataset")
    if args.use_memmap_dataset and args.regular_dataset:
        raise ValueError("--use-memmap-dataset requires compact datasets")
    if args.pooler_checkpoint is None and args.pooler_output is None:
        raise ValueError("provide --pooler-checkpoint or --pooler-output")
    dtype_name = args.encoder_dtype.removeprefix("torch.")
    encoder_dtypes = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype_name not in encoder_dtypes:
        raise ValueError("encoder-dtype must be float16, bfloat16, or float32")
    encoder_dtype = encoder_dtypes[dtype_name]
    train_output = Path(args.train_output)
    validation_output = Path(args.validation_output)
    if train_output.resolve() == validation_output.resolve():
        raise ValueError("train and validation cache directories must be different")
    cache_policies = {
        train_output: {
            "cache_role": "train",
            "split": "train",
            "calibration_fraction": args.calibration_fraction,
            "split_seed": args.seed,
            "cluster_policy": "trajectory",
        },
        validation_output: {
            "cache_role": "validation",
            "split": "test",
            "calibration_fraction": 0.0,
            "split_seed": args.seed,
            "cluster_policy": "trajectory",
        },
    }
    resume = getattr(args, "resume", False)
    cached_trajectories: dict[Path, int] = {}
    for cache_path in (train_output, validation_output):
        if cache_path.exists() and any(cache_path.iterdir()):
            if not resume:
                raise FileExistsError(f"cache directory is not empty: {cache_path}")
            manifest = load_cache_manifest(cache_path)
            if any(
                cluster_id != trajectory_id
                for cluster_id, trajectory_id in zip(
                    manifest.cluster_ids, manifest.trajectory_ids, strict=True
                )
            ):
                raise ValueError(
                    "existing OGBench cache must use per-trajectory cluster IDs"
                )
            if (
                args.max_trajectories is not None
                and manifest.num_trajectories > args.max_trajectories
            ):
                raise ValueError("existing cache exceeds max-trajectories")
            cached_trajectories[cache_path] = manifest.num_trajectories
        else:
            cached_trajectories[cache_path] = 0

    set_seed(args.seed)
    device = _resolve_device(args.device)
    backbone = load_vjepa2_1_backbone(
        args.vjepa_model,
        checkpoint=args.encoder_checkpoint,
        repo_or_dir=args.vjepa_repo,
        device=device,
        dtype=encoder_dtype,
    )
    pooler = CrossAttentionPooler(
        latent_tokens=args.latent_tokens,
        model_dim=args.latent_dim,
        heads=args.pooler_heads,
        layers=args.pooler_layers,
        input_dim=backbone.embed_dim,
    ).to(device=device, dtype=encoder_dtype)
    pooler_metadata = {
        "latent_tokens": args.latent_tokens,
        "latent_dim": args.latent_dim,
        "pooler_heads": args.pooler_heads,
        "pooler_layers": args.pooler_layers,
        "input_dim": backbone.embed_dim,
        "dtype": str(encoder_dtype),
    }
    if args.pooler_checkpoint:
        load_checkpoint(args.pooler_checkpoint, model=pooler, device=device)
    pooler_path = args.pooler_checkpoint
    if args.pooler_output:
        save_checkpoint(args.pooler_output, pooler, metadata=pooler_metadata)
        pooler_path = args.pooler_output
    encoder = PatchLatentEncoder(backbone, pooler).to(device).eval()
    for cache_path, trajectory_count in cached_trajectories.items():
        if trajectory_count == 0:
            continue
        manifest = load_cache_manifest(cache_path)
        if (
            manifest.latent_tokens != args.latent_tokens
            or manifest.latent_dim != args.latent_dim
        ):
            raise ValueError("existing cache latent dimensions do not match the pooler")
        metadata_path = cache_path / "extraction.json"
        if metadata_path.is_file():
            previous = json.loads(metadata_path.read_text(encoding="utf-8"))
            cache_policy = cache_policies[cache_path]
            if (
                previous.get("env_name") != args.env
                or previous.get("vjepa_checkpoint")
                != str(Path(args.encoder_checkpoint).resolve())
                or previous.get("pooler_checkpoint")
                != (str(Path(pooler_path).resolve()) if pooler_path else None)
                or previous.get("dataset_dir")
                != (
                    str(Path(args.dataset_dir).resolve())
                    if args.dataset_dir is not None
                    else None
                )
                or previous.get("memory_mapped_dataset") != args.use_memmap_dataset
                or previous.get("cache_role") != cache_policy["cache_role"]
                or previous.get("split") != cache_policy["split"]
                or previous.get("calibration_fraction")
                != cache_policy["calibration_fraction"]
                or previous.get("split_seed") != cache_policy["split_seed"]
                or previous.get("cluster_policy") != cache_policy["cluster_policy"]
            ):
                raise ValueError("resume extraction settings do not match the existing cache")
    env = None
    try:
        if args.use_memmap_dataset:
            dataset_root = Path(args.dataset_dir)
            train_dataset = load_ogbench_memmap_dataset(dataset_root / args.env)
            validation_dataset = load_ogbench_memmap_dataset(
                dataset_root / f"{args.env}-val"
            )
        else:
            env, train_dataset, validation_dataset = make_env_and_datasets(
                args.env,
                compact_dataset=not args.regular_dataset,
                dataset_dir=args.dataset_dir,
            )
        skip_offset = getattr(args, "skip_trajectories", 0)
        train_window_start = skip_offset + cached_trajectories[train_output]
        train_window_stop = (
            None
            if args.max_trajectories is None
            else skip_offset + args.max_trajectories
        )
        train_manifest = build_ogbench_latent_cache(
            train_dataset,
            encoder,
            train_output,
            batch_size=args.batch_size,
            shard_size=args.shard_size,
            max_trajectories=train_window_stop,
            skip_trajectories=train_window_start,
            resume=resume,
            trajectory_id_prefix=f"{args.env}-train",
            split="train",
            calibration_fraction=args.calibration_fraction,
            split_seed=args.seed,
        )
        validation_manifest = build_ogbench_latent_cache(
            validation_dataset,
            encoder,
            validation_output,
            batch_size=args.batch_size,
            shard_size=args.shard_size,
            max_trajectories=args.max_trajectories,
            skip_trajectories=cached_trajectories[validation_output],
            resume=resume,
            trajectory_id_prefix=f"{args.env}-validation",
            split="test",
            calibration_fraction=0.0,
            split_seed=args.seed,
        )
    finally:
        if env is not None:
            env.close()
    base_extraction_metadata = {
        "env_name": args.env,
        "compact_dataset": not args.regular_dataset,
        "vjepa_model": args.vjepa_model,
        "vjepa_checkpoint": str(Path(args.encoder_checkpoint).resolve()),
        "vjepa_repo": args.vjepa_repo,
        "pooler_checkpoint": (
            str(Path(pooler_path).resolve()) if pooler_path is not None else None
        ),
        "pooler_config": pooler_metadata,
        "batch_size": args.batch_size,
        "shard_size": args.shard_size,
        "max_trajectories": args.max_trajectories,
        "skip_trajectories": getattr(args, "skip_trajectories", 0),
        "resume": resume,
        "memory_mapped_dataset": args.use_memmap_dataset,
        "dataset_dir": (
            str(Path(args.dataset_dir).resolve()) if args.dataset_dir is not None else None
        ),
        "device": str(device),
        "torch_version": str(torch.__version__),
    }
    for cache_path in (train_output, validation_output):
        extraction_metadata = {
            **base_extraction_metadata,
            **cache_policies[cache_path],
        }
        metadata_path = cache_path / "extraction.json"
        temporary_path = metadata_path.with_suffix(".json.tmp")
        temporary_path.write_text(
            json.dumps(extraction_metadata, indent=2),
            encoding="utf-8",
        )
        temporary_path.replace(metadata_path)
    return {
        "env": args.env,
        "device": str(device),
        "train_cache": str(train_output.resolve()),
        "validation_cache": str(validation_output.resolve()),
        "train_manifest": asdict(train_manifest),
        "validation_manifest": asdict(validation_manifest),
        "pooler_checkpoint": (
            str(Path(pooler_path).resolve()) if pooler_path is not None else None
        ),
    }


def run_generate_metaworld_data(args: argparse.Namespace) -> dict[str, object]:
    from .benchmarks.metaworld import (
        METAWORLD_CUSTOM16,
        generate_metaworld_expert_data,
    )

    tasks = tuple(args.tasks) if args.tasks else METAWORLD_CUSTOM16
    return generate_metaworld_expert_data(
        tasks,
        args.output,
        episodes_per_task=args.episodes_per_task,
        max_steps=args.max_steps,
        image_size=args.image_size,
        seed=args.seed,
        max_attempts=args.max_attempts,
        resume=getattr(args, "resume", False),
    )


def _resolve_encoder_dtype(value: str) -> torch.dtype:
    dtype_name = value.removeprefix("torch.")
    encoder_dtypes = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype_name not in encoder_dtypes:
        raise ValueError("encoder-dtype must be float16, bfloat16, or float32")
    return encoder_dtypes[dtype_name]


def _load_raw_frame_encoder(args: argparse.Namespace, device: torch.device):
    from .encoder import CrossAttentionPooler, PatchLatentEncoder
    from .vjepa import load_vjepa2_1_backbone

    encoder_dtype = _resolve_encoder_dtype(args.encoder_dtype)
    backbone = load_vjepa2_1_backbone(
        args.vjepa_model,
        checkpoint=args.encoder_checkpoint,
        repo_or_dir=args.vjepa_repo,
        device=device,
        dtype=encoder_dtype,
    )
    pooler = CrossAttentionPooler(
        latent_tokens=args.latent_tokens,
        model_dim=args.latent_dim,
        heads=args.pooler_heads,
        layers=args.pooler_layers,
        input_dim=backbone.embed_dim,
    ).to(device=device, dtype=encoder_dtype)
    load_checkpoint(args.pooler_checkpoint, model=pooler, device=device)
    encoder = PatchLatentEncoder(backbone, pooler).to(device).eval()
    pooler_config = {
        "latent_tokens": args.latent_tokens,
        "latent_dim": args.latent_dim,
        "pooler_heads": args.pooler_heads,
        "pooler_layers": args.pooler_layers,
        "input_dim": backbone.embed_dim,
        "dtype": str(encoder_dtype),
    }
    return encoder, pooler_config


def run_cache_metaworld(args: argparse.Namespace) -> dict[str, object]:
    from .benchmarks.metaworld import (
        METAWORLD_TRAIN13,
        build_metaworld_goal_artifact,
        build_metaworld_raw_latent_cache,
    )

    if args.batch_size < 1 or args.shard_size < 1:
        raise ValueError("batch-size and shard-size must be positive")
    if args.max_episodes_per_task is not None and args.max_episodes_per_task < 1:
        raise ValueError("max-episodes-per-task must be positive")
    tasks = tuple(args.tasks) if args.tasks else METAWORLD_TRAIN13
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("at least one unique Meta-World task is required")
    if any(task not in METAWORLD_TRAIN13 for task in tasks):
        raise ValueError("Meta-World fitting may only use the 13 training tasks")
    resume = getattr(args, "resume", False)
    cache_path = Path(args.output)
    cached_trajectories = 0
    if cache_path.exists() and any(cache_path.iterdir()):
        if not resume:
            raise FileExistsError(f"cache directory is not empty: {cache_path}")
        manifest = load_cache_manifest(cache_path)
        cached_trajectories = manifest.num_trajectories
        if (
            manifest.latent_tokens != args.latent_tokens
            or manifest.latent_dim != args.latent_dim
        ):
            raise ValueError("existing cache latent dimensions do not match the pooler")
        if (
            args.max_episodes_per_task is not None
            and cached_trajectories > len(tasks) * args.max_episodes_per_task
        ):
            raise ValueError("existing cache exceeds max-episodes-per-task")

    set_seed(args.seed)
    device = _resolve_device(args.device)
    encoder, pooler_config = _load_raw_frame_encoder(args, device)
    metadata = {
        "raw_dir": str(Path(args.raw_dir).resolve()),
        "tasks": list(tasks),
        "vjepa_model": args.vjepa_model,
        "vjepa_checkpoint": str(Path(args.encoder_checkpoint).resolve()),
        "vjepa_repo": args.vjepa_repo,
        "pooler_checkpoint": str(Path(args.pooler_checkpoint).resolve()),
        "pooler_config": pooler_config,
        "batch_size": args.batch_size,
        "shard_size": args.shard_size,
        "max_episodes_per_task": args.max_episodes_per_task,
        "calibration_fraction": args.calibration_fraction,
        "split_seed": args.seed,
        "resume": resume,
        "cached_trajectories_before_run": cached_trajectories,
        "device": str(device),
        "torch_version": str(torch.__version__),
    }
    metadata_path = cache_path / "extraction.json"
    if cached_trajectories and metadata_path.is_file():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        for key in (
            "raw_dir",
            "tasks",
            "vjepa_model",
            "vjepa_checkpoint",
            "vjepa_repo",
            "pooler_checkpoint",
            "pooler_config",
            "batch_size",
            "shard_size",
            "calibration_fraction",
            "split_seed",
        ):
            if previous.get(key) != metadata[key]:
                raise ValueError(
                    "resume extraction settings do not match the existing cache"
                )
    manifest = build_metaworld_raw_latent_cache(
        args.raw_dir,
        encoder,
        cache_path,
        tasks,
        batch_size=args.batch_size,
        shard_size=args.shard_size,
        max_episodes_per_task=args.max_episodes_per_task,
        skip_trajectories=cached_trajectories,
        resume=resume,
        split="train",
        calibration_fraction=args.calibration_fraction,
        split_seed=args.seed,
    )
    goal_artifact = build_metaworld_goal_artifact(
        args.raw_dir,
        encoder,
        tasks,
        batch_size=args.batch_size,
        max_episodes_per_task=args.max_episodes_per_task,
    )
    goal_path = Path(args.goal_output)
    goal_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_goal_path = goal_path.with_suffix(goal_path.suffix + ".tmp")
    torch.save(goal_artifact, temporary_goal_path)
    temporary_goal_path.replace(goal_path)
    temporary_metadata_path = metadata_path.with_suffix(".json.tmp")
    temporary_metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    temporary_metadata_path.replace(metadata_path)
    return {
        "device": str(device),
        "tasks": list(tasks),
        "cache": str(cache_path.resolve()),
        "manifest": asdict(manifest),
        "goal_latents": str(goal_path.resolve()),
        "goal_counts": {
            task: int(goal.shape[0])
            for task, goal in goal_artifact["latents"].items()
        },
        "resume": resume,
    }


def run_goals_metaworld(args: argparse.Namespace) -> dict[str, object]:
    from .benchmarks.metaworld import (
        METAWORLD_CUSTOM16,
        METAWORLD_HELDOUT3,
        METAWORLD_TRAIN13,
        build_metaworld_goal_artifact,
    )

    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    if args.max_episodes_per_task is not None and args.max_episodes_per_task < 1:
        raise ValueError("max-episodes-per-task must be positive")
    if not args.tasks:
        raise ValueError("--tasks is required for held-out Meta-World goal artifacts")
    tasks = tuple(args.tasks)
    if len(set(tasks)) != len(tasks):
        raise ValueError("Meta-World tasks must be unique")
    unknown_tasks = [task for task in tasks if task not in METAWORLD_CUSTOM16]
    if unknown_tasks:
        raise ValueError(f"unsupported Meta-World tasks: {', '.join(unknown_tasks)}")
    heldout_tasks = [task for task in tasks if task in METAWORLD_HELDOUT3]
    if heldout_tasks and not args.allow_evaluation_tasks:
        raise ValueError(
            "held-out Meta-World tasks require --allow-evaluation-tasks because "
            "they may only contribute evaluation goals"
        )

    raw_root = Path(args.raw_dir).resolve()
    output_path = Path(args.output).resolve()
    if output_path == raw_root or output_path.is_relative_to(raw_root):
        raise ValueError("goal artifact output must not be inside the raw data directory")
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"goal artifact already exists: {output_path}")

    set_seed(args.seed)
    device = _resolve_device(args.device)
    encoder, pooler_config = _load_raw_frame_encoder(args, device)
    goal_artifact = build_metaworld_goal_artifact(
        raw_root,
        encoder,
        tasks,
        batch_size=args.batch_size,
        max_episodes_per_task=args.max_episodes_per_task,
    )
    goal_artifact["metadata"] = {
        "purpose": "metaworld_goal_encodings",
        "raw_dir": str(raw_root),
        "tasks": list(tasks),
        "train_tasks": [task for task in tasks if task in METAWORLD_TRAIN13],
        "heldout_tasks": heldout_tasks,
        "vjepa_model": args.vjepa_model,
        "vjepa_checkpoint": str(Path(args.encoder_checkpoint).resolve()),
        "vjepa_repo": args.vjepa_repo,
        "pooler_checkpoint": str(Path(args.pooler_checkpoint).resolve()),
        "pooler_config": pooler_config,
        "batch_size": args.batch_size,
        "max_episodes_per_task": args.max_episodes_per_task,
        "seed": args.seed,
        "device": str(device),
        "torch_version": str(torch.__version__),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(goal_artifact, temporary_path)
    temporary_path.replace(output_path)
    return {
        "device": str(device),
        "tasks": list(tasks),
        "heldout_tasks": heldout_tasks,
        "goal_latents": str(output_path),
        "goal_artifact_identity": _sweep_artifact_identity(output_path),
        "goal_counts": {
            task: int(goal.shape[0])
            for task, goal in goal_artifact["latents"].items()
        },
    }


def _load_evaluation_model(
    args: argparse.Namespace,
) -> tuple[ModelConfig, JumpPredictor, torch.device]:
    device = _resolve_device(args.device)
    payload = load_checkpoint(args.checkpoint)
    metadata = payload.get("metadata", {})
    if "model_config" not in metadata:
        raise ValueError("checkpoint metadata must include model_config")
    model_config = ModelConfig(**metadata["model_config"])
    model = JumpPredictor(model_config)
    load_checkpoint(args.checkpoint, model=model, device=device)
    return model_config, model, device


def _load_evaluation_encoder(
    args: argparse.Namespace,
    model_config: ModelConfig,
    device: torch.device,
):
    from .vjepa import load_vjepa2_1_latent_encoder

    dtype_name = args.encoder_dtype.removeprefix("torch.")
    encoder_dtypes = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype_name not in encoder_dtypes:
        raise ValueError("encoder-dtype must be float16, bfloat16, or float32")
    return load_vjepa2_1_latent_encoder(
        args.vjepa_model,
        checkpoint=args.encoder_checkpoint,
        pooler_checkpoint=args.pooler_checkpoint,
        latent_tokens=model_config.latent_tokens,
        model_dim=model_config.latent_dim,
        pooler_heads=args.pooler_heads,
        pooler_layers=args.pooler_layers,
        repo_or_dir=args.vjepa_repo,
        device=device,
        dtype=encoder_dtypes[dtype_name],
    )


def _evaluation_planner_overrides(args: argparse.Namespace) -> dict[str, object]:
    return {
        name: value
        for name, value in {
            "candidates": args.candidates,
            "iterations": args.iterations,
            "elites": args.elites,
            "execute_steps": args.execute_steps,
            "uncertainty_penalty": args.uncertainty_penalty,
            "min_trusted_steps": args.min_trusted_steps,
        }.items()
        if value is not None
    }


def _evaluation_wall_budget(args: argparse.Namespace) -> float | None:
    budget = getattr(args, "wall_budget_per_plan", None)
    if budget is not None and (
        isinstance(budget, bool) or not math.isfinite(budget) or budget <= 0
    ):
        raise ValueError("wall-budget-per-plan must be positive and finite")
    return budget


def _evaluation_bootstrap_options(args: argparse.Namespace) -> dict[str, object]:
    return {
        "bootstrap_resamples": getattr(args, "bootstrap_resamples", 1000),
        "bootstrap_confidence": getattr(args, "bootstrap_confidence", 0.95),
    }


def _write_json_report(report: dict[str, object], output: str | None) -> None:
    if output is None:
        return
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary_path.replace(output_path)
    report["output"] = str(output_path.resolve())


def _evaluation_provenance(args: argparse.Namespace) -> dict[str, object]:
    metadata = load_checkpoint(args.checkpoint)["metadata"]
    return {
        "checkpoint_identity": _sweep_artifact_identity(args.checkpoint),
        "checkpoint_metadata": metadata,
        "encoder_checkpoint_identity": _sweep_artifact_identity(
            args.encoder_checkpoint
        ),
        "pooler_checkpoint_identity": _sweep_artifact_identity(args.pooler_checkpoint),
        "reference_cache_identity": (
            _sweep_artifact_identity(args.reference_cache)
            if args.reference_cache
            else None
        ),
    }


def run_eval_ogbench(args: argparse.Namespace) -> dict[str, object]:
    from .benchmarks.ogbench import evaluate_ogbench

    if args.episodes < 1 or args.max_steps < 1 or not args.task_ids:
        raise ValueError("episodes, max-steps, and task-ids must be nonempty")
    wall_budget = _evaluation_wall_budget(args)
    set_seed(args.seed)
    model_config, model, device = _load_evaluation_model(args)
    encoder = _load_evaluation_encoder(args, model_config, device)
    report = evaluate_ogbench(
        model,
        encoder,
        args.env,
        reference_cache=args.reference_cache,
        preset_name=args.preset,
        planner_overrides=_evaluation_planner_overrides(args),
        stop_threshold=args.stop_threshold,
        wall_budget_per_plan=wall_budget,
        episodes=args.episodes,
        max_steps=args.max_steps,
        seed=args.seed,
        device=device,
        task_ids=args.task_ids,
        max_reference_states=args.max_reference_states,
        **_evaluation_bootstrap_options(args),
    )
    report["checkpoint"] = str(Path(args.checkpoint).resolve())
    report["encoder_checkpoint"] = str(Path(args.encoder_checkpoint).resolve())
    report["pooler_checkpoint"] = str(Path(args.pooler_checkpoint).resolve())
    report.update(_evaluation_provenance(args))
    report["data_protocol"] = "official_ogbench_validation_test"
    _write_json_report(report, args.output)
    return report


def run_eval_ogbench_curve(args: argparse.Namespace) -> dict[str, object]:
    from .benchmarks.ogbench import evaluate_ogbench
    from .experiments import get_preset

    if args.episodes < 1 or args.max_steps < 1 or not args.task_ids:
        raise ValueError("episodes, max-steps, and task-ids must be nonempty")
    if not args.lookaheads or min(args.lookaheads) < 1:
        raise ValueError("lookaheads must contain positive integers")
    wall_budget = _evaluation_wall_budget(args)
    checkpoint_protocol = _validate_sweep_checkpoint(
        args.checkpoint,
        "one_step_mpc_5",
        args.seed,
    )
    lookaheads = tuple(sorted(set(args.lookaheads)))
    set_seed(args.seed)
    model_config, model, device = _load_evaluation_model(args)
    encoder = _load_evaluation_encoder(args, model_config, device)
    base_config = get_preset("one_step_mpc_5").planner
    results = []
    for lookahead in lookaheads:
        planner_config = replace(
            base_config,
            coarse_schedule=(1,) * lookahead,
            fine_schedule=(1,) * lookahead,
            execute_steps=min(args.execute_steps or 2, lookahead),
        )
        overrides = asdict(planner_config)
        overrides.update(_evaluation_planner_overrides(args))
        report = evaluate_ogbench(
            model,
            encoder,
            args.env,
            reference_cache=args.reference_cache,
            preset_name="one_step_mpc_5",
            planner_overrides=overrides,
            wall_budget_per_plan=wall_budget,
            episodes=args.episodes,
            max_steps=args.max_steps,
            seed=args.seed,
            device=device,
            task_ids=args.task_ids,
            max_reference_states=args.max_reference_states,
            **_evaluation_bootstrap_options(args),
        )
        results.append(
            {
                "lookahead": lookahead,
                "success_rate": report["summary"]["success_rate"],
                "mean_planning_ms": report["summary"]["mean_planning_ms"],
                "mean_forward_passes": report["summary"]["mean_forward_passes"],
                "mean_candidate_evaluations": report["summary"][
                    "mean_candidate_evaluations"
                ],
                "report": report,
            }
        )
    short_success = next(
        (item["success_rate"] for item in results if item["lookahead"] == 5),
        None,
    )
    long_successes = [
        item["success_rate"] for item in results if item["lookahead"] >= 20
    ]
    report = {
        "env_name": args.env,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "encoder_checkpoint": str(Path(args.encoder_checkpoint).resolve()),
        "pooler_checkpoint": str(Path(args.pooler_checkpoint).resolve()),
        "checkpoint_protocol": checkpoint_protocol,
        "seed": args.seed,
        "lookaheads": list(lookaheads),
        "wall_budget_per_plan": wall_budget,
        "results": results,
        "horizon_collapse_gate": {
            "lookahead_5_success": short_success,
            "max_success_at_lookahead_20_or_longer": max(long_successes)
            if long_successes
            else None,
            "passed": short_success is not None
            and short_success > 0.75
            and bool(long_successes)
            and max(long_successes) < 0.35,
        },
    }
    report.update(_evaluation_provenance(args))
    report["data_protocol"] = "official_ogbench_validation_test"
    _write_json_report(report, args.output)
    return report


def run_eval_metaworld(args: argparse.Namespace) -> dict[str, object]:
    from .benchmarks.metaworld import evaluate_metaworld

    if args.episodes < 1 or args.max_steps < 1 or not args.tasks:
        raise ValueError("episodes, max-steps, and tasks must be nonempty")
    if not Path(args.goal_latents).is_file():
        raise ValueError("goal-latents must point to an existing file")
    if (
        args.output is not None
        and Path(args.goal_latents).resolve() == Path(args.output).resolve()
    ):
        raise ValueError("evaluation output must not overwrite the goal artifact")
    wall_budget = _evaluation_wall_budget(args)
    set_seed(args.seed)
    model_config, model, device = _load_evaluation_model(args)
    encoder = _load_evaluation_encoder(args, model_config, device)
    report = evaluate_metaworld(
        model,
        encoder,
        args.tasks,
        args.goal_latents,
        reference_cache=args.reference_cache,
        preset_name=args.preset,
        planner_overrides=_evaluation_planner_overrides(args),
        stop_threshold=args.stop_threshold,
        wall_budget_per_plan=wall_budget,
        episodes=args.episodes,
        max_steps=args.max_steps,
        seed=args.seed,
        device=device,
        max_reference_states=args.max_reference_states,
        environment_version_match=getattr(
            args, "environment_version_match", "unverified_metaworld_v3"
        ),
        **_evaluation_bootstrap_options(args),
    )
    report["checkpoint"] = str(Path(args.checkpoint).resolve())
    report["encoder_checkpoint"] = str(Path(args.encoder_checkpoint).resolve())
    report["pooler_checkpoint"] = str(Path(args.pooler_checkpoint).resolve())
    report["goal_latents"] = str(Path(args.goal_latents).resolve())
    report.update(_evaluation_provenance(args))
    report["goal_latents_identity"] = _sweep_artifact_identity(args.goal_latents)
    report["data_protocol"] = "metaworld_tasks_as_requested"
    _write_json_report(report, args.output)
    return report


def _sweep_artifact_identity(path: str | Path) -> dict[str, object]:
    artifact = Path(path)
    kind = "file"
    if artifact.is_dir():
        artifact = artifact / "manifest.json"
        kind = "cache_manifest"
    stat = artifact.stat()
    digest = hashlib.sha256()
    with artifact.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return {
        "kind": kind,
        "path": str(artifact.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": digest.hexdigest(),
    }


def _load_artifact_mapping(path: str | Path | None) -> dict[str, str]:
    if path is None:
        return {}
    mapping_path = Path(path)
    payload = json.loads(mapping_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not all(
        isinstance(key, str) and isinstance(value, str) and value
        for key, value in payload.items()
    ):
        raise ValueError("artifact-map must be a JSON object of string paths")
    resolved = {}
    for key, value in payload.items():
        artifact_path = Path(value)
        if not artifact_path.is_absolute():
            artifact_path = mapping_path.parent / artifact_path
        if not artifact_path.is_file():
            raise ValueError(f"artifact-map path does not exist: {artifact_path}")
        resolved[key] = str(artifact_path.resolve())
    return resolved


def _validate_sweep_checkpoint(
    checkpoint_path: str,
    preset_name: str,
    seed: int,
) -> dict[str, object]:
    from .experiments import get_preset

    preset = get_preset(preset_name)
    metadata = load_checkpoint(checkpoint_path)["metadata"]
    if metadata.get("split") != "train":
        raise ValueError("sweep checkpoints must be fitted on the train split")
    if metadata.get("seed") != seed:
        raise ValueError("sweep checkpoint training seed must match its evaluation seed")
    actual = metadata.get("model_config")
    if not isinstance(actual, dict):
        raise TypeError("sweep checkpoint metadata must include model_config")
    for field in (
        "beta_nll",
        "cosine_weight",
        "inverse_dynamics_weight",
        "manifold_weight",
        "deterministic",
        "ensemble_size",
    ):
        if actual.get(field) != getattr(preset.model, field):
            raise ValueError(
                f"checkpoint model protocol does not match preset {preset_name}: {field}"
            )
    data_config = metadata.get("data_config")
    if not isinstance(data_config, dict):
        raise TypeError("sweep checkpoint metadata must include data_config")
    horizons = tuple(data_config.get("horizons", ()))
    if preset_name.startswith("one_step_mpc") and horizons != (1,):
        raise ValueError("one-step MPC presets require a checkpoint trained only at k=1")
    return {
        "training_seed": metadata["seed"],
        "training_horizons": list(horizons),
        "model_protocol": {
            field: actual[field]
            for field in (
                "beta_nll",
                "cosine_weight",
                "inverse_dynamics_weight",
                "manifold_weight",
                "deterministic",
                "ensemble_size",
            )
        },
    }


def _resolve_sweep_checkpoints(
    args: argparse.Namespace,
    presets: tuple[str, ...],
    seeds: tuple[int, ...],
) -> dict[tuple[str, int], dict[str, object]]:
    from .experiments import get_preset

    mapping = _load_artifact_mapping(getattr(args, "checkpoint_map", None))
    allowed_keys = set(presets) | {f"{preset}:{seed}" for preset in presets for seed in seeds}
    unknown_keys = set(mapping) - allowed_keys
    if unknown_keys:
        raise ValueError(f"unknown checkpoint-map keys: {sorted(unknown_keys)}")
    assignments: dict[tuple[str, int], dict[str, object]] = {}
    for preset in presets:
        for seed in seeds:
            exact_key = f"{preset}:{seed}"
            if exact_key in mapping:
                checkpoint_path = mapping[exact_key]
                source = "preset_seed"
            elif preset in mapping and len(seeds) == 1:
                checkpoint_path = mapping[preset]
                source = "preset"
            elif len(seeds) == 1:
                checkpoint_path = str(Path(args.checkpoint).resolve())
                source = "fallback"
            else:
                raise ValueError(
                    f"multi-seed sweeps require checkpoint-map key {exact_key}"
                )
            assignments[(preset, seed)] = {
                "path": checkpoint_path,
                "identity": _sweep_artifact_identity(checkpoint_path),
                "source": source,
                "protocol": _validate_sweep_checkpoint(
                    checkpoint_path,
                    preset,
                    seed,
                ),
            }
    for (preset, seed), assignment in assignments.items():
        if get_preset(preset).requires_separate_checkpoint:
            continue
        dual = assignments.get(("adaptive_dual", seed))
        if dual is not None and assignment["identity"] != dual["identity"]:
            raise ValueError(
                f"planner-only preset {preset} must share the adaptive_dual checkpoint for seed {seed}"
            )
    return assignments


def _resolve_sweep_validation_reports(
    args: argparse.Namespace,
    assignments: dict[tuple[str, int], dict[str, object]],
) -> dict[tuple[str, int], dict[str, object] | None]:
    mapping = _load_artifact_mapping(getattr(args, "validation_report_map", None))
    expected_keys = {f"{preset}:{seed}" for preset, seed in assignments}
    if not mapping:
        return {key: None for key in assignments}
    unknown_keys = set(mapping) - expected_keys
    missing_keys = expected_keys - set(mapping)
    if unknown_keys or missing_keys:
        raise ValueError(
            "validation-report-map keys must exactly match preset:seed assignments"
        )
    evidence = {}
    for (preset, seed), assignment in assignments.items():
        report_path = mapping[f"{preset}:{seed}"]
        validation_report = json.loads(Path(report_path).read_text(encoding="utf-8"))
        checkpoint_identity = validation_report.get("checkpoint_identity", {})
        if checkpoint_identity.get("sha256") != assignment["identity"]["sha256"]:
            raise ValueError(
                f"validation report checkpoint does not match {preset}:{seed}"
            )
        for field in ("calibration", "per_horizon", "stop_threshold_source"):
            if field not in validation_report:
                raise ValueError(f"validation report is missing {field}")
        evidence[(preset, seed)] = {
            "identity": _sweep_artifact_identity(report_path),
            "report": validation_report,
        }
    return evidence


def _seed_confidence_interval(
    values: list[float],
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
        "method": "percentile_cluster_bootstrap",
        "cluster_count": len(values),
        "resamples": n_resamples,
        "confidence": confidence,
        "seed": 0,
    }


def _pooled_episode_confidence_intervals(
    runs: list[dict[str, object]],
    *,
    n_resamples: int,
    confidence: float,
) -> dict[str, object]:
    required_fields = {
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
    episodes: list[EpisodeResult] = []
    cluster_labels: list[str] = []
    for run in runs:
        report = run.get("report")
        if not isinstance(report, dict) or not isinstance(report.get("results"), list):
            return {
                "available": False,
                "reason": "run report does not contain episode results",
                "metrics": {},
            }
        for item in report["results"]:
            if not isinstance(item, dict) or not required_fields.issubset(item):
                return {
                    "available": False,
                    "reason": "episode results are missing required metrics",
                    "metrics": {},
                }
            cluster_id = item.get("cluster_id")
            if cluster_id is None:
                cluster_id = item.get("task_id", item.get("task"))
            if cluster_id is None:
                return {
                    "available": False,
                    "reason": "episode results are missing task cluster identifiers",
                    "metrics": {},
                }
            episodes.append(
                EpisodeResult(
                    success=bool(item["success"]),
                    steps=int(item["steps"]),
                    total_reward=float(item["total_reward"]),
                    planning_seconds=float(item["planning_seconds"]),
                    planning_calls=int(item["planning_calls"]),
                    downshifts=int(item["downshifts"]),
                    mean_trusted_steps=float(item["mean_trusted_steps"]),
                    forward_passes=int(item["forward_passes"]),
                    candidate_evaluations=int(item["candidate_evaluations"]),
                    predictor_flops=int(item["predictor_flops"]),
                    predictor_flops_by_plan=tuple(
                        int(value) for value in item.get("predictor_flops_by_plan", ())
                    ),
                    planner_flops=int(item.get("planner_flops", 0)),
                    planner_flops_by_plan=tuple(
                        int(value) for value in item.get("planner_flops_by_plan", ())
                    ),
                    planning_seconds_by_plan=tuple(
                        float(value)
                        for value in item.get("planning_seconds_by_plan", ())
                    ),
                    deadline_limited_plans=int(item.get("deadline_limited_plans", 0)),
                    simulator_steps=int(item.get("simulator_steps", 0)),
                    simulator_steps_by_plan=tuple(
                        int(value) for value in item.get("simulator_steps_by_plan", ())
                    ),
                    reset_encoder_flops=int(item.get("reset_encoder_flops", 0)),
                    reset_encoder_seconds=float(
                        item.get("reset_encoder_seconds", 0.0)
                    ),
                    encoder_flops=int(item.get("encoder_flops", 0)),
                    encoder_flops_by_step=tuple(
                        int(value) for value in item.get("encoder_flops_by_step", ())
                    ),
                    encoder_seconds=float(item.get("encoder_seconds", 0.0)),
                    encoder_seconds_by_step=tuple(
                        float(value)
                        for value in item.get("encoder_seconds_by_step", ())
                    ),
                    decision_flops=int(item.get("decision_flops", 0)),
                    decision_flops_by_plan=tuple(
                        int(value) for value in item.get("decision_flops_by_plan", ())
                    ),
                    decision_seconds=float(item.get("decision_seconds", 0.0)),
                    decision_seconds_by_plan=tuple(
                        float(value)
                        for value in item.get("decision_seconds_by_plan", ())
                    ),
                )
            )
            cluster_labels.append(str(cluster_id))
    if not episodes:
        return {
            "available": False,
            "reason": "no episode results are available",
            "metrics": {},
        }
    result = clustered_episode_confidence_intervals(
        episodes,
        cluster_labels,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=0,
    )
    result["method"] = "percentile_task_cluster_bootstrap_across_seeds"
    return result


def _summarize_sweep_runs(
    runs: list[dict[str, object]],
    *,
    bootstrap_resamples: int = 1000,
    bootstrap_confidence: float = 0.95,
) -> dict[str, object]:
    presets = sorted({str(run["preset"]) for run in runs})
    summary: dict[str, object] = {}
    for preset in presets:
        selected = [run for run in runs if run["preset"] == preset]
        metrics: dict[str, object] = {"seed_count": len(selected)}
        for metric in (
            "success_rate",
            "mean_planning_ms",
            "mean_forward_passes",
            "mean_candidate_evaluations",
            "evaluation_wall_seconds",
        ):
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
                "std": variance**0.5,
                "confidence_interval": _seed_confidence_interval(
                    values,
                    n_resamples=bootstrap_resamples,
                    confidence=bootstrap_confidence,
                ),
            }
        for metric in (
            "total_flops",
            "flops_per_episode",
            "flops_per_step",
            "total_predictor_flops",
            "predictor_flops_per_episode",
            "predictor_flops_per_step",
            "total_planner_flops",
            "planner_flops_per_episode",
            "planner_flops_per_step",
            "total_encoder_flops",
            "total_decision_flops",
            "decision_flops_per_episode",
            "decision_flops_per_step",
        ):
            values = [
                float(run[metric])
                for run in selected
                if run.get(metric) is not None
            ]
            if values:
                average = sum(values) / len(values)
                variance = sum((value - average) ** 2 for value in values) / len(values)
                metrics[metric] = {
                    "mean": average,
                    "std": variance**0.5,
                    "measured_seed_count": len(values),
                    "confidence_interval": _seed_confidence_interval(
                        values,
                        n_resamples=bootstrap_resamples,
                        confidence=bootstrap_confidence,
                    ),
                }
        metrics["pooled_episode_confidence_intervals"] = (
            _pooled_episode_confidence_intervals(
                selected,
                n_resamples=bootstrap_resamples,
                confidence=bootstrap_confidence,
            )
        )
        summary[preset] = metrics
    return summary


def run_sweep(args: argparse.Namespace) -> dict[str, object]:
    from .benchmarks.metaworld import evaluate_metaworld
    from .benchmarks.ogbench import evaluate_ogbench

    if args.benchmark not in {"ogbench", "metaworld"}:
        raise ValueError("benchmark must be ogbench or metaworld")
    if args.episodes < 1 or args.max_steps < 1:
        raise ValueError("episodes and max-steps must be positive")
    presets = tuple(dict.fromkeys(args.presets))
    seeds = tuple(dict.fromkeys(args.seeds))
    if not presets or not seeds:
        raise ValueError("presets and seeds cannot be empty")
    paired = bool(getattr(args, "paired", False))
    wall_budget = _evaluation_wall_budget(args)
    wall_tolerance = getattr(args, "wall_tolerance", 0.1)
    flop_budget = getattr(args, "flop_budget_per_plan", None)
    flop_tolerance = getattr(args, "flop_tolerance", 0.1)
    bootstrap_resamples = getattr(args, "bootstrap_resamples", 1000)
    bootstrap_confidence = getattr(args, "bootstrap_confidence", 0.95)
    if wall_tolerance < 0 or not math.isfinite(wall_tolerance):
        raise ValueError("wall-tolerance must be nonnegative and finite")
    if wall_budget is not None and not paired:
        raise ValueError("wall-budget-per-plan requires --paired")
    if (
        isinstance(bootstrap_resamples, bool)
        or not isinstance(bootstrap_resamples, int)
        or bootstrap_resamples < 1
    ):
        raise ValueError("bootstrap-resamples must be a positive integer")
    if not math.isfinite(bootstrap_confidence) or not 0.0 < bootstrap_confidence < 1.0:
        raise ValueError("bootstrap-confidence must be strictly between zero and one")
    if paired:
        if len(presets) < 2:
            raise ValueError("paired sweeps require at least two presets")
        if "simulator_oracle" in presets:
            raise ValueError(
                "simulator_oracle uses simulator steps rather than predictor FLOPs; "
                "run it as a separate upper-bound sweep"
            )
        if flop_budget is None or flop_budget < 1:
            raise ValueError("paired sweeps require a positive flop-budget-per-plan")
        if flop_tolerance < 0:
            raise ValueError("flop-tolerance cannot be negative")
        args.measure_flops = True
    if args.benchmark == "ogbench" and (not args.env or not args.task_ids):
        raise ValueError("env and task-ids are required for OGBench")
    if args.benchmark == "metaworld" and not args.tasks:
        raise ValueError("tasks cannot be empty for Meta-World")
    if args.benchmark == "metaworld" and not Path(args.goal_latents).is_file():
        raise ValueError("goal-latents must point to an existing file")
    from .experiments import apply_stop_threshold, get_preset, list_presets

    unknown_presets = set(presets) - set(list_presets())
    if unknown_presets:
        raise ValueError(f"unknown experiment presets: {sorted(unknown_presets)}")
    assignments = _resolve_sweep_checkpoints(args, presets, seeds)
    validation_evidence = _resolve_sweep_validation_reports(args, assignments)
    environment_version_match = (
        getattr(args, "environment_version_match", "unverified_metaworld_v3")
        if args.benchmark == "metaworld"
        else None
    )
    signature = {
        "benchmark": args.benchmark,
        "artifacts": {
            name: _sweep_artifact_identity(getattr(args, name))
            for name in ("encoder_checkpoint", "pooler_checkpoint")
        },
        "checkpoint_assignments": {
            f"{preset}:{seed}": assignment["identity"]
            for (preset, seed), assignment in assignments.items()
        },
        "validation_reports": {
            f"{preset}:{seed}": evidence["identity"] if evidence else None
            for (preset, seed), evidence in validation_evidence.items()
        },
        "reference_cache": (
            _sweep_artifact_identity(args.reference_cache)
            if args.reference_cache
            else None
        ),
        "encoder": {
            "model": args.vjepa_model,
            "repo": args.vjepa_repo,
            "pooler_heads": args.pooler_heads,
            "pooler_layers": args.pooler_layers,
            "dtype": args.encoder_dtype,
            "max_reference_states": args.max_reference_states,
            "device": args.device,
        },
        "env": args.env if args.benchmark == "ogbench" else None,
        "tasks": list(args.tasks) if args.benchmark == "metaworld" else None,
        "goal_latents": (
            _sweep_artifact_identity(args.goal_latents)
            if args.benchmark == "metaworld"
            else None
        ),
        "environment_version_match": environment_version_match,
        "task_ids": list(args.task_ids) if args.benchmark == "ogbench" else None,
        "presets": list(presets),
        "seeds": list(seeds),
        "episodes": args.episodes,
        "max_steps": args.max_steps,
        "planner_overrides": _evaluation_planner_overrides(args),
        "stop_threshold": args.stop_threshold,
        "measure_flops": args.measure_flops,
        "paired": paired,
        "wall_budget_per_plan": wall_budget,
        "wall_tolerance": wall_tolerance,
        "flop_budget_per_plan": flop_budget,
        "flop_tolerance": flop_tolerance,
        "bootstrap_resamples": bootstrap_resamples,
        "bootstrap_confidence": bootstrap_confidence,
    }
    output_path = Path(args.output)
    if output_path.is_file():
        report = json.loads(output_path.read_text(encoding="utf-8"))
        if report.get("signature") != signature:
            raise ValueError("existing sweep signature does not match the requested run")
    else:
        report = {"signature": signature, "runs": []}
    runs = report["runs"]
    completed = {(run["preset"], int(run["seed"])) for run in runs}
    pending = [
        (preset, seed)
        for preset in presets
        for seed in seeds
        if (preset, seed) not in completed
    ]
    if pending:
        model_load_seconds = 0.0
        for preset, seed in pending:
            assignment = assignments[(preset, seed)]
            set_seed(seed)
            load_started = time.perf_counter()
            model_config, model, device = _load_evaluation_model(
                argparse.Namespace(
                    **{**vars(args), "checkpoint": assignment["path"]}
                )
            )
            encoder = _load_evaluation_encoder(args, model_config, device)
            load_seconds = time.perf_counter() - load_started
            model_load_seconds += load_seconds
            planner_overrides = _evaluation_planner_overrides(args)
            allocation_report = None
            if paired:
                from .compute_matching import (
                    allocate_planner_budget,
                    calibrate_predictor_flops,
                )

                requested_preset = get_preset(
                    preset,
                    planner_overrides=planner_overrides,
                )
                requested_planner = apply_stop_threshold(
                    requested_preset,
                    args.stop_threshold,
                )
                flop_cost = calibrate_predictor_flops(model, model_config, device)
                allocation = allocate_planner_budget(
                    requested_planner,
                    flop_cost,
                    flop_budget,
                )
                planner_overrides = {
                    **planner_overrides,
                    "candidates": allocation.config.candidates,
                    "iterations": allocation.config.iterations,
                    "elites": allocation.config.elites,
                }
                allocation_report = {
                    **asdict(flop_cost),
                    **asdict(allocation),
                    "uses_stop_threshold": requested_preset.uses_stop_threshold,
                    "stop_threshold_applied": requested_preset.uses_stop_threshold
                    and args.stop_threshold is not None,
                    "config": {
                        **asdict(allocation.config),
                        "stop_threshold": (
                            None
                            if math.isinf(allocation.config.stop_threshold)
                            else allocation.config.stop_threshold
                        ),
                    },
                    "selection_policy": (
                        "maximize estimated worst-case FLOPs, then candidates, "
                        "then iterations without exceeding requested maxima"
                    ),
                }
            evaluation_started = time.perf_counter()
            if args.benchmark == "ogbench":
                evaluation = evaluate_ogbench(
                    model,
                    encoder,
                    args.env,
                    reference_cache=args.reference_cache,
                    preset_name=preset,
                    planner_overrides=planner_overrides,
                    stop_threshold=args.stop_threshold,
                    wall_budget_per_plan=wall_budget,
                    episodes=args.episodes,
                    max_steps=args.max_steps,
                    seed=seed,
                    device=device,
                    task_ids=args.task_ids,
                    max_reference_states=args.max_reference_states,
                    measure_flops=args.measure_flops,
                    **_evaluation_bootstrap_options(args),
                )
            else:
                evaluation = evaluate_metaworld(
                    model,
                    encoder,
                    args.tasks,
                    args.goal_latents,
                    reference_cache=args.reference_cache,
                    preset_name=preset,
                    planner_overrides=planner_overrides,
                    stop_threshold=args.stop_threshold,
                    wall_budget_per_plan=wall_budget,
                    episodes=args.episodes,
                    max_steps=args.max_steps,
                    seed=seed,
                    device=device,
                    max_reference_states=args.max_reference_states,
                    measure_flops=args.measure_flops,
                    environment_version_match=environment_version_match,
                    **_evaluation_bootstrap_options(args),
                )
            total_steps = sum(int(result["steps"]) for result in evaluation["results"])
            total_predictor_flops = sum(
                int(result["predictor_flops"]) for result in evaluation["results"]
            )
            total_planner_flops = sum(
                int(result["planner_flops"]) for result in evaluation["results"]
            )
            total_encoder_flops = sum(
                int(result["encoder_flops"]) for result in evaluation["results"]
            )
            total_decision_flops = sum(
                int(result["decision_flops"]) for result in evaluation["results"]
            )
            total_flops = total_decision_flops if args.measure_flops else None
            runs.append(
                {
                    "benchmark": args.benchmark,
                    "preset": preset,
                    "seed": seed,
                    "checkpoint": assignment["path"],
                    "checkpoint_identity": assignment["identity"],
                    "checkpoint_assignment_source": assignment["source"],
                    "checkpoint_protocol": assignment["protocol"],
                    "validation_evidence": validation_evidence[(preset, seed)],
                    "model_config": asdict(model_config),
                    "data_protocol": (
                        "official_ogbench_validation_test"
                        if args.benchmark == "ogbench"
                        else "metaworld_tasks_as_requested"
                    ),
                    "model_load_seconds": load_seconds,
                    "evaluation_wall_seconds": time.perf_counter()
                    - evaluation_started,
                    "wall_includes_flop_counter": args.measure_flops,
                    "total_flops": total_flops,
                    "flops_per_episode": (
                        total_flops / args.episodes if total_flops is not None else None
                    ),
                    "flops_per_step": (
                        total_flops / total_steps
                        if total_flops is not None and total_steps
                        else None
                    ),
                    "total_predictor_flops": (
                        total_predictor_flops if args.measure_flops else None
                    ),
                    "predictor_flops_per_episode": (
                        total_predictor_flops / args.episodes
                        if args.measure_flops
                        else None
                    ),
                    "predictor_flops_per_step": (
                        total_predictor_flops / total_steps
                        if args.measure_flops and total_steps
                        else None
                    ),
                    "total_planner_flops": (
                        total_planner_flops if args.measure_flops else None
                    ),
                    "planner_flops_per_episode": (
                        total_planner_flops / args.episodes
                        if args.measure_flops
                        else None
                    ),
                    "planner_flops_per_step": (
                        total_planner_flops / total_steps
                        if args.measure_flops and total_steps
                        else None
                    ),
                    "total_encoder_flops": (
                        total_encoder_flops if args.measure_flops else None
                    ),
                    "total_decision_flops": (
                        total_decision_flops if args.measure_flops else None
                    ),
                    "decision_flops_per_episode": (
                        total_decision_flops / args.episodes
                        if args.measure_flops
                        else None
                    ),
                    "decision_flops_per_step": (
                        total_decision_flops / total_steps
                        if args.measure_flops and total_steps
                        else None
                    ),
                    "compute_allocation": allocation_report,
                    "summary": evaluation["summary"],
                    "report": evaluation,
                }
            )
            report["model_load_seconds"] = model_load_seconds
            report["summary"] = _summarize_sweep_runs(
                runs,
                bootstrap_resamples=bootstrap_resamples,
                bootstrap_confidence=bootstrap_confidence,
            )
            _write_json_report(report, args.output)
    report["summary"] = _summarize_sweep_runs(
        runs,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_confidence=bootstrap_confidence,
    )
    if paired:
        from .compute_matching import audit_paired_sweep

        if len(runs) != len(presets) * len(seeds):
            raise ValueError("paired sweep report is incomplete")
        report["compute_match"] = audit_paired_sweep(
            runs,
            flop_budget=flop_budget,
            tolerance=flop_tolerance,
            wall_budget=wall_budget,
            wall_tolerance=wall_tolerance,
        )
    _write_json_report(report, args.output)
    if paired and not report["compute_match"]["passed"]:
        raise ValueError(
            "paired compute audit failed: "
            + "; ".join(report["compute_match"]["errors"][:5])
        )
    return report


def run_release_report(args: argparse.Namespace) -> dict[str, object]:
    from .release import compile_release

    return compile_release(
        args.manifest,
        args.output_dir,
        generator_argv=list(sys.argv),
    )


def run_verify_release(args: argparse.Namespace) -> dict[str, object]:
    from .release import verify_release

    result = verify_release(args.release_dir)
    if not result["passed"]:
        raise ValueError(
            "release integrity verification failed: "
            + "; ".join(result["errors"])
        )
    return result


def run_export_figures(args: argparse.Namespace) -> dict[str, object]:
    from .figures import (
        collect_checkpoint_figure_data,
        compile_figure_bundle,
        export_figures_from_npz,
    )

    methods = tuple(args.methods)
    common = {
        "methods": methods,
        "max_points": args.max_points,
        "seed": args.seed,
        "perplexity": args.perplexity,
        "require_tsne": args.require_tsne,
        "generator_argv": list(sys.argv),
    }
    if args.input:
        if any(
            value is not None
            for value in (args.checkpoint, args.cache, args.reference_cache)
        ):
            raise ValueError("--input cannot be combined with checkpoint/cache arguments")
        return export_figures_from_npz(args.input, args.output_dir, **common)
    if not args.checkpoint or not args.cache:
        raise ValueError("provide --input or both --checkpoint and --cache")
    if args.split not in ("train", "calibration", "test"):
        raise ValueError("split must be train, calibration, or test")
    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("batch-size must be positive; num-workers nonnegative")
    output_path = Path(args.output_dir).resolve()
    for label, source_path in (
        ("cache", args.cache),
        ("reference cache", args.reference_cache),
    ):
        if source_path is None:
            continue
        resolved_source = Path(source_path).resolve()
        if (
            output_path == resolved_source
            or output_path.is_relative_to(resolved_source)
        ):
            raise ValueError(f"output directory must not be inside the source {label}")
    arrays, provenance = collect_checkpoint_figure_data(
        args.checkpoint,
        args.cache,
        split=args.split,
        reference_cache=args.reference_cache,
        max_points=args.max_points,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        device=_resolve_device(args.device),
    )
    source = {
        "kind": "checkpoint_cache",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "cache": str(Path(args.cache).resolve()),
        "reference_cache": (
            str(Path(args.reference_cache).resolve())
            if args.reference_cache
            else None
        ),
    }
    return compile_figure_bundle(
        arrays,
        args.output_dir,
        source=source,
        provenance=provenance,
        **common,
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="worldmodels")
    subparsers = parser.add_subparsers(dest="command", required=True)
    smoke = subparsers.add_parser("smoke", help="run a synthetic end-to-end smoke test")
    smoke.add_argument("--steps", type=int, default=30)
    smoke.add_argument("--episodes", type=int, default=3)
    smoke.add_argument("--episode-steps", type=int, default=8)
    smoke.add_argument("--seed", type=int, default=0)
    smoke.add_argument("--device", default="cpu")
    smoke.add_argument("--output")
    smoke.set_defaults(handler=run_smoke)

    release = subparsers.add_parser(
        "release-report",
        help="compile validated JSON evidence into deterministic release artifacts",
    )
    release.add_argument("--manifest", required=True)
    release.add_argument("--output-dir", required=True)
    release.set_defaults(handler=run_release_report)

    verify = subparsers.add_parser(
        "verify-release",
        help="verify release file inventory and SHA-256 integrity",
    )
    verify.add_argument("--release-dir", required=True)
    verify.set_defaults(handler=run_verify_release)

    export_figures = subparsers.add_parser(
        "export-figures",
        help="export deterministic latent projections and uncertainty heatmaps",
    )
    export_figures.add_argument(
        "--input",
        help="validated figure-data NPZ; alternative to --checkpoint and --cache",
    )
    export_figures.add_argument("--checkpoint")
    export_figures.add_argument("--cache")
    export_figures.add_argument(
        "--reference-cache",
        help="training cache used to fit manifold drift for dual uncertainty",
    )
    export_figures.add_argument(
        "--split",
        choices=("train", "calibration", "test"),
        default="test",
    )
    export_figures.add_argument("--output-dir", required=True)
    export_figures.add_argument(
        "--methods",
        nargs="+",
        choices=("pca", "tsne", "heatmap"),
        default=["pca", "tsne", "heatmap"],
    )
    export_figures.add_argument("--max-points", type=int, default=2000)
    export_figures.add_argument("--seed", type=int, default=0)
    export_figures.add_argument("--perplexity", type=float, default=30.0)
    export_figures.add_argument(
        "--require-tsne",
        action="store_true",
        help="fail instead of recording an unavailable t-SNE export",
    )
    export_figures.add_argument("--batch-size", type=int, default=64)
    export_figures.add_argument("--num-workers", type=int, default=0)
    export_figures.add_argument("--device", default="auto")
    export_figures.set_defaults(handler=run_export_figures)

    import_tdmpc2 = subparsers.add_parser(
        "import-tdmpc2-checkpoint",
        help="safely import an official TD-MPC2 checkpoint and JSON config",
    )
    import_tdmpc2.add_argument("--source-checkpoint", required=True)
    import_tdmpc2.add_argument("--source-config", required=True)
    import_tdmpc2.add_argument("--output", required=True)
    import_tdmpc2.add_argument(
        "--source-revision",
        default=OFFICIAL_TDMPC2_REVISION,
    )
    import_tdmpc2.add_argument("--report")
    import_tdmpc2.set_defaults(handler=run_import_tdmpc2_checkpoint)

    eval_tdmpc2_ogbench = subparsers.add_parser(
        "eval-tdmpc2-ogbench",
        help="evaluate an imported single-task TD-MPC2 baseline on OGBench states",
    )
    eval_tdmpc2_ogbench.add_argument("--checkpoint", required=True)
    eval_tdmpc2_ogbench.add_argument("--upstream-root", required=True)
    eval_tdmpc2_ogbench.add_argument("--env", required=True)
    eval_tdmpc2_ogbench.add_argument(
        "--goal-conditioning", choices=("none", "concat"), default="concat"
    )
    eval_tdmpc2_ogbench.add_argument("--task-ids", type=int, nargs="+", default=[1])
    eval_tdmpc2_ogbench.add_argument("--episodes", type=int, default=10)
    eval_tdmpc2_ogbench.add_argument("--max-steps", type=int, default=50)
    eval_tdmpc2_ogbench.add_argument("--seed", type=int, default=0)
    eval_tdmpc2_ogbench.add_argument("--measure-flops", action="store_true")
    eval_tdmpc2_ogbench.add_argument("--bootstrap-resamples", type=int, default=1000)
    eval_tdmpc2_ogbench.add_argument("--bootstrap-confidence", type=float, default=0.95)
    eval_tdmpc2_ogbench.add_argument("--output")
    eval_tdmpc2_ogbench.set_defaults(handler=run_eval_tdmpc2_ogbench)

    eval_tdmpc2_metaworld = subparsers.add_parser(
        "eval-tdmpc2-metaworld",
        help="evaluate an imported single-task TD-MPC2 baseline on Meta-World",
    )
    eval_tdmpc2_metaworld.add_argument("--checkpoint", required=True)
    eval_tdmpc2_metaworld.add_argument("--upstream-root", required=True)
    eval_tdmpc2_metaworld.add_argument("--tasks", nargs="+", required=True)
    eval_tdmpc2_metaworld.add_argument(
        "--goal-artifact",
        help=(
            "shared format_version=2 Meta-World .pt goal artifact; cached "
            "goal_positions are applied to the simulator before identity hashing"
        ),
    )
    eval_tdmpc2_metaworld.add_argument("--episodes", type=int, default=10)
    eval_tdmpc2_metaworld.add_argument("--max-steps", type=int, default=100)
    eval_tdmpc2_metaworld.add_argument("--seed", type=int, default=0)
    eval_tdmpc2_metaworld.add_argument("--measure-flops", action="store_true")
    eval_tdmpc2_metaworld.add_argument("--bootstrap-resamples", type=int, default=1000)
    eval_tdmpc2_metaworld.add_argument("--bootstrap-confidence", type=float, default=0.95)
    eval_tdmpc2_metaworld.add_argument("--output")
    eval_tdmpc2_metaworld.set_defaults(handler=run_eval_tdmpc2_metaworld)

    sweep_tdmpc2 = subparsers.add_parser(
        "sweep-tdmpc2",
        help="run resumable single-task TD-MPC2 task/seed benchmark sweeps",
    )
    sweep_tdmpc2.add_argument("--benchmark", choices=("ogbench", "metaworld"), required=True)
    sweep_tdmpc2.add_argument("--checkpoint-map", required=True)
    sweep_tdmpc2.add_argument("--upstream-root", required=True)
    sweep_tdmpc2.add_argument("--env")
    sweep_tdmpc2.add_argument("--task-ids", type=int, nargs="+", default=[])
    sweep_tdmpc2.add_argument("--tasks", nargs="+", default=[])
    sweep_tdmpc2.add_argument(
        "--goal-artifact",
        help="shared format_version=2 Meta-World goal artifact for paired resets",
    )
    sweep_tdmpc2.add_argument(
        "--goal-conditioning", choices=("none", "concat"), default="concat"
    )
    sweep_tdmpc2.add_argument("--seeds", type=int, nargs="+", default=[0])
    sweep_tdmpc2.add_argument("--episodes", type=int, default=10)
    sweep_tdmpc2.add_argument("--max-steps", type=int)
    sweep_tdmpc2.add_argument(
        "--stop-on-success", action=argparse.BooleanOptionalAction, default=True
    )
    sweep_tdmpc2.add_argument("--measure-flops", action="store_true")
    sweep_tdmpc2.add_argument("--bootstrap-resamples", type=int, default=1000)
    sweep_tdmpc2.add_argument("--bootstrap-confidence", type=float, default=0.95)
    sweep_tdmpc2.add_argument("--resume", action="store_true")
    sweep_tdmpc2.add_argument("--output", required=True)
    sweep_tdmpc2.set_defaults(handler=run_tdmpc2_sweep)

    audit_tdmpc2 = subparsers.add_parser(
        "audit-tdmpc2-comparison",
        help="audit reset/goal identity and optional matched decision-cycle budgets",
    )
    audit_tdmpc2.add_argument("--learned-report", required=True)
    audit_tdmpc2.add_argument("--baseline-report", required=True)
    audit_tdmpc2.add_argument("--learned-sweep-key")
    audit_tdmpc2.add_argument("--baseline-sweep-key")
    audit_tdmpc2.add_argument("--decision-flop-budget-per-plan", type=int)
    audit_tdmpc2.add_argument("--decision-flop-tolerance", type=float, default=0.1)
    audit_tdmpc2.add_argument(
        "--decision-wall-budget-seconds-per-plan", type=float
    )
    audit_tdmpc2.add_argument("--decision-wall-tolerance", type=float, default=0.1)
    audit_tdmpc2.add_argument("--output", required=True)
    audit_tdmpc2.set_defaults(handler=run_audit_tdmpc2_comparison)

    train_pooler = subparsers.add_parser(
        "train-pooler",
        help="train an action-supervised pooler on official OGBench training trajectories",
    )
    train_pooler.add_argument("--env", required=True)
    train_pooler.add_argument("--dataset-dir", required=True)
    train_pooler.add_argument("--encoder-checkpoint", required=True)
    train_pooler.add_argument("--random-output", required=True)
    train_pooler.add_argument("--output", required=True)
    train_pooler.add_argument("--report")
    train_pooler.add_argument("--vjepa-model", default="base")
    train_pooler.add_argument("--vjepa-repo", default="facebookresearch/vjepa2")
    train_pooler.add_argument("--latent-tokens", type=int, default=16)
    train_pooler.add_argument("--latent-dim", type=int, default=384)
    train_pooler.add_argument("--pooler-heads", type=int, default=8)
    train_pooler.add_argument("--pooler-layers", type=int, default=2)
    train_pooler.add_argument("--encoder-dtype", default="float32")
    train_pooler.add_argument("--batch-size", type=int, default=8)
    train_pooler.add_argument("--steps", type=int, default=300)
    train_pooler.add_argument("--learning-rate", type=float, default=1e-4)
    train_pooler.add_argument("--grad-clip", type=float, default=1.0)
    train_pooler.add_argument("--inverse-pair-weight", type=float, default=0.25)
    train_pooler.add_argument("--inverse-delta-weight", type=float, default=1.0)
    train_pooler.add_argument("--forward-weight", type=float, default=0.5)
    train_pooler.add_argument("--pooler-variance-weight", type=float, default=4.0)
    train_pooler.add_argument("--pooler-covariance-weight", type=float, default=8.0)
    train_pooler.add_argument("--max-trajectories", type=int, default=32)
    train_pooler.add_argument("--skip-trajectories", type=int, default=0)
    train_pooler.add_argument("--calibration-fraction", type=float, default=0.2)
    train_pooler.add_argument("--seed", type=int, default=0)
    train_pooler.add_argument("--device", default="auto")
    train_pooler.set_defaults(handler=run_train_pooler)

    representation_diagnostics = subparsers.add_parser(
        "representation-diagnostics",
        help="measure leakage-free latent representation quality from a cache",
    )
    representation_diagnostics.add_argument("--cache", required=True)
    representation_diagnostics.add_argument(
        "--train-cache",
        help="optional separate cache used to fit representation models on train only",
    )
    representation_diagnostics.add_argument(
        "--split", choices=("train", "calibration", "test"), default="test"
    )
    representation_diagnostics.add_argument("--output")
    representation_diagnostics.add_argument("--projection-dim", type=int, default=256)
    representation_diagnostics.add_argument("--ridge", type=float, default=1.0)
    representation_diagnostics.add_argument(
        "--ridge-grid", type=float, nargs="+", default=[0.1, 1.0, 10.0, 100.0]
    )
    representation_diagnostics.add_argument(
        "--calibration-fraction", type=float, default=0.2
    )
    representation_diagnostics.add_argument(
        "--max-train-transitions", type=int, default=4096
    )
    representation_diagnostics.add_argument(
        "--max-eval-transitions", type=int, default=2048
    )
    representation_diagnostics.add_argument(
        "--ranking-batch-size", type=int, default=128
    )
    representation_diagnostics.add_argument("--seed", type=int, default=0)
    representation_diagnostics.add_argument("--device", default="auto")
    representation_diagnostics.set_defaults(handler=run_representation_diagnostics)

    representation_ceiling = subparsers.add_parser(
        "representation-ceiling",
        help="measure frozen-backbone feature ceilings for relative canary gates",
    )
    representation_ceiling.add_argument("--env", required=True)
    representation_ceiling.add_argument("--dataset-dir", required=True)
    representation_ceiling.add_argument("--encoder-checkpoint", required=True)
    representation_ceiling.add_argument("--output")
    representation_ceiling.add_argument("--vjepa-model", default="base")
    representation_ceiling.add_argument("--vjepa-repo", default="facebookresearch/vjepa2")
    representation_ceiling.add_argument("--encoder-dtype", default="float32")
    representation_ceiling.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    representation_ceiling.add_argument("--seed", type=int, default=0)
    representation_ceiling.add_argument("--max-trajectories", type=int, default=48)
    representation_ceiling.add_argument("--skip-trajectories", type=int, default=0)
    representation_ceiling.add_argument("--trajectory-limit", type=int, default=8)
    representation_ceiling.add_argument("--batch-size", type=int, default=8)
    representation_ceiling.add_argument(
        "--ridge-grid", type=float, nargs="+", default=[0.1, 1.0, 10.0, 100.0]
    )
    representation_ceiling.add_argument("--calibration-fraction", type=float, default=0.2)
    representation_ceiling.add_argument("--device", default="auto")
    representation_ceiling.set_defaults(handler=run_representation_ceiling)

    train = subparsers.add_parser("train", help="train a predictor from a latent cache")
    train.add_argument("--cache", required=True, help="latent trajectory cache directory")
    train.add_argument(
        "--split",
        choices=("train", "calibration", "test"),
        default="train",
        help="cache split to use; fitting only permits train",
    )
    train.add_argument("--output", required=True, help="output checkpoint path")
    train.add_argument("--steps", type=int, default=10_000)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--num-workers", type=int, default=0)
    train.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    train.add_argument("--model-dim", type=int, default=256)
    train.add_argument("--action-heads", type=int, default=4)
    train.add_argument("--action-layers", type=int, default=2)
    train.add_argument("--predictor-layers", type=int, default=4)
    train.add_argument("--dropout", type=float, default=0.0)
    train.add_argument("--min-log-var", type=float, default=-14.0)
    train.add_argument("--max-log-var", type=float, default=4.0)
    train.add_argument("--beta-nll", type=float, default=0.5)
    train.add_argument("--cosine-weight", type=float, default=0.1)
    train.add_argument("--inverse-dynamics-weight", type=float, default=0.1)
    train.add_argument("--manifold-weight", type=float, default=1.0)
    train.add_argument(
        "--action-contrast-weight",
        type=float,
        default=0.0,
        help="weight for raising predictive variance on action-corrupted chunks",
    )
    train.add_argument(
        "--action-contrast-margin",
        type=float,
        default=0.1,
        help="minimum per-sample log-variance separation between corrupted and clean action chunks",
    )
    train.add_argument(
        "--deterministic",
        action="store_true",
        help="train an MSE predictor with zero model uncertainty",
    )
    train.add_argument(
        "--ensemble-size",
        type=int,
        default=1,
        help="number of independently initialized prediction heads",
    )
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--variance-warmup-steps", type=int, default=10)
    train.add_argument("--grad-clip", type=float, default=1.0)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--device", default="auto")
    train.set_defaults(handler=run_train)

    validate = subparsers.add_parser(
        "validate",
        help="evaluate a checkpoint on a held-out latent cache",
    )
    validate.add_argument("--checkpoint", required=True)
    validate.add_argument("--cache", required=True)
    validate.add_argument(
        "--split",
        choices=("train", "calibration", "test"),
        default="test",
        help="cache split to evaluate",
    )
    validate.add_argument(
        "--stop-threshold",
        type=float,
        help="fixed threshold fitted on calibration data; required outside calibration",
    )
    validate.add_argument("--bootstrap-resamples", type=int, default=200)
    validate.add_argument("--bootstrap-confidence", type=float, default=0.95)
    validate.add_argument("--reference-cache")
    validate.add_argument("--output", help="optional JSON report path")
    validate.add_argument("--batch-size", type=int, default=64)
    validate.add_argument("--num-workers", type=int, default=0)
    validate.add_argument("--max-reference-states", type=int, default=10_000)
    validate.add_argument("--reference-chunk-size", type=int, default=4096)
    validate.add_argument("--threshold-quantile", type=float, default=0.85)
    validate.add_argument("--divergence-quantile", type=float, default=0.85)
    validate.add_argument("--compare-iterated", action="store_true")
    validate.add_argument(
        "--robustness",
        action="store_true",
        help="evaluate clean, randomly corrupted-action, and noisy-state regimes",
    )
    validate.add_argument("--ood-noise-std", type=float, default=1.0)
    validate.add_argument("--action-noise-std", type=float, default=1.0)
    validate.add_argument("--seed", type=int, default=0)
    validate.add_argument("--device", default="auto")
    validate.set_defaults(handler=run_validate)

    prepare_ogbench = subparsers.add_parser(
        "prepare-ogbench",
        help="download official OGBench NPZ files and create CRC-checked memmaps",
    )
    prepare_ogbench.add_argument("--env", required=True)
    prepare_ogbench.add_argument("--dataset-dir", default="data/ogbench")
    prepare_ogbench.add_argument("--memmap-dir", default="data/ogbench-mmap")
    prepare_ogbench.add_argument(
        "--check-env",
        action="store_true",
        help="also construct the environment and perform one reset/step check",
    )
    prepare_ogbench.add_argument("--output")
    prepare_ogbench.add_argument("--seed", type=int, default=0)
    prepare_ogbench.set_defaults(handler=run_prepare_ogbench)

    cache_ogbench = subparsers.add_parser(
        "cache-ogbench",
        help="extract V-JEPA 2.1 latents from OGBench datasets",
    )
    cache_ogbench.add_argument("--env", required=True)
    cache_ogbench.add_argument("--encoder-checkpoint", required=True)
    cache_ogbench.add_argument("--train-output", required=True)
    cache_ogbench.add_argument("--validation-output", required=True)
    cache_ogbench.add_argument("--vjepa-model", default="large")
    cache_ogbench.add_argument("--vjepa-repo", default="facebookresearch/vjepa2")
    cache_ogbench.add_argument("--pooler-checkpoint")
    cache_ogbench.add_argument("--pooler-output")
    cache_ogbench.add_argument("--latent-tokens", type=int, default=16)
    cache_ogbench.add_argument("--latent-dim", type=int, default=384)
    cache_ogbench.add_argument("--pooler-heads", type=int, default=8)
    cache_ogbench.add_argument("--pooler-layers", type=int, default=2)
    cache_ogbench.add_argument("--encoder-dtype", default="float32")
    cache_ogbench.add_argument("--batch-size", type=int, default=64)
    cache_ogbench.add_argument("--shard-size", type=int, default=64)
    cache_ogbench.add_argument("--max-trajectories", type=int)
    cache_ogbench.add_argument("--skip-trajectories", type=int, default=0)
    cache_ogbench.add_argument("--calibration-fraction", type=float, default=0.1)
    cache_ogbench.add_argument(
        "--resume",
        action="store_true",
        help="append to an existing cache and skip its completed trajectories",
    )
    cache_ogbench.add_argument("--dataset-dir")
    cache_ogbench.add_argument("--use-memmap-dataset", action="store_true")
    cache_ogbench.add_argument("--regular-dataset", action="store_true")
    cache_ogbench.add_argument("--seed", type=int, default=0)
    cache_ogbench.add_argument("--device", default="auto")
    cache_ogbench.set_defaults(handler=run_cache_ogbench)

    eval_ogbench_curve = subparsers.add_parser(
        "eval-ogbench-curve",
        help="measure one-step MPC success across target lookahead horizons",
    )
    eval_ogbench_curve.add_argument("--checkpoint", required=True)
    eval_ogbench_curve.add_argument("--encoder-checkpoint", required=True)
    eval_ogbench_curve.add_argument("--pooler-checkpoint", required=True)
    eval_ogbench_curve.add_argument("--env", required=True)
    eval_ogbench_curve.add_argument("--lookaheads", type=int, nargs="+", default=[5, 10, 20, 35, 50])
    eval_ogbench_curve.add_argument("--output")
    eval_ogbench_curve.add_argument("--episodes", type=int, default=10)
    eval_ogbench_curve.add_argument("--max-steps", type=int, default=50)
    eval_ogbench_curve.add_argument("--task-ids", type=int, nargs="+", default=[1])
    eval_ogbench_curve.add_argument("--candidates", type=int)
    eval_ogbench_curve.add_argument("--iterations", type=int)
    eval_ogbench_curve.add_argument("--elites", type=int)
    eval_ogbench_curve.add_argument("--execute-steps", type=int)
    eval_ogbench_curve.add_argument("--uncertainty-penalty", type=float)
    eval_ogbench_curve.add_argument("--min-trusted-steps", type=int)
    eval_ogbench_curve.add_argument("--max-reference-states", type=int, default=10_000)
    eval_ogbench_curve.add_argument("--vjepa-model", default="large")
    eval_ogbench_curve.add_argument("--vjepa-repo", default="facebookresearch/vjepa2")
    eval_ogbench_curve.add_argument("--pooler-heads", type=int, default=8)
    eval_ogbench_curve.add_argument("--pooler-layers", type=int, default=2)
    eval_ogbench_curve.add_argument("--encoder-dtype", default="float32")
    eval_ogbench_curve.add_argument("--seed", type=int, default=0)
    eval_ogbench_curve.add_argument("--wall-budget-per-plan", type=float)
    eval_ogbench_curve.add_argument("--bootstrap-resamples", type=int, default=1000)
    eval_ogbench_curve.add_argument("--bootstrap-confidence", type=float, default=0.95)
    eval_ogbench_curve.add_argument("--device", default="auto")
    eval_ogbench_curve.set_defaults(handler=run_eval_ogbench_curve)

    generate_metaworld = subparsers.add_parser(
        "generate-metaworld-data",
        help="generate deterministic expert demonstrations for the Meta-World custom-16 suite",
    )
    generate_metaworld.add_argument("--output", required=True)
    generate_metaworld.add_argument("--tasks", nargs="+")
    generate_metaworld.add_argument("--episodes-per-task", type=int, default=50)
    generate_metaworld.add_argument("--max-steps", type=int, default=200)
    generate_metaworld.add_argument("--image-size", type=int, default=256)
    generate_metaworld.add_argument("--max-attempts", type=int, default=5)
    generate_metaworld.add_argument("--seed", type=int, default=0)
    generate_metaworld.add_argument(
        "--resume",
        action="store_true",
        help="skip successful episodes already recorded in index.json",
    )
    generate_metaworld.set_defaults(handler=run_generate_metaworld_data)

    cache_metaworld = subparsers.add_parser(
        "cache-metaworld",
        help="encode Meta-World expert demonstrations and goal frames as latent caches",
    )
    cache_metaworld.add_argument("--raw-dir", required=True)
    cache_metaworld.add_argument("--output", required=True)
    cache_metaworld.add_argument("--goal-output", required=True)
    cache_metaworld.add_argument("--encoder-checkpoint", required=True)
    cache_metaworld.add_argument("--pooler-checkpoint", required=True)
    cache_metaworld.add_argument("--tasks", nargs="+")
    cache_metaworld.add_argument("--max-episodes-per-task", type=int)
    cache_metaworld.add_argument("--vjepa-model", default="large")
    cache_metaworld.add_argument("--vjepa-repo", default="facebookresearch/vjepa2")
    cache_metaworld.add_argument("--latent-tokens", type=int, default=16)
    cache_metaworld.add_argument("--latent-dim", type=int, default=384)
    cache_metaworld.add_argument("--pooler-heads", type=int, default=8)
    cache_metaworld.add_argument("--pooler-layers", type=int, default=2)
    cache_metaworld.add_argument("--encoder-dtype", default="float32")
    cache_metaworld.add_argument("--batch-size", type=int, default=64)
    cache_metaworld.add_argument("--shard-size", type=int, default=64)
    cache_metaworld.add_argument("--calibration-fraction", type=float, default=0.1)
    cache_metaworld.add_argument(
        "--resume",
        action="store_true",
        help="skip successful raw episodes already stored in the latent cache",
    )
    cache_metaworld.add_argument("--seed", type=int, default=0)
    cache_metaworld.add_argument("--device", default="auto")
    cache_metaworld.set_defaults(handler=run_cache_metaworld)

    goals_metaworld = subparsers.add_parser(
        "goals-metaworld",
        help=(
            "encode task goals as a version-2 artifact without creating a training "
            "latent cache; held-out tasks require --allow-evaluation-tasks"
        ),
    )
    goals_metaworld.add_argument("--raw-dir", required=True)
    goals_metaworld.add_argument("--output", required=True)
    goals_metaworld.add_argument("--tasks", nargs="+", required=True)
    goals_metaworld.add_argument("--encoder-checkpoint", required=True)
    goals_metaworld.add_argument("--pooler-checkpoint", required=True)
    goals_metaworld.add_argument("--max-episodes-per-task", type=int)
    goals_metaworld.add_argument("--vjepa-model", default="large")
    goals_metaworld.add_argument("--vjepa-repo", default="facebookresearch/vjepa2")
    goals_metaworld.add_argument("--latent-tokens", type=int, default=16)
    goals_metaworld.add_argument("--latent-dim", type=int, default=384)
    goals_metaworld.add_argument("--pooler-heads", type=int, default=8)
    goals_metaworld.add_argument("--pooler-layers", type=int, default=2)
    goals_metaworld.add_argument("--encoder-dtype", default="float32")
    goals_metaworld.add_argument("--batch-size", type=int, default=64)
    goals_metaworld.add_argument(
        "--allow-evaluation-tasks",
        action="store_true",
        help="permit the three held-out Meta-World tasks for evaluation goals only",
    )
    goals_metaworld.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing goal artifact after its path has been checked",
    )
    goals_metaworld.add_argument("--seed", type=int, default=0)
    goals_metaworld.add_argument("--device", default="auto")
    goals_metaworld.set_defaults(handler=run_goals_metaworld)

    eval_ogbench = subparsers.add_parser(
        "eval-ogbench",
        help="evaluate a checkpoint with closed-loop OGBench planning",
    )
    eval_ogbench.add_argument("--checkpoint", required=True)
    eval_ogbench.add_argument("--encoder-checkpoint", required=True)
    eval_ogbench.add_argument("--pooler-checkpoint", required=True)
    eval_ogbench.add_argument("--env", required=True)
    eval_ogbench.add_argument("--reference-cache")
    eval_ogbench.add_argument("--preset", default="adaptive_dual")
    eval_ogbench.add_argument("--output")
    eval_ogbench.add_argument("--episodes", type=int, default=10)
    eval_ogbench.add_argument("--max-steps", type=int, default=50)
    eval_ogbench.add_argument("--task-ids", type=int, nargs="+", default=[1])
    eval_ogbench.add_argument("--candidates", type=int)
    eval_ogbench.add_argument("--iterations", type=int)
    eval_ogbench.add_argument("--elites", type=int)
    eval_ogbench.add_argument("--execute-steps", type=int)
    eval_ogbench.add_argument("--uncertainty-penalty", type=float)
    eval_ogbench.add_argument("--min-trusted-steps", type=int)
    eval_ogbench.add_argument("--stop-threshold", type=float)
    eval_ogbench.add_argument("--max-reference-states", type=int, default=10_000)
    eval_ogbench.add_argument("--vjepa-model", default="large")
    eval_ogbench.add_argument("--vjepa-repo", default="facebookresearch/vjepa2")
    eval_ogbench.add_argument("--pooler-heads", type=int, default=8)
    eval_ogbench.add_argument("--pooler-layers", type=int, default=2)
    eval_ogbench.add_argument("--encoder-dtype", default="float32")
    eval_ogbench.add_argument("--seed", type=int, default=0)
    eval_ogbench.add_argument("--wall-budget-per-plan", type=float)
    eval_ogbench.add_argument("--bootstrap-resamples", type=int, default=1000)
    eval_ogbench.add_argument("--bootstrap-confidence", type=float, default=0.95)
    eval_ogbench.add_argument("--device", default="auto")
    eval_ogbench.set_defaults(handler=run_eval_ogbench)

    eval_metaworld = subparsers.add_parser(
        "eval-metaworld",
        help="evaluate a checkpoint with closed-loop Meta-World planning",
    )
    eval_metaworld.add_argument("--checkpoint", required=True)
    eval_metaworld.add_argument("--encoder-checkpoint", required=True)
    eval_metaworld.add_argument("--pooler-checkpoint", required=True)
    eval_metaworld.add_argument("--tasks", nargs="+", required=True)
    eval_metaworld.add_argument(
        "--goal-latents",
        required=True,
        help=(
            "trusted .pt goal artifact with format_version=2, task-mapped latents "
            "shaped [N, D] or [episodes, N, D], matching raw observations, "
            "and goal_positions shaped [3] or [episodes, 3]; positions are applied "
            "to the simulator before reset identity hashing and encoding"
        ),
    )
    eval_metaworld.add_argument("--reference-cache")
    eval_metaworld.add_argument("--preset", default="adaptive_dual")
    eval_metaworld.add_argument("--output")
    eval_metaworld.add_argument("--episodes", type=int, default=10)
    eval_metaworld.add_argument("--max-steps", type=int, default=50)
    eval_metaworld.add_argument("--candidates", type=int)
    eval_metaworld.add_argument("--iterations", type=int)
    eval_metaworld.add_argument("--elites", type=int)
    eval_metaworld.add_argument("--execute-steps", type=int)
    eval_metaworld.add_argument("--uncertainty-penalty", type=float)
    eval_metaworld.add_argument("--min-trusted-steps", type=int)
    eval_metaworld.add_argument("--stop-threshold", type=float)
    eval_metaworld.add_argument("--max-reference-states", type=int, default=10_000)
    eval_metaworld.add_argument("--vjepa-model", default="large")
    eval_metaworld.add_argument("--vjepa-repo", default="facebookresearch/vjepa2")
    eval_metaworld.add_argument("--pooler-heads", type=int, default=8)
    eval_metaworld.add_argument("--pooler-layers", type=int, default=2)
    eval_metaworld.add_argument("--encoder-dtype", default="float32")
    eval_metaworld.add_argument("--seed", type=int, default=0)
    eval_metaworld.add_argument("--wall-budget-per-plan", type=float)
    eval_metaworld.add_argument("--bootstrap-resamples", type=int, default=1000)
    eval_metaworld.add_argument("--bootstrap-confidence", type=float, default=0.95)
    eval_metaworld.add_argument(
        "--environment-version-match",
        choices=("verified", "unverified_metaworld_v3"),
        default="unverified_metaworld_v3",
        help="assert only a Meta-World V3-matched checkpoint can be marked verified",
    )
    eval_metaworld.add_argument("--device", default="auto")
    eval_metaworld.set_defaults(handler=run_eval_metaworld)

    sweep = subparsers.add_parser(
        "sweep",
        help="run resumable multi-seed benchmark presets and aggregate mean/std metrics",
    )
    sweep.add_argument("--benchmark", choices=("ogbench", "metaworld"), required=True)
    sweep.add_argument("--checkpoint", required=True)
    sweep.add_argument(
        "--checkpoint-map",
        help="JSON mapping preset or preset:seed to separately trained checkpoints",
    )
    sweep.add_argument(
        "--validation-report-map",
        help="JSON mapping preset:seed to validation reports with calibration evidence",
    )
    sweep.add_argument("--encoder-checkpoint", required=True)
    sweep.add_argument("--pooler-checkpoint", required=True)
    sweep.add_argument("--env")
    sweep.add_argument("--tasks", nargs="+")
    sweep.add_argument("--goal-latents")
    sweep.add_argument("--reference-cache")
    sweep.add_argument(
        "--presets",
        nargs="+",
        default=[
            "adaptive_dual",
            "adaptive_aleatoric",
            "adaptive_no_inverse",
            "fixed_jump_8",
            "fixed_jump_16",
            "one_step_mpc_5",
            "one_step_mpc_30",
        ],
    )
    sweep.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    sweep.add_argument("--bootstrap-resamples", type=int, default=1000)
    sweep.add_argument("--bootstrap-confidence", type=float, default=0.95)
    sweep.add_argument("--output", required=True)
    sweep.add_argument("--episodes", type=int, default=10)
    sweep.add_argument("--max-steps", type=int, default=50)
    sweep.add_argument("--task-ids", type=int, nargs="+", default=[1])
    sweep.add_argument("--candidates", type=int)
    sweep.add_argument("--iterations", type=int)
    sweep.add_argument("--elites", type=int)
    sweep.add_argument("--execute-steps", type=int)
    sweep.add_argument("--uncertainty-penalty", type=float)
    sweep.add_argument("--min-trusted-steps", type=int)
    sweep.add_argument("--stop-threshold", type=float)
    sweep.add_argument(
        "--measure-flops",
        action="store_true",
        help="count predictor and encoder FLOPs; measured wall time includes counter overhead",
    )
    sweep.add_argument(
        "--paired",
        action="store_true",
        help="allocate per-preset CEM budgets and enforce paired episode FLOP matching",
    )
    sweep.add_argument(
        "--flop-budget-per-plan",
        type=int,
        help="maximum measured predictor FLOPs per planning call in paired mode",
    )
    sweep.add_argument(
        "--flop-tolerance",
        type=float,
        default=0.1,
        help="allowed relative paired predictor-FLOP difference (default: 0.1)",
    )
    sweep.add_argument(
        "--wall-budget-per-plan",
        type=float,
        help="soft per-plan wall-time deadline; requires --paired",
    )
    sweep.add_argument(
        "--wall-tolerance",
        type=float,
        default=0.1,
        help="allowed paired latency difference and deadline overrun (default: 0.1)",
    )
    sweep.add_argument("--max-reference-states", type=int, default=10_000)
    sweep.add_argument("--vjepa-model", default="large")
    sweep.add_argument("--vjepa-repo", default="facebookresearch/vjepa2")
    sweep.add_argument("--pooler-heads", type=int, default=8)
    sweep.add_argument("--pooler-layers", type=int, default=2)
    sweep.add_argument("--encoder-dtype", default="float32")
    sweep.add_argument(
        "--environment-version-match",
        choices=("verified", "unverified_metaworld_v3"),
        default="unverified_metaworld_v3",
        help="Meta-World V3 checkpoint compatibility status used in the sweep signature",
    )
    sweep.add_argument("--device", default="auto")
    sweep.set_defaults(handler=run_sweep)
    args = parser.parse_args()
    print(json.dumps(args.handler(args), indent=2))


if __name__ == "__main__":
    main()
