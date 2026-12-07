from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from itertools import islice
from pathlib import Path

import torch
from torch import Tensor, nn

from .benchmarks.common import transition_dataset_episode_ranges
from .cache import load_trajectory_cache, resolve_trajectory_split
from .data import Trajectory
from .encoder import CrossAttentionPooler


def _transition_tensors(
    trajectories: list[Trajectory],
) -> tuple[Tensor, Tensor, Tensor]:
    current = []
    following = []
    actions = []
    for trajectory in trajectories:
        valid_pairs = trajectory.valids[:-1] & trajectory.valids[1:]
        if not bool(valid_pairs.any()):
            continue
        current.append(trajectory.latents[:-1][valid_pairs])
        following.append(trajectory.latents[1:][valid_pairs])
        actions.append(trajectory.actions[:-1][valid_pairs])
    if not current:
        raise ValueError("trajectories contain no valid adjacent transitions")
    return torch.cat(current), torch.cat(following), torch.cat(actions)


def _limited_indices(count: int, limit: int, seed: int) -> Tensor:
    if limit < 1:
        raise ValueError("transition limits must be positive")
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(count, generator=generator)
    return order[: min(count, limit)]


def _fit_ridge(features: Tensor, targets: Tensor, ridge: float) -> dict[str, Tensor]:
    if ridge <= 0.0:
        raise ValueError("ridge must be positive")
    feature_mean = features.mean(dim=0)
    target_mean = targets.mean(dim=0)
    centered_features = features - feature_mean
    centered_targets = targets - target_mean
    system = centered_features.T @ centered_features
    system.diagonal().add_(ridge)
    coefficients = torch.linalg.solve(system, centered_features.T @ centered_targets)
    return {
        "feature_mean": feature_mean,
        "target_mean": target_mean,
        "coefficients": coefficients,
    }


def _ridge_predict(model: dict[str, Tensor], features: Tensor) -> Tensor:
    return (features - model["feature_mean"]) @ model["coefficients"] + model[
        "target_mean"
    ]


def _r2(target: Tensor, prediction: Tensor) -> float:
    target = target.float()
    prediction = prediction.float()
    total = (target - target.mean(dim=0)).square().sum()
    if float(total) == 0.0:
        return 0.0
    return float(1.0 - (target - prediction).square().sum() / total)


def _cosine_rows(left: Tensor, right: Tensor) -> Tensor:
    return torch.nn.functional.cosine_similarity(
        left.flatten(1), right.flatten(1), dim=-1
    )


def _effective_rank(states: Tensor) -> dict[str, float]:
    if states.ndim != 3 or states.shape[0] < 2:
        raise ValueError("effective rank requires at least two states shaped [N, T, D]")
    states = states.float()
    centered = states - states.mean(dim=0, keepdim=True)
    ranks = []
    for token_index in range(states.shape[1]):
        token_values = centered[:, token_index]
        covariance = token_values.T @ token_values / (states.shape[0] - 1)
        eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0.0)
        total = eigenvalues.sum()
        if float(total) == 0.0:
            ranks.append(0.0)
            continue
        probabilities = eigenvalues / total
        positive = probabilities > 0
        entropy = -(probabilities[positive] * probabilities[positive].log()).sum()
        ranks.append(float(entropy.exp()))
    mean_rank = sum(ranks) / len(ranks)
    return {
        "mean_token_effective_rank": mean_rank,
        "normalized_by_latent_dim": mean_rank / states.shape[-1],
        "per_token_effective_rank": ranks,
    }


def _effective_rank_gram(features: Tensor) -> dict[str, float]:
    """Effective rank from the sample Gram matrix, for feature dims larger than N."""
    if features.ndim != 2 or features.shape[0] < 2:
        raise ValueError("Gram effective rank requires at least two feature rows")
    centered = features.float()
    centered = centered - centered.mean(dim=0, keepdim=True)
    gram = centered @ centered.T / (centered.shape[0] - 1)
    eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(0.0)
    total = eigenvalues.sum()
    if float(total) == 0.0:
        return {
            "mean_token_effective_rank": 0.0,
            "normalized_by_latent_dim": 0.0,
            "per_token_effective_rank": [],
        }
    probabilities = eigenvalues / total
    positive = probabilities > 0
    entropy = -(probabilities[positive] * probabilities[positive].log()).sum()
    rank = float(entropy.exp())
    return {
        "mean_token_effective_rank": rank,
        "normalized_by_latent_dim": rank / centered.shape[1],
        "per_token_effective_rank": [rank],
    }


def _adjacent_cosine(trajectories: list[Trajectory]) -> dict[str, float | int]:
    raw_values = []
    centered_values = []
    delta_ratios = []
    for trajectory in trajectories:
        valid_pairs = trajectory.valids[:-1] & trajectory.valids[1:]
        if not bool(valid_pairs.any()):
            continue
        latents = trajectory.latents.float()
        current = latents[:-1][valid_pairs]
        following = latents[1:][valid_pairs]
        raw_values.append(_cosine_rows(current, following))
        trajectory_mean = latents.mean(dim=0, keepdim=True)
        centered = latents - trajectory_mean
        centered_values.append(
            _cosine_rows(centered[:-1][valid_pairs], centered[1:][valid_pairs])
        )
        delta_ratios.append(
            (following - current).flatten(1).norm(dim=1)
            / current.flatten(1).norm(dim=1).clamp_min(1e-12)
        )
    if not raw_values:
        raise ValueError("trajectories contain no valid adjacent frames")
    raw = torch.cat(raw_values)
    centered = torch.cat(centered_values)
    ratio = torch.cat(delta_ratios)
    return {
        "mean": float(raw.mean()),
        "centered_mean": float(centered.mean()),
        "delta_norm_ratio": float(ratio.mean()),
        "count": raw.numel(),
    }


def _latent_scale(trajectories: list[Trajectory]) -> dict[str, float]:
    """Report absolute and temporal latent scale so collapse is visible."""
    if not trajectories:
        raise ValueError("latent scale requires at least one trajectory")
    within_variances = []
    trajectory_means = []
    frame_norms = []
    frame_dimensional_std = []
    for trajectory in trajectories:
        latents = trajectory.latents.float()
        within_variances.append(
            (latents - latents.mean(dim=0, keepdim=True)).square().mean()
        )
        trajectory_means.append(latents.mean(dim=0))
        frame_norms.append(latents.flatten(1).norm(dim=1))
        frame_dimensional_std.append(latents.std(dim=-1, unbiased=False).flatten())
    means = torch.stack(trajectory_means)
    return {
        "within_trajectory_std": float(torch.stack(within_variances).mean().sqrt()),
        "between_trajectory_std": float(means.std(dim=0, unbiased=False).mean()),
        "mean_frame_norm": float(torch.cat(frame_norms).mean()),
        "mean_frame_dimensional_std": float(torch.cat(frame_dimensional_std).mean()),
    }


def _delta_states(trajectories: list[Trajectory]) -> Tensor:
    deltas = []
    for trajectory in trajectories:
        valid_pairs = trajectory.valids[:-1] & trajectory.valids[1:]
        if bool(valid_pairs.any()):
            deltas.append(
                (trajectory.latents[1:][valid_pairs] - trajectory.latents[:-1][valid_pairs])
                .float()
            )
    if not deltas:
        raise ValueError("trajectories contain no valid adjacent deltas")
    return torch.cat(deltas)


def _fit_projection(
    train_trajectories: list[Trajectory],
    *,
    projection_dim: int,
    max_train_transitions: int,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, Tensor], Tensor, Tensor, Tensor, int]:
    current, following, actions = _transition_tensors(train_trajectories)
    indices = _limited_indices(current.shape[0], max_train_transitions, seed)
    current = current[indices].to(device).flatten(1)
    following = following[indices].to(device).flatten(1)
    actions = actions[indices].to(device)
    feature_count = current.shape[1]
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    current_projection = torch.randn(
        feature_count,
        projection_dim,
        generator=generator,
        device=device,
    ) / projection_dim**0.5
    following_projection = torch.randn(
        feature_count,
        projection_dim,
        generator=generator,
        device=device,
    ) / projection_dim**0.5
    models = {
        "current_mean": current.mean(dim=0),
        "current_std": current.std(dim=0, unbiased=False).clamp_min(1e-6),
        "following_mean": following.mean(dim=0),
        "following_std": following.std(dim=0, unbiased=False).clamp_min(1e-6),
        "current_projection": current_projection,
        "following_projection": following_projection,
    }
    current_projected, following_projected = _project_flat(
        current, following, models
    )
    return (
        models,
        current_projected,
        following_projected,
        actions,
        current.shape[0],
    )


def _project_flat(
    current: Tensor,
    following: Tensor,
    models: dict[str, Tensor],
) -> tuple[Tensor, Tensor]:
    current_projected = (
        (current - models["current_mean"]) / models["current_std"]
    ) @ models["current_projection"]
    following_projected = (
        (following - models["following_mean"]) / models["following_std"]
    ) @ models["following_projection"]
    return current_projected, following_projected


def _project_transitions(
    current: Tensor,
    following: Tensor,
    models: dict[str, Tensor],
) -> tuple[Tensor, Tensor]:
    current = current.to(models["current_mean"].device).flatten(1)
    following = following.to(models["following_mean"].device).flatten(1)
    return _project_flat(current, following, models)


def _partial_r2(target: Tensor, prediction: Tensor, baseline: Tensor) -> float:
    residual = float((target - prediction).square().sum())
    baseline_residual = float((target - baseline).square().sum())
    if baseline_residual == 0.0:
        return 0.0
    return 1.0 - residual / baseline_residual


def _fit_tuned_ridge(
    features_train: Tensor,
    targets_train: Tensor,
    features_calibration: Tensor,
    targets_calibration: Tensor,
    ridges: Sequence[float],
) -> tuple[dict[str, Tensor], dict[str, object]]:
    candidates = []
    best: dict[str, Tensor] | None = None
    best_ridge = None
    best_loss = math.inf
    for ridge in ridges:
        candidate = _fit_ridge(features_train, targets_train, float(ridge))
        calibration_loss = float(
            (_ridge_predict(candidate, features_calibration) - targets_calibration)
            .square()
            .mean()
        )
        candidates.append(
            {"ridge": float(ridge), "calibration_mse": calibration_loss}
        )
        if calibration_loss < best_loss:
            best_loss = calibration_loss
            best = candidate
            best_ridge = float(ridge)
    if best is None or best_ridge is None:
        raise ValueError("ridge tuning requires at least one positive candidate")
    return best, {
        "selected_ridge": best_ridge,
        "calibration_mse": best_loss,
        "candidates": candidates,
        "fit_split": "train",
        "selection_split": "calibration",
    }


def _ranking_metrics(
    prediction: Tensor,
    target: Tensor,
    batch_size: int,
) -> dict[str, float | int]:
    if batch_size < 2:
        raise ValueError("ranking batch size must be at least two")
    reciprocal_ranks = []
    top_one = []
    top_five = []
    chance = []
    for start in range(0, prediction.shape[0], batch_size):
        stop = min(start + batch_size, prediction.shape[0])
        if stop - start < 2:
            continue
        predicted = torch.nn.functional.normalize(prediction[start:stop], dim=-1)
        candidates = torch.nn.functional.normalize(target[start:stop], dim=-1)
        similarities = predicted @ candidates.T
        true_scores = similarities.diagonal().unsqueeze(1)
        ranks = (similarities > true_scores).sum(dim=1) + 1
        reciprocal_ranks.append(ranks.float().reciprocal())
        top_one.append((ranks == 1).float())
        top_five.append((ranks <= 5).float())
        chance.append(torch.full_like(ranks.float(), 1.0 / (stop - start))
        )
    if not reciprocal_ranks:
        raise ValueError("next-state ranking requires at least two evaluation transitions")
    return {
        "count": sum(values.numel() for values in top_one),
        "top1": float(torch.cat(top_one).mean()),
        "top5": float(torch.cat(top_five).mean()),
        "mean_reciprocal_rank": float(torch.cat(reciprocal_ranks).mean()),
        "mean_chance_top1": float(torch.cat(chance).mean()),
    }


def evaluate_representation_cache(
    cache_dir: str | Path,
    *,
    split: str,
    train_cache: str | Path | None = None,
    seed: int = 0,
    projection_dim: int = 256,
    ridge: float = 1.0,
    ridge_grid: Sequence[float] | None = None,
    calibration_fraction: float = 0.2,
    max_train_transitions: int = 4096,
    max_eval_transitions: int = 2048,
    ranking_batch_size: int = 128,
    device: str | torch.device = "cpu",
) -> dict[str, object]:
    if split not in ("train", "calibration", "test"):
        raise ValueError("split must be train, calibration, or test")
    if projection_dim < 1 or max_train_transitions < 1 or max_eval_transitions < 1:
        raise ValueError("projection and transition limits must be positive")
    if not 0.0 <= calibration_fraction < 1.0:
        raise ValueError("calibration-fraction must be in [0, 1)")
    candidate_ridges = tuple(float(value) for value in (ridge_grid or (ridge,)))
    if not candidate_ridges or any(value <= 0.0 for value in candidate_ridges):
        raise ValueError("ridge candidates must be positive")
    resolved_device = torch.device(device)
    eval_trajectories = [
        item for item in load_trajectory_cache(cache_dir) if item.split == split
    ]
    train_source = cache_dir if train_cache is None else train_cache
    source_trajectories = load_trajectory_cache(train_source)
    train_trajectories = [item for item in source_trajectories if item.split == "train"]
    calibration_trajectories = [
        item for item in source_trajectories if item.split == "calibration"
    ]
    tuning_split_source = "calibration_split"
    if not calibration_trajectories:
        if len(train_trajectories) < 2:
            raise ValueError(
                "ridge tuning requires a calibration split or at least two train trajectories"
            )
        held_out = max(1, round(len(train_trajectories) * calibration_fraction))
        held_out = min(held_out, len(train_trajectories) - 1)
        calibration_trajectories = train_trajectories[-held_out:]
        train_trajectories = train_trajectories[:-held_out]
        tuning_split_source = "held_out_train_trajectories"
    if not train_trajectories or not eval_trajectories:
        raise ValueError("representation diagnostics require nonempty train and eval splits")
    models, train_current, train_following, train_actions, train_count = (
        _fit_projection(
            train_trajectories,
            projection_dim=projection_dim,
            max_train_transitions=max_train_transitions,
            seed=seed,
            device=resolved_device,
        )
    )
    calibration_current, calibration_following, calibration_actions = (
        _transition_tensors(calibration_trajectories)
    )
    calibration_current, calibration_following = _project_transitions(
        calibration_current, calibration_following, models
    )
    calibration_actions = calibration_actions.to(resolved_device)
    current, following, actions = _transition_tensors(eval_trajectories)
    indices = _limited_indices(current.shape[0], max_eval_transitions, seed + 2)
    current = current[indices]
    following = following[indices]
    actions = actions[indices]
    current_projected, following_projected = _project_transitions(
        current, following, models
    )
    actions = actions.to(resolved_device)
    generator = torch.Generator().manual_seed(seed + 3)
    shuffled_actions = actions[torch.randperm(actions.shape[0], generator=generator)]

    train_pair_features = torch.cat((train_current, train_following), dim=1)
    calibration_pair_features = torch.cat(
        (calibration_current, calibration_following), dim=1
    )
    train_action_features = torch.cat((train_current, train_actions), dim=1)
    calibration_action_features = torch.cat(
        (calibration_current, calibration_actions), dim=1
    )
    calibration_delta = calibration_following - calibration_current
    train_delta = train_following - train_current

    action_model, action_tuning = _fit_tuned_ridge(
        train_pair_features,
        train_actions,
        calibration_pair_features,
        calibration_actions,
        candidate_ridges,
    )
    dynamics_model, dynamics_tuning = _fit_tuned_ridge(
        train_action_features,
        train_following,
        calibration_action_features,
        calibration_following,
        candidate_ridges,
    )
    delta_model, delta_tuning = _fit_tuned_ridge(
        train_action_features,
        train_delta,
        calibration_action_features,
        calibration_delta,
        candidate_ridges,
    )
    delta_base_model, delta_base_tuning = _fit_tuned_ridge(
        train_current,
        train_delta,
        calibration_current,
        calibration_delta,
        candidate_ridges,
    )

    def refit(
        train_features: Tensor,
        calibration_features: Tensor,
        train_targets: Tensor,
        calibration_targets: Tensor,
        tuning: dict[str, object],
    ) -> dict[str, Tensor]:
        selected = float(tuning["selected_ridge"])
        return _fit_ridge(
            torch.cat((train_features, calibration_features), dim=0),
            torch.cat((train_targets, calibration_targets), dim=0),
            selected,
        )

    action_model = refit(
        train_pair_features,
        calibration_pair_features,
        train_actions,
        calibration_actions,
        action_tuning,
    )
    dynamics_model = refit(
        train_action_features,
        calibration_action_features,
        train_following,
        calibration_following,
        dynamics_tuning,
    )
    delta_model = refit(
        train_action_features,
        calibration_action_features,
        train_delta,
        calibration_delta,
        delta_tuning,
    )
    delta_base_model = refit(
        train_current,
        calibration_current,
        train_delta,
        calibration_delta,
        delta_base_tuning,
    )

    action_prediction = _ridge_predict(
        action_model,
        torch.cat((current_projected, following_projected), dim=1),
    )
    true_dynamics = _ridge_predict(
        dynamics_model,
        torch.cat((current_projected, actions), dim=1),
    )
    shuffled_dynamics = _ridge_predict(
        dynamics_model,
        torch.cat((current_projected, shuffled_actions), dim=1),
    )
    delta_target = following_projected - current_projected
    delta_prediction = _ridge_predict(
        delta_model,
        torch.cat((current_projected, actions), dim=1),
    )
    delta_shuffled = _ridge_predict(
        delta_model,
        torch.cat((current_projected, shuffled_actions), dim=1),
    )
    delta_baseline = _ridge_predict(delta_base_model, current_projected)
    true_cosine = _cosine_rows(true_dynamics, following_projected)
    shuffled_cosine = _cosine_rows(shuffled_dynamics, following_projected)
    state_limit = max_eval_transitions
    states = torch.cat([item.latents for item in eval_trajectories])
    state_indices = _limited_indices(states.shape[0], state_limit, seed + 4)
    states = states[state_indices].to(resolved_device)
    delta_states = _delta_states(eval_trajectories)
    return {
        "cache": str(Path(cache_dir).resolve()),
        "train_cache": str(Path(train_source).resolve()),
        "split": split,
        "train_trajectories": len(train_trajectories),
        "calibration_trajectories": len(calibration_trajectories),
        "eval_trajectories": len(eval_trajectories),
        "train_transitions": train_count,
        "calibration_transitions": calibration_current.shape[0],
        "eval_transitions": current.shape[0],
        "adjacent_frame": _adjacent_cosine(eval_trajectories),
        "latent_variance": float(states.var(dim=0, unbiased=False).mean()),
        "latent_scale": _latent_scale(eval_trajectories),
        "effective_rank": _effective_rank(states),
        "delta_effective_rank": _effective_rank(delta_states),
        "action_predictability": {
            "r2": _r2(actions, action_prediction),
            "shuffled_action_r2": _r2(shuffled_actions, action_prediction),
            "counterfactual_sensitivity": _r2(actions, action_prediction)
            - _r2(shuffled_actions, action_prediction),
        },
        "dynamics": {
            "true_action_cosine": float(true_cosine.mean()),
            "shuffled_action_cosine": float(shuffled_cosine.mean()),
            "counterfactual_action_sensitivity": float(
                (true_cosine - shuffled_cosine).mean()
            ),
            "delta_r2": _r2(delta_target, delta_prediction),
            "delta_base_r2": _r2(delta_target, delta_baseline),
            "delta_action_partial_r2": _partial_r2(
                delta_target, delta_prediction, delta_baseline
            ),
            "delta_shuffled_partial_r2": _partial_r2(
                delta_target, delta_shuffled, delta_baseline
            ),
            "delta_counterfactual_sensitivity": _partial_r2(
                delta_target, delta_prediction, delta_baseline
            )
            - _partial_r2(delta_target, delta_shuffled, delta_baseline),
        },
        "next_state_ranking": _ranking_metrics(
            true_dynamics,
            following_projected,
            ranking_batch_size,
        ),
        "protocol": {
            "seed": seed,
            "projection_dim": projection_dim,
            "ridge": ridge,
            "ridge_grid": list(candidate_ridges),
            "max_train_transitions": max_train_transitions,
            "max_eval_transitions": max_eval_transitions,
            "fit_split": "train",
            "tuning_split_source": tuning_split_source,
            "calibration_fraction": calibration_fraction,
            "action_tuning": action_tuning,
            "dynamics_tuning": dynamics_tuning,
            "delta_tuning": delta_tuning,
            "delta_base_tuning": delta_base_tuning,
        },
    }


def _ceiling_episode_splits(
    train_dataset: Mapping[str, object],
    validation_dataset: Mapping[str, object] | None,
    *,
    trajectory_id_prefix: str,
    calibration_fraction: float,
    split_seed: int,
    max_trajectories: int,
    skip_trajectories: int,
) -> dict[str, list[tuple[int, int]]]:
    ranges = list(
        islice(
            transition_dataset_episode_ranges(train_dataset),
            skip_trajectories,
            skip_trajectories + max_trajectories,
        )
    )
    if not ranges:
        raise ValueError("ceiling probe found no train episodes")
    splits: dict[str, list[tuple[int, int]]] = {
        "train": [],
        "calibration": [],
        "test": [],
    }
    for start, stop in ranges:
        trajectory_id = f"{trajectory_id_prefix}-{start:08d}-{stop:08d}"
        split = resolve_trajectory_split(
            trajectory_id,
            "train",
            calibration_fraction,
            split_seed,
        )
        splits[split].append((start, stop))
    if not splits["calibration"]:
        held_out = max(1, round(len(splits["train"]) * 0.2))
        held_out = min(held_out, len(splits["train"]) - 1)
        if held_out < 1:
            raise ValueError("ceiling probe needs at least two train episodes")
        splits["calibration"] = splits["train"][-held_out:]
        splits["train"] = splits["train"][:-held_out]
    if validation_dataset is not None:
        splits["test"] = list(
            islice(
                transition_dataset_episode_ranges(validation_dataset),
                0,
                max_trajectories,
            )
        )
    if not splits["test"]:
        raise ValueError("ceiling probe requires a nonempty validation split")
    return splits


@torch.no_grad()
def _ceiling_trajectories(
    backbone: nn.Module,
    dataset: Mapping[str, object],
    ranges: list[tuple[int, int]],
    *,
    trajectory_id_prefix: str,
    split: str,
    limit: int,
    seed: int,
    batch_size: int,
    device: torch.device,
) -> list[Trajectory]:
    if limit < 1:
        raise ValueError("ceiling trajectory limit must be positive")
    selection = _limited_indices(len(ranges), limit, seed)
    observations = dataset["observations"]
    actions = dataset["actions"]
    trajectories = []
    for index in selection.tolist():
        start, stop = ranges[index]
        frames = torch.as_tensor(observations[start:stop])
        if frames.dtype == torch.uint8:
            frames = frames.float().div(255.0)
        else:
            frames = frames.float()
        frames = frames.permute(0, 3, 1, 2)
        pooled = []
        for offset in range(0, frames.shape[0], batch_size):
            batch = frames[offset : offset + batch_size].to(device)
            tokens = backbone(batch)
            if not isinstance(tokens, Tensor) or tokens.ndim != 3:
                raise ValueError("backbone must return patch tokens shaped [B, L, D]")
            pooled.append(tokens.float().mean(dim=1).cpu())
        latent = torch.cat(pooled, dim=0).unsqueeze(1)
        trajectory_actions = torch.as_tensor(
            actions[start:stop], dtype=torch.float32
        )[: latent.shape[0]]
        trajectories.append(
            Trajectory(
                latents=latent,
                actions=trajectory_actions,
                trajectory_id=f"{trajectory_id_prefix}-{split}-{start:08d}-{stop:08d}",
                split=split,
            )
        )
    if not trajectories:
        raise ValueError(f"ceiling probe found no {split} trajectories")
    return trajectories


def _aggregate_ceiling(values: Sequence[float]) -> dict[str, object]:
    tensor = torch.tensor(list(values), dtype=torch.float32)
    return {
        "mean": float(tensor.mean()),
        "std": float(tensor.std(unbiased=False)) if tensor.numel() > 1 else 0.0,
        "min": float(tensor.min()),
        "max": float(tensor.max()),
        "values": [float(value) for value in tensor],
    }


def evaluate_backbone_ceiling(
    backbone: nn.Module,
    train_dataset: Mapping[str, object],
    validation_dataset: Mapping[str, object] | None,
    *,
    trajectory_id_prefix: str,
    calibration_fraction: float = 0.2,
    split_seed: int = 0,
    seeds: Sequence[int] = (0, 1, 2),
    max_trajectories: int = 48,
    skip_trajectories: int = 0,
    trajectory_limit: int = 8,
    batch_size: int = 8,
    ridge_grid: Sequence[float] = (0.1, 1.0, 10.0, 100.0),
    device: str | torch.device = "cpu",
) -> dict[str, object]:
    """Measure the frozen-backbone ceiling for the canary gates.

    The probe reports the same temporal metrics as the pooled-latent
    diagnostics, but computed on mean-pooled frozen patch tokens. It is the
    reference for pre-registered relative gates, not a model result.
    """
    resolved_device = torch.device(device)
    if max_trajectories < 2 or trajectory_limit < 2:
        raise ValueError("ceiling probe requires at least two episodes per split")
    if batch_size < 1:
        raise ValueError("ceiling batch size must be positive")
    candidate_ridges = tuple(float(value) for value in ridge_grid)
    if not candidate_ridges or any(value <= 0.0 for value in candidate_ridges):
        raise ValueError("ridge candidates must be positive")
    if not 0.0 <= calibration_fraction < 1.0:
        raise ValueError("calibration-fraction must be in [0, 1)")
    if not seeds:
        raise ValueError("ceiling probe requires at least one seed")
    splits = _ceiling_episode_splits(
        train_dataset,
        validation_dataset,
        trajectory_id_prefix=trajectory_id_prefix,
        calibration_fraction=calibration_fraction,
        split_seed=split_seed,
        max_trajectories=max_trajectories,
        skip_trajectories=skip_trajectories,
    )
    was_training = backbone.training
    backbone.eval()
    per_seed = []
    try:
        for seed in seeds:
            train_trajectories = _ceiling_trajectories(
                backbone,
                train_dataset,
                splits["train"],
                trajectory_id_prefix=trajectory_id_prefix,
                split="train",
                limit=trajectory_limit,
                seed=seed,
                batch_size=batch_size,
                device=resolved_device,
            )
            calibration_trajectories = _ceiling_trajectories(
                backbone,
                train_dataset,
                splits["calibration"],
                trajectory_id_prefix=trajectory_id_prefix,
                split="calibration",
                limit=trajectory_limit,
                seed=seed + 1000,
                batch_size=batch_size,
                device=resolved_device,
            )
            test_trajectories = _ceiling_trajectories(
                backbone,
                validation_dataset,
                splits["test"],
                trajectory_id_prefix=f"{trajectory_id_prefix}-val",
                split="test",
                limit=trajectory_limit,
                seed=seed + 2000,
                batch_size=batch_size,
                device=resolved_device,
            )
            test_states = torch.cat(
                [item.latents.squeeze(1) for item in test_trajectories]
            )
            effective_rank = _effective_rank_gram(test_states)
            adjacent = _adjacent_cosine(test_trajectories)

            train_current, train_following, train_actions = _transition_tensors(
                train_trajectories
            )
            calibration_current, calibration_following, calibration_actions = (
                _transition_tensors(calibration_trajectories)
            )
            test_current, test_following, test_actions = _transition_tensors(
                test_trajectories
            )
            train_current = train_current.flatten(1)
            train_following = train_following.flatten(1)
            calibration_current = calibration_current.flatten(1)
            calibration_following = calibration_following.flatten(1)
            test_current = test_current.flatten(1)
            test_following = test_following.flatten(1)
            feature_mean = train_current.mean(dim=0)
            feature_std = train_current.std(dim=0, unbiased=False).clamp_min(1e-6)

            def standardize(
                features: Tensor,
                mean: Tensor = feature_mean,
                std: Tensor = feature_std,
            ) -> Tensor:
                return (features - mean) / std

            train_current = standardize(train_current)
            calibration_current = standardize(calibration_current)
            test_current = standardize(test_current)
            train_following = standardize(train_following)
            calibration_following = standardize(calibration_following)
            test_following = standardize(test_following)

            train_pair = torch.cat((train_current, train_following), dim=1)
            calibration_pair = torch.cat(
                (calibration_current, calibration_following), dim=1
            )
            train_action_features = torch.cat((train_current, train_actions), dim=1)
            calibration_action_features = torch.cat(
                (calibration_current, calibration_actions), dim=1
            )
            test_action_features = torch.cat((test_current, test_actions), dim=1)
            train_delta = train_following - train_current
            calibration_delta = calibration_following - calibration_current
            test_delta = test_following - test_current

            action_model, action_tuning = _fit_tuned_ridge(
                train_pair,
                train_actions,
                calibration_pair,
                calibration_actions,
                candidate_ridges,
            )
            delta_model, delta_tuning = _fit_tuned_ridge(
                train_action_features,
                train_delta,
                calibration_action_features,
                calibration_delta,
                candidate_ridges,
            )
            base_model, base_tuning = _fit_tuned_ridge(
                train_current,
                train_delta,
                calibration_current,
                calibration_delta,
                candidate_ridges,
            )
            action_model = _fit_ridge(
                torch.cat((train_pair, calibration_pair), dim=0),
                torch.cat((train_actions, calibration_actions), dim=0),
                float(action_tuning["selected_ridge"]),
            )
            delta_model = _fit_ridge(
                torch.cat((train_action_features, calibration_action_features), dim=0),
                torch.cat((train_delta, calibration_delta), dim=0),
                float(delta_tuning["selected_ridge"]),
            )
            base_model = _fit_ridge(
                torch.cat((train_current, calibration_current), dim=0),
                torch.cat((train_delta, calibration_delta), dim=0),
                float(base_tuning["selected_ridge"]),
            )
            test_delta_prediction = _ridge_predict(delta_model, test_action_features)
            test_delta_baseline = _ridge_predict(base_model, test_current)
            test_action_prediction = _ridge_predict(action_model, torch.cat(
                (test_current, test_following), dim=1
            ))
            per_seed.append(
                {
                    "seed": int(seed),
                    "effective_rank_normalized": effective_rank[
                        "normalized_by_latent_dim"
                    ],
                    "adjacent_frame_cosine": adjacent["mean"],
                    "centered_adjacent_cosine": adjacent["centered_mean"],
                    "delta_norm_ratio": adjacent["delta_norm_ratio"],
                    "action_predictability_r2": _r2(
                        test_actions, test_action_prediction
                    ),
                    "delta_action_partial_r2": _partial_r2(
                        test_delta, test_delta_prediction, test_delta_baseline
                    ),
                    "selected_ridge": float(delta_tuning["selected_ridge"]),
                    "train_transitions": train_current.shape[0],
                    "calibration_transitions": calibration_current.shape[0],
                    "test_transitions": test_current.shape[0],
                }
            )
    finally:
        backbone.train(was_training)

    metric_names = (
        "effective_rank_normalized",
        "adjacent_frame_cosine",
        "centered_adjacent_cosine",
        "delta_norm_ratio",
        "action_predictability_r2",
        "delta_action_partial_r2",
    )
    aggregate = {
        name: _aggregate_ceiling([row[name] for row in per_seed])
        for name in metric_names
    }
    return {
        "evidence_status": "frozen_backbone_ceiling_probe",
        "seeds": [int(seed) for seed in seeds],
        "per_seed": per_seed,
        "aggregate": aggregate,
        "protocol": {
            "trajectory_id_prefix": trajectory_id_prefix,
            "calibration_fraction": calibration_fraction,
            "split_seed": split_seed,
            "max_trajectories": max_trajectories,
            "skip_trajectories": skip_trajectories,
            "trajectory_limit": trajectory_limit,
            "batch_size": batch_size,
            "ridge_grid": list(candidate_ridges),
            "pooling": "mean_patch_tokens",
            "fit_split": "train",
            "selection_split": "calibration",
            "eval_split": "test",
            "split_counts": {name: len(ranges) for name, ranges in splits.items()},
        },
    }


def _vicreg_loss(
    states: Tensor,
) -> tuple[Tensor, Tensor]:
    if states.ndim != 3 or states.shape[0] < 2:
        return states.new_zeros(()), states.new_zeros(())
    centered = states - states.mean(dim=0, keepdim=True)
    variance = centered.square().mean(dim=0)
    std = (variance + 1e-6).sqrt()
    variance_loss = torch.nn.functional.relu(1.0 - std).mean()
    normalized = centered / std.detach().unsqueeze(0)
    covariance_losses = []
    for token_index in range(states.shape[1]):
        token_values = normalized[:, token_index]
        covariance = token_values.T @ token_values / (states.shape[0] - 1)
        diagonal = covariance.diagonal()
        off_diagonal = covariance.pow(2).sum() - diagonal.pow(2).sum()
        denominator = max(states.shape[2] * (states.shape[2] - 1), 1)
        covariance_losses.append(off_diagonal / denominator)
    covariance_loss = torch.stack(covariance_losses).mean()
    return variance_loss, covariance_loss


def train_action_supervised_pooler(
    backbone: nn.Module,
    pooler: CrossAttentionPooler,
    dataset: Mapping[str, object],
    *,
    trajectory_id_prefix: str,
    calibration_fraction: float,
    split_seed: int,
    steps: int,
    batch_size: int,
    learning_rate: float,
    grad_clip: float,
    seed: int,
    device: str | torch.device,
    max_trajectories: int | None = None,
    skip_trajectories: int = 0,
    inverse_pair_weight: float = 0.25,
    inverse_delta_weight: float = 1.0,
    forward_weight: float = 0.5,
    variance_weight: float = 4.0,
    covariance_weight: float = 8.0,
) -> dict[str, object]:
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch-size must be positive")
    if learning_rate <= 0.0 or grad_clip <= 0.0:
        raise ValueError("learning-rate and grad-clip must be positive")
    if max_trajectories is not None and max_trajectories < 1:
        raise ValueError("max-trajectories must be positive")
    if skip_trajectories < 0:
        raise ValueError("skip-trajectories must be nonnegative")
    objective_weights = (
        inverse_pair_weight,
        inverse_delta_weight,
        forward_weight,
        variance_weight,
        covariance_weight,
    )
    try:
        numeric_objective_weights = [float(weight) for weight in objective_weights]
    except (TypeError, ValueError) as error:
        raise ValueError("pooler objective weights must be finite and non-negative") from error
    if not all(
        math.isfinite(weight) and weight >= 0.0 for weight in numeric_objective_weights
    ):
        raise ValueError("pooler objective weights must be finite and non-negative")
    resolved_device = torch.device(device)
    ranges = transition_dataset_episode_ranges(dataset)
    if max_trajectories is not None:
        ranges = islice(ranges, skip_trajectories, skip_trajectories + max_trajectories)
    else:
        ranges = islice(ranges, skip_trajectories, None)
    transition_indices = []
    train_trajectories = 0
    calibration_trajectories = 0
    for start, stop in ranges:
        trajectory_id = f"{trajectory_id_prefix}-{start:08d}-{stop:08d}"
        split = resolve_trajectory_split(
            trajectory_id,
            "train",
            calibration_fraction,
            split_seed,
        )
        if split == "train":
            train_trajectories += 1
            transition_indices.extend(range(start, stop - 1))
        else:
            calibration_trajectories += 1
    if not transition_indices:
        raise ValueError("action-supervised pooler training found no train transitions")
    if batch_size == 1 and (variance_weight > 0 or covariance_weight > 0):
        raise ValueError("pooler batch-size must be at least two for rank regularization")
    observations = dataset["observations"]
    raw_actions = dataset["actions"]
    selected_actions = torch.as_tensor(
        raw_actions[transition_indices], dtype=torch.float32
    )
    action_mean = selected_actions.mean(dim=0).to(resolved_device)
    action_std = selected_actions.std(dim=0, unbiased=False).clamp_min(1e-6).to(
        resolved_device
    )
    latent_tokens = int(pooler.latent_queries.shape[1])
    latent_dim = int(pooler.latent_queries.shape[2])
    latent_features = latent_tokens * latent_dim
    action_dim = int(selected_actions.shape[1])
    pair_action_head = nn.Linear(2 * latent_features, action_dim).to(
        device=resolved_device, dtype=torch.float32
    )
    delta_action_head = nn.Linear(latent_features, action_dim).to(
        device=resolved_device, dtype=torch.float32
    )
    forward_delta_head = nn.Sequential(
        nn.Linear(latent_features + action_dim, latent_features),
        nn.GELU(),
        nn.Linear(latent_features, latent_features),
    ).to(device=resolved_device, dtype=torch.float32)
    checkpoint_dtype = pooler.latent_queries.dtype
    pooler.to(device=resolved_device, dtype=torch.float32).train()
    backbone.to(resolved_device).eval()
    parameters = (
        list(pooler.parameters())
        + list(pair_action_head.parameters())
        + list(delta_action_head.parameters())
        + list(forward_delta_head.parameters())
    )
    optimizer = torch.optim.AdamW(
        parameters,
        lr=learning_rate,
    )
    generator = torch.Generator().manual_seed(seed)
    component_names = (
        "inverse_pair",
        "inverse_delta",
        "forward_delta",
        "variance",
        "covariance",
    )
    losses = {name: [] for name in component_names}
    weighted_losses = {
        name: []
        for name in (
            "inverse_pair",
            "inverse_delta",
            "forward_delta",
            "variance",
            "covariance",
            "total",
        )
    }
    for step in range(steps):
        sampled = torch.randint(
            len(transition_indices),
            (batch_size,),
            generator=generator,
        ).tolist()
        indices = [transition_indices[index] for index in sampled]
        current_images = torch.as_tensor(observations[indices])
        following_images = torch.as_tensor(observations[[index + 1 for index in indices]])
        if current_images.dtype == torch.uint8:
            current_images = current_images.float().div(255.0)
        else:
            current_images = current_images.float()
        if following_images.dtype == torch.uint8:
            following_images = following_images.float().div(255.0)
        else:
            following_images = following_images.float()
        current_images = current_images.permute(0, 3, 1, 2).to(resolved_device)
        following_images = following_images.permute(0, 3, 1, 2).to(resolved_device)
        with torch.no_grad():
            current_patches = backbone(current_images).to(torch.float32)
            following_patches = backbone(following_images).to(torch.float32)
        current_latents = pooler(current_patches)
        following_latents = pooler(following_patches)
        current_flat = current_latents.flatten(1)
        following_flat = following_latents.flatten(1)
        latent_delta = following_flat - current_flat
        target_actions = (
            torch.as_tensor(raw_actions[indices], dtype=torch.float32).to(resolved_device)
            - action_mean
        ) / action_std
        with torch.no_grad():
            delta_std = latent_delta.std(dim=0, unbiased=False).clamp_min(1e-6)
            forward_target = latent_delta / delta_std
        inverse_pair_loss = torch.nn.functional.mse_loss(
            pair_action_head(torch.cat((current_flat, following_flat), dim=1)),
            target_actions,
        )
        inverse_delta_loss = torch.nn.functional.mse_loss(
            delta_action_head(latent_delta),
            target_actions,
        )
        forward_delta_loss = torch.nn.functional.mse_loss(
            forward_delta_head(torch.cat((current_flat, target_actions), dim=1)),
            forward_target,
        )
        variance_loss, covariance_loss = _vicreg_loss(
            torch.cat((current_latents, following_latents), dim=0)
        )
        weighted_variance = variance_weight * variance_loss
        weighted_covariance = covariance_weight * covariance_loss
        loss = (
            inverse_pair_weight * inverse_pair_loss
            + inverse_delta_weight * inverse_delta_loss
            + forward_weight * forward_delta_loss
            + weighted_variance
            + weighted_covariance
        )
        step_components = {
            "inverse_pair": inverse_pair_loss,
            "inverse_delta": inverse_delta_loss,
            "forward_delta": forward_delta_loss,
            "variance": variance_loss,
            "covariance": covariance_loss,
        }
        step_weighted_components = {
            "inverse_pair": inverse_pair_weight * inverse_pair_loss,
            "inverse_delta": inverse_delta_weight * inverse_delta_loss,
            "forward_delta": forward_weight * forward_delta_loss,
            "variance": weighted_variance,
            "covariance": weighted_covariance,
            "total": loss,
        }
        if not all(
            bool(torch.isfinite(value))
            for value in (*step_components.values(), *step_weighted_components.values())
        ):
            raise FloatingPointError(
                f"non-finite action-supervised pooler loss at step {step + 1}"
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, grad_clip)
        optimizer.step()
        for name, value in step_components.items():
            losses[name].append(float(value.detach().cpu()))
        for name, value in step_weighted_components.items():
            weighted_losses[name].append(float(value.detach().cpu()))
        final_batch = torch.cat((current_latents, following_latents), dim=0).detach()
    pooler.to(device=resolved_device, dtype=checkpoint_dtype).eval()
    if not all(bool(torch.isfinite(parameter).all()) for parameter in parameters):
        raise FloatingPointError(
            "non-finite action-supervised pooler parameters after training"
        )
    return {
        "steps": steps,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "grad_clip": grad_clip,
        "seed": seed,
        "train_trajectories": train_trajectories,
        "calibration_trajectories_excluded": calibration_trajectories,
        "train_transitions": len(transition_indices),
        "mean_action_mse": sum(losses["inverse_pair"]) / len(losses["inverse_pair"]),
        "final_action_mse": losses["inverse_pair"][-1],
        "mean_loss": sum(weighted_losses["total"]) / len(weighted_losses["total"]),
        "final_loss": weighted_losses["total"][-1],
        "mean_loss_components": {
            name: sum(values) / len(values) for name, values in losses.items()
        },
        "final_loss_components": {name: values[-1] for name, values in losses.items()},
        "mean_weighted_loss_components": {
            name: sum(values) / len(values)
            for name, values in weighted_losses.items()
        },
        "final_weighted_loss_components": {
            name: values[-1] for name, values in weighted_losses.items()
        },
        "loss_component_identity": (
            "mean_loss_components are unweighted; "
            "mean_weighted_loss_components sum to the total"
        ),
        "pooler_output_scale": {
            "final_batch_within_sample_std": float(
                final_batch.permute(1, 0, 2)
                .reshape(final_batch.shape[1], -1)
                .std(dim=1, unbiased=False)
                .mean()
            ),
            "final_batch_mean_frame_norm": float(
                final_batch.flatten(1).norm(dim=1).mean()
            ),
            "vicreg_variance_floor_std": 1e-3,
            "vicreg_variance_component_saturated": (
                sum(losses["variance"]) / len(losses["variance"]) > 0.5
            ),
        },
        "objective_weights": {
            "inverse_pair_weight": inverse_pair_weight,
            "inverse_delta_weight": inverse_delta_weight,
            "forward_weight": forward_weight,
            "variance_weight": variance_weight,
            "covariance_weight": covariance_weight,
        },
        "objective": (
            "adjacent_inverse_plus_delta_inverse_plus_forward_delta_plus_vicreg"
        ),
        "calibration_fraction": calibration_fraction,
        "split_seed": split_seed,
    }
