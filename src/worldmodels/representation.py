from __future__ import annotations

import math
from collections.abc import Mapping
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


def _adjacent_cosine(trajectories: list[Trajectory]) -> dict[str, float | int]:
    values = []
    for trajectory in trajectories:
        valid_pairs = trajectory.valids[:-1] & trajectory.valids[1:]
        if bool(valid_pairs.any()):
            values.append(
                _cosine_rows(
                    trajectory.latents[:-1][valid_pairs],
                    trajectory.latents[1:][valid_pairs],
                )
            )
    if not values:
        raise ValueError("trajectories contain no valid adjacent frames")
    combined = torch.cat(values)
    return {"mean": float(combined.mean()), "count": combined.numel()}


def _fit_representation_models(
    train_trajectories: list[Trajectory],
    *,
    projection_dim: int,
    ridge: float,
    max_train_transitions: int,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, Tensor], int]:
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
    current_mean = current.mean(dim=0)
    following_mean = following.mean(dim=0)
    current_std = current.std(dim=0, unbiased=False).clamp_min(1e-6)
    following_std = following.std(dim=0, unbiased=False).clamp_min(1e-6)
    current_projected = ((current - current_mean) / current_std) @ current_projection
    following_projected = (
        (following - following_mean) / following_std
    ) @ following_projection
    action_model = _fit_ridge(
        torch.cat((current_projected, following_projected), dim=1),
        actions,
        ridge,
    )
    dynamics_model = _fit_ridge(
        torch.cat((current_projected, actions), dim=1),
        following_projected,
        ridge,
    )
    return (
        {
            "current_mean": current_mean,
            "current_std": current_std,
            "following_mean": following_mean,
            "following_std": following_std,
            "current_projection": current_projection,
            "following_projection": following_projection,
            "action_model": action_model,
            "dynamics_model": dynamics_model,
        },
        current.shape[0],
    )


def _project_transitions(
    current: Tensor,
    following: Tensor,
    models: dict[str, Tensor],
) -> tuple[Tensor, Tensor]:
    current = current.to(models["current_mean"].device).flatten(1)
    following = following.to(models["following_mean"].device).flatten(1)
    current_projected = (
        (current - models["current_mean"]) / models["current_std"]
    ) @ models["current_projection"]
    following_projected = (
        (following - models["following_mean"]) / models["following_std"]
    ) @ models["following_projection"]
    return current_projected, following_projected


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
    max_train_transitions: int = 4096,
    max_eval_transitions: int = 2048,
    ranking_batch_size: int = 128,
    device: str | torch.device = "cpu",
) -> dict[str, object]:
    if split not in ("train", "calibration", "test"):
        raise ValueError("split must be train, calibration, or test")
    if projection_dim < 1 or max_train_transitions < 1 or max_eval_transitions < 1:
        raise ValueError("projection and transition limits must be positive")
    resolved_device = torch.device(device)
    eval_trajectories = [
        item for item in load_trajectory_cache(cache_dir) if item.split == split
    ]
    train_source = cache_dir if train_cache is None else train_cache
    train_trajectories = [
        item for item in load_trajectory_cache(train_source) if item.split == "train"
    ]
    if not train_trajectories or not eval_trajectories:
        raise ValueError("representation diagnostics require nonempty train and eval splits")
    models, train_count = _fit_representation_models(
        train_trajectories,
        projection_dim=projection_dim,
        ridge=ridge,
        max_train_transitions=max_train_transitions,
        seed=seed,
        device=resolved_device,
    )
    current, following, actions = _transition_tensors(eval_trajectories)
    indices = _limited_indices(current.shape[0], max_eval_transitions, seed + 2)
    current = current[indices]
    following = following[indices]
    actions = actions[indices]
    current_projected, following_projected = _project_transitions(
        current, following, models
    )
    action_prediction = _ridge_predict(
        models["action_model"],
        torch.cat((current_projected, following_projected), dim=1),
    )
    generator = torch.Generator().manual_seed(seed + 3)
    shuffled_actions = actions[torch.randperm(actions.shape[0], generator=generator)]
    true_dynamics = _ridge_predict(
        models["dynamics_model"],
        torch.cat((current_projected, actions.to(resolved_device)), dim=1),
    )
    shuffled_dynamics = _ridge_predict(
        models["dynamics_model"],
        torch.cat((current_projected, shuffled_actions.to(resolved_device)), dim=1),
    )
    true_cosine = _cosine_rows(true_dynamics, following_projected)
    shuffled_cosine = _cosine_rows(shuffled_dynamics, following_projected)
    state_limit = max_eval_transitions
    states = torch.cat([item.latents for item in eval_trajectories])
    state_indices = _limited_indices(states.shape[0], state_limit, seed + 4)
    states = states[state_indices].to(resolved_device)
    return {
        "cache": str(Path(cache_dir).resolve()),
        "train_cache": str(Path(train_source).resolve()),
        "split": split,
        "train_trajectories": len(train_trajectories),
        "eval_trajectories": len(eval_trajectories),
        "train_transitions": train_count,
        "eval_transitions": current.shape[0],
        "adjacent_frame": _adjacent_cosine(eval_trajectories),
        "latent_variance": float(states.var(dim=0, unbiased=False).mean()),
        "effective_rank": _effective_rank(states),
        "action_predictability": {
            "r2": _r2(actions.to(resolved_device), action_prediction),
            "shuffled_action_r2": _r2(
                shuffled_actions.to(resolved_device), action_prediction
            ),
            "counterfactual_sensitivity": _r2(actions.to(resolved_device), action_prediction)
            - _r2(shuffled_actions.to(resolved_device), action_prediction),
        },
        "dynamics": {
            "true_action_cosine": float(true_cosine.mean()),
            "shuffled_action_cosine": float(shuffled_cosine.mean()),
            "counterfactual_action_sensitivity": float(
                (true_cosine - shuffled_cosine).mean()
            ),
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
            "max_train_transitions": max_train_transitions,
            "max_eval_transitions": max_eval_transitions,
            "fit_split": "train",
        },
    }


def _vicreg_loss(
    states: Tensor,
    variance_weight: float,
    covariance_weight: float,
) -> tuple[Tensor, Tensor]:
    if states.ndim != 3 or states.shape[0] < 2:
        return states.new_zeros(()), states.new_zeros(())
    centered = states - states.mean(dim=0, keepdim=True)
    variance = centered.square().mean(dim=0)
    std = (variance + 1e-4).sqrt()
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
    return variance_weight * variance_loss, covariance_weight * covariance_loss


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
        ranges = islice(ranges, max_trajectories)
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
        "total",
    )
    losses = {name: [] for name in component_names}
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
            torch.cat((current_latents, following_latents), dim=0),
            variance_weight,
            covariance_weight,
        )
        loss = (
            inverse_pair_weight * inverse_pair_loss
            + inverse_delta_weight * inverse_delta_loss
            + forward_weight * forward_delta_loss
            + variance_loss
            + covariance_loss
        )
        step_components = {
            "inverse_pair": inverse_pair_loss,
            "inverse_delta": inverse_delta_loss,
            "forward_delta": forward_delta_loss,
            "variance": variance_loss,
            "covariance": covariance_loss,
            "total": loss,
        }
        if not all(bool(torch.isfinite(value)) for value in step_components.values()):
            raise FloatingPointError(
                f"non-finite action-supervised pooler loss at step {step + 1}"
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, grad_clip)
        optimizer.step()
        for name, value in step_components.items():
            losses[name].append(float(value.detach().cpu()))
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
        "mean_loss": sum(losses["total"]) / len(losses["total"]),
        "final_loss": losses["total"][-1],
        "mean_loss_components": {
            name: sum(values) / len(values) for name, values in losses.items()
        },
        "final_loss_components": {name: values[-1] for name, values in losses.items()},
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
