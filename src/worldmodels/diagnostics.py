from __future__ import annotations

import math
from collections.abc import Iterable
from statistics import mean

import torch
from torch import Tensor
from torch.nn import functional as F

from .calibration import auroc, pearson_correlation, select_stop_threshold
from .model import JumpPredictor
from .uncertainty import ManifoldIndex


def _cosine(prediction: Tensor, target: Tensor) -> Tensor:
    return F.cosine_similarity(prediction.flatten(1), target.flatten(1), dim=-1)


@torch.no_grad()
def compare_direct_and_iterated(
    model: JumpPredictor,
    z_t: Tensor,
    actions: Tensor,
    target: Tensor,
    horizon: int,
) -> dict[str, Tensor]:
    was_training = model.training
    model.eval()
    try:
        return _compare_direct_and_iterated(model, z_t, actions, target, horizon)
    finally:
        model.train(was_training)


def _compare_direct_and_iterated(
    model: JumpPredictor,
    z_t: Tensor,
    actions: Tensor,
    target: Tensor,
    horizon: int,
) -> dict[str, Tensor]:
    if horizon < 1 or horizon > model.config.max_horizon:
        raise ValueError("horizon must be between one and model max_horizon")
    if actions.shape[0] != z_t.shape[0] or actions.shape[-1] != model.config.action_dim:
        raise ValueError("actions do not match the batch or action dimension")
    if actions.shape[1] < horizon:
        raise ValueError("actions contain fewer steps than the requested horizon")

    batch_size = z_t.shape[0]
    direct_actions = torch.zeros(
        batch_size,
        model.config.max_horizon,
        model.config.action_dim,
        device=z_t.device,
        dtype=z_t.dtype,
    )
    direct_actions[:, :horizon] = actions[:, :horizon]
    direct_mask = torch.zeros(
        batch_size,
        model.config.max_horizon,
        device=z_t.device,
        dtype=torch.bool,
    )
    direct_mask[:, :horizon] = True
    direct_prediction = model(
        z_t,
        direct_actions,
        direct_mask,
        torch.full((batch_size,), horizon, dtype=torch.long, device=z_t.device),
    )

    current = z_t
    one_step_actions = torch.zeros_like(direct_actions)
    one_step_mask = torch.zeros_like(direct_mask)
    one_step_mask[:, 0] = True
    one_step_horizon = torch.ones(batch_size, dtype=torch.long, device=z_t.device)
    for step in range(horizon):
        one_step_actions[:, 0] = actions[:, step]
        prediction = model(
            current,
            one_step_actions,
            one_step_mask,
            one_step_horizon,
        )
        current = prediction.mu

    direct_cosine = _cosine(direct_prediction.mu, target)
    iterated_cosine = _cosine(current, target)
    return {
        "direct_cosine": direct_cosine,
        "iterated_cosine": iterated_cosine,
        "improvement": direct_cosine - iterated_cosine,
    }


def _finite_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


@torch.no_grad()
def evaluate_uncertainty_regimes(
    model: JumpPredictor,
    batches: Iterable[dict[str, Tensor]],
    device: torch.device | str,
    *,
    manifold_index: ManifoldIndex | None = None,
    ood_noise_std: float = 1.0,
    threshold_quantile: float = 0.85,
) -> dict[str, object]:
    if ood_noise_std < 0:
        raise ValueError("ood-noise-std must be nonnegative")
    if not 0.0 <= threshold_quantile <= 1.0:
        raise ValueError("threshold-quantile must be in [0, 1]")
    names = ("in_distribution", "shuffled_actions", "ood_state")
    values: dict[str, dict[str, list[Tensor]]] = {
        name: {
            "cosine": [],
            "l2": [],
            "uncertainty": [],
            "aleatoric": [],
            "drift": [],
            "inverse": [],
        }
        for name in names
    }
    was_training = model.training
    model.eval()
    try:
        for raw_batch in batches:
            batch = {name: value.to(device) for name, value in raw_batch.items()}
            actions = batch["actions"]
            mask = batch["action_mask"]
            horizons = batch["horizon"]
            positions = torch.arange(
                actions.shape[1],
                device=actions.device,
            ).unsqueeze(0)
            reverse_indices = (horizons.unsqueeze(1) - 1 - positions).clamp_min(0)
            reverse_indices = reverse_indices.unsqueeze(-1).expand_as(actions)
            shuffled_actions = (
                torch.gather(actions, 1, reverse_indices) * mask.unsqueeze(-1)
            )
            variants = {
                "in_distribution": (batch["z_t"], actions),
                "shuffled_actions": (batch["z_t"], shuffled_actions),
                "ood_state": (
                    batch["z_t"] + ood_noise_std * torch.randn_like(batch["z_t"]),
                    actions,
                ),
            }
            for name, (z_t, variant_actions) in variants.items():
                prediction = model(z_t, variant_actions, mask, horizons)
                target = batch["z_target"]
                aleatoric = prediction.log_var.exp().mean(dim=(1, 2))
                drift = (
                    manifold_index.cosine_drift(prediction.mu)
                    if manifold_index is not None
                    else torch.zeros_like(aleatoric)
                )
                uncertainty = aleatoric + model.config.manifold_weight * drift
                squared_inverse = (
                    prediction.inverse_actions - variant_actions
                ).square()
                inverse = (
                    (squared_inverse * mask.unsqueeze(-1)).sum(dim=(1, 2))
                    / mask.sum(dim=1).clamp_min(1)
                ).sqrt()
                regime = values[name]
                regime["cosine"].append(_cosine(prediction.mu, target).cpu())
                regime["l2"].append(
                    torch.linalg.vector_norm(prediction.mu - target, dim=(1, 2)).cpu()
                )
                regime["uncertainty"].append(uncertainty.cpu())
                regime["aleatoric"].append(aleatoric.cpu())
                regime["drift"].append(drift.cpu())
                regime["inverse"].append(inverse.cpu())
    finally:
        model.train(was_training)

    if not values["in_distribution"]["l2"]:
        raise ValueError("validation data iterator is empty")
    collected = {
        name: {metric: torch.cat(items) for metric, items in regime.items()}
        for name, regime in values.items()
    }
    summary: dict[str, object] = {}
    for name, regime in collected.items():
        summary[name] = {
            "count": regime["l2"].numel(),
            "mean_cosine": float(regime["cosine"].mean()),
            "mean_l2": float(regime["l2"].mean()),
            "mean_uncertainty": float(regime["uncertainty"].mean()),
            "mean_aleatoric_variance": float(regime["aleatoric"].mean()),
            "mean_manifold_drift": float(regime["drift"].mean()),
            "mean_inverse_rmse": float(regime["inverse"].mean()),
            "uncertainty_error_correlation": _finite_or_none(
                pearson_correlation(regime["uncertainty"], regime["l2"])
            ),
        }

    def detection_auroc(positive_names: tuple[str, ...]) -> float | None:
        scores = torch.cat(
            [collected["in_distribution"]["uncertainty"]]
            + [collected[name]["uncertainty"] for name in positive_names]
        )
        labels = torch.cat(
            [
                torch.zeros(collected["in_distribution"]["uncertainty"].numel()),
                *[
                    torch.ones(collected[name]["uncertainty"].numel())
                    for name in positive_names
                ],
            ]
        )
        return _finite_or_none(auroc(scores, labels.float()))

    return {
        "sample_count": sum(
            int(regime["l2"].numel()) for regime in collected.values()
        ),
        "ood_noise_std": ood_noise_std,
        "regimes": summary,
        "shuffled_action_detection_auroc": detection_auroc(("shuffled_actions",)),
        "ood_state_detection_auroc": detection_auroc(("ood_state",)),
        "combined_corruption_detection_auroc": detection_auroc(
            ("shuffled_actions", "ood_state")
        ),
        "stop_threshold": select_stop_threshold(
            collected["in_distribution"]["uncertainty"],
            threshold_quantile,
        ),
        "stop_threshold_source": "in_distribution_validation",
    }


@torch.no_grad()
def evaluate_latent_batches(
    model: JumpPredictor,
    batches: Iterable[dict[str, Tensor]],
    device: torch.device | str,
    *,
    manifold_index: ManifoldIndex | None = None,
    compare_iterated: bool = False,
    divergence_quantile: float = 0.85,
    threshold_quantile: float = 0.85,
) -> dict[str, object]:
    if not 0.0 <= divergence_quantile <= 1.0:
        raise ValueError("divergence-quantile must be in [0, 1]")
    if not 0.0 <= threshold_quantile <= 1.0:
        raise ValueError("threshold-quantile must be in [0, 1]")
    was_training = model.training
    model.eval()
    cosine_values: list[Tensor] = []
    error_values: list[Tensor] = []
    uncertainty_values: list[Tensor] = []
    inverse_values: list[Tensor] = []
    per_horizon: dict[int, dict[str, list[float]]] = {}
    try:
        for raw_batch in batches:
            batch = {name: value.to(device) for name, value in raw_batch.items()}
            prediction = model(
                batch["z_t"],
                batch["actions"],
                batch["action_mask"],
                batch["horizon"],
            )
            target = batch["z_target"]
            cosine_values.append(_cosine(prediction.mu, target).cpu())
            error_values.append(
                torch.linalg.vector_norm(prediction.mu - target, dim=(1, 2)).cpu()
            )
            aleatoric = prediction.log_var.exp().mean(dim=(1, 2))
            if manifold_index is None:
                uncertainty = aleatoric
            else:
                drift = manifold_index.cosine_drift(prediction.mu)
                uncertainty = aleatoric + model.config.manifold_weight * drift
            uncertainty_values.append(uncertainty.cpu())
            mask = batch["action_mask"].unsqueeze(-1)
            squared_inverse = (prediction.inverse_actions - batch["actions"]).square()
            inverse_values.append(
                (
                    (squared_inverse * mask).sum(dim=(1, 2))
                    / mask.sum(dim=(1, 2)).clamp_min(1)
                )
                .sqrt()
                .cpu()
            )
            for horizon in batch["horizon"].unique().tolist():
                selected = batch["horizon"] == horizon
                stats = per_horizon.setdefault(
                    int(horizon),
                    {
                        "cosine": [],
                        "l2": [],
                        "uncertainty": [],
                        "iterated_cosine": [],
                        "improvement": [],
                    },
                )
                stats["cosine"].extend(cosine_values[-1][selected.cpu()].tolist())
                stats["l2"].extend(error_values[-1][selected.cpu()].tolist())
                stats["uncertainty"].extend(
                    uncertainty_values[-1][selected.cpu()].tolist()
                )
                if compare_iterated:
                    comparison = compare_direct_and_iterated(
                        model,
                        batch["z_t"][selected],
                        batch["actions"][selected],
                        target[selected],
                        int(horizon),
                    )
                    stats["iterated_cosine"].extend(
                        comparison["iterated_cosine"].cpu().tolist()
                    )
                    stats["improvement"].extend(
                        comparison["improvement"].cpu().tolist()
                    )
    finally:
        model.train(was_training)

    if not cosine_values:
        raise ValueError("validation data iterator is empty")
    cosine = torch.cat(cosine_values)
    errors = torch.cat(error_values)
    uncertainty = torch.cat(uncertainty_values)
    inverse = torch.cat(inverse_values)
    divergence_threshold = float(torch.quantile(errors, divergence_quantile))
    labels = errors >= divergence_threshold
    positive_count = int(labels.sum())
    negative_count = labels.numel() - positive_count
    divergence_auroc = (
        auroc(uncertainty, labels.float())
        if positive_count and negative_count
        else None
    )
    horizon_metrics: dict[str, dict[str, float | int]] = {}
    for horizon, stats in sorted(per_horizon.items()):
        values: dict[str, float | int] = {
            "count": len(stats["cosine"]),
            "mean_cosine": mean(stats["cosine"]),
            "mean_l2": mean(stats["l2"]),
            "mean_uncertainty": mean(stats["uncertainty"]),
        }
        if compare_iterated:
            values["mean_iterated_cosine"] = mean(stats["iterated_cosine"])
            values["mean_improvement"] = mean(stats["improvement"])
        horizon_metrics[str(horizon)] = values
    return {
        "sample_count": cosine.numel(),
        "mean_cosine": float(cosine.mean()),
        "mean_l2": float(errors.mean()),
        "mean_uncertainty": float(uncertainty.mean()),
        "mean_inverse_rmse": float(inverse.mean()),
        "uncertainty_error_correlation": _finite_or_none(
            pearson_correlation(uncertainty, errors)
        ),
        "divergence_auroc": _finite_or_none(divergence_auroc)
        if divergence_auroc is not None
        else None,
        "divergence_l2_threshold": divergence_threshold,
        "stop_threshold": select_stop_threshold(uncertainty, threshold_quantile),
        "per_horizon": horizon_metrics,
    }
