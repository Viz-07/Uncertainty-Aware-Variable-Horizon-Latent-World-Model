from __future__ import annotations

import math
from collections.abc import Iterable
from statistics import mean

import torch
from torch import Tensor
from torch.nn import functional as F

from .calibration import (
    auroc,
    cluster_bootstrap_ci,
    coverage_gap,
    expected_calibration_error,
    gaussian_nll,
    pearson_correlation,
    reliability_bins,
    reliability_diagnostics,
    select_stop_threshold,
    variance_calibration_slope,
)
from .model import JumpPredictor, corrupt_action_batch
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


def _summarize_regime(regime: dict[str, Tensor]) -> dict[str, float | int | None]:
    return {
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


def _detection_auroc(
    regimes: dict[str, dict[str, Tensor]],
    positive_names: tuple[str, ...],
) -> float | None:
    scores = torch.cat(
        [regimes["in_distribution"]["uncertainty"]]
        + [regimes[name]["uncertainty"] for name in positive_names]
    )
    labels = torch.cat(
        [
            torch.zeros(regimes["in_distribution"]["uncertainty"].numel()),
            *[
                torch.ones(regimes[name]["uncertainty"].numel())
                for name in positive_names
            ],
        ]
    )
    return _finite_or_none(auroc(scores, labels.float()))


@torch.no_grad()
def evaluate_uncertainty_regimes(
    model: JumpPredictor,
    batches: Iterable[dict[str, Tensor]],
    device: torch.device | str,
    *,
    manifold_index: ManifoldIndex | None = None,
    ood_noise_std: float = 1.0,
    action_noise_std: float = 1.0,
    threshold_quantile: float = 0.85,
    stop_threshold: float | None = None,
    seed: int = 0,
) -> dict[str, object]:
    if ood_noise_std < 0:
        raise ValueError("ood-noise-std must be nonnegative")
    if action_noise_std < 0:
        raise ValueError("action-noise-std must be nonnegative")
    if not 0.0 <= threshold_quantile <= 1.0:
        raise ValueError("threshold-quantile must be in [0, 1]")
    generator = torch.Generator(device=torch.device(device)).manual_seed(seed)
    names = (
        "in_distribution",
        "shuffled_actions",
        "noised_actions",
        "negated_actions",
        "ood_state",
    )
    metric_names = ("cosine", "l2", "uncertainty", "aleatoric", "drift", "inverse")
    values: dict[str, dict[str, list[Tensor]]] = {
        name: {metric: [] for metric in (*metric_names, "horizon")} for name in names
    }
    was_training = model.training
    model.eval()
    try:
        for raw_batch in batches:
            batch = {
                name: value.to(device) if isinstance(value, Tensor) else value
                for name, value in raw_batch.items()
            }
            actions = batch["actions"]
            mask = batch["action_mask"]
            horizons = batch["horizon"]
            shuffled_actions = corrupt_action_batch(actions, mask, horizons, generator)
            noised_actions = actions + action_noise_std * torch.randn(
                actions.shape,
                dtype=actions.dtype,
                device=actions.device,
                generator=generator,
            )
            noised_actions = torch.where(mask.unsqueeze(-1), noised_actions, actions)
            negated_actions = torch.where(
                mask.unsqueeze(-1), -actions, actions
            )
            ood_noise = torch.randn(
                batch["z_t"].shape,
                dtype=batch["z_t"].dtype,
                device=batch["z_t"].device,
                generator=generator,
            )
            variants = {
                "in_distribution": (batch["z_t"], actions),
                "shuffled_actions": (batch["z_t"], shuffled_actions),
                "noised_actions": (batch["z_t"], noised_actions),
                "negated_actions": (batch["z_t"], negated_actions),
                "ood_state": (batch["z_t"] + ood_noise_std * ood_noise, actions),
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
                regime["horizon"].append(horizons.cpu())
    finally:
        model.train(was_training)

    if not values["in_distribution"]["l2"]:
        raise ValueError("validation data iterator is empty")
    collected = {
        name: {metric: torch.cat(items) for metric, items in regime.items()}
        for name, regime in values.items()
    }
    summary = {name: _summarize_regime(regime) for name, regime in collected.items()}
    horizon_metrics: dict[str, object] = {}
    sample_horizons = collected["in_distribution"]["horizon"]
    for horizon in sorted(sample_horizons.unique().tolist()):
        selected = sample_horizons == horizon
        horizon_regimes = {
            name: {metric: regime[metric][selected] for metric in metric_names}
            for name, regime in collected.items()
        }
        horizon_metrics[str(int(horizon))] = {
            "count": int(selected.sum()),
            "regimes": {
                name: _summarize_regime(regime)
                for name, regime in horizon_regimes.items()
            },
            "shuffled_action_detection_auroc": _detection_auroc(
                horizon_regimes, ("shuffled_actions",)
            ),
            "noised_action_detection_auroc": _detection_auroc(
                horizon_regimes, ("noised_actions",)
            ),
            "negated_action_detection_auroc": _detection_auroc(
                horizon_regimes, ("negated_actions",)
            ),
            "held_out_corruption_detection_auroc": _detection_auroc(
                horizon_regimes, ("noised_actions", "negated_actions")
            ),
            "ood_state_detection_auroc": _detection_auroc(
                horizon_regimes, ("ood_state",)
            ),
            "combined_corruption_detection_auroc": _detection_auroc(
                horizon_regimes,
                ("shuffled_actions", "noised_actions", "negated_actions", "ood_state"),
            ),
        }
    if stop_threshold is None:
        resolved_stop_threshold = select_stop_threshold(
            collected["in_distribution"]["uncertainty"],
            threshold_quantile,
        )
        stop_threshold_source = "in_distribution_validation"
    else:
        resolved_stop_threshold = stop_threshold
        stop_threshold_source = "fixed_calibration"

    return {
        "sample_count": sum(
            int(regime["l2"].numel()) for regime in collected.values()
        ),
        "ood_noise_std": ood_noise_std,
        "action_noise_std": action_noise_std,
        "corruption_seed": seed,
        "regimes": summary,
        "per_horizon": horizon_metrics,
        "shuffled_action_detection_auroc": _detection_auroc(
            collected, ("shuffled_actions",)
        ),
        "noised_action_detection_auroc": _detection_auroc(
            collected, ("noised_actions",)
        ),
        "negated_action_detection_auroc": _detection_auroc(
            collected, ("negated_actions",)
        ),
        "held_out_corruption_detection_auroc": _detection_auroc(
            collected, ("noised_actions", "negated_actions")
        ),
        "ood_state_detection_auroc": _detection_auroc(collected, ("ood_state",)),
        "combined_corruption_detection_auroc": _detection_auroc(
            collected,
            ("shuffled_actions", "noised_actions", "negated_actions", "ood_state"),
        ),
        "stop_threshold": resolved_stop_threshold,
        "stop_threshold_source": stop_threshold_source,
    }


def _cluster_codes(
    batch: dict[str, Tensor],
    offset: int,
    mapping: dict[str, int],
) -> Tensor:
    labels = batch.get("cluster_id")
    if labels is None:
        labels = batch.get("trajectory_id")
    if isinstance(labels, Tensor):
        labels = labels.tolist()
    batch_size = batch["z_t"].shape[0]
    if labels is not None and len(labels) != batch_size:
        raise ValueError("cluster labels must align with the batch")
    codes = []
    for index in range(batch_size):
        label = None if labels is None else str(labels[index])
        if not label:
            label = f"sample-{offset + index}"
        if label not in mapping:
            mapping[label] = len(mapping)
        codes.append(mapping[label])
    return torch.tensor(codes, dtype=torch.long)


def _calibration_report(
    predicted_variance: Tensor,
    squared_error: Tensor,
    nll: Tensor,
    coverage: Tensor,
    cluster_codes: Tensor,
    cosine: Tensor,
    errors: Tensor,
    *,
    bootstrap_resamples: int,
    bootstrap_confidence: float,
    seed: int,
) -> dict[str, object]:
    bins = reliability_bins(
        predicted_variance,
        squared_error,
        n_bins=min(10, max(1, predicted_variance.numel() // 5)),
    )
    bin_count = min(10, max(1, predicted_variance.numel() // 5))
    coverage_means = coverage.mean(dim=1)
    gaps = coverage_gap(
        coverage_means,
        (1.0, 1.644854, 1.959964),
    )
    calibration_slope = variance_calibration_slope(
        predicted_variance, squared_error
    )
    bin_diagnostics = reliability_diagnostics(
        predicted_variance,
        squared_error,
        n_bins=bin_count,
    )
    if not math.isfinite(bin_diagnostics["max_overdispersion_ratio"]):
        bin_diagnostics["max_overdispersion_ratio"] = None

    def bootstrap(values: Tensor) -> dict[str, float] | None:
        if torch.unique(cluster_codes).numel() < 2:
            return None
        interval = cluster_bootstrap_ci(
            values,
            cluster_codes,
            lambda sample: sample.mean(),
            n_resamples=bootstrap_resamples,
            confidence=bootstrap_confidence,
            seed=seed,
        )
        return {"lower": float(interval[0]), "upper": float(interval[1])}

    coverage_values = {
        f"z_{z_level:.6f}": float(values.mean())
        for z_level, values in zip((1.0, 1.644854, 1.959964), coverage, strict=True)
    }
    return {
        "gaussian_nll": float(nll.mean()),
        "expected_calibration_error": float(
            expected_calibration_error(predicted_variance, squared_error)
        ),
        "reliability_bins": [
            {
                "lower": float(lower),
                "upper": float(upper),
                "count": int(count),
                "mean_variance": float(mean_variance),
                "mean_squared_error": float(mean_squared_error),
            }
            for lower, upper, count, mean_variance, mean_squared_error in zip(
                bins["lower"],
                bins["upper"],
                bins["count"],
                bins["mean_variance"],
                bins["mean_squared_error"],
                strict=True,
            )
        ],
        "interval_coverage": coverage_values,
        "coverage_gap": {
            f"z_{z_level:.6f}": float(gap)
            for z_level, gap in zip((1.0, 1.644854, 1.959964), gaps, strict=True)
        },
        "variance_calibration": {
            "log_slope": calibration_slope
            if math.isfinite(calibration_slope)
            else None,
            "median_predicted_variance": float(predicted_variance.median()),
            "median_squared_error": float(squared_error.median()),
        },
        "reliability_diagnostics": bin_diagnostics,
        "confidence_intervals": {
            "gaussian_nll": bootstrap(nll),
            "mean_cosine": bootstrap(cosine),
            "mean_l2": bootstrap(errors),
            **{
                f"coverage_z_{z_level:.6f}": bootstrap(values)
                for z_level, values in zip(
                    (1.0, 1.644854, 1.959964), coverage, strict=True
                )
            },
        },
        "bootstrap": {
            "resamples": bootstrap_resamples,
            "confidence": bootstrap_confidence,
            "seed": seed,
            "cluster_count": int(torch.unique(cluster_codes).numel()),
        },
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
    stop_threshold: float | None = None,
    bootstrap_resamples: int = 200,
    bootstrap_confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, object]:
    if not 0.0 <= divergence_quantile <= 1.0:
        raise ValueError("divergence-quantile must be in [0, 1]")
    if not 0.0 <= threshold_quantile <= 1.0:
        raise ValueError("threshold-quantile must be in [0, 1]")
    if bootstrap_resamples < 2:
        raise ValueError("bootstrap-resamples must be at least two")
    if not 0.0 < bootstrap_confidence < 1.0:
        raise ValueError("bootstrap-confidence must be strictly between zero and one")
    was_training = model.training
    model.eval()
    cosine_values: list[Tensor] = []
    error_values: list[Tensor] = []
    uncertainty_values: list[Tensor] = []
    inverse_values: list[Tensor] = []
    variance_values: list[Tensor] = []
    squared_error_values: list[Tensor] = []
    nll_values: list[Tensor] = []
    coverage_values: list[Tensor] = []
    cluster_values: list[Tensor] = []
    cluster_mapping: dict[str, int] = {}
    sample_offset = 0
    per_horizon: dict[int, dict[str, list[float]]] = {}
    try:
        for raw_batch in batches:
            batch = {
                name: value.to(device) if isinstance(value, Tensor) else value
                for name, value in raw_batch.items()
            }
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
            variance = prediction.log_var.exp()
            squared_error = (prediction.mu - target).square()
            variance_values.append(variance.mean(dim=(1, 2)).cpu())
            squared_error_values.append(squared_error.mean(dim=(1, 2)).cpu())
            nll_values.append(
                gaussian_nll(
                    target,
                    prediction.mu,
                    prediction.log_var,
                    reduction="none",
                )
                .mean(dim=(1, 2))
                .cpu()
            )
            batch_size = target.shape[0]
            standardized_error = (target - prediction.mu).abs() * torch.exp(
                -0.5 * prediction.log_var
            )
            z_levels = target.new_tensor((1.0, 1.644854, 1.959964)).view(3, 1, 1, 1)
            coverage_values.append(
                (standardized_error.unsqueeze(0) <= z_levels)
                .to(target.dtype)
                .mean(dim=(2, 3))
                .cpu()
            )
            cluster_values.append(
                _cluster_codes(batch, sample_offset, cluster_mapping)
            )
            sample_offset += batch_size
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
    if stop_threshold is None:
        resolved_stop_threshold = select_stop_threshold(uncertainty, threshold_quantile)
        stop_threshold_source = "in_distribution_validation"
    else:
        resolved_stop_threshold = stop_threshold
        stop_threshold_source = "fixed_calibration"
    calibration = _calibration_report(
        torch.cat(variance_values),
        torch.cat(squared_error_values),
        torch.cat(nll_values),
        torch.cat(coverage_values, dim=1),
        torch.cat(cluster_values),
        cosine,
        errors,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_confidence=bootstrap_confidence,
        seed=seed,
    )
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
        "stop_threshold": resolved_stop_threshold,
        "stop_threshold_source": stop_threshold_source,
        "calibration": calibration,
        "per_horizon": horizon_metrics,
    }
