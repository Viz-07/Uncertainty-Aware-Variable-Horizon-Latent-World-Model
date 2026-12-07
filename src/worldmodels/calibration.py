from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
from torch import Tensor


def _validate_vectors(left: Tensor, right: Tensor) -> tuple[Tensor, Tensor]:
    if left.ndim != 1 or right.ndim != 1 or left.shape != right.shape:
        raise ValueError("inputs must be one-dimensional tensors with matching shapes")
    if left.numel() == 0:
        raise ValueError("inputs cannot be empty")
    return left.float(), right.float()


def pearson_correlation(prediction: Tensor, target: Tensor) -> float:
    prediction, target = _validate_vectors(prediction, target)
    prediction_centered = prediction - prediction.mean()
    target_centered = target - target.mean()
    denominator = prediction_centered.norm() * target_centered.norm()
    if float(denominator) == 0.0:
        return float("nan")
    return float((prediction_centered @ target_centered) / denominator)


def auroc(scores: Tensor, labels: Tensor) -> float:
    scores, labels = _validate_vectors(scores, labels)
    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError("labels must contain only zero and one")
    positives = int(labels.sum().item())
    negatives = labels.numel() - positives
    if positives == 0 or negatives == 0:
        raise ValueError("AUROC requires both positive and negative labels")

    sorted_scores, order = torch.sort(scores)
    sorted_labels = labels[order]
    _, counts = torch.unique_consecutive(sorted_scores, return_counts=True)
    rank_starts = torch.cumsum(counts, dim=0) - counts + 1
    average_ranks = rank_starts.float() + (counts.float() - 1.0) / 2.0
    ranks = torch.repeat_interleave(average_ranks, counts)
    positive_rank_sum = float(ranks[sorted_labels.bool()].sum())
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (
        positives * negatives
    )


def select_stop_threshold(uncertainty: Tensor, quantile: float = 0.85) -> float:
    if uncertainty.ndim != 1 or uncertainty.numel() == 0:
        raise ValueError("uncertainty must be a non-empty one-dimensional tensor")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between zero and one")
    return float(torch.quantile(uncertainty.float(), quantile))


def _validate_matching_tensors(
    *tensors: Tensor, names: tuple[str, ...]
) -> tuple[Tensor, ...]:
    if any(tensor.is_complex() for tensor in tensors):
        raise ValueError(f"{', '.join(names)} must be real-valued")
    if any(tensor.shape != tensors[0].shape for tensor in tensors[1:]):
        raise ValueError(f"{', '.join(names)} must have matching shapes")
    if any(tensor.device != tensors[0].device for tensor in tensors[1:]):
        raise ValueError(f"{', '.join(names)} must be on the same device")
    if tensors[0].numel() == 0:
        raise ValueError(f"{', '.join(names)} cannot be empty")

    dtype = tensors[0].dtype
    for tensor in tensors[1:]:
        dtype = torch.promote_types(dtype, tensor.dtype)
    if not dtype.is_floating_point or dtype in (torch.float16, torch.bfloat16):
        dtype = torch.float32
    validated = tuple(tensor.to(dtype=dtype) for tensor in tensors)
    for name, tensor in zip(names, validated, strict=True):
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name} must contain only finite values")
    return validated


def _validate_positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def gaussian_nll(
    target: Tensor,
    mu: Tensor,
    log_var: Tensor,
    reduction: str = "mean",
) -> Tensor:
    """Return Gaussian NLL per element, with optional mean or sum reduction."""
    if reduction not in ("none", "mean", "sum"):
        raise ValueError("reduction must be 'none', 'mean', or 'sum'")
    target, mu, log_var = _validate_matching_tensors(
        target, mu, log_var, names=("target", "mu", "log_var")
    )
    elementwise = 0.5 * (
        math.log(2.0 * math.pi) + log_var + (target - mu).square() * torch.exp(-log_var)
    )
    if reduction == "none":
        return elementwise
    if reduction == "sum":
        return elementwise.sum()
    return elementwise.mean()


def reliability_bins(
    predicted_variance: Tensor,
    squared_error: Tensor,
    n_bins: int = 10,
) -> dict[str, Tensor]:
    """Compare mean predicted variance with mean squared error in equal-width bins."""
    _validate_positive_integer(n_bins, "n_bins")
    predicted_variance, squared_error = _validate_matching_tensors(
        predicted_variance,
        squared_error,
        names=("predicted_variance", "squared_error"),
    )
    if bool((predicted_variance < 0).any()):
        raise ValueError("predicted_variance must be non-negative")
    if bool((squared_error < 0).any()):
        raise ValueError("squared_error must be non-negative")

    variance = predicted_variance.reshape(-1)
    error = squared_error.reshape(-1)
    edges = torch.linspace(
        float(variance.min()),
        float(variance.max()),
        n_bins + 1,
        dtype=variance.dtype,
        device=variance.device,
    )
    if float(variance.min()) == float(variance.max()):
        bin_indices = torch.zeros_like(variance, dtype=torch.long)
    else:
        bin_indices = torch.bucketize(variance, edges[1:-1], right=True)

    counts = torch.bincount(bin_indices, minlength=n_bins)
    denominator = counts.clamp_min(1).to(variance.dtype)
    variance_sums = torch.zeros(
        n_bins, dtype=variance.dtype, device=variance.device
    ).index_add_(0, bin_indices, variance)
    error_sums = torch.zeros(
        n_bins, dtype=variance.dtype, device=variance.device
    ).index_add_(0, bin_indices, error)
    return {
        "lower": edges[:-1],
        "upper": edges[1:],
        "count": counts,
        "mean_variance": variance_sums / denominator,
        "mean_squared_error": error_sums / denominator,
    }


def expected_calibration_error(
    predicted_variance: Tensor,
    squared_error: Tensor,
    n_bins: int = 10,
) -> Tensor:
    """Return sample-weighted absolute variance/MSE gaps across reliability bins."""
    bins = reliability_bins(predicted_variance, squared_error, n_bins)
    sample_count = predicted_variance.numel()
    weights = bins["count"].to(bins["mean_variance"].dtype) / sample_count
    return (weights * (bins["mean_variance"] - bins["mean_squared_error"]).abs()).sum()


def coverage_gap(
    coverage: Tensor,
    z_levels: float | Sequence[float] | Tensor = (1.0, 1.644854, 1.959964),
) -> Tensor:
    """Return empirical interval coverage minus the nominal Gaussian coverage."""
    levels = torch.as_tensor(
        z_levels, dtype=coverage.dtype, device=coverage.device
    )
    if levels.ndim == 0:
        levels = levels.reshape(1)
    if coverage.ndim != 1 or coverage.shape != levels.shape:
        raise ValueError("coverage must be one-dimensional and match z_levels")
    nominal = torch.erf(levels / math.sqrt(2.0))
    return coverage - nominal


def variance_calibration_slope(
    predicted_variance: Tensor,
    squared_error: Tensor,
) -> float:
    """Log-space slope of MSE on predicted variance; one is calibrated."""
    variance, error = _validate_matching_tensors(
        predicted_variance,
        squared_error,
        names=("predicted_variance", "squared_error"),
    )
    variance = variance.flatten().clamp_min(0.0)
    error = error.flatten().clamp_min(0.0)
    scale = float(variance.median())
    epsilon = max(scale * 1e-6, 1e-12)
    log_variance = torch.log(variance + epsilon)
    log_error = torch.log(error + epsilon)
    centered_variance = log_variance - log_variance.mean()
    centered_error = log_error - log_error.mean()
    denominator = float(centered_variance.square().sum())
    if denominator == 0.0:
        return float("nan")
    return float(
        (centered_variance * centered_error).sum() / denominator
    )


def reliability_diagnostics(
    predicted_variance: Tensor,
    squared_error: Tensor,
    n_bins: int = 10,
) -> dict[str, float]:
    """Summarize bin sparsity and over-dispersion beyond ECE."""
    bins = reliability_bins(predicted_variance, squared_error, n_bins)
    counts = bins["count"].float()
    total = counts.sum().clamp_min(1.0)
    modal_fraction = float(counts.max() / total)
    populated = bins["count"] > 0
    variance = bins["mean_variance"][populated]
    error = bins["mean_squared_error"][populated]
    overdispersion = variance / error.clamp_min(torch.finfo(error.dtype).tiny)
    return {
        "modal_bin_fraction": modal_fraction,
        "populated_bin_count": int(populated.sum()),
        "max_overdispersion_ratio": float(overdispersion.max())
        if overdispersion.numel()
        else float("nan"),
    }


def interval_coverage(
    target: Tensor,
    mu: Tensor,
    log_var: Tensor,
    z_levels: float | Sequence[float] | Tensor = (1.0, 2.0),
) -> Tensor:
    """Return empirical coverage for each Gaussian interval half-width z."""
    target, mu, log_var = _validate_matching_tensors(
        target, mu, log_var, names=("target", "mu", "log_var")
    )
    levels = torch.as_tensor(z_levels, dtype=target.dtype, device=target.device)
    if levels.ndim == 0:
        levels = levels.reshape(1)
    if levels.ndim != 1 or levels.numel() == 0:
        raise ValueError("z_levels must be a non-empty one-dimensional sequence")
    if not bool(torch.isfinite(levels).all()):
        raise ValueError("z_levels must contain only finite values")
    if bool((levels <= 0).any()):
        raise ValueError("z_levels must be strictly positive")

    standardized_error = (target - mu).abs() / torch.exp(0.5 * log_var)
    covered = standardized_error.reshape(1, -1) <= levels.reshape(-1, 1)
    return covered.to(target.dtype).mean(dim=1)


def cluster_bootstrap_ci(
    values: Tensor,
    cluster_labels: Tensor,
    statistic: Callable[[Tensor], Tensor | float],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Tensor:
    """Return a percentile CI by resampling whole clusters with replacement."""
    _validate_positive_integer(n_resamples, "n_resamples")
    if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between zero and one")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError("seed must be a non-negative signed 64-bit integer")
    if values.ndim not in (1, 2):
        raise ValueError("values must be one- or two-dimensional")
    if cluster_labels.ndim != 1:
        raise ValueError("cluster_labels must be one-dimensional")
    if values.shape[0] != cluster_labels.shape[0]:
        raise ValueError("values and cluster_labels must have matching leading dimensions")
    if values.device != cluster_labels.device:
        raise ValueError("values and cluster_labels must be on the same device")
    if values.numel() == 0:
        raise ValueError("values and cluster_labels cannot be empty")
    if cluster_labels.is_complex():
        raise ValueError("cluster_labels must be real-valued")
    if cluster_labels.is_floating_point() and not bool(
        torch.isfinite(cluster_labels).all()
    ):
        raise ValueError("cluster_labels must contain only finite values")
    (values,) = _validate_matching_tensors(values, names=("values",))

    unique_labels, inverse = torch.unique(
        cluster_labels, sorted=True, return_inverse=True
    )
    n_clusters = unique_labels.numel()
    if n_clusters < 2:
        raise ValueError("cluster bootstrap requires at least two clusters")
    cluster_values = [values[inverse == index] for index in range(n_clusters)]

    generator = torch.Generator().manual_seed(seed)
    draws = torch.randint(
        n_clusters,
        (n_resamples, n_clusters),
        generator=generator,
    ).to(values.device)
    estimates: list[Tensor] = []
    for draw in draws:
        sample = torch.cat([cluster_values[int(index)] for index in draw])
        estimate = torch.as_tensor(statistic(sample))
        if estimate.is_complex():
            raise ValueError("statistic must return a real scalar")
        estimate = estimate.detach().to(dtype=torch.float64, device=values.device)
        if estimate.ndim != 0:
            raise ValueError("statistic must return a scalar")
        if not bool(torch.isfinite(estimate)):
            raise ValueError("statistic must return a finite value")
        estimates.append(estimate)

    tail_probability = (1.0 - confidence) / 2.0
    quantiles = torch.tensor(
        [tail_probability, 1.0 - tail_probability],
        dtype=torch.float64,
        device=values.device,
    )
    return torch.quantile(torch.stack(estimates), quantiles)
