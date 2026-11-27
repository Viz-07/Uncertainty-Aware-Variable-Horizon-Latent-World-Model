from __future__ import annotations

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
