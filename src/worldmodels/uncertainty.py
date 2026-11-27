from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F


class ManifoldIndex:
    def __init__(self, max_reference_states: int = 100_000, chunk_size: int = 4096) -> None:
        if max_reference_states < 1 or chunk_size < 1:
            raise ValueError("max_reference_states and chunk_size must be positive")
        self.max_reference_states = max_reference_states
        self.chunk_size = chunk_size
        self._reference: Tensor | None = None

    def fit(self, latents: Tensor) -> ManifoldIndex:
        if latents.ndim != 3 or latents.shape[0] == 0:
            raise ValueError("latents must be a non-empty tensor with shape [M, N, D]")
        if latents.shape[0] > self.max_reference_states:
            indices = torch.linspace(
                0,
                latents.shape[0] - 1,
                self.max_reference_states,
                device=latents.device,
            ).long()
            latents = latents[indices]
        self._reference = F.normalize(latents.float(), dim=-1).detach()
        return self

    def to(self, device: torch.device | str) -> ManifoldIndex:
        if self._reference is not None:
            self._reference = self._reference.to(device)
        return self

    def cosine_drift(self, latents: Tensor) -> Tensor:
        if self._reference is None:
            raise RuntimeError("ManifoldIndex must be fitted before use")
        if latents.ndim != 3 or latents.shape[1:] != self._reference.shape[1:]:
            raise ValueError("query latents do not match the fitted latent shape")
        query = F.normalize(latents.float(), dim=-1)
        reference = self._reference.to(device=query.device, dtype=query.dtype)
        batch_size, num_tokens, _ = query.shape
        drift = latents.new_zeros(batch_size)

        for token_index in range(num_tokens):
            token_query = query[:, token_index]
            best_similarity = latents.new_full((batch_size,), -1.0)
            for start in range(0, reference.shape[0], self.chunk_size):
                stop = min(start + self.chunk_size, reference.shape[0])
                similarity = token_query @ reference[start:stop, token_index].T
                best_similarity = torch.maximum(best_similarity, similarity.max(dim=-1).values)
            drift += 1.0 - best_similarity
        return drift / num_tokens


def fit_manifold_index_from_cache(
    cache_dir: str | Path,
    *,
    max_reference_states: int = 10_000,
    chunk_size: int = 4096,
    seed: int = 0,
    device: str | torch.device = "cpu",
    split: str | None = None,
) -> ManifoldIndex:
    from .cache import iter_trajectory_shards

    if max_reference_states < 1 or chunk_size < 1:
        raise ValueError("max-reference-states and chunk-size must be positive")
    if split not in (None, "train", "calibration", "test"):
        raise ValueError("split must be train, calibration, test, or None")
    generator = torch.Generator().manual_seed(seed)
    reference: Tensor | None = None
    seen = 0
    for trajectories in iter_trajectory_shards(cache_dir):
        for trajectory in trajectories:
            if split is not None and trajectory.split != split:
                continue
            latents = trajectory.latents[trajectory.valids].float()
            if latents.shape[0] == 0:
                continue
            if reference is None:
                reference = torch.empty(
                    max_reference_states,
                    *latents.shape[1:],
                    dtype=torch.float32,
                )
            if seen < max_reference_states:
                fill_count = min(latents.shape[0], max_reference_states - seen)
                reference[seen : seen + fill_count] = latents[:fill_count]
                seen += fill_count
                latents = latents[fill_count:]
            if latents.shape[0] == 0:
                continue
            positions = torch.arange(seen + 1, seen + latents.shape[0] + 1)
            draws = (torch.rand(latents.shape[0], generator=generator) * positions).long()
            selected = (draws < max_reference_states).nonzero(as_tuple=True)[0]
            reference[draws[selected]] = latents[selected]
            seen += latents.shape[0]
    if reference is None or seen == 0:
        raise ValueError("reference cache contains no valid latent states")
    index = ManifoldIndex(
        max_reference_states=max_reference_states,
        chunk_size=chunk_size,
    )
    index.fit(reference[: min(seen, max_reference_states)])
    return index.to(device)
