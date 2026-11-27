from __future__ import annotations

import torch
from torch import Tensor, nn


class CrossAttentionPooler(nn.Module):
    def __init__(
        self,
        latent_tokens: int,
        model_dim: int,
        heads: int = 8,
        layers: int = 2,
        dropout: float = 0.0,
        input_dim: int | None = None,
    ) -> None:
        super().__init__()
        if latent_tokens < 1 or model_dim < 1 or layers < 1:
            raise ValueError("latent_tokens, model_dim, and layers must be positive")
        if input_dim is not None and input_dim < 1:
            raise ValueError("input_dim must be positive")
        self.latent_queries = nn.Parameter(
            torch.randn(1, latent_tokens, model_dim) * 0.02
        )
        self.input_projection = (
            nn.Identity()
            if input_dim is None or input_dim == model_dim
            else nn.Linear(input_dim, model_dim)
        )
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "token_norm": nn.LayerNorm(model_dim),
                        "attention": nn.MultiheadAttention(
                            model_dim,
                            heads,
                            dropout=dropout,
                            batch_first=True,
                        ),
                        "query_norm": nn.LayerNorm(model_dim),
                        "mlp": nn.Sequential(
                            nn.Linear(model_dim, 4 * model_dim),
                            nn.GELU(),
                            nn.Linear(4 * model_dim, model_dim),
                        ),
                    }
                )
                for _ in range(layers)
            ]
        )

    def forward(self, patch_tokens: Tensor) -> Tensor:
        if patch_tokens.ndim != 3:
            raise ValueError("patch_tokens must have shape [B, L, D]")
        patch_tokens = self.input_projection(patch_tokens)
        queries = self.latent_queries.expand(patch_tokens.shape[0], -1, -1)
        for layer in self.layers:
            tokens = layer["token_norm"](patch_tokens)
            attended, _ = layer["attention"](
                queries,
                tokens,
                tokens,
                need_weights=False,
            )
            queries = layer["query_norm"](queries + attended)
            queries = queries + layer["mlp"](queries)
        return queries


class PatchLatentEncoder(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        pooler: CrossAttentionPooler,
        prefix_tokens: int = 0,
    ) -> None:
        super().__init__()
        if prefix_tokens < 0:
            raise ValueError("prefix_tokens cannot be negative")
        self.backbone = backbone
        self.pooler = pooler
        self.prefix_tokens = prefix_tokens
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True) -> PatchLatentEncoder:
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, backbone_inputs: Tensor) -> Tensor:
        patch_tokens = self.backbone(backbone_inputs)
        if not isinstance(patch_tokens, Tensor) or patch_tokens.ndim != 3:
            raise ValueError("backbone must return a tensor with shape [B, L, D]")
        patch_tokens = patch_tokens[:, self.prefix_tokens :]
        if patch_tokens.shape[1] == 0:
            raise ValueError("backbone returned no patch tokens after prefix removal")
        return self.pooler(patch_tokens)


@torch.no_grad()
def encode_frames(
    encoder: PatchLatentEncoder,
    frames: Tensor,
    batch_size: int = 64,
) -> Tensor:
    if frames.ndim < 2 or frames.shape[0] == 0:
        raise ValueError("frames must be a non-empty tensor with a leading time dimension")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    device = next(encoder.parameters()).device
    was_training = encoder.training
    encoder.eval()
    try:
        encoded = []
        for start in range(0, frames.shape[0], batch_size):
            stop = min(start + batch_size, frames.shape[0])
            encoded.append(encoder(frames[start:stop].to(device)))
        return torch.cat(encoded, dim=0)
    finally:
        encoder.train(was_training)
