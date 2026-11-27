from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import ModelConfig
from .uncertainty import ManifoldIndex


@dataclass
class Prediction:
    mu: Tensor
    log_var: Tensor
    inverse_actions: Tensor


class JumpPredictor(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        if config.max_horizon < 1:
            raise ValueError("max_horizon must be positive")

        self.state_projection = nn.Linear(config.latent_dim, config.model_dim)
        self.state_position = nn.Parameter(
            torch.randn(1, config.latent_tokens, config.model_dim) * 0.02
        )
        self.state_type = nn.Parameter(torch.zeros(1, 1, config.model_dim))
        self.action_projection = nn.Linear(config.action_dim, config.model_dim)
        self.action_position = nn.Parameter(
            torch.randn(1, config.max_horizon, config.model_dim) * 0.02
        )
        self.action_type = nn.Parameter(torch.zeros(1, 1, config.model_dim))
        horizon_positions = torch.arange(config.max_horizon + 1).float().unsqueeze(1)
        horizon_angles = horizon_positions * torch.exp(
            torch.arange(0, config.model_dim, 2).float()
            * (-math.log(10_000.0) / config.model_dim)
        ).unsqueeze(0)
        horizon_embedding = torch.zeros(config.max_horizon + 1, config.model_dim)
        horizon_embedding[:, 0::2] = torch.sin(horizon_angles)[
            :, : horizon_embedding[:, 0::2].shape[1]
        ]
        horizon_embedding[:, 1::2] = torch.cos(horizon_angles)[
            :, : horizon_embedding[:, 1::2].shape[1]
        ]
        self.register_buffer("horizon_embedding", horizon_embedding, persistent=False)

        action_layer = nn.TransformerEncoderLayer(
            d_model=config.model_dim,
            nhead=config.action_heads,
            dim_feedforward=4 * config.model_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.action_encoder = nn.TransformerEncoder(
            action_layer,
            num_layers=config.action_layers,
            enable_nested_tensor=False,
        )
        predictor_layer = nn.TransformerEncoderLayer(
            d_model=config.model_dim,
            nhead=config.action_heads,
            dim_feedforward=4 * config.model_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.predictor = nn.TransformerEncoder(
            predictor_layer,
            num_layers=config.predictor_layers,
            enable_nested_tensor=False,
        )
        self.mu_head = nn.Linear(config.model_dim, config.latent_dim)
        self.log_var_head = nn.Linear(config.model_dim, config.latent_dim)
        self.inverse_dynamics = nn.Sequential(
            nn.Linear(2 * config.latent_tokens * config.latent_dim, config.model_dim),
            nn.GELU(),
            nn.Linear(config.model_dim, config.max_horizon * config.action_dim),
        )
        causal_mask = torch.triu(
            torch.ones(config.max_horizon, config.max_horizon, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(
        self,
        z_t: Tensor,
        actions: Tensor,
        action_mask: Tensor,
        horizon: Tensor,
    ) -> Prediction:
        if actions.shape != (z_t.shape[0], self.config.max_horizon, self.config.action_dim):
            raise ValueError("actions must have shape [B, max_horizon, action_dim]")
        if action_mask.shape != actions.shape[:2]:
            raise ValueError("action_mask must have shape [B, max_horizon]")
        if horizon.shape != (z_t.shape[0],):
            raise ValueError("horizon must have shape [B]")

        action_tokens = self.action_projection(actions) + self.action_position
        action_tokens = action_tokens + self.action_type
        action_hidden = self.action_encoder(
            action_tokens,
            mask=self.causal_mask,
            src_key_padding_mask=~action_mask,
        )
        action_lengths = action_mask.sum(dim=1).clamp_min(1)
        batch_indices = torch.arange(z_t.shape[0], device=z_t.device)
        action_token = action_hidden[batch_indices, action_lengths - 1].unsqueeze(1)
        action_token = action_token + self.horizon_embedding[horizon].unsqueeze(1)

        state_tokens = self.state_projection(z_t) + self.state_position + self.state_type
        predictor_input = torch.cat((state_tokens, action_token), dim=1)
        predictor_output = self.predictor(predictor_input)
        state_output = predictor_output[:, : self.config.latent_tokens]
        mu = self.mu_head(state_output)
        log_var = self.log_var_head(state_output).clamp(
            self.config.min_log_var,
            self.config.max_log_var,
        )
        inverse_input = torch.cat((z_t.flatten(1), mu.flatten(1)), dim=-1)
        inverse_actions = self.inverse_dynamics(inverse_input).view(
            -1,
            self.config.max_horizon,
            self.config.action_dim,
        )
        return Prediction(mu=mu, log_var=log_var, inverse_actions=inverse_actions)

    def uncertainty(
        self,
        prediction: Prediction,
        manifold_index: ManifoldIndex | None = None,
    ) -> Tensor:
        aleatoric = prediction.log_var.exp().mean(dim=(1, 2))
        if manifold_index is None:
            return aleatoric
        drift = manifold_index.cosine_drift(prediction.mu)
        return aleatoric + self.config.manifold_weight * drift

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def masked_mse(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    if mask.ndim == 2:
        mask = mask.unsqueeze(-1)
    mask = mask.to(dtype=prediction.dtype)
    squared_error = (prediction - target).square()
    return (squared_error * mask).sum() / mask.sum().clamp_min(1.0)


def jump_loss(
    prediction: Prediction,
    batch: dict[str, Tensor],
    config: ModelConfig,
    train_variance: bool = True,
) -> dict[str, Tensor]:
    if not 0.0 < config.beta_nll <= 1.0:
        raise ValueError("beta-nll must be in (0, 1]")
    target = batch["z_target"]
    variance = prediction.log_var.exp()
    squared_error = (prediction.mu - target).square()
    if train_variance:
        nll = 0.5 * (squared_error / variance + prediction.log_var)
        regression_loss = config.beta_nll * nll.mean()
    else:
        regression_loss = 0.5 * squared_error.mean()

    cosine_loss = 1.0 - F.cosine_similarity(prediction.mu, target, dim=-1).mean()
    inverse_loss = masked_mse(
        prediction.inverse_actions,
        batch["actions"],
        batch["action_mask"],
    )
    total = (
        regression_loss
        + config.cosine_weight * cosine_loss
        + config.inverse_dynamics_weight * inverse_loss
    )
    return {
        "loss": total,
        "regression": regression_loss,
        "cosine": cosine_loss,
        "inverse_dynamics": inverse_loss,
        "mean_variance": variance.mean().detach(),
    }
