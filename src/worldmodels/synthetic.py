from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .evaluation import StepResult


@dataclass(frozen=True)
class SyntheticEnvironmentConfig:
    latent_tokens: int = 4
    latent_dim: int = 8
    action_dim: int = 3
    seed: int = 0
    goal_tolerance: float = 0.15


class SyntheticLatentEnvironment:
    def __init__(self, config: SyntheticEnvironmentConfig) -> None:
        self.config = config
        self.generator = torch.Generator().manual_seed(config.seed)
        self.basis = torch.randn(
            config.latent_tokens,
            config.latent_dim,
            generator=self.generator,
        )
        self.basis = self.basis / self.basis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        self.token_bias = 0.1 * torch.randn(
            config.latent_tokens,
            config.latent_dim,
            generator=self.generator,
        )
        self.control = torch.randn(
            config.action_dim,
            config.latent_dim,
            generator=self.generator,
        ) / config.action_dim**0.5
        self.state = torch.zeros(config.latent_dim)
        self.goal_state = torch.zeros(config.latent_dim)
        self.current_latent = torch.zeros(config.latent_tokens, config.latent_dim)
        self.goal_latent = torch.zeros(config.latent_tokens, config.latent_dim)

    def _encode(self, state: Tensor) -> Tensor:
        return state.unsqueeze(0) * self.basis + self.token_bias

    def reset(self, seed: int | None = None) -> tuple[Tensor, Tensor]:
        if seed is not None:
            self.generator = torch.Generator().manual_seed(seed)
        self.state = torch.randn(self.config.latent_dim, generator=self.generator)
        self.goal_state = 0.7 * torch.randn(
            self.config.latent_dim,
            generator=self.generator,
        )
        self.current_latent = self._encode(self.state)
        self.goal_latent = self._encode(self.goal_state)
        return self.current_latent, self.goal_latent

    def step(self, action: Tensor) -> StepResult:
        if action.shape != (self.config.action_dim,):
            raise ValueError("action has the wrong dimension")
        action = action.detach().cpu().float()
        self.state = 0.92 * self.state + 0.45 * torch.tanh(action) @ self.control
        self.current_latent = self._encode(self.state)
        distance = float((self.state - self.goal_state).norm())
        success = distance <= self.config.goal_tolerance
        return StepResult(
            latent=self.current_latent,
            reward=-distance,
            done=success,
            success=success,
        )
