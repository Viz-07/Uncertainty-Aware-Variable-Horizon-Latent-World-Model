from __future__ import annotations

import random
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ModelConfig:
    latent_tokens: int = 16
    latent_dim: int = 384
    action_dim: int = 6
    max_horizon: int = 16
    model_dim: int = 256
    action_heads: int = 4
    action_layers: int = 2
    predictor_layers: int = 4
    dropout: float = 0.0
    min_log_var: float = -14.0
    max_log_var: float = 4.0
    beta_nll: float = 0.5
    cosine_weight: float = 0.1
    inverse_dynamics_weight: float = 0.1
    manifold_weight: float = 1.0
    action_contrast_weight: float = 0.0
    action_contrast_margin: float = 0.1
    deterministic: bool = False
    ensemble_size: int = 1


@dataclass(frozen=True)
class DataConfig:
    horizons: tuple[int, ...] = (1, 2, 4, 8, 16)
    max_horizon: int = 16


@dataclass(frozen=True)
class PlannerConfig:
    candidates: int = 256
    iterations: int = 5
    elites: int = 32
    coarse_schedule: tuple[int, ...] = (8, 4, 2)
    fine_schedule: tuple[int, ...] = (4, 2, 1)
    stop_threshold: float = 1.0
    uncertainty_penalty: float = 0.1
    metric: str = "cosine"
    min_trusted_steps: int = 2
    execute_steps: int = 2
    initial_std: float = 0.5
    min_std: float = 0.02
    allow_downshift: bool = True
    time_budget_seconds: float | None = None


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 64
    learning_rate: float = 3e-4
    variance_warmup_steps: int = 10
    grad_clip: float = 1.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
