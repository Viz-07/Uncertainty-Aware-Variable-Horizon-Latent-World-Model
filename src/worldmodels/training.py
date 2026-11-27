from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor

from .config import TrainingConfig
from .model import JumpPredictor, jump_loss


def train_steps(
    model: JumpPredictor,
    batches: Iterable[dict[str, Tensor | list[str]]],
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
    device: torch.device | str,
    num_steps: int,
    start_step: int = 0,
) -> dict[str, float]:
    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    model.train()
    batch_iterator = iter(batches)
    totals = {"loss": 0.0, "regression": 0.0, "cosine": 0.0, "inverse_dynamics": 0.0}

    for offset in range(num_steps):
        step = start_step + offset
        try:
            raw_batch = next(batch_iterator)
        except StopIteration:
            batch_iterator = iter(batches)
            try:
                raw_batch = next(batch_iterator)
            except StopIteration as error:
                raise ValueError("training data iterator is empty") from error
        batch = {
            name: value.to(device) if isinstance(value, Tensor) else value
            for name, value in raw_batch.items()
        }
        optimizer.zero_grad(set_to_none=True)
        prediction = model(
            batch["z_t"],
            batch["actions"],
            batch["action_mask"],
            batch["horizon"],
        )
        losses = jump_loss(
            prediction,
            batch,
            model.config,
            train_variance=step >= config.variance_warmup_steps,
        )
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
        for name in totals:
            totals[name] += float(losses[name].detach().cpu())

    return {name: value / num_steps for name, value in totals.items()}
