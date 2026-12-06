from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor

from .config import TrainingConfig
from .model import JumpPredictor, corrupt_action_batch, jump_loss


def train_steps(
    model: JumpPredictor,
    batches: Iterable[dict[str, Tensor | list[str]]],
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
    device: torch.device | str,
    num_steps: int,
    start_step: int = 0,
    action_contrast_seed: int = 0,
) -> dict[str, float]:
    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    if model.config.action_contrast_weight < 0:
        raise ValueError("action-contrast-weight must be nonnegative")
    if model.config.action_contrast_margin < 0:
        raise ValueError("action-contrast-margin must be nonnegative")
    model.train()
    batch_iterator = iter(batches)
    totals = {
        "loss": 0.0,
        "regression": 0.0,
        "cosine": 0.0,
        "inverse_dynamics": 0.0,
        "action_contrast": 0.0,
    }
    generator = torch.Generator(device=torch.device(device)).manual_seed(
        action_contrast_seed
    )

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
        contrast_weight = model.config.action_contrast_weight
        contrast_active = (
            step >= config.variance_warmup_steps
            and not model.config.deterministic
            and contrast_weight > 0.0
        )
        if contrast_active:
            shuffled_actions = corrupt_action_batch(
                batch["actions"],
                batch["action_mask"],
                batch["horizon"],
                generator,
            )
            shuffled_prediction = model(
                batch["z_t"],
                shuffled_actions,
                batch["action_mask"],
                batch["horizon"],
            )
            shuffled_variance = shuffled_prediction.log_var.exp()
            shuffled_nll = 0.5 * (
                (shuffled_prediction.mu - batch["z_target"]).square()
                / shuffled_variance
                + shuffled_prediction.log_var
            ).mean()
            positive_nll = (
                0.5
                * (
                    (prediction.mu - batch["z_target"]).square()
                    / prediction.log_var.exp()
                    + prediction.log_var
                )
                .mean()
                .detach()
            )
            losses["action_contrast"] = torch.nn.functional.relu(
                model.config.action_contrast_margin - (shuffled_nll - positive_nll)
            )
            losses["loss"] = losses["loss"] + contrast_weight * losses["action_contrast"]
        else:
            losses["action_contrast"] = prediction.mu.new_zeros(())
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
        for name in totals:
            totals[name] += float(losses[name].detach().cpu())

    return {name: value / num_steps for name, value in totals.items()}
