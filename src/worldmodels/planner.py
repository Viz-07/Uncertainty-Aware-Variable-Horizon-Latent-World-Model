from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import PlannerConfig
from .uncertainty import ManifoldIndex


@dataclass
class PlanResult:
    actions: Tensor
    schedule: tuple[int, ...]
    score: Tensor
    trusted_steps: int
    trusted_control_steps: int
    cumulative_uncertainty: float
    uncertainty_trace: tuple[float, ...]
    downshifted: bool
    forward_passes: int = 0
    candidate_evaluations: int = 0
    predictor_flops: int = 0
    planner_flops: int = 0
    iterations_run: int = 0
    deadline_limited: bool = False
    simulator_steps: int = 0


@runtime_checkable
class PlannerProtocol(Protocol):
    def plan(
        self,
        z_t: Tensor,
        goal_z: Tensor,
        generator: torch.Generator | None = None,
    ) -> PlanResult: ...


class AdaptiveCEMPlanner:
    def __init__(
        self,
        model: nn.Module,
        action_dim: int,
        max_horizon: int,
        config: PlannerConfig | None = None,
        manifold_index: ManifoldIndex | None = None,
        measure_flops: bool = False,
    ) -> None:
        self.model = model
        self.action_dim = action_dim
        self.max_horizon = max_horizon
        self.config = config or PlannerConfig()
        self.manifold_index = manifold_index
        self.measure_flops = measure_flops
        if self.config.metric not in {"cosine", "l2"}:
            raise ValueError("metric must be 'cosine' or 'l2'")
        if not self.config.coarse_schedule or not self.config.fine_schedule:
            raise ValueError("planner schedules cannot be empty")
        if any(horizon < 1 for horizon in self.config.coarse_schedule + self.config.fine_schedule):
            raise ValueError("planner horizons must be positive")
        if max(self.config.coarse_schedule + self.config.fine_schedule) > max_horizon:
            raise ValueError("planner schedules exceed the model max_horizon")
        if self.config.candidates < 1 or self.config.iterations < 1 or self.config.elites < 1:
            raise ValueError("candidates, iterations, and elites must be positive")
        if self.config.elites > self.config.candidates:
            raise ValueError("elites cannot exceed candidates")
        if self.config.execute_steps < 1:
            raise ValueError("execute_steps must be positive")
        if self.config.stop_threshold < 0:
            raise ValueError("stop_threshold cannot be negative")
        budget = self.config.time_budget_seconds
        if budget is not None and (
            isinstance(budget, bool) or not 0.0 < budget < float("inf")
        ):
            raise ValueError("time_budget_seconds must be positive and finite")
        self.device = next(model.parameters()).device

    def _distance(self, prediction: Tensor, goal: Tensor) -> Tensor:
        if self.config.metric == "cosine":
            return 1.0 - F.cosine_similarity(
                prediction.flatten(1),
                goal.flatten(0).unsqueeze(0).expand(prediction.shape[0], -1),
                dim=-1,
            )
        return (prediction - goal.unsqueeze(0)).square().mean(dim=(1, 2))

    def _evaluate(
        self,
        z_t: Tensor,
        goal_z: Tensor,
        plan_actions: Tensor,
        plan_mask: Tensor,
        schedule: tuple[int, ...],
    ) -> tuple[Tensor, Tensor, Tensor, list[Tensor]]:
        candidates = plan_actions.shape[0]
        current = z_t.unsqueeze(0).expand(candidates, -1, -1)
        trusted_latent = current.clone()
        cumulative_uncertainty = torch.zeros(candidates, device=self.device)
        trusted_steps = torch.zeros(candidates, dtype=torch.long, device=self.device)
        trusted_control_steps = torch.zeros(candidates, dtype=torch.long, device=self.device)
        uncertainty_trace: list[Tensor] = []

        for macro_index, horizon in enumerate(schedule):
            model_inputs = (
                current,
                plan_actions[:, macro_index],
                plan_mask[:, macro_index],
                torch.full((candidates,), horizon, dtype=torch.long, device=self.device),
            )
            prediction = self.model(*model_inputs)
            uncertainty = self.model.uncertainty(prediction, self.manifold_index)
            uncertainty_trace.append(uncertainty.detach())
            proposed_uncertainty = cumulative_uncertainty + uncertainty
            trusted = proposed_uncertainty <= self.config.stop_threshold
            trusted_latent = torch.where(
                trusted.unsqueeze(-1).unsqueeze(-1),
                prediction.mu,
                trusted_latent,
            )
            trusted_steps += trusted.long()
            trusted_control_steps += trusted.long() * horizon
            cumulative_uncertainty = proposed_uncertainty
            current = prediction.mu

        scores = self._distance(trusted_latent, goal_z)
        scores = scores + self.config.uncertainty_penalty * cumulative_uncertainty
        return scores, trusted_steps, trusted_control_steps, uncertainty_trace

    def _run_schedule(
        self,
        z_t: Tensor,
        goal_z: Tensor,
        schedule: tuple[int, ...],
        generator: torch.Generator,
        deadline: float | None,
    ) -> tuple[PlanResult, bool]:
        macro_steps = len(schedule)
        mean = torch.zeros(
            macro_steps,
            self.max_horizon,
            self.action_dim,
            device=self.device,
        )
        std = torch.full_like(mean, self.config.initial_std)
        best_result: PlanResult | None = None
        iterations_run = 0
        deadline_limited = False

        for _ in range(self.config.iterations):
            if (
                deadline is not None
                and best_result is not None
                and time.perf_counter() >= deadline
            ):
                deadline_limited = True
                break
            iterations_run += 1
            samples = mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(
                self.config.candidates,
                macro_steps,
                self.max_horizon,
                self.action_dim,
                device=self.device,
                generator=generator,
            )
            plan_mask = torch.zeros(
                self.config.candidates,
                macro_steps,
                self.max_horizon,
                dtype=torch.bool,
                device=self.device,
            )
            for macro_index, horizon in enumerate(schedule):
                plan_mask[:, macro_index, :horizon] = True

            scores, trusted_steps, trusted_control_steps, trace = self._evaluate(
                z_t,
                goal_z,
                samples,
                plan_mask,
                schedule,
            )
            elite_count = min(self.config.elites, self.config.candidates)
            elite_indices = torch.topk(scores, elite_count, largest=False).indices
            elite_samples = samples[elite_indices]
            mean = elite_samples.mean(dim=0)
            std = elite_samples.std(dim=0, unbiased=False).clamp_min(self.config.min_std)

            best_index = elite_indices[0]
            best_result = PlanResult(
                actions=samples[
                    best_index,
                    0,
                    : min(self.config.execute_steps, schedule[0]),
                ].detach().cpu(),
                schedule=schedule,
                score=scores[best_index].detach().cpu(),
                trusted_steps=int(trusted_steps[best_index].item()),
                trusted_control_steps=int(trusted_control_steps[best_index].item()),
                cumulative_uncertainty=float(
                    sum(step[best_index].item() for step in trace)
                ),
                uncertainty_trace=tuple(
                    float(step[best_index].item()) for step in trace
                ),
                downshifted=False,
            )
            if deadline is not None and time.perf_counter() >= deadline:
                deadline_limited = True

        if best_result is None:
            raise RuntimeError("CEM requires at least one iteration")
        best_result.forward_passes = iterations_run * macro_steps
        best_result.candidate_evaluations = (
            self.config.candidates * iterations_run * macro_steps
        )
        best_result.iterations_run = iterations_run
        best_result.deadline_limited = deadline_limited
        should_downshift = best_result.trusted_steps < self.config.min_trusted_steps
        return best_result, should_downshift

    def plan(
        self,
        z_t: Tensor,
        goal_z: Tensor,
        generator: torch.Generator | None = None,
    ) -> PlanResult:
        if not self.measure_flops:
            return self._plan(z_t, goal_z, generator)
        from torch.utils.flop_counter import FlopCounterMode

        with FlopCounterMode(display=False) as counter:
            result = self._plan(z_t, goal_z, generator)
        counts = counter.get_flop_counts()
        result.planner_flops = int(counter.get_total_flops())
        model_counts = counts.get(type(self.model).__name__, {})
        result.predictor_flops = int(sum(model_counts.values()))
        return result

    @torch.no_grad()
    def _plan(
        self,
        z_t: Tensor,
        goal_z: Tensor,
        generator: torch.Generator | None = None,
    ) -> PlanResult:
        z_t = z_t.to(self.device)
        goal_z = goal_z.to(self.device)
        if generator is None:
            generator = torch.Generator(device=self.device)

        was_training = self.model.training
        self.model.eval()
        deadline = (
            None
            if self.config.time_budget_seconds is None
            else time.perf_counter() + self.config.time_budget_seconds
        )
        try:
            coarse_result, should_downshift = self._run_schedule(
                z_t,
                goal_z,
                self.config.coarse_schedule,
                generator,
                deadline,
            )
            if not should_downshift or not self.config.allow_downshift:
                return coarse_result
            if deadline is not None and time.perf_counter() >= deadline:
                coarse_result.deadline_limited = True
                return coarse_result

            fine_result, _ = self._run_schedule(
                z_t,
                goal_z,
                self.config.fine_schedule,
                generator,
                deadline,
            )
            fine_result.downshifted = True
            fine_result.actions = fine_result.actions[: self.config.execute_steps]
            fine_result.forward_passes += coarse_result.forward_passes
            fine_result.candidate_evaluations += coarse_result.candidate_evaluations
            fine_result.iterations_run += coarse_result.iterations_run
            fine_result.deadline_limited = (
                fine_result.deadline_limited or coarse_result.deadline_limited
            )
            return fine_result
        finally:
            self.model.train(was_training)
