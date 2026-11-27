from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from .config import ModelConfig, PlannerConfig


@dataclass(frozen=True)
class ExperimentPreset:
    name: str
    model: ModelConfig
    planner: PlannerConfig
    use_manifold: bool
    requires_separate_checkpoint: bool = True


def _fixed_schedule(schedule: tuple[int, ...], **overrides: Any) -> PlannerConfig:
    options = {"candidates": 256, **overrides}
    candidates = options.pop("candidates")
    config = PlannerConfig(
        candidates=candidates,
        iterations=5,
        elites=32,
        coarse_schedule=schedule,
        fine_schedule=schedule,
        stop_threshold=float("inf"),
        uncertainty_penalty=0.0,
        min_trusted_steps=0,
        execute_steps=min(2, schedule[0]),
    )
    return replace(config, **options)


def get_preset(
    name: str,
    model_overrides: dict[str, Any] | None = None,
    planner_overrides: dict[str, Any] | None = None,
) -> ExperimentPreset:
    model_overrides = model_overrides or {}
    planner_overrides = planner_overrides or {}

    if name == "adaptive_dual":
        preset = ExperimentPreset(
            name=name,
            model=ModelConfig(**model_overrides),
            planner=PlannerConfig(**planner_overrides),
            use_manifold=True,
        )
    elif name == "adaptive_aleatoric":
        preset = ExperimentPreset(
            name=name,
            model=replace(ModelConfig(**model_overrides), manifold_weight=0.0),
            planner=PlannerConfig(**planner_overrides),
            use_manifold=False,
        )
    elif name == "adaptive_no_inverse":
        preset = ExperimentPreset(
            name=name,
            model=replace(ModelConfig(**model_overrides), inverse_dynamics_weight=0.0),
            planner=PlannerConfig(**planner_overrides),
            use_manifold=True,
        )
    elif name == "adaptive_no_cosine":
        preset = ExperimentPreset(
            name=name,
            model=replace(ModelConfig(**model_overrides), cosine_weight=0.0),
            planner=PlannerConfig(**planner_overrides),
            use_manifold=True,
        )
    elif name in {
        "adaptive_no_uncertainty",
        "adaptive_no_manifold",
        "adaptive_no_downshift",
        "adaptive_no_refinement",
    }:
        planner = PlannerConfig(**planner_overrides)
        if name == "adaptive_no_uncertainty":
            planner = replace(
                planner,
                stop_threshold=float("inf"),
                uncertainty_penalty=0.0,
                min_trusted_steps=0,
            )
        elif name == "adaptive_no_downshift":
            planner = replace(planner, fine_schedule=planner.coarse_schedule)
        elif name == "adaptive_no_refinement":
            planner = replace(planner, min_trusted_steps=0)
        preset = ExperimentPreset(
            name=name,
            model=ModelConfig(**model_overrides),
            planner=planner,
            use_manifold=name != "adaptive_no_manifold",
            requires_separate_checkpoint=False,
        )
    elif name == "fixed_jump_8":
        preset = ExperimentPreset(
            name=name,
            model=ModelConfig(**model_overrides),
            planner=_fixed_schedule((8,), **planner_overrides),
            use_manifold=False,
            requires_separate_checkpoint=False,
        )
    elif name == "fixed_jump_16":
        preset = ExperimentPreset(
            name=name,
            model=ModelConfig(**model_overrides),
            planner=_fixed_schedule((16,), **planner_overrides),
            use_manifold=False,
            requires_separate_checkpoint=False,
        )
    elif name == "one_step_mpc_5":
        preset = ExperimentPreset(
            name=name,
            model=ModelConfig(**model_overrides),
            planner=_fixed_schedule((1, 1, 1, 1, 1), **planner_overrides),
            use_manifold=False,
        )
    elif name == "one_step_mpc_30":
        preset = ExperimentPreset(
            name=name,
            model=ModelConfig(**model_overrides),
            planner=_fixed_schedule(
                (1,) * 30,
                **{"candidates": 64, **planner_overrides},
            ),
            use_manifold=False,
        )
    else:
        raise ValueError(f"unknown experiment preset: {name}")
    return preset


def list_presets() -> tuple[str, ...]:
    return (
        "adaptive_dual",
        "adaptive_aleatoric",
        "adaptive_no_inverse",
        "adaptive_no_cosine",
        "adaptive_no_uncertainty",
        "adaptive_no_manifold",
        "adaptive_no_downshift",
        "adaptive_no_refinement",
        "fixed_jump_8",
        "fixed_jump_16",
        "one_step_mpc_5",
        "one_step_mpc_30",
    )
