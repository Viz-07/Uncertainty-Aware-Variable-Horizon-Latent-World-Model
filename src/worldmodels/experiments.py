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
    uses_stop_threshold: bool = True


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


def apply_stop_threshold(
    preset: ExperimentPreset,
    stop_threshold: float | None,
) -> PlannerConfig:
    if stop_threshold is None or not preset.uses_stop_threshold:
        return preset.planner
    return replace(preset.planner, stop_threshold=stop_threshold)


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
    elif name == "adaptive_ensemble":
        preset = ExperimentPreset(
            name=name,
            model=replace(ModelConfig(**model_overrides), ensemble_size=3),
            planner=PlannerConfig(**planner_overrides),
            use_manifold=True,
        )
    elif name == "adaptive_deterministic":
        preset = ExperimentPreset(
            name=name,
            model=replace(ModelConfig(**model_overrides), deterministic=True),
            planner=replace(
                PlannerConfig(**planner_overrides),
                stop_threshold=float("inf"),
                uncertainty_penalty=0.0,
                min_trusted_steps=0,
            ),
            use_manifold=False,
            uses_stop_threshold=False,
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
    elif name == "simulator_oracle":
        preset = ExperimentPreset(
            name=name,
            model=ModelConfig(**model_overrides),
            planner=PlannerConfig(
                **{
                    "coarse_schedule": (8,),
                    "fine_schedule": (8,),
                    "execute_steps": 2,
                    "stop_threshold": float("inf"),
                    "uncertainty_penalty": 0.0,
                    "min_trusted_steps": 0,
                    **planner_overrides,
                }
            ),
            use_manifold=False,
            requires_separate_checkpoint=False,
            uses_stop_threshold=False,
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
            planner = replace(planner, allow_downshift=False)
        elif name == "adaptive_no_refinement":
            planner = replace(
                planner,
                stop_threshold=float("inf"),
                min_trusted_steps=0,
            )
        preset = ExperimentPreset(
            name=name,
            model=ModelConfig(**model_overrides),
            planner=planner,
            use_manifold=name != "adaptive_no_manifold",
            requires_separate_checkpoint=False,
            uses_stop_threshold=name
            not in {"adaptive_no_uncertainty", "adaptive_no_refinement"},
        )
    elif name in {
        "fixed_jump_1",
        "fixed_jump_2",
        "fixed_jump_4",
        "fixed_jump_8",
        "fixed_jump_16",
    }:
        horizon = int(name.removeprefix("fixed_jump_"))
        preset = ExperimentPreset(
            name=name,
            model=ModelConfig(**model_overrides),
            planner=_fixed_schedule((horizon,), **planner_overrides),
            use_manifold=False,
            requires_separate_checkpoint=False,
            uses_stop_threshold=False,
        )
    elif name == "one_step_mpc_5":
        preset = ExperimentPreset(
            name=name,
            model=ModelConfig(**model_overrides),
            planner=_fixed_schedule((1, 1, 1, 1, 1), **planner_overrides),
            use_manifold=False,
            uses_stop_threshold=False,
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
            uses_stop_threshold=False,
        )
    else:
        raise ValueError(f"unknown experiment preset: {name}")
    return preset


def list_presets() -> tuple[str, ...]:
    return (
        "adaptive_dual",
        "adaptive_deterministic",
        "adaptive_ensemble",
        "adaptive_aleatoric",
        "adaptive_no_inverse",
        "adaptive_no_cosine",
        "adaptive_no_uncertainty",
        "adaptive_no_manifold",
        "adaptive_no_downshift",
        "adaptive_no_refinement",
        "fixed_jump_1",
        "fixed_jump_2",
        "fixed_jump_4",
        "fixed_jump_8",
        "fixed_jump_16",
        "one_step_mpc_5",
        "one_step_mpc_30",
        "simulator_oracle",
    )
