import math
import unittest

from worldmodels.experiments import apply_stop_threshold, get_preset, list_presets


class ExperimentPresetTests(unittest.TestCase):
    def test_adaptive_presets_isolate_uncertainty_components(self) -> None:
        dual = get_preset("adaptive_dual")
        deterministic = get_preset("adaptive_deterministic")
        ensemble = get_preset("adaptive_ensemble")
        aleatoric = get_preset("adaptive_aleatoric")
        no_inverse = get_preset("adaptive_no_inverse")
        no_cosine = get_preset("adaptive_no_cosine")
        self.assertTrue(dual.use_manifold)
        self.assertTrue(deterministic.model.deterministic)
        self.assertFalse(deterministic.use_manifold)
        self.assertEqual(deterministic.planner.stop_threshold, float("inf"))
        self.assertTrue(deterministic.requires_separate_checkpoint)
        self.assertEqual(ensemble.model.ensemble_size, 3)
        self.assertTrue(ensemble.use_manifold)
        self.assertTrue(ensemble.requires_separate_checkpoint)
        self.assertFalse(aleatoric.use_manifold)
        self.assertEqual(aleatoric.model.manifold_weight, 0.0)
        self.assertEqual(no_inverse.model.inverse_dynamics_weight, 0.0)
        self.assertEqual(no_cosine.model.cosine_weight, 0.0)
        self.assertTrue(no_inverse.requires_separate_checkpoint)
        self.assertTrue(no_cosine.requires_separate_checkpoint)

    def test_planner_ablations_share_the_dual_checkpoint(self) -> None:
        no_uncertainty = get_preset("adaptive_no_uncertainty")
        no_manifold = get_preset("adaptive_no_manifold")
        no_downshift = get_preset("adaptive_no_downshift")
        no_refinement = get_preset("adaptive_no_refinement")
        self.assertEqual(no_uncertainty.planner.stop_threshold, float("inf"))
        self.assertEqual(no_uncertainty.planner.uncertainty_penalty, 0.0)
        self.assertFalse(no_manifold.use_manifold)
        self.assertFalse(no_downshift.planner.allow_downshift)
        self.assertEqual(no_downshift.planner.fine_schedule, (4, 2, 1))
        self.assertTrue(math.isfinite(no_downshift.planner.stop_threshold))
        self.assertGreater(no_downshift.planner.uncertainty_penalty, 0.0)
        self.assertEqual(no_refinement.planner.min_trusted_steps, 0)
        self.assertEqual(no_refinement.planner.stop_threshold, float("inf"))
        self.assertEqual(
            no_refinement.planner.uncertainty_penalty,
            get_preset("adaptive_dual").planner.uncertainty_penalty,
        )
        for preset in (
            no_uncertainty,
            no_manifold,
            no_downshift,
            no_refinement,
            get_preset("fixed_jump_8"),
        ):
            self.assertFalse(preset.requires_separate_checkpoint)

    def test_fixed_presets_disable_truncation(self) -> None:
        for horizon in (1, 2, 4, 8, 16):
            fixed = get_preset(f"fixed_jump_{horizon}")
            self.assertEqual(fixed.planner.coarse_schedule, (horizon,))
            self.assertEqual(fixed.planner.fine_schedule, (horizon,))
            self.assertEqual(fixed.planner.stop_threshold, float("inf"))
            self.assertEqual(fixed.planner.min_trusted_steps, 0)
            self.assertFalse(fixed.requires_separate_checkpoint)

    def test_global_threshold_only_applies_to_threshold_using_presets(self) -> None:
        for name in (
            "adaptive_dual",
            "adaptive_aleatoric",
            "adaptive_ensemble",
            "adaptive_no_inverse",
            "adaptive_no_cosine",
            "adaptive_no_manifold",
            "adaptive_no_downshift",
        ):
            preset = get_preset(name)
            self.assertEqual(apply_stop_threshold(preset, 0.25).stop_threshold, 0.25)
        for name in (
            "adaptive_deterministic",
            "adaptive_no_uncertainty",
            "adaptive_no_refinement",
            "fixed_jump_8",
            "one_step_mpc_5",
            "one_step_mpc_30",
        ):
            preset = get_preset(name)
            self.assertEqual(
                apply_stop_threshold(preset, 0.25).stop_threshold,
                float("inf"),
            )

    def test_simulator_oracle_preset_uses_true_environment_rollouts(self) -> None:
        oracle = get_preset("simulator_oracle")
        self.assertEqual(oracle.planner.coarse_schedule, (8,))
        self.assertEqual(oracle.planner.fine_schedule, (8,))
        self.assertEqual(oracle.planner.execute_steps, 2)
        self.assertEqual(oracle.planner.stop_threshold, float("inf"))
        self.assertEqual(oracle.planner.uncertainty_penalty, 0.0)
        self.assertEqual(oracle.planner.min_trusted_steps, 0)
        self.assertFalse(oracle.use_manifold)
        self.assertFalse(oracle.requires_separate_checkpoint)
        self.assertFalse(oracle.uses_stop_threshold)
        self.assertEqual(
            apply_stop_threshold(oracle, 0.25).stop_threshold,
            float("inf"),
        )

    def test_overrides_and_preset_listing(self) -> None:
        preset = get_preset(
            "one_step_mpc_30",
            model_overrides={"action_dim": 9},
            planner_overrides={"candidates": 128, "iterations": 2},
        )
        self.assertEqual(preset.model.action_dim, 9)
        self.assertEqual(preset.planner.candidates, 128)
        self.assertEqual(preset.planner.iterations, 2)
        self.assertEqual(len(preset.planner.coarse_schedule), 30)
        self.assertEqual(set(list_presets()), {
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
        })


if __name__ == "__main__":
    unittest.main()
