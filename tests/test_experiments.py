import unittest

from worldmodels.experiments import get_preset, list_presets


class ExperimentPresetTests(unittest.TestCase):
    def test_adaptive_presets_isolate_uncertainty_components(self) -> None:
        dual = get_preset("adaptive_dual")
        aleatoric = get_preset("adaptive_aleatoric")
        no_inverse = get_preset("adaptive_no_inverse")
        self.assertTrue(dual.use_manifold)
        self.assertFalse(aleatoric.use_manifold)
        self.assertEqual(aleatoric.model.manifold_weight, 0.0)
        self.assertEqual(no_inverse.model.inverse_dynamics_weight, 0.0)

    def test_fixed_presets_disable_truncation(self) -> None:
        fixed = get_preset("fixed_jump_8")
        self.assertEqual(fixed.planner.coarse_schedule, (8,))
        self.assertEqual(fixed.planner.fine_schedule, (8,))
        self.assertEqual(fixed.planner.stop_threshold, float("inf"))
        self.assertEqual(fixed.planner.min_trusted_steps, 0)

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
            "adaptive_aleatoric",
            "adaptive_no_inverse",
            "fixed_jump_8",
            "fixed_jump_16",
            "one_step_mpc_5",
            "one_step_mpc_30",
        })


if __name__ == "__main__":
    unittest.main()
