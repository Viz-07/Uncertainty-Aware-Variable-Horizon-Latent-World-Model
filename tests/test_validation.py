import argparse
import json
import tempfile
import unittest
from pathlib import Path

import torch

from worldmodels.__main__ import run_train, run_validate
from worldmodels.cache import save_trajectory_cache
from worldmodels.checkpoint import load_checkpoint
from worldmodels.config import ModelConfig
from worldmodels.data import Trajectory, synthetic_trajectories
from worldmodels.diagnostics import (
    evaluate_latent_batches,
    evaluate_uncertainty_regimes,
)
from worldmodels.model import JumpPredictor
from worldmodels.uncertainty import ManifoldIndex, fit_manifold_index_from_cache


class CacheValidationTests(unittest.TestCase):
    def test_manifold_index_is_streamed_and_reproducible(self) -> None:
        trajectories = synthetic_trajectories(
            num_trajectories=5,
            trajectory_length=6,
            latent_tokens=2,
            latent_dim=3,
            action_dim=2,
            seed=2,
        )
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            save_trajectory_cache(trajectories, cache_dir, shard_size=2)
            first = fit_manifold_index_from_cache(
                cache_dir,
                max_reference_states=4,
                seed=7,
            )
            second = fit_manifold_index_from_cache(
                cache_dir,
                max_reference_states=4,
                seed=7,
            )
            self.assertEqual(first._reference.shape[0], 4)
            self.assertTrue(torch.equal(first._reference, second._reference))

    def test_manifold_index_rejects_cache_without_valid_states(self) -> None:
        trajectory = synthetic_trajectories(
            num_trajectories=1,
            trajectory_length=4,
            latent_tokens=2,
            latent_dim=3,
            action_dim=2,
        )[0]
        trajectory = Trajectory(
            latents=trajectory.latents,
            actions=trajectory.actions,
            valids=torch.zeros(4, dtype=torch.bool),
        )
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            save_trajectory_cache([trajectory], cache_dir)
            with self.assertRaisesRegex(ValueError, "no valid latent states"):
                fit_manifold_index_from_cache(cache_dir)

    def test_batch_metrics_include_each_horizon_and_restore_mode(self) -> None:
        config = ModelConfig(
            latent_tokens=2,
            latent_dim=4,
            action_dim=2,
            max_horizon=4,
            model_dim=8,
            action_heads=2,
            action_layers=1,
            predictor_layers=1,
        )
        model = JumpPredictor(config)
        model.train()
        generator = torch.Generator().manual_seed(3)
        z_t = torch.randn(4, 2, 4, generator=generator)
        actions = torch.randn(4, 4, 2, generator=generator)
        horizons = torch.tensor([1, 2, 2, 4])
        mask = torch.arange(4).unsqueeze(0) < horizons.unsqueeze(1)
        batch = {
            "z_t": z_t,
            "z_target": z_t + 0.1 * torch.randn(4, 2, 4, generator=generator),
            "actions": actions,
            "action_mask": mask,
            "horizon": horizons,
            "goal_z": z_t,
        }
        index = ManifoldIndex(max_reference_states=8).fit(z_t)
        metrics = evaluate_latent_batches(
            model,
            [batch],
            "cpu",
            manifold_index=index,
            compare_iterated=True,
        )
        self.assertTrue(model.training)
        self.assertEqual(metrics["sample_count"], 4)
        self.assertEqual(set(metrics["per_horizon"]), {"1", "2", "4"})
        self.assertEqual(metrics["per_horizon"]["2"]["count"], 2)
        self.assertIn("mean_iterated_cosine", metrics["per_horizon"]["4"])
        self.assertIn("mean_improvement", metrics["per_horizon"]["4"])
        self.assertGreaterEqual(metrics["stop_threshold"], 0.0)
        self.assertGreaterEqual(metrics["mean_inverse_rmse"], 0.0)

    def test_uncertainty_regimes_cover_clean_shuffled_and_ood_chunks(self) -> None:
        config = ModelConfig(
            latent_tokens=2,
            latent_dim=4,
            action_dim=2,
            max_horizon=4,
            model_dim=8,
            action_heads=2,
            action_layers=1,
            predictor_layers=1,
        )
        model = JumpPredictor(config)
        model.train()
        generator = torch.Generator().manual_seed(5)
        z_t = torch.randn(4, 2, 4, generator=generator)
        actions = torch.randn(4, 4, 2, generator=generator)
        horizons = torch.tensor([1, 2, 2, 4])
        batch = {
            "z_t": z_t,
            "z_target": z_t + 0.1 * torch.randn(4, 2, 4, generator=generator),
            "actions": actions,
            "action_mask": torch.arange(4).unsqueeze(0) < horizons.unsqueeze(1),
            "horizon": horizons,
        }
        torch.manual_seed(9)
        report = evaluate_uncertainty_regimes(
            model,
            [batch],
            "cpu",
            ood_noise_std=2.0,
        )
        self.assertTrue(model.training)
        self.assertEqual(report["sample_count"], 20)
        self.assertEqual(
            {name: values["count"] for name, values in report["regimes"].items()},
            {
                "in_distribution": 4,
                "shuffled_actions": 4,
                "noised_actions": 4,
                "negated_actions": 4,
                "ood_state": 4,
            },
        )
        for key in (
            "shuffled_action_detection_auroc",
            "noised_action_detection_auroc",
            "negated_action_detection_auroc",
            "held_out_corruption_detection_auroc",
            "ood_state_detection_auroc",
            "combined_corruption_detection_auroc",
        ):
            self.assertGreaterEqual(report[key], 0.0)
            self.assertLessEqual(report[key], 1.0)
        self.assertEqual(report["stop_threshold_source"], "in_distribution_validation")
        self.assertEqual(report["regimes"]["ood_state"]["mean_manifold_drift"], 0.0)
        with self.assertRaisesRegex(ValueError, "ood-noise-std"):
            evaluate_uncertainty_regimes(model, [batch], "cpu", ood_noise_std=-1.0)

    def test_training_and_validation_enforce_split_protocol_and_provenance(self) -> None:
        trajectories = synthetic_trajectories(
            num_trajectories=7,
            trajectory_length=6,
            latent_tokens=2,
            latent_dim=4,
            action_dim=2,
            seed=11,
        )
        for index, trajectory in enumerate(trajectories):
            trajectory.trajectory_id = f"trajectory-{index}"
            trajectory.split = "test" if index == 6 else "calibration" if index >= 4 else "train"
            trajectory.cluster_id = f"cluster-{index}"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache_dir = root / "cache"
            checkpoint_path = root / "predictor.pt"
            save_trajectory_cache(trajectories, cache_dir, shard_size=2)
            train_args = argparse.Namespace(
                cache=str(cache_dir),
                output=str(checkpoint_path),
                steps=2,
                batch_size=2,
                num_workers=0,
                horizons=[1, 2, 4],
                model_dim=8,
                action_heads=2,
                action_layers=1,
                predictor_layers=1,
                dropout=0.0,
                min_log_var=-6.0,
                max_log_var=4.0,
                beta_nll=0.5,
                cosine_weight=0.1,
                inverse_dynamics_weight=0.0,
                manifold_weight=1.0,
                action_contrast_weight=0.5,
                action_contrast_margin=0.25,
                deterministic=False,
                ensemble_size=1,
                learning_rate=1e-3,
                variance_warmup_steps=0,
                grad_clip=1.0,
                seed=3,
                device="cpu",
                split="train",
            )
            train_result = run_train(train_args)
            self.assertEqual(
                train_result["split_trajectory_counts"],
                {"train": 4, "calibration": 2, "test": 1},
            )
            self.assertEqual(len(train_result["checkpoint_identity"]["sha256"]), 64)
            metadata = load_checkpoint(checkpoint_path)["metadata"]
            self.assertEqual(
                metadata["loss_protocol"],
                "beta_weighted_gaussian_nll+action_contrastive_margin",
            )
            self.assertEqual(metadata["model_config"]["inverse_dynamics_weight"], 0.0)
            self.assertEqual(metadata["model_config"]["action_contrast_weight"], 0.5)
            self.assertEqual(metadata["split"], "train")
            self.assertIn("sha256", metadata["cache_identity"])

            validation_options = {
                "checkpoint": str(checkpoint_path),
                "cache": str(cache_dir),
                "reference_cache": None,
                "output": None,
                "batch_size": 2,
                "num_workers": 0,
                "max_reference_states": 4,
                "reference_chunk_size": 4,
                "threshold_quantile": 0.85,
                "stop_threshold": None,
                "divergence_quantile": 0.85,
                "compare_iterated": False,
                "robustness": False,
                "ood_noise_std": 1.0,
                "bootstrap_resamples": 20,
                "bootstrap_confidence": 0.95,
                "seed": 3,
                "device": "cpu",
            }
            calibration = run_validate(
                argparse.Namespace(**validation_options, split="calibration")
            )
            self.assertEqual(calibration["stop_threshold_source"], "calibration_split_fit")
            self.assertIn("gaussian_nll", calibration["calibration"])
            self.assertIn("interval_coverage", calibration["calibration"])
            self.assertIsNotNone(
                calibration["calibration"]["confidence_intervals"]["gaussian_nll"]
            )
            with self.assertRaisesRegex(ValueError, "stop-threshold is required"):
                run_validate(argparse.Namespace(**validation_options, split="test"))

            test_output = root / "test-report.json"
            test_report = run_validate(
                argparse.Namespace(
                    **{
                        **validation_options,
                        "split": "test",
                        "stop_threshold": 0.5,
                        "output": str(test_output),
                    }
                )
            )
            self.assertEqual(test_report["stop_threshold"], 0.5)
            self.assertEqual(test_report["stop_threshold_source"], "fixed_calibration")
            self.assertEqual(test_report["checkpoint_identity"]["sha256"], train_result["checkpoint_identity"]["sha256"])
            self.assertEqual(json.loads(test_output.read_text())["split"], "test")
            train_args.split = "test"
            with self.assertRaisesRegex(ValueError, "only use the train split"):
                run_train(train_args)

    def test_empty_validation_data_is_rejected(self) -> None:
        config = ModelConfig(
            latent_tokens=2,
            latent_dim=4,
            action_dim=2,
            max_horizon=4,
            model_dim=8,
            action_heads=2,
            action_layers=1,
            predictor_layers=1,
        )
        with self.assertRaisesRegex(ValueError, "validation data iterator is empty"):
            evaluate_latent_batches(JumpPredictor(config), [], "cpu")


if __name__ == "__main__":
    unittest.main()
