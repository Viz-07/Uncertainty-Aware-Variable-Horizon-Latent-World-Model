import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from worldmodels.cache import resolve_trajectory_split, save_trajectory_cache
from worldmodels.data import Trajectory
from worldmodels.encoder import CrossAttentionPooler
from worldmodels.representation import (
    evaluate_backbone_ceiling,
    evaluate_representation_cache,
    train_action_supervised_pooler,
)


class TinyBackbone(nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        flattened = images.flatten(1)
        return torch.stack((flattened, -flattened), dim=1)


class HalfTinyBackbone(nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        flattened = images.flatten(1).to(torch.float16)
        return torch.stack((flattened, -flattened), dim=1)


def action_trajectories() -> list[Trajectory]:
    generator = torch.Generator().manual_seed(7)
    basis = torch.randn(2, 4, generator=generator)
    basis = basis / basis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    control = torch.randn(2, 4, generator=generator) / 2**0.5
    trajectories = []
    for index in range(12):
        actions = torch.randn(10, 2, generator=generator)
        state = torch.zeros(4)
        latents = []
        for action in actions:
            state = 0.6 * state + action @ control
            latents.append(state.unsqueeze(0) * basis)
        split = "train" if index < 8 else "calibration" if index < 10 else "test"
        trajectories.append(
            Trajectory(
                latents=torch.stack(latents),
                actions=actions,
                trajectory_id=f"representation-{index}",
                split=split,
                cluster_id=f"cluster-{index}",
            )
        )
    return trajectories


class RepresentationDiagnosticTests(unittest.TestCase):
    def test_ceiling_probe_reports_multiseed_raw_feature_metrics(self) -> None:
        generator = torch.Generator().manual_seed(3)
        episodes, length = 16, 8
        observations = torch.randint(
            0,
            256,
            (episodes * length, 2, 2, 3),
            generator=generator,
            dtype=torch.uint8,
        )
        actions = torch.randn(episodes * length, 2, generator=generator)
        terminals = torch.zeros(episodes * length, dtype=torch.bool)
        terminals[length - 1 :: length] = True
        dataset = {
            "observations": observations,
            "actions": actions,
            "terminals": terminals,
            "next_observations": observations.clone(),
        }
        report = evaluate_backbone_ceiling(
            TinyBackbone(),
            dataset,
            dataset,
            trajectory_id_prefix="cube-train",
            seeds=(0, 1),
            max_trajectories=12,
            trajectory_limit=3,
            batch_size=4,
            ridge_grid=(1.0,),
        )

        self.assertEqual(report["evidence_status"], "frozen_backbone_ceiling_probe")
        self.assertEqual(len(report["per_seed"]), 2)
        for name in (
            "effective_rank_normalized",
            "adjacent_frame_cosine",
            "centered_adjacent_cosine",
            "delta_norm_ratio",
            "action_predictability_r2",
            "delta_action_partial_r2",
        ):
            self.assertIn(name, report["aggregate"])
            self.assertEqual(len(report["aggregate"][name]["values"]), 2)
            self.assertTrue(
                all(
                    torch.isfinite(torch.tensor(value))
                    for value in report["aggregate"][name]["values"]
                )
            )
        self.assertEqual(report["protocol"]["pooling"], "mean_patch_tokens")

    def test_cache_diagnostics_are_leakage_free_and_action_sensitive(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "cache"
            save_trajectory_cache(action_trajectories(), cache, shard_size=4)
            report = evaluate_representation_cache(
                cache,
                split="test",
                seed=3,
                projection_dim=8,
                max_train_transitions=128,
                max_eval_transitions=64,
                ranking_batch_size=16,
            )

        self.assertEqual(report["protocol"]["fit_split"], "train")
        self.assertEqual(report["train_trajectories"], 8)
        self.assertEqual(report["eval_trajectories"], 2)
        self.assertGreater(report["adjacent_frame"]["count"], 0)
        self.assertGreater(report["latent_variance"], 0.0)
        self.assertGreater(report["effective_rank"]["normalized_by_latent_dim"], 0.0)
        self.assertGreater(
            report["action_predictability"]["r2"],
            report["action_predictability"]["shuffled_action_r2"],
        )
        self.assertGreater(
            report["dynamics"]["counterfactual_action_sensitivity"],
            0.0,
        )
        self.assertGreater(
            report["next_state_ranking"]["top1"],
            report["next_state_ranking"]["mean_chance_top1"],
        )

    def test_diagnostics_fit_on_a_separate_train_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trajectories = action_trajectories()
            train_cache = root / "train-cache"
            test_cache = root / "test-cache"
            save_trajectory_cache(trajectories[:8], train_cache, shard_size=4)
            save_trajectory_cache(trajectories[10:], test_cache, shard_size=2)
            report = evaluate_representation_cache(
                test_cache,
                train_cache=train_cache,
                split="test",
                seed=3,
                projection_dim=8,
                max_train_transitions=128,
                max_eval_transitions=64,
                ranking_batch_size=16,
            )

        self.assertEqual(report["train_cache"], str(train_cache.resolve()))
        self.assertEqual(report["cache"], str(test_cache.resolve()))
        self.assertEqual(report["train_trajectories"], 6)
        self.assertEqual(report["calibration_trajectories"], 2)
        self.assertEqual(report["protocol"]["tuning_split_source"], "held_out_train_trajectories")
        self.assertEqual(report["eval_trajectories"], 2)
        self.assertEqual(report["train_transitions"], 54)

    def test_diagnostics_reject_missing_eval_split(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "cache"
            trajectories = action_trajectories()
            for trajectory in trajectories:
                trajectory.split = "train"
            save_trajectory_cache(trajectories, cache, shard_size=4)
            with self.assertRaisesRegex(ValueError, "nonempty train and eval splits"):
                evaluate_representation_cache(cache, split="test", projection_dim=8)


class ActionSupervisedPoolerTests(unittest.TestCase):
    def test_training_excludes_calibration_and_updates_pooler(self) -> None:
        generator = torch.Generator().manual_seed(11)
        observations = torch.randint(
            0,
            256,
            (16, 2, 2, 3),
            generator=generator,
            dtype=torch.uint8,
        )
        actions = torch.randn(16, 2, generator=generator)
        terminals = torch.tensor([False, False, True, True] * 4)
        valids = torch.tensor([True, True, True, False] * 4)
        dataset = {
            "observations": observations,
            "actions": actions,
            "terminals": terminals,
            "valids": valids,
        }
        torch.manual_seed(5)
        pooler = CrossAttentionPooler(
            latent_tokens=2,
            model_dim=4,
            heads=2,
            layers=1,
            input_dim=12,
        )
        before = {
            name: parameter.detach().clone()
            for name, parameter in pooler.named_parameters()
        }
        report = train_action_supervised_pooler(
            TinyBackbone(),
            pooler,
            dataset,
            trajectory_id_prefix="cube-train",
            calibration_fraction=0.5,
            split_seed=0,
            steps=3,
            batch_size=4,
            learning_rate=1e-3,
            grad_clip=1.0,
            seed=0,
            device="cpu",
            max_trajectories=4,
        )

        expected_splits = [
            resolve_trajectory_split(
                f"cube-train-{start:08d}-{stop:08d}",
                "train",
                0.5,
                0,
            )
            for start, stop in ((0, 4), (4, 8), (8, 12), (12, 16))
        ]
        self.assertEqual(
            report["train_trajectories"], expected_splits.count("train")
        )
        self.assertEqual(
            report["calibration_trajectories_excluded"],
            expected_splits.count("calibration"),
        )
        self.assertEqual(report["train_transitions"], 3 * expected_splits.count("train"))
        self.assertTrue(
            any(
                not torch.equal(parameter, before[name])
                for name, parameter in pooler.named_parameters()
            )
        )
        self.assertEqual(
            report["objective"],
            "adjacent_inverse_plus_delta_inverse_plus_forward_delta_plus_vicreg",
        )
        self.assertEqual(
            set(report["mean_loss_components"]),
            {
                "inverse_pair",
                "inverse_delta",
                "forward_delta",
                "variance",
                "covariance",
            },
        )
        self.assertEqual(
            set(report["mean_weighted_loss_components"]),
            {
                "inverse_pair",
                "inverse_delta",
                "forward_delta",
                "variance",
                "covariance",
                "total",
            },
        )
        weighted = report["mean_weighted_loss_components"]
        self.assertTrue(
            abs(
                weighted["total"]
                - sum(
                    value
                    for name, value in weighted.items()
                    if name != "total"
                )
            )
            < 1e-5
        )
        self.assertTrue(
            all(torch.isfinite(torch.tensor(value)) for value in report["mean_loss_components"].values())
        )

    def test_rank_regularization_requires_batch_at_least_two(self) -> None:
        dataset = {
            "observations": torch.zeros(4, 2, 2, 3, dtype=torch.uint8),
            "actions": torch.randn(4, 2),
            "terminals": torch.zeros(4, dtype=torch.bool),
            "valids": torch.ones(4, dtype=torch.bool),
        }
        pooler = CrossAttentionPooler(latent_tokens=2, model_dim=4, heads=2, layers=1, input_dim=12)
        with self.assertRaisesRegex(ValueError, "batch-size must be at least two"):
            train_action_supervised_pooler(
                TinyBackbone(),
                pooler,
                dataset,
                trajectory_id_prefix="cube-train",
                calibration_fraction=0.0,
                split_seed=0,
                steps=1,
                batch_size=1,
                learning_rate=1e-3,
                grad_clip=1.0,
                seed=0,
                device="cpu",
            )

    def test_objective_weights_reject_nan(self) -> None:
        dataset = {
            "observations": torch.zeros(4, 2, 2, 3, dtype=torch.uint8),
            "actions": torch.randn(4, 2),
            "terminals": torch.zeros(4, dtype=torch.bool),
            "valids": torch.ones(4, dtype=torch.bool),
        }
        pooler = CrossAttentionPooler(latent_tokens=2, model_dim=4, heads=2, layers=1, input_dim=12)
        with self.assertRaisesRegex(ValueError, "objective weights"):
            train_action_supervised_pooler(
                TinyBackbone(),
                pooler,
                dataset,
                trajectory_id_prefix="cube-train",
                calibration_fraction=0.0,
                split_seed=0,
                steps=1,
                batch_size=2,
                learning_rate=1e-3,
                grad_clip=1.0,
                seed=0,
                device="cpu",
                covariance_weight=float("nan"),
            )

    def test_float16_pooler_training_uses_float32_master_weights(self) -> None:
        generator = torch.Generator().manual_seed(11)
        dataset = {
            "observations": torch.randint(
                0,
                256,
                (4, 2, 2, 3),
                generator=generator,
                dtype=torch.uint8,
            ),
            "actions": torch.randn(4, 2, generator=generator),
            "terminals": torch.zeros(4, dtype=torch.bool),
            "valids": torch.ones(4, dtype=torch.bool),
        }
        pooler = CrossAttentionPooler(
            latent_tokens=2,
            model_dim=4,
            heads=2,
            layers=1,
            input_dim=12,
        ).to(dtype=torch.float16)

        report = train_action_supervised_pooler(
            HalfTinyBackbone(),
            pooler,
            dataset,
            trajectory_id_prefix="cube-train",
            calibration_fraction=0.0,
            split_seed=0,
            steps=1,
            batch_size=2,
            learning_rate=1e-3,
            grad_clip=1.0,
            seed=0,
            device="cpu",
        )

        self.assertEqual(pooler.latent_queries.dtype, torch.float16)
        self.assertTrue(torch.isfinite(torch.tensor(report["final_action_mse"])))
        self.assertEqual(report["train_transitions"], 3)

    def test_training_rejects_non_finite_loss_before_saving_metrics(self) -> None:
        dataset = {
            "observations": torch.zeros(4, 2, 2, 3, dtype=torch.uint8),
            "actions": torch.full((4, 2), float("nan")),
            "terminals": torch.zeros(4, dtype=torch.bool),
            "valids": torch.ones(4, dtype=torch.bool),
        }
        pooler = CrossAttentionPooler(
            latent_tokens=2,
            model_dim=4,
            heads=2,
            layers=1,
            input_dim=12,
        )

        with self.assertRaisesRegex(FloatingPointError, "non-finite.*step 1"):
            train_action_supervised_pooler(
                TinyBackbone(),
                pooler,
                dataset,
                trajectory_id_prefix="cube-train",
                calibration_fraction=0.0,
                split_seed=0,
                steps=1,
                batch_size=2,
                learning_rate=1e-3,
                grad_clip=1.0,
                seed=0,
                device="cpu",
            )


if __name__ == "__main__":
    unittest.main()
