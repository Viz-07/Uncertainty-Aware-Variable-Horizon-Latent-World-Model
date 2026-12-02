import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from worldmodels.__main__ import (
    run_cache_metaworld,
    run_cache_ogbench,
    run_generate_metaworld_data,
    run_goals_metaworld,
)
from worldmodels.benchmarks.metaworld import METAWORLD_CUSTOM16
from worldmodels.cache import CacheManifest, load_trajectory_cache
from worldmodels.checkpoint import load_checkpoint, save_checkpoint
from worldmodels.encoder import CrossAttentionPooler, PatchLatentEncoder


class TinyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_dim = 4
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        values = images.float().mean(dim=(1, 2, 3)) * self.weight
        return values[:, None, None].expand(-1, 4, 4)


class TinyEnvironment:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class OGBenchCacheCommandTests(unittest.TestCase):
    def test_cache_command_saves_reproducible_pooler_and_provenance(self) -> None:
        dataset = {
            "observations": torch.zeros(4, 8, 8, 3, dtype=torch.uint8),
            "actions": torch.zeros(4, 2),
            "terminals": torch.tensor([False, False, False, True]),
            "next_observations": torch.zeros(4, 8, 8, 3, dtype=torch.uint8),
        }
        environment = TinyEnvironment()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            encoder_checkpoint = root / "vjepa.pt"
            encoder_checkpoint.touch()
            pooler_output = root / "pooler.pt"
            train_output = root / "train"
            validation_output = root / "validation"
            args = argparse.Namespace(
                env="visual-cube-single-play-v0",
                encoder_checkpoint=str(encoder_checkpoint),
                train_output=str(train_output),
                validation_output=str(validation_output),
                vjepa_model="large",
                vjepa_repo="facebookresearch/vjepa2",
                pooler_checkpoint=None,
                pooler_output=str(pooler_output),
                latent_tokens=2,
                latent_dim=8,
                pooler_heads=2,
                pooler_layers=1,
                encoder_dtype="float32",
                batch_size=2,
                shard_size=1,
                max_trajectories=None,
                calibration_fraction=0.25,
                dataset_dir=None,
                use_memmap_dataset=False,
                regular_dataset=False,
                seed=4,
                device="cpu",
            )
            with (
                patch(
                    "worldmodels.benchmarks.ogbench.make_env_and_datasets",
                    return_value=(environment, dataset, dataset),
                ),
                patch(
                    "worldmodels.vjepa.load_vjepa2_1_backbone",
                    return_value=TinyBackbone(),
                ),
            ):
                result = run_cache_ogbench(args)
            self.assertTrue(environment.closed)
            self.assertEqual(result["train_manifest"]["num_trajectories"], 1)
            self.assertEqual(result["train_manifest"]["latent_tokens"], 2)
            self.assertEqual(result["train_manifest"]["latent_dim"], 8)
            self.assertTrue(pooler_output.is_file())
            metadata = json.loads((train_output / "extraction.json").read_text())
            validation_metadata = json.loads(
                (validation_output / "extraction.json").read_text()
            )
            self.assertEqual(metadata["env_name"], args.env)
            self.assertEqual(metadata["pooler_config"]["input_dim"], 4)
            self.assertEqual(metadata["compact_dataset"], True)
            self.assertNotEqual(metadata, validation_metadata)
            self.assertEqual(metadata["cache_role"], "train")
            self.assertEqual(metadata["split"], "train")
            self.assertEqual(metadata["calibration_fraction"], 0.25)
            self.assertEqual(metadata["split_seed"], 4)
            self.assertEqual(metadata["cluster_policy"], "trajectory")
            self.assertEqual(validation_metadata["cache_role"], "validation")
            self.assertEqual(validation_metadata["split"], "test")
            self.assertEqual(validation_metadata["calibration_fraction"], 0.0)
            self.assertEqual(validation_metadata["split_seed"], 4)
            self.assertEqual(validation_metadata["cluster_policy"], "trajectory")
            self.assertEqual(
                result["train_manifest"]["cluster_ids"],
                result["train_manifest"]["trajectory_ids"],
            )

            pooler = CrossAttentionPooler(
                latent_tokens=2,
                model_dim=8,
                heads=2,
                layers=1,
                input_dim=4,
            )
            load_checkpoint(pooler_output, model=pooler)
            encoder = PatchLatentEncoder(TinyBackbone(), pooler).eval()
            image = dataset["observations"][0].float().permute(2, 0, 1).unsqueeze(0)
            with torch.no_grad():
                reproduced = encoder(image)
            cached = load_trajectory_cache(train_output)[0].latents[0].unsqueeze(0)
            self.assertTrue(torch.allclose(reproduced, cached, atol=1e-3))

            args.max_trajectories = 1
            args.resume = True
            with (
                patch(
                    "worldmodels.benchmarks.ogbench.make_env_and_datasets",
                    return_value=(environment, dataset, dataset),
                ),
                patch(
                    "worldmodels.vjepa.load_vjepa2_1_backbone",
                    return_value=TinyBackbone(),
                ),
            ):
                resumed = run_cache_ogbench(args)
            self.assertEqual(resumed["train_manifest"]["num_trajectories"], 1)
            self.assertEqual(resumed["validation_manifest"]["num_trajectories"], 1)
            self.assertEqual(resumed["validation_manifest"]["splits"], ("test",))
            self.assertIn(
                resumed["train_manifest"]["splits"][0], ("train", "calibration")
            )
            self.assertEqual(
                resumed["train_manifest"]["trajectory_ids"][0],
                f"{args.env}-train-00000000-00000004",
            )

            args.calibration_fraction = 0.5
            with (
                patch(
                    "worldmodels.benchmarks.ogbench.make_env_and_datasets",
                    return_value=(environment, dataset, dataset),
                ),
                patch(
                    "worldmodels.vjepa.load_vjepa2_1_backbone",
                    return_value=TinyBackbone(),
                ),
                self.assertRaisesRegex(
                    ValueError, "resume extraction settings do not match"
                ),
            ):
                run_cache_ogbench(args)
            args.calibration_fraction = 0.25

            for key, value in (
                ("cache_role", "train"),
                ("split", "train"),
                ("calibration_fraction", 0.25),
                ("split_seed", 5),
            ):
                with self.subTest(field=key):
                    (validation_output / "extraction.json").write_text(
                        json.dumps({**validation_metadata, key: value}),
                        encoding="utf-8",
                    )
                    with (
                        patch(
                            "worldmodels.benchmarks.ogbench.make_env_and_datasets",
                            return_value=(environment, dataset, dataset),
                        ),
                        patch(
                            "worldmodels.vjepa.load_vjepa2_1_backbone",
                            return_value=TinyBackbone(),
                        ),
                        self.assertRaisesRegex(
                            ValueError, "resume extraction settings do not match"
                        ),
                    ):
                        run_cache_ogbench(args)

            manifest_path = train_output / "manifest.json"
            manifest_payload = json.loads(manifest_path.read_text())
            manifest_payload["cluster_ids"] = [args.env]
            manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")
            with (
                patch(
                    "worldmodels.benchmarks.ogbench.make_env_and_datasets",
                    return_value=(environment, dataset, dataset),
                ),
                patch(
                    "worldmodels.vjepa.load_vjepa2_1_backbone",
                    return_value=TinyBackbone(),
                ),
                self.assertRaisesRegex(ValueError, "per-trajectory cluster IDs"),
            ):
                run_cache_ogbench(args)

    def test_memmap_cache_does_not_construct_an_environment(self) -> None:
        dataset = {
            "observations": torch.zeros(2, 8, 8, 3, dtype=torch.uint8),
            "actions": torch.zeros(2, 2),
            "terminals": torch.tensor([True, True]),
            "valids": torch.tensor([True, False]),
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            encoder_checkpoint = root / "vjepa.pt"
            encoder_checkpoint.touch()
            args = argparse.Namespace(
                env="visual-cube-single-play-v0",
                encoder_checkpoint=str(encoder_checkpoint),
                train_output=str(root / "train"),
                validation_output=str(root / "validation"),
                vjepa_model="large",
                vjepa_repo="facebookresearch/vjepa2",
                pooler_checkpoint=None,
                pooler_output=str(root / "pooler.pt"),
                latent_tokens=2,
                latent_dim=8,
                pooler_heads=2,
                pooler_layers=1,
                encoder_dtype="float32",
                batch_size=2,
                shard_size=1,
                max_trajectories=None,
                calibration_fraction=0.25,
                dataset_dir=str(root / "datasets"),
                use_memmap_dataset=True,
                regular_dataset=False,
                seed=4,
                device="cpu",
                resume=False,
            )
            with (
                patch(
                    "worldmodels.benchmarks.ogbench.load_ogbench_memmap_dataset",
                    return_value=dataset,
                ),
                patch(
                    "worldmodels.benchmarks.ogbench.make_ogbench_env",
                    side_effect=AssertionError("memmap extraction must not build an env"),
                ),
                patch(
                    "worldmodels.benchmarks.ogbench.make_env_and_datasets",
                    side_effect=AssertionError("memmap extraction must load arrays"),
                ),
                patch(
                    "worldmodels.vjepa.load_vjepa2_1_backbone",
                    return_value=TinyBackbone(),
                ),
            ):
                result = run_cache_ogbench(args)
            self.assertEqual(result["train_manifest"]["num_trajectories"], 1)
            self.assertEqual(result["validation_manifest"]["num_trajectories"], 1)

    def test_cache_command_requires_a_pooler_checkpoint_or_output(self) -> None:
        args = argparse.Namespace(
            batch_size=1,
            shard_size=1,
            max_trajectories=None,
            dataset_dir=None,
            use_memmap_dataset=False,
            regular_dataset=False,
            pooler_checkpoint=None,
            pooler_output=None,
        )
        with self.assertRaisesRegex(ValueError, "--pooler-checkpoint or --pooler-output"):
            run_cache_ogbench(args)


class MetaWorldGoalCommandTests(unittest.TestCase):
    def _args(
        self,
        root: Path,
        *,
        tasks: list[str],
        allow_evaluation_tasks: bool = False,
        overwrite: bool = False,
    ) -> argparse.Namespace:
        encoder_checkpoint = root / "vjepa.pt"
        encoder_checkpoint.touch()
        pooler_checkpoint = root / "pooler.pt"
        save_checkpoint(
            pooler_checkpoint,
            CrossAttentionPooler(
                latent_tokens=2,
                model_dim=8,
                heads=2,
                layers=1,
                input_dim=4,
            ),
        )
        return argparse.Namespace(
            raw_dir=str(root / "raw"),
            output=str(root / "goals.pt"),
            tasks=tasks,
            encoder_checkpoint=str(encoder_checkpoint),
            pooler_checkpoint=str(pooler_checkpoint),
            max_episodes_per_task=None,
            vjepa_model="base",
            vjepa_repo="facebookresearch/vjepa2",
            latent_tokens=2,
            latent_dim=8,
            pooler_heads=2,
            pooler_layers=1,
            encoder_dtype="float32",
            batch_size=2,
            allow_evaluation_tasks=allow_evaluation_tasks,
            overwrite=overwrite,
            seed=4,
            device="cpu",
        )

    def _write_raw_episode(self, raw_dir: Path, task: str, index: int) -> None:
        task_dir = raw_dir / task
        task_dir.mkdir(parents=True, exist_ok=True)
        frames = np.full((2, 8, 8, 3), index + 1, dtype=np.uint8)
        states = np.asarray(
            [[0.0, 0.0, 0.0, float(index), 1.0, 2.0], [0.0, 0.0, 0.0, 3.0, 4.0, 5.0]],
            dtype=np.float32,
        )
        np.savez(
            task_dir / f"episode_{index:06d}.npz",
            observations=frames,
            state_observations=states,
            success=np.asarray(True),
        )

    def test_heldout_goal_encoding_requires_an_explicit_evaluation_flag(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_raw_episode(root / "raw", "window-open-v3", 0)
            args = self._args(root, tasks=["window-open-v3"])
            with (
                patch(
                    "worldmodels.vjepa.load_vjepa2_1_backbone",
                    return_value=TinyBackbone(),
                ),
                self.assertRaisesRegex(ValueError, "held-out Meta-World tasks"),
            ):
                run_goals_metaworld(args)
            self.assertFalse(Path(args.output).exists())

    def test_heldout_goal_encoding_writes_only_a_goal_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(2):
                self._write_raw_episode(root / "raw", "window-open-v3", index)
            args = self._args(
                root,
                tasks=["window-open-v3"],
                allow_evaluation_tasks=True,
            )
            with patch(
                "worldmodels.vjepa.load_vjepa2_1_backbone",
                return_value=TinyBackbone(),
            ):
                result = run_goals_metaworld(args)

            self.assertEqual(result["heldout_tasks"], ["window-open-v3"])
            self.assertEqual(result["goal_counts"], {"window-open-v3": 2})
            artifact = torch.load(args.output, weights_only=True, map_location="cpu")
            self.assertEqual(artifact["format_version"], 2)
            self.assertEqual(tuple(artifact["latents"]["window-open-v3"].shape), (2, 2, 8))
            self.assertEqual(tuple(artifact["goal_positions"]["window-open-v3"].shape), (2, 3))
            self.assertTrue(torch.equal(artifact["goal_positions"]["window-open-v3"][1], torch.tensor([3.0, 4.0, 5.0])))
            self.assertEqual(artifact["metadata"]["heldout_tasks"], ["window-open-v3"])
            self.assertEqual(artifact["metadata"]["train_tasks"], [])
            self.assertEqual(artifact["metadata"]["seed"], 4)
            self.assertFalse(Path(root / "cache").exists())

            with (
                patch(
                    "worldmodels.vjepa.load_vjepa2_1_backbone",
                    return_value=TinyBackbone(),
                ),
                self.assertRaises(FileExistsError),
            ):
                run_goals_metaworld(args)

            args.output = str(root / "raw" / "unsafe.pt")
            with (
                patch(
                    "worldmodels.vjepa.load_vjepa2_1_backbone",
                    return_value=TinyBackbone(),
                ),
                self.assertRaisesRegex(ValueError, "must not be inside"),
            ):
                run_goals_metaworld(args)


class MetaWorldDataCommandTests(unittest.TestCase):
    def test_generation_defaults_to_custom16_and_forwards_protocol(self) -> None:
        args = argparse.Namespace(
            tasks=None,
            output="data/metaworld",
            episodes_per_task=3,
            max_steps=25,
            image_size=32,
            seed=7,
            max_attempts=2,
            resume=False,
        )
        expected = {"episodes": 48, "successful_episodes": 48}
        with patch(
            "worldmodels.benchmarks.metaworld.generate_metaworld_expert_data",
            return_value=expected,
        ) as generate:
            result = run_generate_metaworld_data(args)
        self.assertIs(result, expected)
        generate.assert_called_once_with(
            METAWORLD_CUSTOM16,
            "data/metaworld",
            episodes_per_task=3,
            max_steps=25,
            image_size=32,
            seed=7,
            max_attempts=2,
            resume=False,
        )

    def test_cache_command_writes_stacked_goals_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            encoder_checkpoint = root / "vjepa.pt"
            encoder_checkpoint.touch()
            pooler_checkpoint = root / "pooler.pt"
            save_checkpoint(
                pooler_checkpoint,
                CrossAttentionPooler(
                    latent_tokens=2,
                    model_dim=8,
                    heads=2,
                    layers=1,
                    input_dim=4,
                ),
            )
            args = argparse.Namespace(
                raw_dir=str(root / "raw"),
                output=str(root / "cache"),
                goal_output=str(root / "goals.pt"),
                encoder_checkpoint=str(encoder_checkpoint),
                pooler_checkpoint=str(pooler_checkpoint),
                tasks=["reach-v3"],
                max_episodes_per_task=2,
                vjepa_model="base",
                vjepa_repo="facebookresearch/vjepa2",
                latent_tokens=2,
                latent_dim=8,
                pooler_heads=2,
                pooler_layers=1,
                encoder_dtype="float32",
                batch_size=2,
                shard_size=1,
                calibration_fraction=0.2,
                seed=4,
                device="cpu",
            )
            manifest = CacheManifest(
                version=1,
                num_shards=1,
                num_trajectories=2,
                latent_tokens=2,
                latent_dim=8,
                action_dim=4,
                dtype="torch.float16",
            )
            goals = {"reach-v3": torch.zeros(2, 2, 8)}
            Path(args.output).mkdir()
            with (
                patch(
                    "worldmodels.vjepa.load_vjepa2_1_backbone",
                    return_value=TinyBackbone(),
                ),
                patch(
                    "worldmodels.benchmarks.metaworld.build_metaworld_raw_latent_cache",
                    return_value=manifest,
                ) as build_cache,
                patch(
                    "worldmodels.benchmarks.metaworld.build_metaworld_goal_artifact",
                    return_value={
                        "format_version": 2,
                        "latents": goals,
                        "observations": {
                            "reach-v3": torch.zeros(2, 8, 8, 3, dtype=torch.uint8)
                        },
                        "goal_positions": {
                            "reach-v3": torch.tensor(
                                [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
                            )
                        },
                    },
                ) as build_goals,
            ):
                result = run_cache_metaworld(args)
            self.assertEqual(result["manifest"]["num_trajectories"], 2)
            self.assertEqual(result["goal_counts"], {"reach-v3": 2})
            saved_goals = torch.load(args.goal_output, weights_only=True)
            self.assertEqual(saved_goals["format_version"], 2)
            self.assertEqual(
                tuple(saved_goals["goal_positions"]["reach-v3"].shape), (2, 3)
            )
            self.assertTrue(
                torch.equal(
                    saved_goals["latents"]["reach-v3"],
                    goals["reach-v3"],
                )
            )
            self.assertEqual(
                tuple(saved_goals["observations"]["reach-v3"].shape),
                (2, 8, 8, 3),
            )
            metadata = json.loads((Path(args.output) / "extraction.json").read_text())
            self.assertEqual(metadata["tasks"], ["reach-v3"])
            self.assertEqual(metadata["pooler_config"]["input_dim"], 4)
            self.assertEqual(metadata["max_episodes_per_task"], 2)
            build_cache.assert_called_once()
            self.assertEqual(build_cache.call_args.args[3], ("reach-v3",))
            self.assertEqual(build_cache.call_args.kwargs["split"], "train")
            self.assertEqual(build_cache.call_args.kwargs["calibration_fraction"], 0.2)
            self.assertEqual(build_cache.call_args.kwargs["split_seed"], 4)
            build_goals.assert_called_once()


if __name__ == "__main__":
    unittest.main()
