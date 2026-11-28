import gc
import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from worldmodels.benchmarks.common import (
    encode_observations,
    rgb_batch_encoder,
    transition_dataset_trajectories,
)
from worldmodels.benchmarks.metaworld import (
    METAWORLD_TRAIN13,
    MetaWorldLatentEnvironment,
    build_metaworld_goal_latents,
    build_metaworld_raw_latent_cache,
    generate_metaworld_expert_data,
    make_metaworld_custom16_envs,
    make_metaworld_custom16_vector_env,
    make_metaworld_env,
)
from worldmodels.benchmarks.ogbench import (
    OGBENCH_DATASET_URL,
    OGBenchLatentEnvironment,
    build_ogbench_latent_cache,
    convert_ogbench_npz_to_memmap,
    download_ogbench_dataset,
    iter_ogbench_dataset_trajectories,
    load_ogbench_memmap_dataset,
    make_env_and_datasets,
    make_ogbench_env,
    ogbench_dataset_trajectories,
    prepare_ogbench_dataset,
    validate_ogbench_npz,
)
from worldmodels.cache import load_trajectory_cache


def encode_features(batch: torch.Tensor) -> torch.Tensor:
    return torch.stack((batch, 2.0 * batch), dim=1)


def encode_images(images: torch.Tensor) -> torch.Tensor:
    values = images.float().mean(dim=(1, 2, 3))
    return values[:, None, None].expand(-1, 2, 3)


class FakeOGBenchEnvironment:
    def __init__(self) -> None:
        self.reset_options = None
        self.closed = False

    def reset(self, *, seed, options):
        self.reset_options = options
        return (
            torch.zeros(4, 5, 3, dtype=torch.uint8),
            {"goal": torch.ones(4, 5, 3, dtype=torch.uint8)},
        )

    def step(self, action):
        return (
            torch.ones(4, 5, 3, dtype=torch.uint8),
            1.0,
            False,
            False,
            {"success": True},
        )

    def close(self) -> None:
        self.closed = True


class FakeMetaWorldEnvironment:
    def __init__(self) -> None:
        self.closed = False

    def reset(self, *, seed):
        return torch.zeros(5), {}

    def render(self):
        return torch.full((4, 5, 3), 255, dtype=torch.uint8)

    def step(self, action):
        return (
            torch.ones(5),
            2.0,
            False,
            False,
            {"success": True},
        )

    def close(self) -> None:
        self.closed = True


class ExpertMetaWorldEnvironment:
    def __init__(self) -> None:
        self.closed = False

    def reset(self, *, seed):
        return np.zeros(5, dtype=np.float32), {}

    def render(self):
        return np.full((6, 8, 3), 127, dtype=np.uint8)[::-1]

    def step(self, action):
        return np.ones(5, dtype=np.float32), 1.0, False, False, {"success": True}

    def close(self) -> None:
        self.closed = True


class BenchmarkDatasetTests(unittest.TestCase):
    def test_compact_dataset_preserves_episode_boundaries(self) -> None:
        observations = torch.arange(20, dtype=torch.float32).reshape(10, 2)
        dataset = {
            "observations": observations,
            "actions": torch.arange(10, dtype=torch.float32).unsqueeze(1),
            "terminals": torch.tensor([0, 0, 0, 1, 1, 0, 0, 0, 1, 1]),
            "valids": torch.tensor([1, 1, 1, 1, 0, 1, 1, 1, 1, 0]),
        }
        trajectories = transition_dataset_trajectories(
            dataset,
            encode_features,
            goal_observations=observations,
            goal_encoder=encode_features,
            batch_size=3,
        )
        self.assertEqual(len(trajectories), 2)
        self.assertEqual(trajectories[0].latents.shape, (5, 2, 2))
        self.assertTrue(
            torch.equal(trajectories[0].latents[:, 0], observations[:5])
        )
        self.assertTrue(
            torch.equal(trajectories[1].latents[:, 0], observations[5:])
        )
        self.assertTrue(torch.equal(trajectories[0].actions[:, 0], torch.arange(5.0)))
        self.assertTrue(torch.equal(trajectories[0].goals, encode_features(observations[:1])[0]))

    def test_streaming_dataset_limits_trajectories(self) -> None:
        observations = torch.arange(20, dtype=torch.float32).reshape(10, 2)
        dataset = {
            "observations": observations,
            "actions": torch.arange(10, dtype=torch.float32).unsqueeze(1),
            "terminals": torch.tensor([0, 0, 0, 1, 1, 0, 0, 0, 1, 1]),
            "valids": torch.tensor([1, 1, 1, 1, 0, 1, 1, 1, 1, 0]),
        }
        trajectories = transition_dataset_trajectories(
            dataset,
            encode_features,
            max_trajectories=1,
        )
        self.assertEqual(len(trajectories), 1)
        self.assertTrue(torch.equal(trajectories[0].latents[:, 0], observations[:5]))
        resumed = transition_dataset_trajectories(
            dataset,
            encode_features,
            max_trajectories=2,
            skip_trajectories=1,
        )
        self.assertEqual(len(resumed), 1)
        self.assertTrue(torch.equal(resumed[0].latents[:, 0], observations[5:10]))

    def test_memory_mapped_ogbench_dataset_matches_compact_format(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            observations = np.arange(40, dtype=np.uint8).reshape(10, 2, 2, 1)
            actions = np.arange(20, dtype=np.float32).reshape(10, 2)
            terminals = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 1], dtype=bool)
            np.save(root / "observations.npy", observations)
            np.save(root / "actions.npy", actions)
            np.save(root / "terminals.npy", terminals)
            dataset = load_ogbench_memmap_dataset(root)
            self.assertIsInstance(dataset["observations"], np.memmap)
            np.testing.assert_array_equal(
                dataset["terminals"],
                np.array([0, 0, 0, 1, 1, 0, 0, 0, 1, 1], dtype=np.float32),
            )
            np.testing.assert_array_equal(
                dataset["valids"],
                np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 0], dtype=bool),
            )
            del dataset
            gc.collect()

    def test_regular_dataset_appends_terminal_next_observation(self) -> None:
        dataset = {
            "observations": torch.tensor([[0.0], [1.0], [2.0], [10.0], [11.0], [12.0]]),
            "next_observations": torch.tensor([[1.0], [2.0], [3.0], [11.0], [12.0], [13.0]]),
            "actions": torch.arange(6, dtype=torch.float32).unsqueeze(1),
            "terminals": torch.tensor([0, 0, 1, 0, 0, 1]),
        }
        trajectories = transition_dataset_trajectories(dataset, encode_features)
        self.assertEqual(len(trajectories), 2)
        self.assertEqual(trajectories[0].latents.shape[0], 4)
        self.assertEqual(trajectories[0].actions.shape[0], 4)
        self.assertTrue(torch.equal(trajectories[0].latents[-1, 0], torch.tensor([3.0])))
        self.assertTrue(torch.equal(trajectories[1].latents[-1, 0], torch.tensor([13.0])))
        self.assertEqual(trajectories[0].actions[-1].item(), 0.0)

    def test_invalid_compact_interior_is_rejected(self) -> None:
        dataset = {
            "observations": torch.zeros(3, 2),
            "actions": torch.zeros(3, 1),
            "terminals": torch.tensor([0, 0, 1]),
            "valids": torch.tensor([1, 0, 1]),
        }
        with self.assertRaisesRegex(ValueError, "invalid interior"):
            transition_dataset_trajectories(dataset, encode_features)

    def test_ogbench_rgb_dataset_wrapper(self) -> None:
        observations = torch.arange(180, dtype=torch.uint8).reshape(5, 3, 4, 3)
        dataset = {
            "observations": observations,
            "actions": torch.zeros(5, 2),
            "terminals": torch.tensor([0, 0, 0, 1, 1]),
            "valids": torch.tensor([1, 1, 1, 1, 0]),
        }
        trajectories = ogbench_dataset_trajectories(dataset, encode_images)
        self.assertEqual(trajectories[0].latents.shape, (5, 2, 3))

    def test_ogbench_cache_builder_consumes_streaming_iterator(self) -> None:
        observations = torch.arange(180, dtype=torch.uint8).reshape(5, 3, 4, 3)
        dataset = {
            "observations": observations,
            "actions": torch.zeros(5, 2),
            "terminals": torch.tensor([0, 0, 0, 1, 1]),
            "valids": torch.tensor([1, 1, 1, 1, 0]),
        }
        iterator = iter_ogbench_dataset_trajectories(dataset, encode_images)
        self.assertTrue(hasattr(iterator, "__next__"))
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            manifest = build_ogbench_latent_cache(
                dataset,
                encode_images,
                cache_dir,
                batch_size=2,
                shard_size=1,
            )
            self.assertEqual(manifest.num_trajectories, 1)
            self.assertEqual(manifest.dtype, "torch.float16")
            restored = load_trajectory_cache(cache_dir)
            self.assertEqual(restored[0].latents.shape, (5, 2, 3))

    def test_ogbench_cache_defaults_to_per_trajectory_clusters(self) -> None:
        dataset = {
            "observations": torch.zeros(4, 8, 8, 3, dtype=torch.uint8),
            "next_observations": torch.zeros(4, 8, 8, 3, dtype=torch.uint8),
            "actions": torch.zeros(4, 2),
            "terminals": torch.tensor([False, True, False, True]),
        }
        with tempfile.TemporaryDirectory() as directory:
            manifest = build_ogbench_latent_cache(
                dataset,
                encode_images,
                Path(directory) / "cache",
                batch_size=2,
                shard_size=1,
            )
            trajectories = load_trajectory_cache(Path(directory) / "cache")
            self.assertEqual(manifest.num_trajectories, 2)
            self.assertEqual(manifest.cluster_ids, manifest.trajectory_ids)
            self.assertEqual(len(set(manifest.cluster_ids)), 2)
            self.assertEqual(
                [trajectory.cluster_id for trajectory in trajectories],
                list(manifest.trajectory_ids),
            )

    def test_npz_memmap_conversion_verifies_crc_and_resumes(self) -> None:
        observations = np.arange(240, dtype=np.uint8).reshape(5, 4, 4, 3)
        actions = np.arange(10, dtype=np.float32).reshape(5, 2)
        terminals = np.array([0, 0, 1, 0, 1], dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "dataset.npz"
            output = root / "memmap"
            np.savez(
                source,
                observations=observations,
                actions=actions,
                terminals=terminals,
            )
            metadata = convert_ogbench_npz_to_memmap(source, output)
            self.assertTrue(metadata["complete"])
            self.assertEqual(set(metadata["arrays"]), {"observations", "actions", "terminals"})
            np.testing.assert_array_equal(np.load(output / "observations.npy"), observations)
            np.testing.assert_array_equal(np.load(output / "actions.npy"), actions)
            first_mtime = (output / "observations.npy").stat().st_mtime_ns
            resumed = convert_ogbench_npz_to_memmap(source, output)
            self.assertEqual(resumed, metadata)
            self.assertEqual((output / "observations.npy").stat().st_mtime_ns, first_mtime)
            dataset = load_ogbench_memmap_dataset(output)
            np.testing.assert_array_equal(
                dataset["valids"],
                np.array([True, True, False, True, False]),
            )
            del dataset
            gc.collect()

    def test_npz_memmap_conversion_rejects_corrupt_crc(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "dataset.npz"
            np.savez(
                source,
                observations=np.zeros((2, 4, 4, 3), dtype=np.uint8),
                actions=np.zeros((2, 2), dtype=np.float32),
                terminals=np.zeros(2, dtype=np.float32),
            )
            raw = bytearray(source.read_bytes())
            for signature, offset in ((b"PK\x03\x04", 14), (b"PK\x01\x02", 16)):
                position = raw.find(signature)
                self.assertGreaterEqual(position, 0)
                raw[position + offset : position + offset + 4] = b"\x00" * 4
            source.write_bytes(raw)
            with self.assertRaises(zipfile.BadZipFile):
                convert_ogbench_npz_to_memmap(source, root / "memmap")
            with self.assertRaises(zipfile.BadZipFile):
                validate_ogbench_npz(source)

    def test_download_does_not_require_ogbench_runtime(self) -> None:
        requests = []

        def response(request):
            requests.append(request.full_url)
            output = io.BytesIO()
            np.savez(
                output,
                observations=np.zeros((2, 4, 4, 3), dtype=np.uint8),
                actions=np.zeros((2, 2), dtype=np.float32),
                terminals=np.array([0, 1], dtype=np.float32),
            )
            output.seek(0)
            output.status = 200
            return output

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_name = "visual-cube-single-play-v0"
            with (
                patch.dict(sys.modules, {"ogbench": None}),
                patch("urllib.request.urlopen", side_effect=response),
            ):
                paths = download_ogbench_dataset(dataset_name, root)
            self.assertEqual(
                requests,
                [
                    f"{OGBENCH_DATASET_URL}/{dataset_name}.npz",
                    f"{OGBENCH_DATASET_URL}/{dataset_name}-val.npz",
                ],
            )
            self.assertTrue(all(validate_ogbench_npz(path)["complete"] for path in paths.values()))

    def test_download_finalizes_valid_partials_without_network(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_name = "visual-cube-single-play-v0"
            for suffix in ("", "-val"):
                partial = root / f"{dataset_name}{suffix}.npz.partial"
                with partial.open("wb") as output:
                    np.savez(
                        output,
                        observations=np.zeros((2, 4, 4, 3), dtype=np.uint8),
                        actions=np.zeros((2, 2), dtype=np.float32),
                        terminals=np.array([0, 1], dtype=np.float32),
                    )
            with patch("urllib.request.urlopen") as urlopen:
                paths = download_ogbench_dataset(dataset_name, root)
            urlopen.assert_not_called()
            for path in paths.values():
                self.assertTrue(path.is_file())
                self.assertFalse(path.with_suffix(path.suffix + ".partial").exists())
                self.assertTrue(validate_ogbench_npz(path)["complete"])

    def test_prepare_ogbench_converts_train_and_validation_sources(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = {"train": root / "train.npz", "validation": root / "validation.npz"}
            for path in sources.values():
                np.savez(
                    path,
                    observations=np.zeros((2, 4, 4, 3), dtype=np.uint8),
                    actions=np.zeros((2, 2), dtype=np.float32),
                    terminals=np.array([0, 1], dtype=np.float32),
                )
            with patch(
                "worldmodels.benchmarks.ogbench.download_ogbench_dataset",
                return_value=sources,
            ) as download:
                report = prepare_ogbench_dataset(
                    "visual-antmaze-medium-navigate-v0",
                    root / "downloads",
                    root / "memmaps",
                )
            download.assert_called_once()
            self.assertEqual(report["dataset"], "visual-antmaze-medium-navigate-v0")
            self.assertTrue(all(item["complete"] for item in report["conversions"].values()))

    def test_rgb_wrapper_moves_inputs_to_encoder_device(self) -> None:
        def encode(images: torch.Tensor) -> torch.Tensor:
            return images.mean(dim=(1, 2, 3))[:, None, None]

        with patch(
            "worldmodels.benchmarks.common._encoder_device",
            return_value=torch.device("meta"),
        ):
            result = rgb_batch_encoder(encode)(torch.zeros(2, 4, 5, 3))
        self.assertEqual(result.device.type, "meta")

    def test_batch_encoder_restores_training_mode(self) -> None:
        encoder = torch.nn.Dropout()
        encoder.train()
        encode_observations(torch.randn(5, 2, 2), encoder, batch_size=2)
        self.assertTrue(encoder.training)

    def test_metaworld_expert_data_cache_and_goal_latents(self) -> None:
        environments = []

        def factory(task, *, seed):
            environment = ExpertMetaWorldEnvironment()
            environments.append(environment)
            return environment

        policy = Mock()
        policy.get_action.return_value = np.zeros(4, dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw_dir = root / "raw"
            with patch(
                "worldmodels.benchmarks.metaworld.make_metaworld_policy",
                return_value=policy,
            ):
                report = generate_metaworld_expert_data(
                    ["reach-v3"],
                    raw_dir,
                    episodes_per_task=2,
                    max_steps=3,
                    image_size=4,
                    seed=10,
                    env_factory=factory,
                )
            self.assertEqual(report["successful_episodes"], 2)
            self.assertTrue(all(environment.closed for environment in environments))
            environments.clear()
            with patch(
                "worldmodels.benchmarks.metaworld.make_metaworld_policy",
                return_value=policy,
            ):
                resumed = generate_metaworld_expert_data(
                    ["reach-v3"],
                    raw_dir,
                    episodes_per_task=3,
                    max_steps=3,
                    image_size=4,
                    seed=10,
                    env_factory=factory,
                    resume=True,
                )
            self.assertEqual(resumed["episodes"], 3)
            self.assertEqual(len(environments), 1)
            cache_dir = root / "cache"
            manifest = build_metaworld_raw_latent_cache(
                raw_dir,
                encode_images,
                cache_dir,
                ["reach-v3"],
                batch_size=2,
                shard_size=1,
                max_episodes_per_task=2,
            )
            self.assertEqual(manifest.num_trajectories, 2)
            first_shard = (cache_dir / "shard_00000.pt").read_bytes()
            manifest = build_metaworld_raw_latent_cache(
                raw_dir,
                encode_images,
                cache_dir,
                ["reach-v3"],
                batch_size=2,
                shard_size=1,
                max_episodes_per_task=3,
                resume=True,
            )
            self.assertEqual(manifest.num_trajectories, 3)
            self.assertEqual(
                (cache_dir / "shard_00000.pt").read_bytes(),
                first_shard,
            )
            manifest = build_metaworld_raw_latent_cache(
                raw_dir,
                encode_images,
                cache_dir,
                ["reach-v3"],
                batch_size=2,
                shard_size=1,
                max_episodes_per_task=3,
                resume=True,
            )
            self.assertEqual(manifest.num_trajectories, 3)
            goals = build_metaworld_goal_latents(
                raw_dir,
                encode_images,
                ["reach-v3"],
                batch_size=2,
            )
            self.assertEqual(tuple(goals["reach-v3"].shape), (3, 2, 3))

    def test_paper_task_sets_have_thirteen_train_and_three_held_out_tasks(self) -> None:
        self.assertEqual(len(METAWORLD_TRAIN13), 13)
        self.assertEqual(len(set(METAWORLD_TRAIN13)), 13)


class BenchmarkEnvironmentTests(unittest.TestCase):
    def test_ogbench_reset_reencodes_goal_and_success_step(self) -> None:
        environment = FakeOGBenchEnvironment()
        encoder = Mock(side_effect=encode_images)
        adapter = OGBenchLatentEnvironment(environment, encoder)
        initial, goal = adapter.reset(seed=4, task_id=2)
        self.assertEqual(initial.shape, (2, 3))
        self.assertEqual(goal.shape, (2, 3))
        self.assertEqual(environment.reset_options, {"task_id": 2, "render_goal": True})
        self.assertEqual(encoder.call_count, 2)
        adapter.reset(seed=5, task_id=2)
        self.assertEqual(encoder.call_count, 4)
        result = adapter.step(torch.zeros(5))
        self.assertTrue(result.done)
        self.assertTrue(result.success)
        self.assertEqual(result.reward, 1.0)
        adapter.close()
        self.assertTrue(environment.closed)

    def test_ogbench_factory_is_lazy_and_forwards_options(self) -> None:
        factory = Mock(return_value=(object(), {}, {}))
        module = SimpleNamespace(make_env_and_datasets=factory)
        with patch.dict(sys.modules, {"ogbench": module}):
            make_env_and_datasets("visual-cube-single-play-v0", dataset_dir="data")
        factory.assert_called_once_with(
            "visual-cube-single-play-v0",
            compact_dataset=True,
            dataset_dir="data",
        )

    def test_ogbench_environment_factory_uses_dataset_name_conversion(self) -> None:
        factory = Mock(return_value=object())
        module = SimpleNamespace(make_env_and_datasets=factory)
        with patch.dict(sys.modules, {"ogbench": module}):
            environment = make_ogbench_env("visual-cube-single-play-v0", seed=4)
        self.assertIs(environment, factory.return_value)
        factory.assert_called_once_with(
            "visual-cube-single-play-v0",
            env_only=True,
            seed=4,
        )

    def test_metaworld_requires_explicit_goal_and_stops_on_success(self) -> None:
        adapter = MetaWorldLatentEnvironment(FakeMetaWorldEnvironment(), encode_images)
        with self.assertRaisesRegex(ValueError, "no generic goal-image API"):
            adapter.reset(seed=1)
        initial, goal = adapter.reset(seed=1, goal_latent=torch.zeros(2, 3))
        self.assertEqual(initial.shape, (2, 3))
        self.assertTrue(torch.equal(goal, torch.zeros(2, 3)))
        result = adapter.step(torch.zeros(4))
        self.assertTrue(result.done)
        self.assertTrue(result.success)

    def test_metaworld_factories(self) -> None:
        gym = SimpleNamespace(make=Mock(return_value=object()))
        with patch("worldmodels.benchmarks.metaworld._gym", return_value=gym):
            make_metaworld_env("reach-v3", seed=3)
            self.assertEqual(gym.make.call_args.kwargs["env_name"], "reach-v3")
            self.assertEqual(gym.make.call_args.kwargs["render_mode"], "rgb_array")
            names = tuple(f"task-{index}-v3" for index in range(16))
            with patch(
                "worldmodels.benchmarks.metaworld.make_metaworld_env",
                side_effect=[object() for _ in names],
            ) as single_factory:
                environments = make_metaworld_custom16_envs(names, seed=2)
                self.assertEqual(len(environments), 16)
                self.assertEqual(single_factory.call_args_list[1].kwargs["seed"], 3)
            make_metaworld_custom16_vector_env(names, seed=2)
            self.assertEqual(gym.make.call_args.kwargs["envs_list"], list(names))
            self.assertTrue(gym.make.call_args.kwargs["use_one_hot"])
        with self.assertRaisesRegex(ValueError, "16 unique"):
            make_metaworld_custom16_envs(["reach-v3"])


if __name__ == "__main__":
    unittest.main()
