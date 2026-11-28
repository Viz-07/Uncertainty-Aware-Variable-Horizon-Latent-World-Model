import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from worldmodels.cache import save_trajectory_cache
from worldmodels.checkpoint import load_checkpoint
from worldmodels.config import ModelConfig
from worldmodels.data import synthetic_trajectories
from worldmodels.model import JumpPredictor


class SmokeCommandTests(unittest.TestCase):
    def test_synthetic_smoke_command(self) -> None:
        root = Path(__file__).resolve().parents[1]
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "worldmodels",
                "smoke",
                "--steps",
                "3",
                "--seed",
                "0",
                "--device",
                "cpu",
            ],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["train_steps"], 3)
        self.assertGreater(payload["parameters"], 0)
        self.assertIn("schedule", payload["plan"])
        self.assertIn("downshifted", payload["plan"])
        self.assertEqual(payload["plan"]["executed_actions"], 2)
        self.assertIn("success_rate", payload["evaluation"])
        self.assertIn("mean_planning_ms", payload["evaluation"])


class ColabNotebookTests(unittest.TestCase):
    def test_canary_notebook_is_valid_and_compiles(self) -> None:
        root = Path(__file__).resolve().parents[1]
        notebook = json.loads(
            (root / "notebooks" / "colab_canary.ipynb").read_text(encoding="utf-8")
        )
        code_cells = [
            cell for cell in notebook["cells"] if cell["cell_type"] == "code"
        ]
        self.assertGreaterEqual(len(code_cells), 7)
        for index, cell in enumerate(code_cells):
            compile("".join(cell["source"]), f"colab-cell-{index}", "exec")


class TrainCommandTests(unittest.TestCase):
    def test_cache_training_writes_reproducible_checkpoint_metadata(self) -> None:
        root = Path(__file__).resolve().parents[1]
        trajectories = synthetic_trajectories(
            num_trajectories=3,
            trajectory_length=8,
            latent_tokens=2,
            latent_dim=4,
            action_dim=3,
            seed=4,
        )
        trajectories[-1].split = "test"
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            output = Path(directory) / "runs" / "predictor.pt"
            save_trajectory_cache(trajectories, cache_dir, shard_size=2)
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "worldmodels",
                    "train",
                    "--cache",
                    str(cache_dir),
                    "--output",
                    str(output),
                    "--steps",
                    "2",
                    "--batch-size",
                    "4",
                    "--num-workers",
                    "0",
                    "--horizons",
                    "1",
                    "2",
                    "--model-dim",
                    "16",
                    "--action-layers",
                    "1",
                    "--predictor-layers",
                    "1",
                    "--seed",
                    "11",
                    "--device",
                    "cpu",
                ],
                cwd=root,
                check=False,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            result = json.loads(completed.stdout)
            self.assertEqual(result["train_steps"], 2)
            self.assertEqual(result["cache_trajectories"], 3)
            self.assertEqual(result["cache_shards"], 2)
            self.assertEqual(result["horizons"], [1, 2])
            self.assertIn("loss", result["metrics"])
            self.assertTrue(output.is_file())
            self.assertFalse(output.with_suffix(".pt.tmp").exists())

            payload = load_checkpoint(output)
            metadata = payload["metadata"]
            model = JumpPredictor(ModelConfig(**metadata["model_config"]))
            restored = load_checkpoint(output, model=model)
            self.assertEqual(
                restored["metadata"]["model_config"], metadata["model_config"]
            )
            self.assertEqual(metadata["seed"], 11)
            self.assertEqual(metadata["train_steps"], 2)
            self.assertEqual(metadata["loss_protocol"], "beta_weighted_gaussian_nll")
            self.assertFalse(metadata["model_config"]["deterministic"])
            self.assertEqual(metadata["model_config"]["ensemble_size"], 1)
            self.assertEqual(metadata["cache_manifest"]["num_shards"], 2)
            self.assertEqual(metadata["model_config"]["latent_tokens"], 2)
            self.assertEqual(metadata["model_config"]["latent_dim"], 4)
            self.assertEqual(metadata["model_config"]["action_dim"], 3)
            self.assertEqual(metadata["model_config"]["max_horizon"], 2)
            self.assertEqual(metadata["data_config"]["horizons"], (1, 2))
            self.assertIn("optimizer_state_dict", payload)

            report_path = Path(directory) / "reports" / "validation.json"
            validation = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "worldmodels",
                    "validate",
                    "--checkpoint",
                    str(output),
                    "--cache",
                    str(cache_dir),
                    "--reference-cache",
                    str(cache_dir),
                    "--split",
                    "test",
                    "--stop-threshold",
                    "0.5",
                    "--output",
                    str(report_path),
                    "--batch-size",
                    "4",
                    "--max-reference-states",
                    "8",
                    "--compare-iterated",
                    "--device",
                    "cpu",
                ],
                cwd=root,
                check=False,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(validation.returncode, 0, validation.stderr)
            validation_result = json.loads(validation.stdout)
            self.assertTrue(validation_result["use_manifold"])
            self.assertGreater(validation_result["sample_count"], 0)
            self.assertEqual(
                set(validation_result["per_horizon"]),
                {"1", "2"},
            )
            self.assertGreaterEqual(validation_result["stop_threshold"], 0.0)
            self.assertEqual(validation_result["stop_threshold_source"], "fixed_calibration")
            self.assertEqual(validation_result["split"], "test")
            self.assertTrue(report_path.is_file())
            self.assertFalse(report_path.with_suffix(".json.tmp").exists())

    def test_training_cli_supports_deterministic_and_ensemble_variants(self) -> None:
        root = Path(__file__).resolve().parents[1]
        trajectories = synthetic_trajectories(
            num_trajectories=3,
            trajectory_length=8,
            latent_tokens=2,
            latent_dim=4,
            action_dim=3,
            seed=4,
        )
        trajectories[-1].split = "test"
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            save_trajectory_cache(trajectories, cache_dir, shard_size=2)
            base_command = [
                sys.executable,
                "-m",
                "worldmodels",
                "train",
                "--cache",
                str(cache_dir),
                "--steps",
                "2",
                "--batch-size",
                "4",
                "--num-workers",
                "0",
                "--horizons",
                "1",
                "2",
                "--model-dim",
                "16",
                "--action-layers",
                "1",
                "--predictor-layers",
                "1",
                "--seed",
                "11",
                "--device",
                "cpu",
            ]
            variants = (
                (
                    "deterministic",
                    ["--deterministic"],
                    "deterministic_mse",
                    True,
                    1,
                ),
                (
                    "ensemble",
                    ["--ensemble-size", "3"],
                    "ensemble_beta_weighted_gaussian_nll",
                    False,
                    3,
                ),
            )
            for name, flags, protocol, deterministic, ensemble_size in variants:
                with self.subTest(variant=name):
                    output = Path(directory) / f"{name}.pt"
                    completed = subprocess.run(
                        base_command + ["--output", str(output)] + flags,
                        cwd=root,
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                    self.assertEqual(completed.returncode, 0, completed.stderr)
                    payload = load_checkpoint(output)
                    metadata = payload["metadata"]
                    self.assertEqual(metadata["loss_protocol"], protocol)
                    self.assertEqual(
                        metadata["model_config"]["deterministic"],
                        deterministic,
                    )
                    self.assertEqual(
                        metadata["model_config"]["ensemble_size"],
                        ensemble_size,
                    )
                    model = JumpPredictor(ModelConfig(**metadata["model_config"]))
                    load_checkpoint(output, model=model)
                    if ensemble_size > 1:
                        self.assertEqual(len(model.mu_heads), ensemble_size)
                        self.assertEqual(len(model.log_var_heads), ensemble_size)

            invalid_cases = (
                (
                    ["--deterministic", "--ensemble-size", "3"],
                    "mutually exclusive",
                ),
                (["--ensemble-size", "0"], "ensemble-size must be positive"),
            )
            for flags, message in invalid_cases:
                with self.subTest(flags=flags):
                    completed = subprocess.run(
                        base_command
                        + ["--output", str(Path(directory) / "invalid.pt")]
                        + flags,
                        cwd=root,
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                    self.assertNotEqual(completed.returncode, 0)
                    self.assertIn(message, completed.stderr)


if __name__ == "__main__":
    unittest.main()
