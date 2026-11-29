from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import types
import unittest
import xml.etree.ElementTree as ET
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from worldmodels.cache import save_trajectory_cache
from worldmodels.checkpoint import load_checkpoint, save_checkpoint
from worldmodels.config import DataConfig, ModelConfig
from worldmodels.data import synthetic_trajectories
from worldmodels.figures import (
    collect_checkpoint_figure_data,
    compile_figure_bundle,
    export_figures_from_npz,
)
from worldmodels.model import JumpPredictor


class FigureExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        generator = np.random.default_rng(41)
        count = 48
        z_t = generator.normal(size=(count, 3, 6))
        target = z_t + 0.2 * generator.normal(size=z_t.shape)
        prediction = target + 0.3 * generator.normal(size=z_t.shape)
        error = np.linalg.norm(prediction - target, axis=(1, 2))
        self.arrays = {
            "z_t": z_t,
            "target": target,
            "prediction": prediction,
            "uncertainty": 0.2 + error,
            "aleatoric": 0.1 + error / 2,
            "manifold_drift": error / 2,
            "error": error,
            "cosine": np.sum(prediction * target, axis=(1, 2))
            / (
                np.linalg.norm(prediction, axis=(1, 2))
                * np.linalg.norm(target, axis=(1, 2))
            ),
            "horizon": np.resize(np.asarray([1, 2, 4, 8]), count),
            "regime": np.resize(np.asarray(["clean", "shuffled", "ood"]), count),
            "cluster_id": np.asarray([f"task-{index // 4}" for index in range(count)]),
            "trajectory_id": np.asarray(
                [f"trajectory-{index}" for index in range(count)]
            ),
        }

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _write_npz(self, arrays: dict[str, np.ndarray] | None = None) -> Path:
        path = self.root / "figure-input.npz"
        np.savez_compressed(path, **(self.arrays if arrays is None else arrays))
        return path

    def _hashes(self, directory: Path) -> dict[str, str]:
        return {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in directory.iterdir()
            if path.is_file()
        }

    def test_pca_and_heatmaps_are_deterministic_and_checksummed(self) -> None:
        first = self.root / "first"
        second = self.root / "second"
        result = compile_figure_bundle(
            self.arrays,
            first,
            methods=("pca", "heatmap"),
            generator_argv=["worldmodels", "export-figures"],
        )
        compile_figure_bundle(
            self.arrays,
            second,
            methods=("pca", "heatmap"),
            generator_argv=["worldmodels", "export-figures"],
        )
        self.assertTrue(result["passed"])
        self.assertEqual(self._hashes(first), self._hashes(second))
        self.assertIn("pca-comparison.svg", result["outputs"])
        self.assertIn("uncertainty-by-horizon.svg", result["outputs"])
        self.assertIn("uncertainty-error.svg", result["outputs"])
        self.assertEqual(result["methods"]["pca"]["status"], "generated")
        self.assertEqual(result["methods"]["heatmap"]["status"], "generated")
        self.assertEqual(
            result["scientific_eligibility"], "not_established_by_figure_export"
        )
        for name in (
            "pca-comparison.svg",
            "uncertainty-by-horizon.svg",
            "uncertainty-error.svg",
        ):
            root = ET.parse(first / name).getroot()
            self.assertTrue(root.tag.endswith("svg"))
        checksums = {}
        for line in (first / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            digest, name = line.split("  ", maxsplit=1)
            checksums[name] = digest
        self.assertEqual(set(checksums), set(result["outputs"]) - {"SHA256SUMS"})
        for name, digest in checksums.items():
            self.assertEqual(
                hashlib.sha256((first / name).read_bytes()).hexdigest(), digest
            )
        summary = json.loads(
            (first / "figure-summary.json").read_text(encoding="utf-8")
        )
        self.assertEqual(summary["outputs"], result["outputs"])

    def test_subsampling_preserves_aligned_indices_and_values(self) -> None:
        output = self.root / "sampled"
        result = compile_figure_bundle(
            self.arrays,
            output,
            methods=("pca",),
            max_points=7,
            seed=19,
        )
        with (output / "pca-target.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        indices = np.asarray([int(row["sample_index"]) for row in rows])
        self.assertEqual(len(indices), 7)
        self.assertEqual(len(set(indices.tolist())), 7)
        self.assertTrue(np.all(indices[:-1] < indices[1:]))
        with np.load(output / "figure-data.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["sample_index"], indices)
            np.testing.assert_array_equal(
                data["horizon"], self.arrays["horizon"][indices]
            )
            np.testing.assert_allclose(data["target"], self.arrays["target"][indices])
        self.assertEqual(
            result["sampling"]["method"], "seeded_random_without_replacement"
        )
        self.assertEqual(result["plotted_sample_count"], 7)

    def test_npz_rerender_preserves_original_sample_indices(self) -> None:
        indexed = dict(self.arrays)
        indexed["sample_index"] = np.arange(len(self.arrays["target"])) * 13 + 5
        first = self.root / "indexed"
        compile_figure_bundle(
            indexed,
            first,
            methods=("pca",),
            max_points=7,
            seed=19,
        )
        with np.load(first / "figure-data.npz", allow_pickle=False) as data:
            expected = data["sample_index"].copy()
        second = self.root / "rerendered"
        export_figures_from_npz(
            first / "figure-data.npz",
            second,
            methods=("pca",),
            max_points=7,
        )
        with np.load(second / "figure-data.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["sample_index"], expected)
            label_to_row = {
                int(label): row for row, label in enumerate(indexed["sample_index"])
            }
            source_rows = np.asarray([label_to_row[int(label)] for label in expected])
            np.testing.assert_allclose(data["target"], indexed["target"][source_rows])
        with (second / "pca-target.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        np.testing.assert_array_equal(
            np.asarray([int(row["sample_index"]) for row in rows]),
            expected,
        )

    def test_unknown_arrays_empty_token_axes_and_invalid_sample_indices_are_rejected(
        self,
    ) -> None:
        count = len(self.arrays["target"])
        invalid_cases = []
        unknown = dict(self.arrays)
        unknown["unexpected"] = np.zeros(count)
        invalid_cases.append(unknown)
        empty_tokens = dict(self.arrays)
        empty_tokens["z_t"] = np.empty((count, 0, self.arrays["z_t"].shape[-1]))
        invalid_cases.append(empty_tokens)
        float_indices = dict(self.arrays)
        float_indices["sample_index"] = np.arange(count, dtype=np.float64)
        invalid_cases.append(float_indices)
        duplicate_indices = dict(self.arrays)
        duplicate_indices["sample_index"] = np.zeros(count, dtype=np.int64)
        invalid_cases.append(duplicate_indices)
        overflow_indices = dict(self.arrays)
        overflow_indices["sample_index"] = np.arange(count, dtype=np.uint64)
        overflow_indices["sample_index"][-1] = np.iinfo(np.uint64).max
        invalid_cases.append(overflow_indices)
        negative_epistemic = dict(self.arrays)
        negative_epistemic["epistemic"] = -np.ones(count)
        invalid_cases.append(negative_epistemic)
        for index, arrays in enumerate(invalid_cases):
            with self.subTest(index=index):
                output = self.root / f"strict-invalid-{index}"
                with self.assertRaises(ValueError):
                    compile_figure_bundle(arrays, output, methods=("pca",))
                self.assertFalse(output.exists())

    def test_input_research_complete_label_cannot_promote_generated_figures(
        self,
    ) -> None:
        source = self.root / "self-labeled.npz"
        np.savez_compressed(
            source,
            z_t=self.arrays["z_t"],
            target=self.arrays["target"],
            metadata_json=np.asarray(
                json.dumps(
                    {"evidence_status": "research_complete", "use_manifold": False}
                )
            ),
        )
        output = self.root / "self-labeled-output"
        result = export_figures_from_npz(source, output, methods=("pca",))
        self.assertEqual(result["evidence_status"], "unverified")
        self.assertEqual(
            result["provenance"]["input_evidence_status"], "research_complete"
        )
        self.assertEqual(
            result["provenance"]["input_provenance"]["evidence_status"],
            "research_complete",
        )
        self.assertNotIn("use_manifold", result["provenance"])
        self.assertFalse(any("aleatoric-only" in item for item in result["warnings"]))
        self.assertEqual(
            result["scientific_eligibility"],
            "not_established_by_figure_export",
        )
        self.assertTrue(
            any("preserved only as provenance" in item for item in result["warnings"])
        )
        with np.load(output / "figure-data.npz", allow_pickle=False) as data:
            metadata = json.loads(data["metadata_json"].item())
        self.assertEqual(metadata["evidence_status"], "unverified")
        self.assertEqual(metadata["input_evidence_status"], "research_complete")

    def test_cli_rejects_output_inside_source_cache_or_reference_cache(self) -> None:
        cache = self.root / "cache"
        reference = self.root / "reference"
        for label, output in (
            ("source cache", cache / "figures"),
            ("source reference cache", reference / "figures"),
        ):
            with self.subTest(label=label):
                completed = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "worldmodels",
                        "export-figures",
                        "--checkpoint",
                        str(self.root / "missing.pt"),
                        "--cache",
                        str(cache),
                        "--reference-cache",
                        str(reference),
                        "--output-dir",
                        str(output),
                        "--methods",
                        "pca",
                    ],
                    cwd=Path(__file__).resolve().parents[1],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                self.assertNotEqual(completed.returncode, 0)
                self.assertIn(
                    f"output directory must not be inside the {label}", completed.stderr
                )
                self.assertFalse(output.exists())

    def test_missing_tsne_dependency_is_explicit_and_optionally_fatal(self) -> None:
        def unavailable(name: str) -> object:
            raise ImportError(name)

        with patch(
            "worldmodels.figures.importlib.import_module", side_effect=unavailable
        ):
            output = self.root / "without-tsne"
            result = compile_figure_bundle(
                self.arrays,
                output,
                methods=("tsne",),
                require_tsne=False,
            )
            self.assertTrue(result["passed"])
            self.assertEqual(
                result["methods"]["tsne"]["status"], "unavailable_dependency"
            )
            self.assertFalse((output / "tsne-comparison.svg").exists())
            self.assertTrue(any(item["method"] == "tsne" for item in result["skipped"]))
            with self.assertRaisesRegex(ValueError, "required t-SNE export failed"):
                compile_figure_bundle(
                    self.arrays,
                    self.root / "required-tsne",
                    methods=("tsne",),
                    require_tsne=True,
                )
            self.assertFalse((self.root / "required-tsne").exists())

    def test_tsne_stub_uses_shared_pca_and_resolved_perplexity(self) -> None:
        calls: list[dict[str, object]] = []

        class FakeTSNE:
            def __init__(self, **kwargs: object) -> None:
                calls.append(kwargs)

            def fit_transform(self, values: np.ndarray) -> np.ndarray:
                initialization = calls[-1]["init"]
                self.assert_initialization(initialization, values)
                return np.asarray(initialization) + 0.01

            @staticmethod
            def assert_initialization(
                initialization: object, values: np.ndarray
            ) -> None:
                self.assertEqual(np.asarray(initialization).shape, (values.shape[0], 2))

        sklearn = types.ModuleType("sklearn")
        sklearn.__version__ = "test-version"
        manifold = types.ModuleType("sklearn.manifold")
        manifold.TSNE = FakeTSNE

        def import_module(name: str) -> object:
            return {"sklearn": sklearn, "sklearn.manifold": manifold}[name]

        small = {name: value[:4] for name, value in self.arrays.items()}
        with patch(
            "worldmodels.figures.importlib.import_module", side_effect=import_module
        ):
            output = self.root / "with-tsne"
            result = compile_figure_bundle(
                small,
                output,
                methods=("tsne",),
                perplexity=30,
                seed=7,
            )
        self.assertEqual(result["methods"]["tsne"]["status"], "generated")
        self.assertEqual(result["methods"]["tsne"]["perplexity"], 11.0)
        self.assertEqual(result["methods"]["tsne"]["requested_perplexity"], 30.0)
        self.assertEqual(calls[0]["random_state"], 7)
        self.assertTrue((output / "tsne-comparison.svg").exists())

    def test_malformed_arrays_are_rejected_before_output_creation(self) -> None:
        invalid_cases = []
        nonfinite = dict(self.arrays)
        nonfinite["uncertainty"] = nonfinite["uncertainty"].copy()
        nonfinite["uncertainty"][0] = np.nan
        invalid_cases.append(nonfinite)
        mismatched = dict(self.arrays)
        mismatched["prediction"] = mismatched["prediction"][:-1]
        invalid_cases.append(mismatched)
        invalid_horizon = dict(self.arrays)
        invalid_horizon["horizon"] = invalid_horizon["horizon"].copy()
        invalid_horizon["horizon"][0] = 0
        invalid_cases.append(invalid_horizon)
        for index, arrays in enumerate(invalid_cases):
            with self.subTest(index=index):
                output = self.root / f"invalid-{index}"
                with self.assertRaises(ValueError):
                    compile_figure_bundle(arrays, output, methods=("pca",))
                self.assertFalse(output.exists())

    def test_npz_object_arrays_and_invalid_metadata_are_rejected(self) -> None:
        object_input = self.root / "objects.npz"
        np.savez_compressed(
            object_input,
            z_t=self.arrays["z_t"],
            target=self.arrays["target"],
            uncertainty=np.asarray(
                [{"value": 1}] * len(self.arrays["target"]), dtype=object
            ),
        )
        with self.assertRaises(ValueError):
            export_figures_from_npz(object_input, self.root / "object-output")
        metadata_input = self.root / "metadata.npz"
        np.savez_compressed(
            metadata_input,
            z_t=self.arrays["z_t"],
            target=self.arrays["target"],
            metadata_json=np.asarray("[]"),
        )
        with self.assertRaises(TypeError):
            export_figures_from_npz(metadata_input, self.root / "metadata-output")

    def test_missing_heatmap_arrays_are_reported_not_fabricated(self) -> None:
        output = self.root / "missing-heatmap"
        result = compile_figure_bundle(
            {"z_t": self.arrays["z_t"], "target": self.arrays["target"]},
            output,
            methods=("heatmap",),
        )
        self.assertEqual(result["methods"]["heatmap"]["status"], "missing_arrays")
        self.assertFalse((output / "uncertainty-by-horizon.svg").exists())
        self.assertFalse((output / "uncertainty-error.svg").exists())
        self.assertTrue(
            any("missing_arrays" == item["status"] for item in result["skipped"])
        )

    def test_nonempty_output_directory_is_not_overwritten(self) -> None:
        output = self.root / "occupied"
        output.mkdir()
        sentinel = output / "keep.txt"
        sentinel.write_text("keep", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "must be empty"):
            compile_figure_bundle(self.arrays, output, methods=("pca",))
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_checkpoint_collection_preserves_labels_and_dual_uncertainty_schema(
        self,
    ) -> None:
        model_config = ModelConfig(
            latent_tokens=2,
            latent_dim=4,
            action_dim=2,
            max_horizon=2,
            model_dim=8,
            action_heads=2,
            action_layers=1,
            predictor_layers=1,
        )
        data_config = DataConfig(horizons=(1, 2), max_horizon=2)
        torch.manual_seed(3)
        model = JumpPredictor(model_config)
        checkpoint = self.root / "model.pt"
        save_checkpoint(
            checkpoint,
            model,
            metadata={
                "model_config": asdict(model_config),
                "data_config": asdict(data_config),
            },
        )
        trajectories = [
            replace(
                trajectory,
                split="test",
                trajectory_id=f"test-{index}",
                cluster_id=f"task-{index}",
            )
            for index, trajectory in enumerate(
                synthetic_trajectories(
                    num_trajectories=4,
                    trajectory_length=8,
                    latent_tokens=2,
                    latent_dim=4,
                    action_dim=2,
                    seed=5,
                )
            )
        ]
        cache = self.root / "cache"
        save_trajectory_cache(trajectories, cache, shard_size=2)
        reference = self.root / "reference"
        save_trajectory_cache(
            [replace(trajectory, split="train") for trajectory in trajectories],
            reference,
            shard_size=2,
        )
        arrays, provenance = collect_checkpoint_figure_data(
            checkpoint,
            cache,
            reference_cache=reference,
            split="test",
            max_points=5,
            batch_size=2,
            seed=11,
            device="cpu",
        )
        self.assertEqual(arrays["prediction"].shape, (5, 2, 4))
        self.assertEqual(arrays["horizon"].shape, (5,))
        self.assertEqual(arrays["cluster_id"].shape, (5,))
        self.assertEqual(arrays["trajectory_id"].shape, (5,))
        self.assertTrue(provenance["use_manifold"])
        self.assertFalse(provenance["sampling"]["complete_split"])
        self.assertEqual(provenance["evidence_status"], "unverified")
        self.assertEqual(provenance["device"], "cpu")
        for name in (
            "z_t",
            "target",
            "prediction",
            "uncertainty",
            "aleatoric",
            "epistemic",
            "manifold_drift",
            "error",
        ):
            self.assertTrue(np.isfinite(arrays[name]).all(), name)
        np.testing.assert_array_equal(
            arrays["epistemic"], np.zeros_like(arrays["epistemic"])
        )

        deterministic_config = replace(model_config, deterministic=True)
        deterministic_model = JumpPredictor(deterministic_config)
        deterministic_checkpoint = self.root / "deterministic.pt"
        save_checkpoint(
            deterministic_checkpoint,
            deterministic_model,
            metadata={
                "model_config": asdict(deterministic_config),
                "data_config": asdict(data_config),
            },
        )
        deterministic_arrays, deterministic_provenance = collect_checkpoint_figure_data(
            deterministic_checkpoint,
            cache,
            reference_cache=reference,
            split="test",
            max_points=5,
            batch_size=2,
            seed=11,
            device="cpu",
        )
        self.assertFalse(deterministic_provenance["use_manifold"])
        self.assertEqual(
            deterministic_provenance["uncertainty_mode"], "deterministic_zero"
        )
        for name in ("uncertainty", "aleatoric", "epistemic", "manifold_drift"):
            np.testing.assert_array_equal(
                deterministic_arrays[name],
                np.zeros_like(deterministic_arrays[name]),
            )

        ensemble_config = replace(model_config, ensemble_size=2)
        ensemble_checkpoint = self.root / "ensemble.pt"
        save_checkpoint(
            ensemble_checkpoint,
            JumpPredictor(ensemble_config),
            metadata={
                "model_config": asdict(ensemble_config),
                "data_config": asdict(data_config),
            },
        )
        ensemble_arrays, ensemble_provenance = collect_checkpoint_figure_data(
            ensemble_checkpoint,
            cache,
            reference_cache=reference,
            split="test",
            max_points=5,
            batch_size=2,
            seed=11,
            device="cpu",
        )
        self.assertEqual(ensemble_provenance["uncertainty_mode"], "ensemble_dual")
        self.assertTrue(np.all(ensemble_arrays["epistemic"] >= 0.0))
        self.assertTrue(np.any(ensemble_arrays["epistemic"] > 0.0))
        np.testing.assert_allclose(
            ensemble_arrays["uncertainty"],
            ensemble_arrays["aleatoric"]
            + ensemble_arrays["epistemic"]
            + ensemble_config.manifold_weight * ensemble_arrays["manifold_drift"],
            rtol=1e-5,
            atol=1e-6,
        )
        no_reference_arrays, no_reference_provenance = collect_checkpoint_figure_data(
            ensemble_checkpoint,
            cache,
            split="test",
            max_points=5,
            batch_size=2,
            seed=11,
            device="cpu",
        )
        self.assertEqual(
            no_reference_provenance["uncertainty_mode"],
            "ensemble_aleatoric_epistemic",
        )
        no_reference_result = compile_figure_bundle(
            no_reference_arrays,
            self.root / "ensemble-no-reference",
            source={"kind": "checkpoint_cache"},
            provenance=no_reference_provenance,
            methods=("pca",),
        )
        self.assertTrue(
            any(
                "includes aleatoric and epistemic variance only" in warning
                for warning in no_reference_result["warnings"]
            )
        )

        saturated_config = replace(ensemble_config, max_log_var=0.0)
        saturated_model = JumpPredictor(saturated_config)
        with torch.no_grad():
            for index, head in enumerate(saturated_model.mu_heads):
                head.weight.zero_()
                head.bias.fill_(float(2 * index - 1))
            for head in saturated_model.log_var_heads:
                head.weight.zero_()
                head.bias.zero_()
        saturated_checkpoint = self.root / "saturated-ensemble.pt"
        save_checkpoint(
            saturated_checkpoint,
            saturated_model,
            metadata={
                "model_config": asdict(saturated_config),
                "data_config": asdict(data_config),
            },
        )
        saturated_arrays, saturated_provenance = collect_checkpoint_figure_data(
            saturated_checkpoint,
            cache,
            split="test",
            max_points=5,
            batch_size=2,
            seed=11,
            device="cpu",
        )
        self.assertEqual(
            saturated_provenance["ensemble_variance_allocation"],
            "proportional_to_clamped_total",
        )
        np.testing.assert_allclose(saturated_arrays["uncertainty"], np.ones(5))
        np.testing.assert_allclose(saturated_arrays["aleatoric"], np.full(5, 0.5))
        np.testing.assert_allclose(saturated_arrays["epistemic"], np.full(5, 0.5))
        np.testing.assert_allclose(
            saturated_arrays["uncertainty"],
            saturated_arrays["aleatoric"] + saturated_arrays["epistemic"],
        )

        def load_then_mutate(path: Path, *, device: torch.device) -> dict[str, object]:
            loaded = load_checkpoint(path, device=device)
            path.write_bytes(b"checkpoint changed during collection")
            return loaded

        with (
            patch("worldmodels.figures.load_checkpoint", side_effect=load_then_mutate),
            self.assertRaisesRegex(
                ValueError, "source checkpoint changed while figure data were collected"
            ),
        ):
            collect_checkpoint_figure_data(
                deterministic_checkpoint,
                cache,
                split="test",
                max_points=5,
                batch_size=2,
                seed=11,
                device="cpu",
            )

    def test_cli_npz_round_trip(self) -> None:
        source = self._write_npz()
        output = self.root / "cli-output"
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "worldmodels",
                "export-figures",
                "--input",
                str(source),
                "--output-dir",
                str(output),
                "--methods",
                "pca",
                "heatmap",
            ],
            cwd=Path(__file__).resolve().parents[1],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = json.loads(completed.stdout)
        self.assertTrue(result["passed"])
        self.assertEqual(result["source"]["kind"], "npz")
        self.assertTrue((output / "figure-summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
