from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from worldmodels.release import (
    RELEASE_OUTPUT_FILES,
    compile_release,
    verify_release,
)


class ReleaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.sweep = {
            "scientific_status": "engineering_evaluation_not_promoted",
            "runs": [
                {
                    "seed": seed,
                    "preset": "adaptive",
                    "report": {
                        "summary": {
                            "success_rate": success,
                            "mean_steps": 20.0 + seed,
                            "mean_reward": 1.5 + seed,
                            "mean_decision_ms": 4.0 + seed,
                            "mean_decision_flops": 1000.0 + seed,
                            "mean_planner_flops": 900.0 + seed,
                            "mean_encoder_flops": 100.0,
                            "mean_forward_passes": 8.0,
                        },
                        "episodes": [
                            {"success": True, "steps": 5},
                            {"success": False, "steps": 50},
                        ],
                    },
                }
                for seed, success in ((0, 1.0), (1, 0.5))
            ],
        }
        self.audit = {
            "scientific_status": "compute_audit_failed_not_a_scientific_comparison",
            "scientific_comparison_eligible": False,
            "errors": ["decision budget mismatch"],
            "comparison_blocker": "one seed exceeded the FLOP tolerance",
        }
        self.eligible = {
            "scientific_status": "eligible_compute_matched_comparison",
            "scientific_comparison_eligible": True,
            "compute_match_verified": True,
        }
        (self.root / "sweep.json").write_text(json.dumps(self.sweep), encoding="utf-8")
        (self.root / "audit.json").write_text(json.dumps(self.audit), encoding="utf-8")
        (self.root / "eligible.json").write_text(
            json.dumps(self.eligible), encoding="utf-8"
        )
        self.manifest = {
            "schema_version": 1,
            "title": "Test release",
            "inputs": [
                {
                    "label": "sweep",
                    "path": "sweep.json",
                    "role": "sweep",
                    "evidence_status": "smoke_only",
                },
                {"label": "audit", "path": "audit.json", "role": "audit"},
                {"label": "eligible", "path": "eligible.json", "role": "audit"},
            ],
            "commands": [
                {
                    "argv": ["worldmodels", "sweep", "--help"],
                    "cwd": ".",
                    "description": "Example provenance command",
                }
            ],
        }
        self.manifest_path = self.root / "manifest.json"
        self.manifest_path.write_text(json.dumps(self.manifest), encoding="utf-8")

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_compiler_generates_deterministic_evidence_bundle(self) -> None:
        first = self.root / "first"
        second = self.root / "second"
        result = compile_release(self.manifest_path, first, generator_argv=["test"])
        self.assertTrue(result["passed"])
        self.assertEqual(result["row_count"], 2)
        self.assertEqual(result["failure_count"], 4)
        self.assertFalse(result["all_inputs_labeled_research_complete"])
        compile_release(self.manifest_path, second, generator_argv=["test"])
        for name in RELEASE_OUTPUT_FILES:
            self.assertEqual(
                hashlib.sha256((first / name).read_bytes()).digest(),
                hashlib.sha256((second / name).read_bytes()).digest(),
                name,
            )
        summary = json.loads((first / "release-summary.json").read_text(encoding="utf-8"))
        self.assertEqual(
            summary["evidence_status_counts"],
            {
                "comparison_eligible_not_research_complete": 1,
                "smoke_only": 1,
                "unverified": 1,
            },
        )
        self.assertEqual(summary["ablation_rows"][0]["seeds"], ["0", "1"])
        self.assertAlmostEqual(summary["ablation_rows"][0]["success_rate_mean"], 0.75)
        self.assertAlmostEqual(summary["ablation_rows"][0]["success_rate_std"], 0.25)
        manuscript = (first / "manuscript.md").read_text(encoding="utf-8")
        self.assertIn("scaffold, not a completed scientific manuscript", manuscript)
        self.assertIn("asserted by this compiler", manuscript)
        self.assertIn("not claimable here", manuscript)
        self.assertIn("arXiv:2606.21775", manuscript)
        self.assertIn("arXiv:2604.03208", manuscript)
        self.assertIn("## Limitations and reviewer risks", manuscript)
        self.assertTrue(verify_release(first)["passed"])

    def test_tables_include_all_metrics_and_escape_latex(self) -> None:
        output = self.root / "tables"
        compile_release(self.manifest_path, output)
        with (output / "ablation-table.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(rows[0]["method"], "adaptive")
        self.assertIn("mean_decision_flops_mean", rows[0])
        self.assertEqual(rows[0]["mean_decision_flops_mean"], "1000.5")
        markdown = (output / "ablation-table.md").read_text(encoding="utf-8")
        self.assertIn("0.750 ± 0.250", markdown)
        self.assertIn("smoke_only", markdown)
        latex = (output / "ablation-table.tex").read_text(encoding="utf-8")
        self.assertIn(r"0.750 $\pm$ 0.250", latex)
        self.assertNotIn("±", latex)
        self.assertNotIn("—", latex)

    def test_checksum_tampering_is_rejected(self) -> None:
        output = self.root / "tampered"
        compile_release(self.manifest_path, output)
        with (output / "ablation-table.md").open("a", encoding="utf-8") as handle:
            handle.write("tampered\n")
        result = verify_release(output)
        self.assertFalse(result["passed"])
        self.assertIn("checksum mismatch: ablation-table.md", result["errors"])

    def test_missing_and_unsafe_checksum_entries_are_rejected(self) -> None:
        output = self.root / "unsafe"
        compile_release(self.manifest_path, output)
        checksum = output / "SHA256SUMS"
        checksum.write_text(
            f"{'0' * 64}  ../outside.txt\n{checksum.read_text(encoding='utf-8')}",
            encoding="utf-8",
        )
        result = verify_release(output)
        self.assertFalse(result["passed"])
        self.assertTrue(any("unexpected file" in error for error in result["errors"]))

    def test_missing_output_is_rejected(self) -> None:
        output = self.root / "missing"
        compile_release(self.manifest_path, output)
        (output / "commands.json").unlink()
        result = verify_release(output)
        self.assertFalse(result["passed"])
        self.assertIn("missing release files: commands.json", result["errors"])

    def test_malformed_and_binary_json_inputs_are_rejected(self) -> None:
        malformed = self.root / "malformed.json"
        malformed.write_bytes(b"PK\x03\x04not-json")
        manifest = dict(self.manifest)
        manifest["inputs"] = [{"path": malformed.name, "role": "other"}]
        path = self.root / "bad-manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "cannot read valid JSON"):
            compile_release(path, self.root / "bad-output")

    def test_nonfinite_json_is_rejected(self) -> None:
        report = self.root / "nonfinite.json"
        report.write_text('{"value": NaN}', encoding="utf-8")
        manifest = {"schema_version": 1, "inputs": [{"path": report.name}]}
        path = self.root / "nonfinite-manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            compile_release(path, self.root / "nonfinite-output")

    def test_duplicate_json_keys_are_rejected(self) -> None:
        report = self.root / "duplicate-keys.json"
        report.write_text('{"value": 1, "value": 2}', encoding="utf-8")
        manifest = {"schema_version": 1, "inputs": [{"path": report.name}]}
        path = self.root / "duplicate-keys-manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate JSON object key"):
            compile_release(path, self.root / "duplicate-keys-output")

    def test_nonempty_output_directory_is_not_overwritten(self) -> None:
        output = self.root / "occupied"
        output.mkdir()
        sentinel = output / "keep.txt"
        sentinel.write_text("keep", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "must be empty"):
            compile_release(self.manifest_path, output)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_invalid_commands_and_duplicate_labels_are_rejected(self) -> None:
        manifest = dict(self.manifest)
        manifest["commands"] = [{"argv": [], "cwd": "."}]
        path = self.root / "bad-command.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaises(ValueError):
            compile_release(path, self.root / "bad-command-output")
        manifest = dict(self.manifest)
        manifest["inputs"] = [
            {"path": "sweep.json", "label": "same"},
            {"path": "audit.json", "label": "same"},
        ]
        path = self.root / "duplicate-label.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unique"):
            compile_release(path, self.root / "duplicate-label-output")

    def test_evaluation_results_alias_is_supported(self) -> None:
        report = {
            "preset": "tdmpc2",
            "seed": 3,
            "max_steps": 50,
            "summary": {"success_rate": 0.0, "mean_steps": 50.0},
            "episodes": 1,
            "results": [{"success": False, "steps": 50}],
        }
        (self.root / "evaluation.json").write_text(json.dumps(report), encoding="utf-8")
        manifest = {
            "schema_version": 1,
            "inputs": [
                {
                    "path": "evaluation.json",
                    "role": "evaluation",
                    "evidence_status": "smoke_only",
                }
            ],
        }
        path = self.root / "evaluation-manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        output = self.root / "evaluation-release"
        result = compile_release(path, output)
        self.assertEqual(result["row_count"], 1)
        self.assertEqual(result["failure_count"], 1)
        summary = json.loads((output / "release-summary.json").read_text())
        self.assertEqual(summary["failures"][0]["category"], "step_limit")
        self.assertEqual(summary["rows"][0]["method"], "tdmpc2")

    def test_same_preset_across_scopes_is_not_pooled(self) -> None:
        inputs = []
        for index, env in enumerate(("visual-cube-single-play-v0", "visual-scene-play-v0")):
            report = {
                "benchmark": "ogbench",
                "env_name": env,
                "task_ids": [1],
                "preset": "adaptive_dual",
                "seed": 0,
                "summary": {"success_rate": float(index)},
                "results": [{"success": bool(index), "steps": 50}],
            }
            name = f"scope-{index}.json"
            (self.root / name).write_text(json.dumps(report), encoding="utf-8")
            inputs.append({"path": name, "role": "evaluation", "label": name})
        manifest = {"schema_version": 1, "inputs": inputs}
        path = self.root / "scope-manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        output = self.root / "scope-release"
        result = compile_release(path, output)
        self.assertEqual(result["row_count"], 2)
        summary = json.loads((output / "release-summary.json").read_text())
        self.assertEqual(len(summary["ablation_rows"]), 2)
        self.assertEqual(
            {row["scope"] for row in summary["ablation_rows"]},
            {
                "ogbench/visual-cube-single-play-v0/tasks=1",
                "ogbench/visual-scene-play-v0/tasks=1",
            },
        )

    def test_cli_compile_and_verify_round_trip(self) -> None:
        root = Path(__file__).resolve().parents[1]
        output = self.root / "cli-release"
        compiled = subprocess.run(
            [
                sys.executable,
                "-m",
                "worldmodels",
                "release-report",
                "--manifest",
                str(self.manifest_path),
                "--output-dir",
                str(output),
            ],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(compiled.returncode, 0, compiled.stderr)
        self.assertTrue(json.loads(compiled.stdout)["passed"])
        verified = subprocess.run(
            [
                sys.executable,
                "-m",
                "worldmodels",
                "verify-release",
                "--release-dir",
                str(output),
            ],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(verified.returncode, 0, verified.stderr)
        self.assertTrue(json.loads(verified.stdout)["passed"])

    def test_no_evaluation_rows_produces_empty_tables_not_results(self) -> None:
        manifest = {
            "schema_version": 1,
            "inputs": [{"path": "audit.json", "role": "audit"}],
        }
        path = self.root / "audit-only.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        output = self.root / "audit-only-output"
        result = compile_release(path, output)
        self.assertEqual(result["row_count"], 0)
        self.assertIn("No evaluation rows were supplied", (output / "ablation-table.md").read_text())
        self.assertTrue(verify_release(output)["passed"])


if __name__ == "__main__":
    unittest.main()
