import ast
import json
import unittest
from pathlib import Path


class ColabNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook_path = Path(__file__).resolve().parents[1] / "notebooks" / "colab_canary.ipynb"
        cls.notebook = json.loads(cls.notebook_path.read_text(encoding="utf-8"))
        cls.cells = {cell["id"]: cell for cell in cls.notebook["cells"]}

    def source(self, cell_id):
        source = self.cells[cell_id]["source"]
        return "".join(source) if isinstance(source, list) else source

    def test_all_code_cells_compile(self):
        for cell in self.notebook["cells"]:
            if cell["cell_type"] == "code":
                source = cell["source"]
                source = "".join(source) if isinstance(source, list) else source
                with self.subTest(cell=cell["id"]):
                    compile(source, f"{self.notebook_path}:{cell['id']}", "exec")

    def test_configuration_mounts_drive_without_creating_checkout(self):
        source = self.source("configuration")
        self.assertIn("drive.mount('/content/drive')", source)
        self.assertIn("ARTIFACT_RUN_NAME = PROJECT_REF.replace('/', '_')", source)
        self.assertIn("'v0.1.0-canary-8'", source)
        self.assertIn(
            "CACHE_SHARD_SIZE = int(os.environ.get('WORLDMODELS_CACHE_SHARD_SIZE', '8'))",
            source,
        )
        self.assertNotIn("ARTIFACTS.mkdir", source)

    def test_cache_uses_incremental_drive_shards(self):
        source = self.source("run-variants")
        self.assertIn("'--shard-size', CACHE_SHARD_SIZE,", source)
        self.assertNotIn("'--shard-size', 64,", source)

    def test_canary_trains_rank_regularized_pooler_and_contrastive_predictor(self):
        config = self.source("configuration")
        for declaration in (
            "POOLER_INVERSE_PAIR_WEIGHT = 0.25",
            "POOLER_VARIANCE_WEIGHT = 4.0",
            "POOLER_COVARIANCE_WEIGHT = 8.0",
            "ACTION_CONTRAST_WEIGHT = 1.0",
            "ACTION_CONTRAST_MARGIN = 1.0",
            "ENSEMBLE_SIZE = ",
        ):
            with self.subTest(declaration=declaration):
                self.assertIn(declaration, config)

        pooler = self.source("prepare-and-poolers")
        for flag in (
            "'--inverse-pair-weight'",
            "'--inverse-delta-weight'",
            "'--forward-weight'",
            "'--pooler-variance-weight'",
            "'--pooler-covariance-weight'",
        ):
            with self.subTest(flag=flag):
                self.assertIn(flag, pooler)

        predictor = self.source("train-evaluate")
        for flag in (
            "'--action-contrast-weight'",
            "'--action-contrast-margin'",
            "'--ensemble-size'",
        ):
            with self.subTest(flag=flag):
                self.assertIn(flag, predictor)

        self.assertIn("'pooler_training': pooler_metrics", self.source("summarize"))

    def test_v8_preregisters_ceiling_relative_gates_and_fresh_subset(self) -> None:
        config = self.source("configuration")
        self.assertIn("TRAJECTORY_SKIP = 32", config)
        self.assertIn("CEILING_SEEDS = [8, 9, 10]", config)
        self.assertIn("SEED = 8", config)

        criteria = self.source("criteria")
        for name in (
            "'held_out_corruption_auroc_min'",
            "'delta_action_partial_r2_absolute_floor'",
            "'effective_rank_absolute_floor'",
        ):
            with self.subTest(name=name):
                self.assertIn(name, criteria)
        rules = self.source("criteria")
        for name in (
            "'rank_retention_min'",
            "'partial_r2_retention_min'",
            "'centered_cosine_margin'",
            "'paired_wins_min'",
        ):
            with self.subTest(name=name):
                self.assertIn(name, rules)

        ceiling = self.source("ceiling-probe")
        self.assertIn("'representation-ceiling'", ceiling)
        self.assertIn("'--skip-trajectories', TRAJECTORY_SKIP", ceiling)

        pooler = self.source("prepare-and-poolers")
        self.assertIn("'--skip-trajectories', TRAJECTORY_SKIP", pooler)

        variants = self.source("run-variants")
        self.assertIn("'--skip-trajectories', TRAJECTORY_SKIP", variants)
        self.assertIn("'--calibration-fraction', CALIBRATION_FRACTION", variants)

        preflight = self.source("preflight")
        self.assertIn("'paired_win_count'", preflight)
        self.assertIn("'within_trajectory_std'", preflight)

        summarize = self.source("summarize")
        self.assertIn("'paired_probe_gate'", summarize)
        self.assertIn("'held_out_corruption_auroc'", summarize)
        self.assertIn("'resolved_thresholds'", summarize)

    def test_install_creates_artifacts_after_checkout(self):
        source = self.source("install-tagged-checkout")
        tree = ast.parse(source)
        mkdir_lines = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "mkdir"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "ARTIFACTS"
        ]
        clone_line = next(
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "run_shell"
            and node.args
            and isinstance(node.args[0], ast.List)
            and any(
                isinstance(item, ast.Constant) and item.value == "clone"
                for item in node.args[0].elts
            )
        )
        self.assertEqual(len(mkdir_lines), 1)
        self.assertGreater(mkdir_lines[0], clone_line)

    def test_summary_records_revision_and_drive_provenance(self):
        source = self.source("summarize")
        for field in (
            "'project_revision': PROJECT_REVISION",
            "'source_archive_sha256': SOURCE_ARCHIVE_SHA256",
            "'artifacts_path': str(ARTIFACTS)",
            "'runtime': RUNTIME",
        ):
            with self.subTest(field=field):
                self.assertIn(field, source)


if __name__ == "__main__":
    unittest.main()
