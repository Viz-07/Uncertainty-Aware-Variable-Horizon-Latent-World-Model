import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from worldmodels.__main__ import run_import_tdmpc2_checkpoint
from worldmodels.baselines import (
    OFFICIAL_TDMPC2_REVISION,
    TDMPC2AdapterConfig,
    TDMPC2Planner,
    get_baseline,
    import_tdmpc2_checkpoint,
    list_baselines,
    load_tdmpc2_agent,
    load_tdmpc2_checkpoint,
)
from worldmodels.evaluation import evaluate_episode
from worldmodels.planner import PlannerProtocol


class FakeTDMPC2Agent:
    def __init__(self, *, mpc: bool = True, multitask: bool = False) -> None:
        self.device = torch.device("cpu")
        self.cfg = SimpleNamespace(
            mpc=mpc,
            multitask=multitask,
            horizon=3,
            iterations=6,
            num_samples=512,
            num_elites=64,
            num_pi_trajs=24,
            action_dim=2,
            episodic=False,
        )
        self.calls = []

    def act(self, obs, t0=False, eval_mode=False, task=None):
        self.calls.append((obs.clone(), t0, eval_mode, task))
        return torch.tensor([[0.25, -0.5]], device=self.device)


def planning_config() -> dict[str, object]:
    return {
        "action_dim": 2,
        "horizon": 3,
        "iterations": 6,
        "num_samples": 512,
        "num_elites": 64,
        "num_pi_trajs": 24,
        "latent_dim": 32,
        "mpc": True,
        "multitask": False,
        "min_std": 0.05,
        "max_std": 2.0,
        "temperature": 0.5,
    }


class TDMPC2CheckpointTests(unittest.TestCase):
    def test_registry_keeps_baseline_separate_from_presets(self) -> None:
        self.assertEqual(list_baselines(), ("tdmpc2",))
        spec = get_baseline("tdmpc2")
        self.assertEqual(spec.method_family, "external_baseline")
        self.assertEqual(spec.comparison_role, "strong_baseline")
        self.assertFalse(spec.is_adaptive_planner_ablation)
        self.assertEqual(spec.source_revision, OFFICIAL_TDMPC2_REVISION)
        with self.assertRaisesRegex(ValueError, "unknown baseline"):
            get_baseline("adaptive_dual")

    def test_weights_only_import_preserves_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "official.pt"
            config = root / "config.json"
            output = root / "nested" / "baseline.pt"
            torch.save(
                {"model": {"encoder.weight": torch.arange(6).reshape(2, 3)}}, source
            )
            config.write_text(json.dumps(planning_config()), encoding="utf-8")

            metadata = import_tdmpc2_checkpoint(
                source,
                config,
                output,
                metadata={"training_seed": 3},
            )
            payload = load_tdmpc2_checkpoint(output)
            self.assertEqual(payload["format_version"], 1)
            self.assertEqual(payload["method_kind"], "tdmpc2")
            self.assertTrue(
                torch.equal(
                    payload["model_state_dict"]["encoder.weight"],
                    torch.arange(6).reshape(2, 3),
                )
            )
            self.assertEqual(payload["config"], planning_config())
            self.assertEqual(metadata["source_revision"], OFFICIAL_TDMPC2_REVISION)
            self.assertTrue(metadata["matches_pinned_official_revision"])
            self.assertTrue(metadata["weights_only_import"])
            self.assertEqual(metadata["training_seed"], 3)
            self.assertFalse(output.with_suffix(".pt.tmp").exists())

    def test_import_rejects_source_overwrite_and_invalid_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "official.pt"
            config = root / "config.json"
            torch.save({"model": {"weight": torch.ones(1)}}, source)
            config.write_text(json.dumps(planning_config()), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must not overwrite"):
                import_tdmpc2_checkpoint(source, config, source)

            invalid = planning_config()
            invalid["num_elites"] = 1024
            config.write_text(json.dumps(invalid), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "num_elites"):
                import_tdmpc2_checkpoint(source, config, root / "baseline.pt")

    def test_import_cli_report_does_not_claim_benchmark_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "official.pt"
            config = root / "config.json"
            output = root / "baseline.pt"
            report_path = root / "report.json"
            torch.save({"model": {"weight": torch.ones(1)}}, source)
            config.write_text(json.dumps(planning_config()), encoding="utf-8")
            report = run_import_tdmpc2_checkpoint(
                Namespace(
                    source_checkpoint=str(source),
                    source_config=str(config),
                    output=str(output),
                    source_revision=OFFICIAL_TDMPC2_REVISION,
                    report=str(report_path),
                )
            )
            self.assertEqual(
                report["scientific_status"],
                "checkpoint_import_only_not_a_benchmark_result",
            )
            written = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(
                written,
                {key: value for key, value in report.items() if key != "output"},
            )
            self.assertEqual(report["output"], str(report_path.resolve()))
            self.assertTrue(output.exists())

    def test_loader_adds_upstream_package_directory_to_import_path(self) -> None:
        class LoadedAgent:
            def __init__(self, cfg) -> None:
                self.cfg = cfg
                self.loaded = None
                self.evaluating = False

            def load(self, state) -> None:
                self.loaded = state

            def eval(self) -> None:
                self.evaluating = True

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package_root = root / "tdmpc2"
            package_root.mkdir()
            (package_root / "tdmpc2.py").write_text("", encoding="utf-8")
            config = {
                "obs": "state",
                "obs_shape": {"state": [39]},
                "multitask": False,
                "compile": True,
            }
            payload = {
                "model_state_dict": {"weight": torch.ones(1)},
                "config": config,
                "metadata": {"source_revision": OFFICIAL_TDMPC2_REVISION},
            }
            upstream_module = ModuleType("tdmpc2")
            upstream_module.TDMPC2 = LoadedAgent
            omegaconf_module = ModuleType("omegaconf")
            omegaconf_module.OmegaConf = SimpleNamespace(
                create=lambda values: SimpleNamespace(**values)
            )
            with (
                patch(
                    "worldmodels.baselines.tdmpc2.subprocess.run",
                    return_value=SimpleNamespace(
                        stdout=f"{OFFICIAL_TDMPC2_REVISION}\n"
                    ),
                ),
                patch(
                    "worldmodels.baselines.tdmpc2.torch.cuda.is_available",
                    return_value=True,
                ),
                patch(
                    "worldmodels.baselines.tdmpc2.load_tdmpc2_checkpoint",
                    return_value=payload,
                ),
                patch.dict(
                    sys.modules,
                    {"tdmpc2": upstream_module, "omegaconf": omegaconf_module},
                ),
            ):
                agent, runtime = load_tdmpc2_agent(root / "baseline.pt", root)
            self.addCleanup(sys.path.remove, str(package_root))
            self.assertIn(str(package_root), sys.path)
            self.assertFalse(agent.cfg.compile)
            self.assertTrue(agent.evaluating)
            self.assertEqual(agent.loaded, {"model": payload["model_state_dict"]})
            self.assertEqual(runtime["upstream_revision"], OFFICIAL_TDMPC2_REVISION)

    def test_loader_rejects_worldmodel_checkpoint_format(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "jump.pt"
            torch.save({"format_version": 1, "model_state_dict": {}}, path)
            with self.assertRaisesRegex(ValueError, "not a TD-MPC2 baseline"):
                load_tdmpc2_checkpoint(path)


class TDMPC2PlannerTests(unittest.TestCase):
    def test_adapter_satisfies_protocol_and_episode_evaluator(self) -> None:
        agent = FakeTDMPC2Agent()
        planner = TDMPC2Planner(agent, TDMPC2AdapterConfig(seed=11))
        self.assertIsInstance(planner, PlannerProtocol)
        actions = []

        def step(action: torch.Tensor):
            actions.append(action.clone())
            return SimpleNamespace(
                latent=torch.zeros(3),
                reward=1.0,
                done=len(actions) == 1,
                success=True,
            )

        result = evaluate_episode(
            planner,
            torch.zeros(3),
            torch.ones(3),
            step,
            max_steps=4,
        )
        self.assertTrue(result.success)
        self.assertEqual(result.steps, 1)
        self.assertEqual(result.planning_calls, 1)
        self.assertEqual(result.candidate_evaluations, 512 * 6)
        self.assertEqual(result.forward_passes, 1 + 5 + 6 * 8)
        self.assertEqual(actions[0].shape, (2,))
        self.assertTrue(agent.calls[0][1])
        self.assertTrue(agent.calls[0][2])

    def test_goal_concatenation_and_episode_reset(self) -> None:
        agent = FakeTDMPC2Agent()
        planner = TDMPC2Planner(agent, TDMPC2AdapterConfig(goal_conditioning="concat"))
        planner.plan(torch.zeros(3), torch.ones(3))
        planner.plan(torch.zeros(3), torch.ones(3))
        planner.reset()
        planner.plan(torch.zeros(3), torch.ones(3))
        self.assertEqual(agent.calls[0][0].shape, (6,))
        self.assertTrue(
            torch.equal(agent.calls[0][0], torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]))
        )
        self.assertEqual([call[1] for call in agent.calls], [True, False, True])

    def test_non_mpc_agent_compute_and_multitask_contract(self) -> None:
        agent = FakeTDMPC2Agent(mpc=False, multitask=True)
        with self.assertRaisesRegex(ValueError, "explicit task"):
            TDMPC2Planner(agent)
        planner = TDMPC2Planner(agent, TDMPC2AdapterConfig(task=4))
        result = planner.plan(torch.zeros(3), torch.zeros(3))
        self.assertEqual(result.forward_passes, 2)
        self.assertEqual(result.candidate_evaluations, 0)
        self.assertEqual(agent.calls[0][3], 4)

    def test_flop_measurement_records_backend(self) -> None:
        class ComputingAgent(FakeTDMPC2Agent):
            def act(self, obs, t0=False, eval_mode=False, task=None):
                self.calls.append((obs.clone(), t0, eval_mode, task))
                weight = torch.arange(6, dtype=torch.float32).reshape(2, 3)
                return torch.nn.functional.linear(obs, weight).unsqueeze(0)

        planner = TDMPC2Planner(
            ComputingAgent(), TDMPC2AdapterConfig(measure_flops=True)
        )
        result = planner.plan(torch.zeros(3), torch.zeros(3))
        self.assertIn(
            planner.last_predictor_flops_backend,
            {"torch_profiler_with_flops", "flop_counter_mode"},
        )
        self.assertGreaterEqual(result.predictor_flops, 0)

    def test_invalid_goal_shape_and_action_are_rejected(self) -> None:
        agent = FakeTDMPC2Agent()
        planner = TDMPC2Planner(agent, TDMPC2AdapterConfig(goal_conditioning="concat"))
        with self.assertRaisesRegex(ValueError, "shapes must match"):
            planner.plan(torch.zeros(3), torch.zeros(4))
        agent.act = lambda *args, **kwargs: torch.tensor([[float("nan"), 0.0]])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            planner.plan(torch.zeros(3), torch.zeros(3))


if __name__ == "__main__":
    unittest.main()
