import json
import tempfile
import unittest
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

from worldmodels.baselines import (
    OFFICIAL_TDMPC2_REVISION,
    resolve_tdmpc2_sweep_assignments,
    run_tdmpc2_sweep,
)
from worldmodels.evaluation import EpisodeResult, summarize_episodes


def checkpoint_config() -> dict[str, object]:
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
        "obs": "state",
        "obs_shape": {"state": 4},
    }


def save_checkpoint(
    path: Path, seed: int, *, revision: str = OFFICIAL_TDMPC2_REVISION
) -> None:
    torch.save(
        {
            "format_version": 1,
            "method_kind": "tdmpc2",
            "model_state_dict": {"weight": torch.tensor([float(seed)])},
            "config": checkpoint_config(),
            "metadata": {
                "baseline_id": "tdmpc2",
                "source_revision": revision,
                "weights_only_import": True,
                "comparison_role": "strong_baseline",
                "training_seed": seed,
            },
        },
        path,
    )


def sweep_args(
    root: Path, *, resume: bool = False, benchmark: str = "ogbench"
) -> Namespace:
    return Namespace(
        benchmark=benchmark,
        checkpoint_map=str(root / "map.json"),
        upstream_root=str(root / "upstream"),
        env="visual-cube-single-play-v0" if benchmark == "ogbench" else None,
        task_ids=[1, 2] if benchmark == "ogbench" else [],
        tasks=[] if benchmark == "ogbench" else ["reach-v3"],
        goal_conditioning="concat",
        seeds=[0, 1],
        episodes=2,
        max_steps=3,
        stop_on_success=True,
        measure_flops=False,
        bootstrap_resamples=20,
        bootstrap_confidence=0.95,
        resume=resume,
        output=str(root / "sweep.json"),
    )


def fake_evaluation(
    *,
    task: int,
    seed: int,
    measure_flops: bool,
    episode_indices: tuple[int, ...] | None = None,
) -> dict[str, object]:
    episode = EpisodeResult(
        success=seed == 1,
        steps=2,
        total_reward=float(seed + 1),
        planning_seconds=0.01,
        planning_calls=2,
        downshifts=0,
        mean_trusted_steps=0.0,
        forward_passes=108,
        candidate_evaluations=3072,
        predictor_flops=100 if measure_flops else 0,
        predictor_flops_by_plan=(50, 50) if measure_flops else (0, 0),
        planning_seconds_by_plan=(0.01, 0.01),
    )
    indices = tuple(range(2)) if episode_indices is None else episode_indices
    return {
        "baseline_id": "tdmpc2",
        "summary": summarize_episodes([episode] * len(indices)),
        "results": [
            {
                "task_id": task,
                "cluster_id": f"task-{task}",
                "episode": index,
                "reset_seed": seed + index,
                **asdict(episode),
            }
            for index in indices
        ],
        "environment_steps_per_action": 1,
        "scientific_status": "engineering_evaluation_not_promoted",
    }


class TDMPC2SweepTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.paths = {}
        for task in (1, 2):
            for seed in (0, 1):
                path = self.root / f"task-{task}-seed-{seed}.pt"
                save_checkpoint(path, seed)
                self.paths[(task, seed)] = path
        mapping = {
            f"ogbench:visual-cube-single-play-v0:task-{task}:seed-{seed}": path.name
            for (task, seed), path in self.paths.items()
        }
        (self.root / "map.json").write_text(json.dumps(mapping), encoding="utf-8")

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_metaworld_sweep_records_shared_goal_artifact_and_protects_it(self) -> None:
        args = sweep_args(self.root, benchmark="metaworld")
        args.seeds = [0]
        args.episodes = 1
        args.checkpoint_map = str(self.root / "metaworld-map.json")
        args.goal_artifact = str(self.root / "goals.pt")
        torch.save(
            {
                "format_version": 2,
                "goal_positions": {"reach-v3": torch.tensor([[4.0, 5.0, 6.0]])},
            },
            args.goal_artifact,
        )
        Path(args.checkpoint_map).write_text(
            json.dumps({"metaworld:reach-v3:seed-0": self.paths[(1, 0)].name}),
            encoding="utf-8",
        )
        args.output = args.goal_artifact
        with self.assertRaisesRegex(ValueError, "must not overwrite"):
            run_tdmpc2_sweep(args)
        args.output = str(self.root / "metaworld-sweep.json")

        def evaluate(*positional, **kwargs):
            episode = EpisodeResult(False, 1, 0.0, 0.01, 1, 0, 0.0)
            self.assertTrue(
                torch.equal(
                    kwargs["goal_positions"]["reach-v3"],
                    torch.tensor([[4.0, 5.0, 6.0]]),
                )
            )
            return {
                "baseline_id": "tdmpc2",
                "summary": summarize_episodes([episode]),
                "goal_target_protocol": "cached_goal_positions_applied_to_simulator",
                "results": [
                    {
                        "task": "reach-v3",
                        "episode": 0,
                        "reset_seed": 0,
                        "steps": 1,
                        "predictor_flops": 0,
                        "goal_target_verified": True,
                        **asdict(episode),
                    }
                ],
                "scientific_status": "engineering_evaluation_not_promoted",
            }

        with (
            patch(
                "worldmodels.baselines.tdmpc2_sweep.load_tdmpc2_agent",
                return_value=(object(), {"checkpoint_provenance": {}}),
            ),
            patch(
                "worldmodels.baselines.tdmpc2_sweep.evaluate_tdmpc2_metaworld",
                side_effect=evaluate,
            ),
        ):
            report = run_tdmpc2_sweep(args)
        nested = report["runs"][0]["report"]
        self.assertEqual(nested["goal_artifact_format_version"], 2)
        self.assertEqual(
            nested["goal_artifact_identity"], report["signature"]["goal_artifact"]
        )
        self.assertTrue(nested["results"][0]["goal_target_verified"])
        self.assertFalse(report["paired_comparison_eligible"])

    def test_exact_task_seed_assignments_preserve_identity(self) -> None:
        assignments = resolve_tdmpc2_sweep_assignments(
            self.root / "map.json",
            benchmark="ogbench",
            env_name="visual-cube-single-play-v0",
            tasks=(),
            task_ids=[1, 2],
            seeds=[0, 1],
        )
        self.assertEqual(len(assignments), 4)
        self.assertEqual(
            assignments[0].key, "ogbench:visual-cube-single-play-v0:task-1:seed-0"
        )
        self.assertEqual(assignments[0].checkpoint, str(self.paths[(1, 0)].resolve()))
        self.assertEqual(assignments[0].checkpoint_protocol["training_seed"], 0)
        self.assertEqual(
            assignments[0].checkpoint_identity["kind"], "tdmpc2_baseline_checkpoint"
        )

    def test_map_rejects_missing_unknown_shared_and_mismatched_checkpoints(
        self,
    ) -> None:
        kwargs = {
            "benchmark": "ogbench",
            "env_name": "visual-cube-single-play-v0",
            "tasks": (),
            "task_ids": [1, 2],
            "seeds": [0, 1],
        }
        mapping_path = self.root / "map.json"
        original = json.loads(mapping_path.read_text(encoding="utf-8"))
        missing = dict(original)
        missing.pop(next(iter(missing)))
        mapping_path.write_text(json.dumps(missing), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing="):
            resolve_tdmpc2_sweep_assignments(mapping_path, **kwargs)

        unknown = {**original, "unexpected": original[next(iter(original))]}
        mapping_path.write_text(json.dumps(unknown), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unknown="):
            resolve_tdmpc2_sweep_assignments(mapping_path, **kwargs)

        shared_seed = dict(original)
        shared_seed["ogbench:visual-cube-single-play-v0:task-1:seed-1"] = shared_seed[
            "ogbench:visual-cube-single-play-v0:task-1:seed-0"
        ]
        mapping_path.write_text(json.dumps(shared_seed), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "distinct trained checkpoint"):
            resolve_tdmpc2_sweep_assignments(mapping_path, **kwargs)

        shared_task = dict(original)
        shared_task["ogbench:visual-cube-single-play-v0:task-2:seed-0"] = shared_task[
            "ogbench:visual-cube-single-play-v0:task-1:seed-0"
        ]
        mapping_path.write_text(json.dumps(shared_task), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "cannot be shared across tasks"):
            resolve_tdmpc2_sweep_assignments(mapping_path, **kwargs)

        mismatched = dict(original)
        mismatched["ogbench:visual-cube-single-play-v0:task-1:seed-1"] = self.paths[
            (1, 0)
        ].name
        mapping_path.write_text(json.dumps(mismatched), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "distinct trained checkpoint"):
            resolve_tdmpc2_sweep_assignments(mapping_path, **kwargs)

        save_checkpoint(self.paths[(1, 1)], 0)
        mapping_path.write_text(json.dumps(original), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "training seed must match"):
            resolve_tdmpc2_sweep_assignments(mapping_path, **kwargs)

    def test_sweep_output_cannot_overwrite_map_or_checkpoint(self) -> None:
        args = sweep_args(self.root)
        args.output = args.checkpoint_map
        with self.assertRaisesRegex(ValueError, "must not overwrite"):
            run_tdmpc2_sweep(args)
        args.output = str(self.paths[(1, 0)])
        with self.assertRaisesRegex(ValueError, "must not overwrite"):
            run_tdmpc2_sweep(args)

    def test_resume_continues_only_missing_runs_and_keeps_evidence_unpromoted(
        self,
    ) -> None:
        args = sweep_args(self.root)
        loaded: list[str] = []
        evaluation_calls = 0

        def load(checkpoint, upstream_root):
            loaded.append(str(Path(checkpoint).resolve()))
            return object(), {
                "checkpoint_provenance": {"source_revision": OFFICIAL_TDMPC2_REVISION}
            }

        def evaluate(agent, env_name, **kwargs):
            nonlocal evaluation_calls
            evaluation_calls += 1
            if evaluation_calls == 2:
                raise RuntimeError("interrupted after first persisted run")
            return fake_evaluation(
                task=kwargs["task_ids"][0],
                seed=kwargs["seed"],
                measure_flops=kwargs["measure_flops"],
                episode_indices=tuple(kwargs["episode_indices"]),
            )

        with (
            patch(
                "worldmodels.baselines.tdmpc2_sweep.load_tdmpc2_agent", side_effect=load
            ),
            patch(
                "worldmodels.baselines.tdmpc2_sweep.evaluate_tdmpc2_ogbench",
                side_effect=evaluate,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                run_tdmpc2_sweep(args)
            self.assertTrue(Path(args.output).is_file())
            partial = json.loads(Path(args.output).read_text(encoding="utf-8"))
            self.assertEqual(partial["format_version"], 2)
            self.assertEqual(len(partial["runs"]), 1)
            self.assertEqual(len(loaded), 2)
            with self.assertRaisesRegex(ValueError, "pass --resume"):
                run_tdmpc2_sweep(args)
            args.resume = True
            Path(args.output).write_text(
                json.dumps({**partial, "format_version": 1}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "legacy TD-MPC2 sweeps"):
                run_tdmpc2_sweep(args)
            tampered = {**partial, "scientific_status": "promoted"}
            Path(args.output).write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid scientific_status"):
                run_tdmpc2_sweep(args)
            Path(args.output).write_text(json.dumps(partial), encoding="utf-8")
            report = run_tdmpc2_sweep(args)

        self.assertEqual(len(loaded), 5)
        self.assertEqual(len(report["runs"]), 4)
        self.assertEqual({run["seed"] for run in report["runs"]}, {0, 1})
        for run in report["runs"]:
            task = int(run["task"])
            expected_indices = [0, 2] if task == 1 else [1, 3]
            self.assertEqual(
                [row["episode"] for row in run["report"]["results"]],
                expected_indices,
            )
            self.assertEqual(
                [row["reset_seed"] for row in run["report"]["results"]],
                [run["seed"] + index for index in expected_indices],
            )
        self.assertFalse(report["paired_sweep_supported"])
        self.assertFalse(report["paired_comparison_eligible"])
        self.assertEqual(
            report["scientific_status"], "engineering_evaluation_not_promoted"
        )
        self.assertTrue(all(run["total_flops"] is None for run in report["runs"]))
        self.assertEqual(report["summary"]["tasks"]["1"]["seed_count"], 2)
        self.assertIsNotNone(
            report["summary"]["tasks"]["1"]["success_rate"]["confidence_interval"]
        )
        self.assertTrue(
            report["summary"]["overall_pooled_episode_confidence_intervals"][
                "available"
            ]
        )
        written = json.loads(Path(args.output).read_text(encoding="utf-8"))
        returned = json.loads(
            json.dumps({key: value for key, value in report.items() if key != "output"})
        )
        self.assertEqual(written, returned)
        self.assertEqual(report["output"], str(Path(args.output).resolve()))

        with (
            patch("worldmodels.baselines.tdmpc2_sweep.load_tdmpc2_agent") as loader,
            patch(
                "worldmodels.baselines.tdmpc2_sweep.evaluate_tdmpc2_ogbench"
            ) as evaluator,
        ):
            resumed = run_tdmpc2_sweep(args)
            loader.assert_not_called()
            evaluator.assert_not_called()
        self.assertEqual(resumed["summary"], report["summary"])

    def test_metaworld_defaults_to_official_action_timeout(self) -> None:
        for seed in (0, 1):
            save_checkpoint(self.root / f"reach-{seed}.pt", seed)
        (self.root / "map.json").write_text(
            json.dumps(
                {
                    f"metaworld:reach-v3:seed-{seed}": f"reach-{seed}.pt"
                    for seed in (0, 1)
                }
            ),
            encoding="utf-8",
        )
        args = sweep_args(self.root, benchmark="metaworld")
        args.max_steps = None
        observed_steps = []

        def evaluate(agent, tasks, **kwargs):
            observed_steps.append(kwargs["max_steps"])
            episode = EpisodeResult(
                success=False,
                steps=1,
                total_reward=0.0,
                planning_seconds=0.001,
                planning_calls=1,
                downshifts=0,
                mean_trusted_steps=0.0,
            )
            return {
                "baseline_id": "tdmpc2",
                "summary": summarize_episodes([episode] * args.episodes),
                "results": [
                    {
                        "task": tasks[0],
                        "cluster_id": tasks[0],
                        "episode": index,
                        "reset_seed": kwargs["seed"] + index,
                        **asdict(episode),
                    }
                    for index in kwargs["episode_indices"]
                ],
                "environment_steps_per_action": 2,
            }

        with (
            patch(
                "worldmodels.baselines.tdmpc2_sweep.load_tdmpc2_agent",
                return_value=(object(), {"checkpoint_provenance": {}}),
            ),
            patch(
                "worldmodels.baselines.tdmpc2_sweep.evaluate_tdmpc2_metaworld",
                side_effect=evaluate,
            ),
        ):
            report = run_tdmpc2_sweep(args)
        self.assertEqual(observed_steps, [100, 100])
        self.assertTrue(
            all(
                run["report"]["environment_steps_per_action"] == 2
                for run in report["runs"]
            )
        )
        self.assertFalse(
            report["summary"]["overall_pooled_episode_confidence_intervals"][
                "available"
            ]
        )


if __name__ == "__main__":
    unittest.main()
