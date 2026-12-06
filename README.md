# Uncertainty-Aware Variable-Horizon Latent World Model

Research code for chunk-conditioned variable-step latent prediction, heteroscedastic uncertainty, manifold drift, and uncertainty-triggered adaptive CEM planning.

## Evidence status

**This release is smoke-only, not a validated scientific result.** The real predictor currently available was trained on one OGBench trajectory. Its shuffled-action detection is approximately chance, uncertainty/error correlation is below the predefined target, and no complete closed-loop benchmark matrix has been run. See [the research claims and evidence matrix](docs/research-claims.md).

Software tests verify implementation behavior; they do not establish the research claims.

Variable-step latent prediction is already published (VLWM, arXiv:2606.21775) and hierarchical latent subgoals are already published (HWM, arXiv:2604.03208). The claimable contribution here is the uncertainty-aware adaptive-horizon layer on top of them; the verified citations and reviewer risks are recorded in [related work and positioning](docs/related-work.md).

## Installation

Python 3.11 or newer is required.

```bash
python -m pip install -e ".[dev]"
```

For benchmark and V-JEPA support:

```bash
python -m pip install -e ".[benchmarks,vjepa]"
```

V-JEPA weights, OGBench/Meta-World data, latent caches, and trained checkpoints are not stored in Git. Download or generate them separately and keep them in ignored artifact directories.

## Reproduce the synthetic smoke pipeline

```bash
python -m worldmodels smoke --device cpu --output outputs/smoke.json
python -m unittest discover -s tests
python -m ruff check src tests
python -m build
```

The smoke pipeline uses synthetic latents and a synthetic closed-loop environment. It is an engineering check only.

## Benchmark workflow

The CLI exposes dataset preparation, latent-cache extraction, training, validation, horizon-collapse evaluation, and resumable multi-seed sweeps.

```bash
python -m worldmodels --help
python -m worldmodels prepare-ogbench --help
python -m worldmodels cache-ogbench --help
python -m worldmodels train-pooler --help
python -m worldmodels representation-diagnostics --help
python -m worldmodels train --help
python -m worldmodels validate --help
python -m worldmodels eval-ogbench-curve --help
python -m worldmodels sweep --help
```

Use the `ogbench`, `metaworld`, or `benchmarks` optional dependency group for the corresponding environment. Long extraction jobs should run one at a time with conservative batch sizes and `--resume`. Horizon-collapse curves reject checkpoints whose metadata does not certify train-split, matching-seed, k=1-only training.

With `--use-memmap-dataset`, cache extraction reads prepared arrays directly and does not construct a simulator, so it can run on hosts where navigation environment construction is unavailable. Closed-loop evaluation still requires a supported benchmark runtime.

### Leakage-free training and calibration

OGBench training trajectories are assigned deterministically to train/calibration splits; official validation trajectories remain test-only. Meta-World fitting is restricted to the 13 training tasks. Production caches should use shard size 64.

Each OGBench trajectory is its own cluster (`cluster_id == trajectory_id`) so bootstrap intervals preserve within-trajectory dependence. Resuming a cache rejects environment-wide cluster IDs and extraction metadata that conflicts with this policy.

```bash
python -m worldmodels train --cache outputs/cache --split train \
  --horizons 1 2 4 8 16 --seed 0 --output checkpoints/dual-0.pt
python -m worldmodels validate --checkpoint checkpoints/dual-0.pt \
  --cache outputs/cache --reference-cache outputs/cache --split calibration \
  --output outputs/calibration-0.json
python -m worldmodels validate --checkpoint checkpoints/dual-0.pt \
  --cache outputs/cache --reference-cache outputs/cache --split test \
  --stop-threshold 0.5 --compare-iterated --output outputs/test-0.json
```

`tau_stop` is fitted only with `--split calibration`. Test and closed-loop evaluation of threshold-enabled presets require an explicit finite, nonnegative `--stop-threshold`; reports record whether it was fitted or fixed. Presets that explicitly disable thresholding (`adaptive_deterministic`, `adaptive_no_uncertainty`, `adaptive_no_refinement`, fixed-jump, and one-step MPC) ignore the global threshold so it cannot silently re-enable the ablated mechanism. Train separate objective ablations instead of reusing the dual checkpoint, for example:

```bash
python -m worldmodels train --cache outputs/cache --split train \
  --horizons 1 2 4 8 16 --inverse-dynamics-weight 0 \
  --seed 0 --output checkpoints/no-inverse-0.pt
python -m worldmodels train --cache outputs/cache --split train \
  --horizons 1 2 4 8 16 --deterministic \
  --seed 0 --output checkpoints/deterministic-0.pt
python -m worldmodels train --cache outputs/cache --split train \
  --horizons 1 2 4 8 16 --ensemble-size 3 \
  --seed 0 --output checkpoints/ensemble-0.pt
```

### Research run sequencing

The training/evaluation commands already exist in this repository; research does **not** wait for every infrastructure task. Execution is represented by tasks #28 (real caches), #29 (training/calibration), and #32 (benchmarks/baselines/ablations). They start when their prerequisites are available: verified data, GPU access, trained checkpoints, calibration, and the required compute-comparison protocol. Remaining infrastructure and release tasks can proceed in parallel.

### VS Code + Google Colab

The official **Google Colab** extension can run this repository's notebooks on Colab GPUs directly from VS Code. It uses the Google account's existing Colab compute entitlement; it does not create a separate pool of runtime hours. The extension is installed in this workspace's VS Code profile, and `.vscode/extensions.json` recommends it along with Jupyter and Python.

1. Open `notebooks/colab_canary.ipynb`, or run the VS Code task **Open Colab canary notebook**.
2. Click **Select Kernel** → **Colab** → **New Colab Server**, choose a T4 high-RAM runtime, and complete Google sign-in in the browser.
3. Run the configuration cell and authorize the Google Drive mount. No credential should be entered in the notebook or shell.
4. The notebook clones the tagged checkout into Drive, installs `[benchmarks,vjepa]`, verifies CUDA, and runs the existing CLI commands. OGBench preparation downloads official data when it is absent.
5. Optional: `.vscode/settings.json` enables **Colab: Open Terminal** and the experimental **Colab: Mount Server To Workspace...** command. Server mounting exposes the runtime filesystem inside VS Code; it does not make local edits automatically execute on the remote runtime.

Drive layout:

```text
/content/drive/MyDrive/worldmodels-canary/
├── weights/vjepa2_1_vitb_dist_vitG_384.pt
├── data/ogbench/
├── data/ogbench-mmap/
└── repo/
    ├── .git/
    └── outputs/canary/v0.1.0-canary-7/
```

Artifacts are isolated by `PROJECT_REF`, so changing the tag or commit cannot silently reuse an earlier canary's checkpoints or reports. Resume the same ref to reuse completed stages. Colab runtimes are not persistent multi-day workers; reconnect to the same Drive checkout after a disconnect. The full extraction and five-seed research program should move to the approved persistent Ubuntu GPU VM after the canary passes.

If the repository is private, upload a source archive of the tagged checkout to Drive and set `PROJECT_ARCHIVE` and `WORLDMODELS_REPO` to a new path. Do not put GitHub or Google tokens in URLs, notebooks, source files, or shell history.

### Representation canary

The Colab workflow in `notebooks/colab_canary.ipynb` compares a seeded random pooler with an action-supervised pooler on a deterministic, trajectory-complete cube-single subset. Pooler fitting and representation probes use training trajectories only; official validation trajectories remain test-only. The notebook writes resumable checkpoints, cache manifests, logs, and JSON diagnostics to Drive, and evaluates pre-registered scaling gates without claiming benchmark results.

The pooler objective is composite rather than inverse-dynamics only: adjacent-pair inverse prediction, latent-delta inverse prediction, normalized forward-delta prediction, and VICReg-style variance/covariance rank regularization (canary weights `0.25 / 1.0 / 0.5 / 4.0 / 8.0`). The predictor additionally receives an action-contrast term (`--action-contrast-weight`, `--action-contrast-margin`) that pushes the per-sample predictive log-variance of an action-corrupted chunk at least a margin above the clean chunk, using the same corruption protocol as the diagnostic gate, and canary predictors are ensembles so epistemic variance contributes. Canary v5 failed the counterfactual-sensitivity, effective-rank, and shuffled-action-AUROC gates; the v6 contrast term was an NLL difference against a detached reference and CPU pre-flight proved it inert, so v7 replaces it and retunes both stages (evidence in `docs/research-claims.md`). No canary authorizes production extraction until its returned Drive artifacts clear the gates.

The equivalent commands are:

```bash
python -m worldmodels train-pooler --env visual-cube-single-play-v0 \
  --dataset-dir outputs/ogbench-mmap --encoder-checkpoint weights/vjepa2.pt \
  --random-output checkpoints/random-pooler.pt \
  --output checkpoints/action-supervised-pooler.pt \
  --report outputs/train-pooler.json --max-trajectories 32 --seed 0 --device cuda \
  --inverse-pair-weight 0.25 --inverse-delta-weight 1.0 --forward-weight 0.5 \
  --pooler-variance-weight 4.0 --pooler-covariance-weight 8.0
python -m worldmodels train --cache outputs/train-cache --split train \
  --horizons 1 2 4 8 16 --model-dim 256 --ensemble-size 3 \
  --action-contrast-weight 1.0 --action-contrast-margin 1.0 \
  --seed 0 --device cuda --output outputs/action-supervised/predictor.pt
python -m worldmodels representation-diagnostics \
  --train-cache outputs/train-cache --cache outputs/validation-cache --split test \
  --output outputs/representation-test.json --device cuda --seed 0
```

Use `--train-cache` whenever fitting data and official validation data live in separate caches. Diagnostics report adjacent-frame cosine, latent variance/effective rank, action predictability with a shuffled-action control, counterfactual dynamics sensitivity, and next-state ranking. Real canary evidence remains pending until the returned Drive artifacts are inspected.

### Checkpoint-isolated sweeps

Multi-seed sweeps require a JSON map with an exact `preset:seed` key for every run. Planner-only variants may point to the same checkpoint as `adaptive_dual` for that seed; model-objective variants must use separately trained checkpoints. The sweep validates training seed, split, and objective weights and records SHA-256 identities.

```json
{
  "adaptive_dual:0": "checkpoints/dual-0.pt",
  "adaptive_no_inverse:0": "checkpoints/no-inverse-0.pt",
  "adaptive_no_uncertainty:0": "checkpoints/dual-0.pt"
}
```

```bash
python -m worldmodels sweep --benchmark ogbench \
  --env visual-cube-single-play-v0 --task-ids 0 \
  --checkpoint checkpoints/dual-0.pt \
  --checkpoint-map outputs/checkpoint-map.json \
  --validation-report-map outputs/validation-report-map.json \
  --presets adaptive_dual adaptive_no_inverse adaptive_no_uncertainty \
  --seeds 0 --stop-threshold 0.5 --output outputs/sweep.json
```

The optional validation-report map uses the same `preset:seed` keys. Attached reports must match the checkpoint SHA-256 and preserve calibration, direct-versus-iterated, and clustered confidence-interval evidence inside the sweep JSON. `adaptive_no_downshift` keeps trusted-prefix truncation and uncertainty scoring but disables the second schedule; `adaptive_no_refinement` scores the full coarse rollout with the uncertainty penalty and no trusted-prefix truncation or second schedule.

Evaluation reports include percentile bootstrap confidence intervals over task clusters (`task-{task_id}` for OGBench and task names for Meta-World). Sweeps additionally report seed-cluster intervals for each aggregate metric and task-cluster intervals computed from episodes pooled across seeds. Ratio metrics such as FLOPs per step are recomputed from resampled episode rows rather than averaging per-episode ratios. Fewer than two clusters is reported as unavailable rather than fabricating an interval; `--bootstrap-resamples` and `--bootstrap-confidence` control the resampling.

For compute-matched comparisons, add `--paired --flop-budget-per-plan N --flop-tolerance 0.1`. This calibrates each checkpoint's predictor FLOPs, allocates CEM candidates and iterations under the worst-case coarse-plus-fine schedule, fingerprints paired initial/goal latents, and fails if achieved per-plan predictor FLOPs exceed the budget or differ beyond the tolerance. Add `--wall-budget-per-plan S --wall-tolerance 0.1` to apply the same soft deadline to each planning call and audit paired per-plan latencies; the coarse and fine schedules share one deadline, at least one CEM iteration always runs, and refinement is skipped when the coarse pass exhausts it. Because deadlines are checked between iterations, an indivisible iteration or the first mandatory iteration may exceed the requested budget and is rejected when it exceeds the tolerance. Standalone `eval-ogbench`, `eval-ogbench-curve`, and `eval-metaworld` also accept `--wall-budget-per-plan`. Reports retain per-plan FLOP and latency traces plus deadline-limited counts; without a wall budget, wall-clock matching remains explicitly unclaimed.

### Held-out Meta-World goal artifacts

Meta-World fitting remains restricted to the 13 training tasks. The three held-out tasks contribute evaluation goals only, so `goals-metaworld` encodes their successful terminal frames into the same version-2 artifact without creating or appending a training latent cache. The command requires `--allow-evaluation-tasks`, refuses unknown tasks, rejects outputs nested in the raw-data directory, and preserves atomic non-overwriting behavior.


```bash
python -m worldmodels goals-metaworld \
  --raw-dir data/metaworld-custom16 --output outputs/goals-heldout3.pt \
  --tasks window-open-v3 handle-pull-v3 push-v3 \
  --encoder-checkpoint weights/vjepa2.pt --pooler-checkpoint checkpoints/pooler.pt \
  --allow-evaluation-tasks --device cuda --seed 0
```

The resulting artifact can be passed to `eval-metaworld --goal-latents` or `sweep --goal-latents`. Its embedded metadata records the train/held-out task split and encoder/pooler identities, while the evaluation path still re-encodes and verifies each raw goal observation before a scientific identity audit can pass.

### TD-MPC2 strong baseline

TD-MPC2 is registered as a separate external strong baseline, not an adaptive-planner preset or ablation. The adapter pins official source revision `332f19e4aba4bffe2dc736f45ea7f7bdc585903a`, imports model weights with `torch.load(..., weights_only=True)`, records checkpoint/config SHA-256 and source-revision provenance, and loads the pinned upstream agent through its dictionary API without invoking upstream unsafe deserialization.

```bash
python -m worldmodels import-tdmpc2-checkpoint \
  --source-checkpoint third_party/tdmpc2.pt --source-config third_party/tdmpc2.json \
  --output checkpoints/tdmpc2-baseline.pt --report outputs/tdmpc2-import.json
python -m worldmodels eval-tdmpc2-ogbench --help
python -m worldmodels eval-tdmpc2-metaworld --help
```

The state-only execution path requires CUDA because the official agent constructs optimizers with `capturable=True`. OGBench uses raw state observations with reset-info goals concatenated along dimension 0. Meta-World V3 uses the full goal-observable state vector and reproduces the official two underlying environment steps per agent action; its CLI timeout defaults to 100 actions. Reports include raw reset/goal SHA-256 identities, privileged OGBench reset/goal identities, episode and task-cluster intervals, and optional total `agent.act()` FLOPs labeled separately from JumpPredictor FLOPs. FLOP reports identify the backend (`torch_profiler_with_flops` on current PyTorch, with a legacy `FlopCounterMode` fallback), and runtime provenance records Python, PyTorch, OmegaConf, and TensorDict versions.

This integration is engineering smoke coverage only. A real CUDA smoke run loaded the official hosted `mw-reach-1` weights into the pinned agent and completed `reach-v3` successfully in 13 actions on a 4 GB GTX 1650; this is not a benchmark result. Official hosted Meta-World checkpoints were trained with V2 goal-observable environments, while this adapter evaluates Gymnasium V3, so reports mark the version match as unverified. The official hosting inspected here does not provide OGBench checkpoints, and leakage-free OGBench training remains required. The path currently accepts one task per single-task checkpoint and is explicitly ineligible for the paired adaptive-planner FLOP audit.

Cross-representation identity auditing is now available through `audit-tdmpc2-comparison`. It requires identical benchmark, seed, task, episode, and reset-seed sets, then checks privileged OGBench initial/goal identities or Meta-World privileged simulator initial/goal identities with verified learned-goal provenance. Environment names and SHA-256 identities must be present and canonical, declared episode counts must match the complete contiguous global task schedule, and sweep wrapper seeds must agree with nested report seeds. Meta-World goal provenance is verified only when the planned latent is encoded from the audited raw goal observation and its cached `goal_positions` are applied to the simulator before reset identity hashing and observation encoding; `cache-metaworld` writes a version-2 artifact containing task-mapped latents, raw goal observations, and goal positions. Meta-World resets initialize the selected task once, disable random task reselection, unfreeze construction-time reset vectors, and sample the official reset space under the episode's global NumPy seed; the complete rollout remains inside that RNG scope and the prior NumPy state is restored afterward. Both learned and TD-MPC2 evaluations use this deterministic reset protocol and accept the same shared version-2 goal artifact through `eval-metaworld --goal-latents`, `sweep --goal-latents`, `eval-tdmpc2-metaworld --goal-artifact`, and `sweep-tdmpc2 --goal-artifact`. Legacy version-1 or latent-only Meta-World files remain usable for engineering runs but cannot pass the scientific identity audit. Meta-World initial identity hashes the full-precision observation plus exposed simulator `qpos` and `qvel`; `eval-metaworld` and `sweep` accept `--environment-version-match verified` only for checkpoint compatibility explicitly confirmed by the operator, while the default remains `unverified_metaworld_v3` and sweep resume signatures include the status. The flag never substitutes for exact goal-observation re-encoding. OGBench evaluations seed NumPy's global RNG for each whole episode and restore the prior state afterward because AntMaze/HumanoidMaze reset noise and teleport dynamics use it outside Gymnasium's seeded RNG; goal latents are re-encoded for every reset rather than cached by task. A passing audit proves reset/goal pairing only and still sets `scientific_comparison_eligible = false` until unified end-to-end compute profiles and matched-budget checks exist. The command parses and hashes one byte snapshot per input and refuses an output path that aliases either input.

```bash
python -m worldmodels audit-tdmpc2-comparison \
  --learned-report outputs/learned-sweep.json --learned-sweep-key adaptive_dual:0 \
  --baseline-report outputs/tdmpc2-sweep.json --baseline-sweep-key seed-0 \
  --output outputs/tdmpc2-identity-audit.json
```

Use `sweep-tdmpc2` for resumable task/seed runs. Map keys are exact: `ogbench:<env>:task-<id>:seed-<seed>` or `metaworld:<task>:seed-<seed>`. Relative checkpoint paths resolve against the map file. For multi-task sweeps, each run records the same global task-cycle episode indices and reset seeds as the learned evaluator; select all baseline tasks for one seed with `--baseline-sweep-key seed-N`. The audit rejects duplicate run keys and duplicate task/episode/reset identities instead of silently collapsing them. Sweep reports use format version 2; legacy version-1 reports with local task episode indices must be regenerated before resume or comparison.

```json
{
  "ogbench:visual-cube-single-play-v0:task-1:seed-0": "checkpoints/cube-task1-seed0.pt",
  "ogbench:visual-cube-single-play-v0:task-1:seed-1": "checkpoints/cube-task1-seed1.pt"
}
```

```bash
python -m worldmodels sweep-tdmpc2 --benchmark ogbench \
  --env visual-cube-single-play-v0 --task-ids 1 --seeds 0 1 \
  --checkpoint-map outputs/tdmpc2-map.json --upstream-root third_party/tdmpc2 \
  --output outputs/tdmpc2-sweep.json
python -m worldmodels sweep-tdmpc2 --benchmark ogbench \
  --env visual-cube-single-play-v0 --task-ids 1 --seeds 0 1 \
  --checkpoint-map outputs/tdmpc2-map.json --upstream-root third_party/tdmpc2 \
  --resume --output outputs/tdmpc2-sweep.json
```

The sweep rejects missing/unknown keys, checkpoint reuse across tasks or seeds, source-revision mismatches, and a declared training seed that differs from its evaluation seed. Every completed run is persisted atomically with checkpoint SHA-256, protocol, runtime provenance, and raw reset/goal identities. Resume requires an identical signature and revalidates persisted evidence instead of trusting a green status. Summaries report per-task seed mean/std and seed-cluster intervals plus pooled task-cluster episode intervals; fewer than two task clusters yields an explicitly unavailable interval. Meta-World defaults to 100 agent actions and retains two environment steps per action.

### Exact simulator upper bound

Select `--preset simulator_oracle` in standalone OGBench or Meta-World evaluation to run CEM against the true environment reward. Each candidate is rolled out with the actual MuJoCo simulator after restoring a checkpoint containing the full `MjData`, wrapper Python state, and RNG state; the same checkpoint is restored after the candidate and after planning finishes. Candidate scoring does not use the learned predictor or encoder. The default privileged horizon is 8 with 2 executed actions, and `--candidates`, `--iterations`, `--elites`, `--execute-steps`, and `--wall-budget-per-plan` remain configurable.

Oracle reports identify `planner_kind = exact_simulator_cem` and include candidate counts, per-plan simulator-step traces, deadline-limited counts, and the same task-cluster intervals as learned CEM. Simulator steps are reported separately from predictor FLOPs: the oracle is an upper-bound baseline, not a predictor-FLOP-matched ablation, so it should not be included in a `--paired` FLOP audit. Real upper-bound benchmark results remain pending.

### Latent and uncertainty figure exports

Export shared-coordinate PCA/t-SNE comparisons and uncertainty heatmaps directly from a checkpoint and version-2 latent cache. The command validates checkpoint/cache dimensions, uses a seeded shuffled cache prefix for bounded memory, records the resolved device, and verifies checkpoint/cache identities before and after collection so source changes abort the export. Supply `--reference-cache` to fit manifold drift on training data. Without drift, single-head uncertainty is aleatoric-only, ensemble uncertainty includes aleatoric and epistemic components, and deterministic models report zero uncertainty. Ensemble components are proportionally reconciled to the model's clamped total predictive variance so their sum remains consistent with the planner's uncertainty.

```bash
python -m pip install -e '.[figures]'
python -m worldmodels export-figures \
  --checkpoint checkpoints/dual-0.pt \
  --cache outputs/ogbench-cube-test \
  --reference-cache outputs/ogbench-cube-train \
  --split test --output-dir outputs/figures/dual-0 \
  --methods pca tsne heatmap --max-points 2000 --seed 0 --perplexity 30 \
  --require-tsne
```

PCA uses NumPy SVD with deterministic component-sign normalization. SVG rendering requires no plotting package. t-SNE uses scikit-learn with shared-PCA initialization and a fixed seed; if scikit-learn is unavailable, the export records `unavailable_dependency` and omits t-SNE unless `--require-tsne` makes that a hard failure. Perplexity is reduced explicitly when the combined source/target/prediction sample count is too small.

A previously exported `figure-data.npz` can be rendered without rerunning the model:

```bash
python -m worldmodels export-figures \
  --input outputs/figures/dual-0/figure-data.npz \
  --output-dir outputs/figures/dual-0-rerender \
  --methods pca heatmap
```

Required NPZ arrays are `z_t` and `target`, each shaped `[samples, tokens, dim]` or `[samples, dim]`. Optional aligned arrays are `prediction`, `uncertainty`, `aleatoric`, `epistemic`, `manifold_drift`, `error`, `cosine`, `horizon`, `regime`, `cluster_id`, `trajectory_id`, and original `sample_index` labels; per-sample numeric arrays use `[samples]`, and labels must be non-object string arrays. Unknown, malformed, mismatched, object, non-finite, empty-token, duplicate-index, and overflowing-index arrays are rejected. Outputs include `pca-comparison.svg`, `tsne-comparison.svg` when available, per-group CSV point data, `uncertainty-by-horizon.svg/.csv`, `uncertainty-error.svg/.csv`, the plotted `figure-data.npz`, `figure-summary.json`, and `SHA256SUMS`. The output directory must be empty or absent and cannot be inside a source cache. Rerendered NPZ metadata is retained as untrusted `input_provenance`; it cannot promote the generated figures beyond `unverified` or establish scientific eligibility.

### Research release evidence compiler

Compile inspected JSON reports into deterministic ablation tables, a failure ledger, a manuscript scaffold, command provenance, and SHA-256 checksums. The output directory must be empty or absent; the compiler never overwrites existing evidence.

```json
{
  "schema_version": 1,
  "title": "Research evidence release",
  "inputs": [
    {
      "label": "ogbench-five-seeds",
      "path": "outputs/ogbench-sweep.json",
      "role": "sweep",
      "evidence_status": "unverified"
    }
  ],
  "commands": [
    {
      "argv": ["python", "-m", "worldmodels", "sweep", "--help"],
      "cwd": ".",
      "description": "Replace with the exact executed command"
    }
  ]
}
```

```bash
python -m worldmodels release-report \
  --manifest outputs/release-manifest.json \
  --output-dir outputs/research-release
python -m worldmodels verify-release --release-dir outputs/research-release
```

Input paths are relative to the manifest unless absolute. Roles are `sweep`, `evaluation`, `audit`, `diagnostic`, or `other`. Allowed evidence labels are `research_complete`, `comparison_eligible_not_research_complete`, `smoke_only`, `smoke_only_canary`, and `unverified`; unknown scientific statuses remain `unverified`. The compiler does not infer research completion from filenames, successful exits, or checksums. Verification establishes bundle integrity only, not scientific eligibility.

## Repository layout

- `src/worldmodels/model.py`: variable-step predictor and losses.
- `src/worldmodels/planner.py`: adaptive coarse-to-fine CEM.
- `src/worldmodels/oracle.py`: exact simulator-state CEM upper bound.
- `src/worldmodels/baselines/`: pinned TD-MPC2 external baseline adapter.
- `src/worldmodels/vjepa.py`: frozen V-JEPA 2.1 encoder integration.
- `src/worldmodels/benchmarks/`: OGBench and Meta-World adapters.
- `src/worldmodels/diagnostics.py`: direct/iterated and uncertainty-regime evaluation.
- `src/worldmodels/release.py`: deterministic evidence compiler and integrity verifier.
- `src/worldmodels/figures.py`: deterministic latent projections, uncertainty heatmaps, and figure-data exports.
- `src/worldmodels/cache.py`: sharded latent-cache I/O.
- `tests/`: unit and integration tests.

### External inputs required from the user

- **For the canary:** a Google account with access to a T4 high-RAM Colab runtime, browser sign-in approval for the official VS Code extension, and Google Drive authorization. Runtime availability and charges follow the account's Colab plan.
- **Drive contents:** the official V-JEPA 2.1 ViT-B/384 checkpoint at `/content/drive/MyDrive/worldmodels-canary/weights/vjepa2_1_vitb_dist_vitG_384.pt`, plus at least 25 GB free for the canary data, memmaps, and outputs. The notebook can download official OGBench data itself.
- **Only if GitHub is private:** a source archive of the tagged checkout uploaded to Drive. Never share a token or password.
- **After canary approval:** approval and budget for the persistent Ubuntu GPU VM specified in the research plan (NVIDIA L4 24 GB preferred, T4 acceptable, 8 vCPU, 32–64 GB RAM, 500 GB NVMe), plus object storage if its disk is insufficient.

No paid proprietary API is required. Physical Franka hardware is needed only if real-world transfer is later claimed.

## Artifact and publication policy

Never commit raw datasets, model weights, latent caches, credentials, or environment files. Small, inspected machine-generated summaries may be published under `reports/`. Release tags must distinguish smoke, protocol, data, and completed-result milestones.
