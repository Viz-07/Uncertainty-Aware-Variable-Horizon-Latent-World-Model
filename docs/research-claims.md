# Research Claims and Evidence Matrix

This matrix separates implemented mechanisms from established findings. A claim becomes supported only when its required evidence has been inspected and reproduced from a tagged checkout.

| Claim | Required evidence | Current status |
|---|---|---|
| Variable horizons improve long-horizon latent prediction | Fixed-horizon 1/2/4/8/16 comparisons; direct-versus-iterated diagnostics; held-out trajectories | Pending; smoke direct jumps underperform iterated rollouts |
| Uncertainty predicts latent divergence | Calibration-split AUROC > 0.85; reliability bins; NLL; coverage | Below target in smoke run (~0.79) |
| Uncertainty tracks true prediction error | Calibration-split Pearson r > 0.7 with clustered confidence intervals | Below target in smoke run (~0.51) |
| Invalid actions are distinguishable from valid actions | Seeded random action corruptions, including horizon 1; AUROC and confidence intervals | Corruption protocol implemented and tested; real AUROC evidence pending |
| Latent features retain action-relevant information | Action predictability, counterfactual sensitivity, effective rank, random-pooler control | Pending Colab canary |
| One-step MPC exhibits horizon collapse | Closed-loop lookaheads 5/10/20/35/50; >75% at L=5 and <35% at L>=20 | Pending |
| Adaptive horizon improves planning | Equal-wall-clock/equal-FLOP comparisons against fixed and one-step MPC | Pending |
| Manifold drift improves reliability | Dual versus aleatoric-only uncertainty and planner ablations | Pending |
| Inverse dynamics improves prediction/planning | Separately trained checkpoints with and without the auxiliary loss | Checkpoint isolation implemented and tested; real ablation evidence pending |
| Variable-step jumps outperform iteration at k=16 | Held-out direct cosine at least 0.15 above 16 iterated one-step rollouts | Below target in smoke run |
| Results reproduce across tasks and seeds | Five seeds, all OGBench manipulation/navigation tasks, Meta-World 13 train/3 held-out tasks, mean/std and confidence intervals | Pending |
| Method is computationally worthwhile | Success versus latency, wall time, forward passes, and GPU FLOPs | Infrastructure implemented; real measurements pending |
| Method compares with strong alternatives | TD-MPC2 and exact MuJoCo oracle-simulator CEM upper bound | Exact simulator CEM, full state restoration, simulator-step accounting, and real OGBench/Meta-World smoke checks implemented; pinned TD-MPC2 state-only loader, provenance, raw reset/goal audit, clustered intervals, CPU/fake-agent tests, and resumable exact task/seed checkpoint-map sweeps implemented. One official `mw-reach-1` CUDA `reach-v3` episode is an engineering smoke check only; leakage-free OGBench checkpoints, version-matched Meta-World evidence, compute-matched profiles, and scientific comparisons remain pending |
| Visual robustness transfers under simulated domain shift | Franka tabletop domain randomization and held-out distractors/lighting/camera shifts | Pending |
| Release is reproducible | Clean tagged checkout, dependency record, command manifest, checksums, and regenerated summaries | Pending |

## Protocol baseline

- Prediction uses standard beta-weighted Gaussian NLL with beta = 0.5, variance warmup, and bounded log variance.
- The deterministic ablation uses MSE with zero model uncertainty; the multi-head ensemble combines member means and aleatoric/epistemic variance and trains every member with beta-NLL.
- Fixed-horizon controls cover k in {1, 2, 4, 8, 16}; the no-downshift control bypasses refinement instead of rerunning an identical schedule. Horizon-collapse curves require a train-split, matching-seed checkpoint trained only at k=1 and record that protocol in the report.
- `adaptive_no_downshift` retains cumulative-uncertainty trusted-prefix truncation and uncertainty scoring on the coarse schedule but disables the fine schedule. `adaptive_no_refinement` removes trusted-prefix truncation and the second schedule while retaining the uncertainty penalty on the full coarse rollout.
- Global stop thresholds apply only to threshold-enabled presets; deterministic, no-uncertainty, no-refinement, fixed-horizon, and one-step controls cannot be silently re-enabled by a CLI threshold.
- Version-2 caches store deterministic trajectory IDs, train/calibration/test labels, cluster IDs, and compact cloned tensor storage. OGBench uses per-trajectory cluster IDs; resume rejects environment-wide identities and mismatched cluster-policy metadata.
- Thresholds are fitted on calibration only; test diagnostics and planning use fixed thresholds.
- Calibration reports include Gaussian NLL, reliability bins, ECE, interval coverage, and whole-cluster bootstrap confidence intervals.
- Per-evaluation intervals resample complete task clusters (`task-{task_id}` for OGBench, task name for Meta-World). Sweeps add seed-cluster intervals for aggregate metrics and pooled-across-seed task-cluster intervals for episode metrics. Ratio metrics are recomputed from resampled rows; fewer than two clusters yields an explicitly unavailable interval.
- Multi-seed model ablations require separately trained per-seed checkpoints; sweeps record checkpoint/config/split identities and can attach matching validation evidence.
- Paired sweeps calibrate predictor-only FLOPs, allocate CEM populations under a declared worst-case schedule budget, verify initial/goal latent fingerprints, and reject achieved per-plan FLOP mismatches. Optional deadline-based wall matching applies one soft per-plan deadline across coarse and fine schedules and audits per-plan latency traces, budget overruns, and paired latency differences. At least one CEM iteration is mandatory, so indivisible-iteration overruns remain possible and are rejected beyond the declared tolerance. Wall-clock matching remains explicitly unclaimed when no wall budget is supplied, and real benchmark measurements remain pending.
- Action-supervised pooler fitting and representation probes use training trajectories only; separate train and official-validation caches are supported without split overlap.
- TD-MPC2 remains a separate external baseline with pinned official source and weights-only checkpoint import. Its current raw-state single-task path reports total agent-act FLOPs, not predictor FLOPs, and explicitly rejects paired adaptive-planner claims until cross-representation reset/goal auditing and matched compute profiles exist. Official Meta-World execution uses two environment steps per agent action. Hosted Meta-World checkpoints use the pinned upstream's V2 goal-observable environments, while repository evaluation uses Gymnasium V3; reports mark this as an unverified version match and keep the real CUDA reach smoke check engineering-only. Resumable baseline sweeps require exact task/seed map keys and distinct checkpoint files per task and seed; resume revalidates signatures, checkpoint identities, protocols, and engineering-only evidence status.
- The Colab canary pre-registers action-sensitivity and non-collapse gates, compares random and action-supervised poolers, and keeps calibration/direct-jump diagnostics separate from final research gates.

These are implementation and protocol properties, not scientific findings. The historical smoke numbers above predate the corrected protocol and must not be reused as benchmark evidence.

## Reporting rules

- Fit preprocessing, poolers, manifold indexes, and uncertainty thresholds on training/calibration data only.
- Keep official validation and Meta-World held-out tasks out of model selection.
- Report negative and below-gate results without substitution.
- Do not describe synthetic tests, partial caches, or one-trajectory pilots as benchmark evidence.
