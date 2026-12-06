# Positioning against nearest prior work

Every citation below was verified against the arXiv abstract page on 2026-12-06. Dates and
numbers are quoted from the abstracts, not from secondary summaries.

| Prior work | Verified identifier | What it already does | What it does not do |
| --- | --- | --- | --- |
| VLWM — *Beyond the Next Step: Variable-Length Latent World Models for Long-Horizon Planning* (Du, Zhang, Wang, Wang; 19 Jun 2026) | arXiv:2606.21775 | One predictor trained at variable action-sequence lengths, curriculum over horizons, planning with temporally extended jumps; ~13% average gain over LeWM | No predictive uncertainty, no data-dependent horizon selection, fixed maximum horizon, no frozen video backbone with spatially coherent tokens |
| HWM — *Hierarchical Planning with Latent World Models* (Zhang, Terver, Zholus, …, LeCun, Ballas; v1 3 Apr 2026, v3 12 Oct 2026, CoRL 2026) | arXiv:2604.03208 | Multiple temporal scales in one shared latent space, long-horizon predictions used as subgoals for the short-horizon model by latent matching, learned macro-action encoder for action chunks; 70% vs 0% on real Franka pick-and-place | Strides are fixed by architecture, not chosen online; no uncertainty-triggered scale switching; subgoals come from the long-horizon model rather than from a collapse-aware schedule |
| *The Planning Limits of Latent World Models* (Alrasheed, Azam, Akhtar; 30 Sep 2026) | arXiv:2609.39235 | Diagnoses the plannable range: with five-step rollouts, action ranking is reliable only 5–10 control steps ahead while goals are 16–53 steps away; an 81× larger predictor and longer-rollout training do not extend it; V-JEPA 2.1 is the most consistent of five frozen backbones; success falls 92%→41% even with the real simulator; nearby expert subgoals lift success 30%→76% | Names autonomous subgoal/horizon generation as the open problem; provides no mechanism for generating it |
| *The Objective Is the Bottleneck* (Singh; 13 Aug 2026) | arXiv:2608.12959 | Shows squared latent distance tracks true distance at r=0.426 and saturates, so CEM minimises a proxy that non-monotonically encodes goal distance; changing only the objective lifts offset-100 success 26.0%→98.0% | Fixes the planner objective, not the world model; no adaptive horizon and no uncertainty signal |
| RC-aux — *Predictive but Not Plannable* (Li, Li, Maeda, Ogawa, Haseyama; 8 May 2026) | arXiv:2605.07278 | Adds multi-horizon open-loop prediction plus budget-conditioned reachability supervision and temporal hard negatives, and a reachability-aware planner | Reachability budget is supplied by the planner configuration, not inferred from model uncertainty at run time |
| V-JEPA 2.1 (Mur-Labadia, Muckley, Bar, Assran, Sinha, Rabbat; 15 Mar 2026) | arXiv:2603.14482 | Self-supervised video model with a dense predictive loss that yields spatially coherent dense features while keeping global scene understanding | Not a planner; no action-conditioned variable-step predictor or calibrated uncertainty attached to the backbone |
| *VJEPA: Variational JEPA as Probabilistic World Models* (Huang; 20 Jan 2026) | arXiv:2601.14354 | Argues deterministic JEPA regression masks probabilistic semantics and gives a variational formulation | Does not implement an uncertainty-triggered planning schedule |

## The claim we can defend

The contribution is the **uncertainty-aware adaptive-horizon layer on top of variable-step
prediction**, not variable-step prediction itself. Concretely:

1. **Uncertainty-triggered horizon truncation and downshift.** The coarse schedule
   `(8, 4, 2)` is truncated to its trusted prefix and downshifted to `(4, 2, 1)` when
   cumulative predictive uncertainty crosses `tau_stop`. Neither VLWM (fixed maximum
   horizon) nor HWM (architecturally fixed strides) selects the scale from a run-time
   signal.
2. **Dual uncertainty.** Heteroscedastic β-NLL variance plus nearest-neighbour cosine drift
   over a cached latent index, trained so the variance term is *action*-aware
   (`--action-contrast-weight`), which is the failure mode canary v5 exposed.
3. **Motivation is measured, not asserted.** The horizon-collapse numbers we reproduce come
   from arXiv:2609.39235, and that paper explicitly lists autonomous subgoal/horizon
   generation as unsolved.

## Honest risks a reviewer will raise

- **VLWM + V-JEPA 2.1 as a trivial baseline.** Answer: VLWM has no uncertainty and a fixed
  horizon, so it cannot truncate or downshift; it must still be run with the same backbone
  and budget in the ablation table, otherwise this objection stands.
- **ArXiv:2609.39235 shows the limit persists under *perfect* prediction.** That weakens any
  claim that better uncertainty alone fixes long-horizon planning. Our mechanism must
  therefore be evaluated as *scale selection that keeps subgoals inside the plannable range*
  (their 30%→76% subgoal result), not as "uncertainty cures compounding error".
- **Goal-distance metric pathology (arXiv:2608.12959, arXiv:2605.07278).** Our cost is still
  latent distance to a goal; if we do not report a reachability-aware or corrected objective
  as a control, a reviewer can attribute any gain to the proxy rather than to adaptive horizon.
- Novelty of variable-step latent prediction itself is **not** claimable; VLWM holds it.
