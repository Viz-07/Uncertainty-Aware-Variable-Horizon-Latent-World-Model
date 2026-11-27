# Uncertainty-Aware Variable-Horizon Latent World Model

Research code for chunk-conditioned variable-step latent prediction, heteroscedastic uncertainty, manifold drift, and uncertainty-triggered adaptive CEM planning.

## Evidence status

**This release is smoke-only, not a validated scientific result.** The real predictor currently available was trained on one OGBench trajectory. Its shuffled-action detection is approximately chance, uncertainty/error correlation is below the predefined target, and no complete closed-loop benchmark matrix has been run. See [the research claims and evidence matrix](docs/research-claims.md).

Software tests verify implementation behavior; they do not establish the research claims.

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
python -m worldmodels train --help
python -m worldmodels validate --help
python -m worldmodels eval-ogbench-curve --help
python -m worldmodels sweep --help
```

Use the `ogbench`, `metaworld`, or `benchmarks` optional dependency group for the corresponding environment. Long extraction jobs should run one at a time with conservative batch sizes and `--resume`.

## Repository layout

- `src/worldmodels/model.py`: variable-step predictor and losses.
- `src/worldmodels/planner.py`: adaptive coarse-to-fine CEM.
- `src/worldmodels/vjepa.py`: frozen V-JEPA 2.1 encoder integration.
- `src/worldmodels/benchmarks/`: OGBench and Meta-World adapters.
- `src/worldmodels/diagnostics.py`: direct/iterated and uncertainty-regime evaluation.
- `src/worldmodels/cache.py`: sharded latent-cache I/O.
- `tests/`: unit and integration tests.

## Artifact and publication policy

Never commit raw datasets, model weights, latent caches, credentials, or environment files. Small, inspected machine-generated summaries may be published under `reports/`. Release tags must distinguish smoke, protocol, data, and completed-result milestones.
