**Work In Progress**
---

# Factor Weaver

Master's thesis developing a reinforcement learning framework for portfolio management that integrates price, technical, fundamental, and behavioral (attention & sentiment) features across a dynamic equity universe of the top 50 S&P500 constituents. Uses an actor-critic architecture trained via PPO to output portfolio weights (no short-selling) maximizing risk-adjusted returns (Sharpe) under transaction costs, evaluated against benchmarks like equal-weight and mean-variance.

```mermaid
flowchart LR
  sources["sources<br/>LSEG · Yahoo · MarketPsych"] --> data["data pipeline<br/>fetch → build"]
  data --> panel[("panel + prices<br/>dynamic top-50 universe")]
  panel --> models["models<br/>RL policy + benchmarks"]
  panel --> engine
  models --> engine["shared daily<br/>engine"]
  engine --> results["metrics · equity curves<br/>MLflow · report"]
```

## Status

- Implemented: data pipeline through the technical, fundamental, and behavioral feature builds (LSEG universe/prices/fundamentals, Yahoo index/yield series, MarketPsych); config, CLI and workflows (`data`, `report`); tests.
- Implemented: `align` and `clean` panel builds.
- Implemented: shared engine, walk-forward folds, the basic benchmarks (1/N, mean-variance, S&P500 reference), and the `train`, `eval` and `report` workflows.
- Placeholders with final interfaces: `gbrt` (gradient-boosted regression trees), `blb` (Black-Litterman-Bayes), `rl`.

## Tech stack

- Implemented: Python, pandas, pyarrow, lseg-data, yfinance, scikit-learn, PyPortfolioOpt, MLflow, YAML configs, ruff + pyright, pytest.
- Planned: PyTorch, Gymnasium, hand-rolled PPO, cross-stock transformer, Dirichlet policy head.

## Usage

```sh
uv sync                                    # create/update .venv from uv.lock
uv run factor-weaver data                  # run all steps (fetch then build)
uv run factor-weaver data fetch [steps]    # raw data acquisition only (cached)
uv run factor-weaver data build [steps]    # derived datasets only
uv run factor-weaver data --list           # step/output status
uv run factor-weaver data fetch --refresh  # refetch cached raw data
uv run factor-weaver train [models ...]    # fit models on each walk-forward fold (--refresh refits)
uv run factor-weaver eval [models ...]     # walk-forward backtest via the shared engine (MLflow run each)
uv run factor-weaver report                # compare the latest eval runs per test window (MLflow)
```

Run from the repository root so the relative `config/` and `data/` paths resolve.
Fetch steps are existence-cached (whole outputs and per-RIC/per-symbol price caches);
`-v` logs every cache hit/fetch.

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — modules, data pipeline, runtime flow
- [`docs/data.md`](docs/data.md) — sample, variables, sources
- [`docs/features.md`](docs/features.md) — feature set, definitions, normalization
- [`docs/methodology.md`](docs/methodology.md) — environment, model architecture, evaluation
- [`docs/models.md`](docs/models.md) — benchmarks + shared backtest engine
- [`docs/literature.md`](docs/literature.md) — annotated references
