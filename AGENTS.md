# Factor Weaver — Agent Guide

## Status

- Implemented: data pipeline (LSEG universe/prices/fundamentals, Yahoo index/yield series, MarketPsych) through `align`/`clean` (stock-day panel with a `member` flag); shared engine; walk-forward folds and metrics (incl. Rank IC and feature importance of scored models); benchmarks `equal_weight`, `mean_variance`, `gbrt`, `blb` (Black–Litterman–Bayes via skfolio) and the S&P500 reference (`index_buy_hold`); `train`/`eval`/`report` workflows with MLflow.
- Placeholders with their final interfaces: `rl` (`env`, `model`, `ppo`, `policy`).
- Open (`todo.md`): GBRT turnover and feature use, BLB turnover, RL, ablation/cost/rebalance variants, significance test.

## Project

Master's thesis: RL framework for portfolio management integrating price, technical, fundamental, and behavioral (attention & sentiment) features. Dynamic top-50 S&P500 universe, actor-critic via PPO, no short-selling, Sharpe maximization under transaction costs.

Stack in use: Python, pandas + parquet, scikit-learn + PyPortfolioOpt + skfolio + pmdarima (benchmarks), YAML configs, MLflow tracking, rich, pytest, ruff + pyright, uv. Planned for RL (tentative, not yet a dependency): PyTorch, Gymnasium (not FinRL), hand-rolled PPO (CleanRL reference), cross-stock transformer encoder, Dirichlet policy head. See `docs/methodology.md` for rationale.

## Repository structure

```
src/factor_weaver/
├── cli.py            # argparse dispatcher, logging setup (entry point)
├── config.py         # YAML config loading (config/*.yaml merged by workflow)
├── output.py         # shared rich consoles (out, err)
├── workflows/        # CLI glue: data, train, evaluate (`eval` command), report
├── data/             # MODULE 1
│   ├── pipeline.py   #   step manifest (Step: phase, ins, outs) + dependency-aware runner
│   ├── store.py      #   shared parquet read/write + cache paths
│   ├── fetch/        #   external I/O only, one module per source: lseg, yahoo, marketpsych (writes data/raw/)
│   └── build/        #   derived data only: universe, prices, technical, fundamental, behavioral, panel (align + clean)
├── engine/           # MODULE 2: simulated market shared by training and evaluation
│   ├── market.py     #   processed panel -> Market arrays, upto(t), rebalance days
│   └── backtest.py   #   accounting: mark, rebalance, net, run, buy_and_hold
├── models/           # MODULE 3: weight-producing models; __init__.py = Model(make, fit) contract, REGISTRY, fitted-state helpers
│   ├── benchmarks/   #   equal_weight, mean_variance, optimize (shared window, covariance + tangency), gbrt, blb
│   └── rl/           #   env, model, ppo, policy (placeholders)
└── eval/             # MODULE 4: folds (walk-forward), metrics (CAGR … Calmar, turnover)

config/               # YAML configs: data.yaml (paths, sources), models.yaml (one entry per run), eval.yaml (engine, window, folds, MLflow)
data/                 # tracked symlinks → external dir (raw, interim, processed)
docs/                 # documentation (architecture, data, methodology, models, literature)
notebooks/            # exploratory quarto notebooks (universe, panel, eval runs)
experiments/          # run outputs: mlflow.db, mlruns (eval artifacts), models (fitted folds)
papers/               # research references (INDEX.md, notes/, md/, pdf/)
tests/                # pytest checks on synthetic data
```

## Workflows

- `cli.py` dispatches to workflow modules exposing `add_arguments(subparsers)` and `run(cfg, args)`; each subparser registers `run` and its `configs` tuple via `set_defaults(...)`.
- `data/pipeline.py` holds the ordered `STEPS` manifest. `Step(name, run, phase, ins, outs)` declares config-key inputs/outputs; the runner pulls producers of missing inputs and logs each addition. Phases: `fetch` writes only `data/raw/`; `build` writes only `data/interim|processed`.
- `factor-weaver data [fetch|build] [steps ...]`: runs all steps, one phase, or a subset (always manifest order). `--list` shows step/output status; `--refresh` refetches cached data; `-v` enables debug logging.
- `factor-weaver train [MODEL ...]` (default: every `models.yaml` entry): for each model with a `fit` and each walk-forward fold, fits into `experiments/models/<name>/<year>/`, all folds in parallel (`state.json` = panel hash + spec + fold scheme, only the spec keys in `Model.fit_keys` must match; `done` = finished). Finished folds are skipped, unfinished ones are fitted again in place, a fold fitted with another panel or config is reported and needs `--refresh`. `--start/--end` override the window.
- `factor-weaver eval [MODEL ...]` (default: every `models.yaml` entry plus `index_buy_hold`): runs each model walk-forward through the shared engine, one process per model (one provider per test year, portfolio carried across years) and logs one MLflow run; a `models.Scored` provider also logs its Rank IC and per-input feature importance (Rank IC drop with the input zeroed, model fixed; `ic.parquet`); `--start/--end` override the window. It never trains: a model that is not trained on the current panel and config, or not implemented, is an error when named and skipped with a warning otherwise.
- `factor-weaver report [--experiment NAME] [--out PATH]`: queries the shared MLflow experiment (`tags.kind = eval`) and prints the latest run of each configured model (`models.yaml` order) per test window, or writes them as CSV; warns when runs come from another panel or from several code versions; adds Sharpe difference tests (Ledoit–Wolf 2008 HAC via financetoolkit, plain p-values): each model vs `equal_weight` and the S&P500, each variant vs its base entry. Latest wins regardless of engine params (e.g. a `fees_bps: 0` experiment replaces the 10 bps run).
- Fetch steps are existence-cached: whole-step skip when outputs exist, per-RIC/per-symbol/per-slice skip inside the `per_item` steps (LSEG prices/fundamentals, Yahoo prices, MarketPsych); whole-step and cached LSEG/Yahoo steps need no credentials or network, while MarketPsych still lists files before its per-slice cache check.

## Key files

| File                   | Purpose                                                                   |
| ---------------------- | ------------------------------------------------------------------------- |
| `README.md`            | User-facing overview, status, quickstart                                  |
| `docs/architecture.md` | Module architecture, contracts (Market, engine, model), data pipeline, runtime flow |
| `docs/methodology.md`  | Environment setup, model architecture, evaluation plan                    |
| `docs/models.md`       | Per-model docs: replication targets, methods, configs, engine equivalence |
| `docs/data.md`         | Variables, sources (LSEG, Yahoo, MarketPsych)                             |
| `docs/features.md`     | Feature selection, definitions, normalization                             |
| `docs/literature.md`   | 52 annotated references organized by research point with inline citations |
| `todo.md`              | Current pending items                                                     |

## Dependencies

- S&P500 constituent list, joiner/leaver history (since 1994), RIC mapping, and market cap (`TR.CompanyMarketCap`, fallback `TR.F.MktCap`): fetched from LSEG data API, cached in `data/raw/lseg/`; used for top-50 universe selection (membership taken on the first `^SP500TR` trading day after each quarter-end).
- Price data: LSEG data API daily OHLCV for every universe stock (RTS-adjusted raw cache in `data/raw/lseg/prices/` with unadjusted close and `TR.TotalReturn`, dividend records in `data/raw/lseg/dividends/`, from `lseg.start` for lookback; no fallback source); `build/prices.py` applies cash dividends from the records; Yahoo Finance (`yfinance`) only for the extra index/yield series in `yahoo.extra_symbols` (per-symbol cache in `data/raw/yahoo/prices/`).
- Fundamentals: LSEG data API quarterly `TR.F.*` raw cache in `data/raw/lseg/fundamentals/` (one long parquet per RIC, as originally reported, USD, from `lseg.start` for lookback; availability = `max(source_date, original_announcement_date)`, 60-day fallback); `build/fundamental.py` writes stock-quarter features to `data/interim/fundamental.parquet`; `align` enters each on the next trading day, carried ≤365 days.
- Technical: computed in `build/technical.py` from `prices.parquet`, market cap, and quarterly shares to `data/interim/technical.parquet`.
- Behavioral: MarketPsych file API raw slices in `data/raw/marketpsych/`; `build/behavioral.py` clips to `[marketpsych.start, end)`, dedupes slices, computes daily `sentiment` and `attention` (`docs/features.md`, NaN when undefined) per PermID, and maps them to its universe RIC(s) in `data/interim/behavioral.parquet`.
- Panel: `build/panel.py` `align` writes the stock-day grid (every stock that is ever a member × every `^SP500TR` trading day it has a price, plus member days without a price; `member` flags the top-50 days of its quarter; `close`, `ret`, market columns `rf`/`mkt_ret`/`vix`, raw features and `fund_date`, NaN kept) to `data/interim/panel.parquet`; `clean` ranks features per date to [-1, 1] over tradable member rows, NaN → 0, `fund_date` raw (days, NaN kept), delisting tails (`close` NaN) masked, non-member rows (return history only) left NaN in the ranked columns, prices/returns/market columns untouched, plus `*_n` model inputs in [-1, 1] (`ret_n`/`fund_date_n` ranked, `fund_date_n` missing → 1; `mkt_ret_n`/`rf_n`/`vix_n` winsorized at 1%/99% and min-max scaled, percentiles fitted before `clean.fit_end`), to `data/processed/panel.parquet`. `build prices` applies the `^SP500TR` calendar and adds `ret`; Yahoo series are fetched from `yahoo.start`.
- Engine/evaluation (per `docs/models.md`): `engine/market.py` is the only reader of `data/processed/panel.parquet` outside the data pipeline; scikit-learn (Ledoit–Wolf, GBRT), PyPortfolioOpt (tangency optimizer), skfolio (BLB factor model and posterior; pinned, plus a uv constraint keeping `cvxpy` and `cvxpy-base` on one release), pmdarima (BLB ARIMA views; searched in parallel with joblib), financetoolkit (Sharpe difference test; declares pandas>=3, overridden to 2.x in `[tool.uv]` since pandas 3 breaks the data pipeline), mlflow (tracking; sqlite store `experiments/mlflow.db`, artifacts `experiments/mlruns`) — declared in `pyproject.toml`, imported inside functions (slow imports). The engine holds stocks only and cash earns nothing; shared settings in `eval.yaml` (`ENGINE`): 10 bps per side, `no_trade_band` 0.01 per name, monthly rebalance (`rl` overrides to daily); `weight_cap` 0.10 only for `mean_variance` and `blb` (`models.yaml`), gbrt holds its equal-weighted top forecast decile; test window 2013–2025, expanding training from 1998, 3 validation years, one fold per year; `rf` (from the `^IRX` yield, not a price) serves Sharpe, Sortino and the tangency rate, `mkt_ret` the S&P500 reference.
- Dev: `uv sync` installs the project plus the `dev` dependency group into `.venv`; run checks with `uv run pytest tests/`, `ruff check .`, `pyright src`.

## Conventions

- When adding code, start with `pyproject.toml`, a dependency manifest, and a linter config before writing implementation.
- Adding a data source/step: create the module under `data/fetch/` or `data/build/`, add one `Step` entry to `STEPS` in `data/pipeline.py`, add its output keys to `config/data.yaml`.
- Adding a model: one module with `make` (and `fit` if it learns per fold) under `models/benchmarks/` or `models/rl/`, one `REGISTRY` entry in `models/__init__.py`, one entry under `models:` in `config/models.yaml`. A variant of an existing model is only a config entry with a `model:` key naming its base entry; it inherits that entry and overrides only the keys it sets. Feature models select `engine.market.INPUTS` groups through `inputs`.
- Models never read data files: they get a `Market` cut at the decision day (`upto`), and their targets must pass the engine's validation (long-only, sum 1, members only, `weight_cap` when the model sets one).
- Diagrams live inline as mermaid in `docs/`; keep the minimal nested-bullet style of existing docs.
- The thesis is written in LaTeX in a separate directory (not here).
- Ponytail mode active — prefer stdlib, fewest files, shortest working diff. No unrequested abstractions.

## Research references

Papers live in `papers/`. Start from `papers/INDEX.md`, then read
`papers/notes/<slug>.md`, and grep `papers/md/` for details. Open
`papers/pdf/` only when a figure or table matters. Cite papers in code
comments, docs and commit messages as `[<slug>]`. Modify
`papers/pdf/` or `papers/md/` only when requested by the user.
Use docling with --table-mode fast when converting from pdf to markdown.
When you learn something new about how a paper applies to this project,
update its note's "Relevance" section.

## Git

- Remote `origin` (GitHub `life00/factor-weaver`); work happens on `main`.
- Commit history mixes `docs:`, `feat(data):`, `fix`, `refactor`, and `chore` commits.
