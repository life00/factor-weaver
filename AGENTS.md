# Factor Weaver — Agent Guide

**Status: data pipeline implemented through the technical, fundamental, and behavioral feature builds** (LSEG retrieval, top-50 universe, LSEG prices/fundamentals, Yahoo index/yield series, MarketPsych); `align`/`clean` build the member-day panel. Walk-forward evaluation folds are configured (`eval.yaml`) but not implemented. Models, shared engine, and `train`/`eval` workflows are stubbed per `PLAN.md`.

## Project

Master's thesis: RL framework for portfolio management integrating price, technical, fundamental, and behavioral (attention & sentiment) features. Dynamic top-50 S&P500 universe, actor-critic via PPO, no short-selling, Sharpe maximization under transaction costs.

Tentative stack (under consideration): Python, PyTorch, Gymnasium (not FinRL), hand-rolled PPO (CleanRL reference), cross-stock transformer encoder, Dirichlet policy head, scikit-learn + PyPortfolioOpt benchmarks, YAML configs, MLflow tracking, ruff + pyright. See `docs/methodology.md` for rationale.

## Repository structure

```
src/factor_weaver/
├── cli.py            # argparse dispatcher, logging setup (entry point)
├── config.py         # YAML config loading (config/*.yaml merged by workflow)
├── output.py         # shared rich consoles (out, err)
├── workflows/        # CLI glue: data, train, evaluate, report
├── data/             # MODULE 1
│   ├── pipeline.py   #   step manifest (Step: phase, ins, outs) + dependency-aware runner
│   ├── store.py      #   shared parquet read/write + cache paths
│   ├── fetch/        #   external I/O only, one module per source: lseg, yahoo, marketpsych (writes data/raw/)
│   └── build/        #   derived data only: universe, prices, technical, fundamental, behavioral, panel (align + clean)
├── models/           # MODULE 2: weight-producing models: simple, optimize, mean_variance, black_litterman, ml_forecast, rl/ (env, model, ppo, policy)
└── eval/             # MODULE 3: backtest (shared engine + metrics)

config/               # YAML configs (data paths, engine params, model params)
data/                 # tracked symlinks → external dir (raw, interim, processed)
docs/                 # documentation (architecture, data, methodology, models, literature)
notebooks/            # exploratory quarto notebooks
experiments/          # run outputs (logs, checkpoints, results, mlruns)
tests/                # pytest checks (universe/prices tests synthetic)
```

## Workflows

- `cli.py` dispatches to workflow modules exposing `add_arguments(subparsers)` and `run(cfg, args)`; each subparser registers `run` and its `configs` tuple via `set_defaults(...)`.
- `data/pipeline.py` holds the ordered `STEPS` manifest. `Step(name, run, phase, ins, outs)` declares config-key inputs/outputs; the runner pulls producers of missing inputs and logs each addition. Phases: `fetch` writes only `data/raw/`; `build` writes only `data/interim|processed`.
- `factor-weaver data [fetch|build] [steps ...]`: runs all steps, one phase, or a subset (always manifest order). `--list` shows step/output status; `--refresh` refetches cached data; `-v` enables debug logging.
- `factor-weaver train [MODEL]` (default `rl`): dispatches through `models.TRAINERS`; `--resume` continues from a checkpoint (stub).
- `factor-weaver eval [MODEL ...]`: runs each selected `models.REGISTRY` provider (default all) through the shared engine; `--start/--end` override the eval window; `--checkpoint` overrides the RL checkpoint. Bare `eval` skips `rl` with a warning when no checkpoint is configured (stub).
- `factor-weaver report [--experiment NAME] [--out PATH]`: queries the shared MLflow experiment (`tags.kind = eval`) into a comparison table or CSV.
- Fetch steps are existence-cached: whole-step skip when outputs exist, per-RIC/per-symbol/per-slice skip inside the `per_item` steps (LSEG prices/fundamentals, Yahoo prices, MarketPsych); whole-step and cached LSEG/Yahoo steps need no credentials or network, while MarketPsych still lists files before its per-slice cache check.

## Key files

| File                   | Purpose                                                                   |
| ---------------------- | ------------------------------------------------------------------------- |
| `README.md`            | User-facing overview, status, quickstart                                  |
| `PLAN.md`              | Benchmark + evaluation implementation plan: models, engine, phases        |
| `docs/architecture.md` | Module architecture, data pipeline, runtime flow (mermaid diagrams)       |
| `docs/methodology.md`  | Environment setup, model architecture, evaluation plan                    |
| `docs/models.md`       | Per-model docs: replication targets, methods, configs, engine equivalence |
| `docs/data.md`         | Variables, sources (LSEG, Yahoo, MarketPsych)                             |
| `docs/literature.md`   | 49 annotated references organized by research point with inline citations |
| `todo.md`              | Current pending items                                                     |

## Dependencies

- S&P500 constituent list, joiner/leaver history (since 1994), RIC mapping, and market cap (`TR.CompanyMarketCap`, fallback `TR.F.MktCap`): fetched from LSEG data API, cached in `data/raw/lseg/`; used for top-50 universe selection (membership taken on the first `^SP500TR` trading day after each quarter-end).
- Price data: LSEG data API daily OHLCV for every universe stock (RTS-adjusted raw cache in `data/raw/lseg/prices/` with unadjusted close and `TR.TotalReturn`, dividend records in `data/raw/lseg/dividends/`, from `lseg.start` for lookback; no fallback source); `build/prices.py` applies cash dividends from the records; Yahoo Finance (`yfinance`) only for the extra index/yield series in `yahoo.extra_symbols` (per-symbol cache in `data/raw/yahoo/prices/`).
- Fundamentals: LSEG data API quarterly `TR.F.*` raw cache in `data/raw/lseg/fundamentals/` (one long parquet per RIC, as originally reported, USD, from `lseg.start` for lookback; availability = `max(source_date, original_announcement_date)`, 60-day fallback); `build/fundamental.py` writes stock-quarter features to `data/interim/fundamental.parquet`; `align` enters each on the next trading day, carried ≤365 days.
- Technical: computed in `build/technical.py` from `prices.parquet`, market cap, and quarterly shares to `data/interim/technical.parquet`.
- Behavioral: MarketPsych file API raw slices in `data/raw/marketpsych/`; `build/behavioral.py` clips to `[marketpsych.start, end)`, dedupes slices, computes daily `sentiment` and `attention` (`docs/features.md`, NaN when undefined) per PermID, and maps them to its universe RIC(s) in `data/interim/behavioral.parquet`.
- Panel: `build/panel.py` `align` writes the member-day grid (every universe member × every `^SP500TR` trading day of its quarter; `close`, `ret`, market columns `rf`/`mkt_ret`/`vix`, raw features and `fund_date`, NaN kept) to `data/interim/panel.parquet`; `clean` ranks features per date to [-1, 1] over tradable rows, NaN → 0, `fund_date` raw (days, NaN kept), delisting tails (`close` NaN) masked, prices/returns/market columns untouched, plus `*_n` model inputs in [-1, 1] (`ret_n`/`fund_date_n` ranked, `fund_date_n` missing → 1; `mkt_ret_n`/`rf_n`/`vix_n` = tanh(α · expanding-window z-score) over the full `extra_prices` history, ≥756 days, α per column fitted before `clean.spread_end`), to `data/processed/panel.parquet`. `build prices` applies the `^SP500TR` calendar and adds `ret`; Yahoo series are fetched from `yahoo.start`.
- Benchmarks/evaluation (per `docs/models.md`): scikit-learn (GBRT, Ledoit–Wolf), PyPortfolioOpt (tangency optimizer), mlflow (tracking) — declared in `pyproject.toml`; risk-free via `^IRX` (yield series, not a price).
- Dev: `uv sync` installs the project plus the `dev` dependency group into `.venv`; run checks with `uv run pytest tests/`, `ruff check .`, `pyright src`.

## Conventions

- When adding code, start with `pyproject.toml`, a dependency manifest, and a linter config before writing implementation.
- Adding a data source/step: create the module under `data/fetch/` or `data/build/`, add one `Step` entry to `STEPS` in `data/pipeline.py`, add its output keys to `config/data.yaml`.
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

- No remote configured. Single local branch (`main`).
- Commit history mixes `docs:`, `feat(data):`, `fix`, `refactor`, and `chore` commits.
