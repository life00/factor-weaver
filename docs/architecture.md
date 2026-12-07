# Architecture

- modules
  - `cli.py` — argparse dispatch, logging setup (entry point)
  - `config.py` — merges `config/*.yaml` left-to-right per workflow
  - `output.py` — shared rich consoles for logs and printed output
  - `workflows/` — CLI glue: `data` (pipeline), `train` (fit each fold), `evaluate` (walk-forward backtest, MLflow run), `report` (MLflow table)
  - `data/` — MODULE 1: raw sources → panel
    - `pipeline.py` — ordered `Step` manifest + dependency-aware runner
    - `store.py` — parquet writes + cache paths
    - `fetch/` — external I/O only, one module per source (`lseg`, `yahoo`, `marketpsych`); writes `data/raw/`
    - `build/` — derived data only (`universe`, `prices`, `technical`, `fundamental`, `behavioral`, `panel` (align + clean)); writes `data/interim|processed`
  - `engine/` — MODULE 2: the simulated market shared by training and evaluation
    - `market.py` — the processed panel as arrays (`Market`), `upto(t)`, rebalance days
    - `backtest.py` — accounting: `mark`, `rebalance`, `net`, `run`, `buy_and_hold`
  - `models/` — MODULE 3: weight-producing models; contract, registry and fitted-state helpers in `models/__init__.py`
    - `benchmarks/` — `equal_weight`, `mean_variance`, `optimize` (shared window, covariance + tangency), `gbrt`, `blb` (skfolio BLB posterior)
    - `rl/` — `env`, `model`, `ppo`, `policy` (placeholders)
  - `eval/` — MODULE 4: evaluation protocol and measurement
    - `folds.py` — walk-forward folds
    - `metrics.py` — CAGR … Sharpe; Rank IC and feature importance of a model's score
- imports go one way: `data` → `engine` → `eval` → `models` → `workflows`

```mermaid
flowchart TB
  cli["cli.py<br/>argparse · logging"] --> config["config.py<br/>YAML merge"]
  cli --> workflows["workflows/<br/>data · train · evaluate · report"]

  workflows --> pipeline["data/pipeline.py<br/>Step manifest + runner"]
  pipeline --> fetch["data/fetch/<br/>lseg · yahoo · marketpsych"]
  pipeline --> build["data/build/<br/>universe · prices · technical · fundamental · behavioral · panel"]
  fetch --> raw[("data/raw/")]
  build --> interim[("data/interim")]
  build --> processed[("data/processed<br/>panel")]

  processed --> market["engine/market.py<br/>Market · upto(t)"]
  workflows --> models["models/<br/>make · fit"]
  workflows --> folds["eval/folds.py<br/>walk-forward folds"]
  market --> models
  market --> engine["engine/backtest.py<br/>mark · rebalance · run"]
  models --> engine
  models <--> fitted[("experiments/models<br/>fitted folds")]
  engine --> metrics["eval/metrics.py"]
  metrics --> experiments[("experiments/<br/>MLflow")]
```

- data pipeline
  - `Step(name, run, phase, ins, outs, per_item)` declares config-key inputs/outputs
  - phases
    - `fetch` writes only `data/raw/`; whole-output steps are skipped when their outputs exist, `per_item` steps always run to fill gaps (per-RIC LSEG prices/fundamentals, per-symbol Yahoo series, MarketPsych slices)
    - `build` writes only `data/interim|processed`; build steps always run
  - selecting a step pulls the producers of missing inputs transitively, including producers outside the requested phase (logged `+ name`); execution is always manifest order
  - `--refresh` refetches cached raw data; use it instead of deleting cache files
  - `factor-weaver data --list` prints each step's phase, outputs and existence
- market (`engine/market.py`)
  - the only reader of `data/processed/panel.parquet` outside the data pipeline
  - `Market`: `dates` (T trading days), `assets` (N universe RICs), `ret` [T, N], `member` [T, N], `x` [T, N, 17 inputs], `rf` [T], `mkt` [T]
  - `upto(t)`: views cut at day `t`; a model only ever receives a market cut at its decision time, so it cannot look ahead
  - `INPUTS`: the input columns by group (ret, technical, fundamental, fund_date, behavioral, market); `features(groups, market)` gives the `x` columns of a model's `inputs`
- engine (`engine/backtest.py`)
  - one day: forced exits at yesterday's close → returns and drift → rebalance at today's close on the model's schedule (`docs/models.md`)
  - the same functions serve the backtest loop (`run`) and, later, the RL environment: one accounting for training and evaluation
  - targets are validated (long-only, fully invested, members only, capped), never repaired
- model contract (`models/__init__.py`)
  - `Model(make, fit)`: `make` builds the provider of one fold, `fit` (optional) learns from the fold's training and validation years and saves under the fold directory
  - provider: `(market up to today, weights held) → target weights`
  - `Scored(decide)`: a provider that allocates on a per-stock score of today's inputs; `decide(market, held) → (scorer, allocate)` fits what depends on the history once, so `eval` can re-score perturbed inputs with the model fixed (Rank IC, feature importance)
  - `spec(cfg, name)`: the engine settings of `eval.yaml`, overlaid with the base entry named by the entry's `model` key, overlaid with the model's own `models.yaml` entry
  - `models.yaml: models` lists the runs; an entry's `model` key names the implementation in `models.REGISTRY` (default: its own name), so a variant is one more entry that overrides only what changes
  - fitted state: `experiments/models/<name>/<year>/` with `state.json` (panel hash, spec, fold scheme; only the spec keys in `Model.fit_keys` must match) and `done`
- walk-forward (`eval/folds.py`)
  - one `Fold(year, train, valid, test)` per test year of `eval.yaml: window`; index ranges into `Market.dates`
  - `fit` and `make` get `market.upto(last validation day)`
- configs
  - `config/data.yaml` — source params and paths (LSEG, Yahoo, universe, step outputs)
  - `config/eval.yaml` — engine (`fees_bps`, `no_trade_band`, `rebalance`), `window`, `walk_forward`, `models_out`, MLflow
  - `config/models.yaml` — `models:` one entry per run with its params
- runtime flow
  - `factor-weaver data` → raw caches → interim/processed datasets
  - `factor-weaver train` → fitted folds under `experiments/models` (skips finished folds, resumes unfinished ones, `--refresh` refits)
  - `factor-weaver eval` → each selected model walk-forward through the shared engine → one MLflow run each
  - `factor-weaver report` → MLflow query → the latest run of each configured model per test window, table/CSV; warns on mixed panel or code versions

## Status

| Module                                         | Status      |
| ---------------------------------------------- | ----------- |
| `data/fetch/*`, `data/build/*`                 | implemented |
| `engine/market`, `engine/backtest`             | implemented |
| `eval/folds`, `eval/metrics`                   | implemented |
| `models/benchmarks/{equal_weight,mean_variance,optimize,gbrt,blb}` | implemented |
| `models/rl/*`                                  | placeholder |
| `workflows/{data,train,evaluate,report}`       | implemented |
