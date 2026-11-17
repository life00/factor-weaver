# PLAN — Benchmark Models & Evaluation Framework

> Status: models planned; module skeletons stubbed. Data builds are implemented
> through technical, fundamental, and behavioral features; Phase 1 runs on the
> built price/universe/feature files; Phase 2 additionally needs the panel data file (§2).
> Detailed per-model documentation: `docs/models.md`.

## 1. Goal

Evaluate the RL portfolio policy against 5 benchmark models inside ONE
identical simulated trading environment:

| # | Model             | Type        | Replication target                        | Factors used                  |
|---|-------------------|-------------|-------------------------------------------|-------------------------------|
| 1 | `equal_weight`    | naive       | DeMiguel et al. (2009)                    | none                          |
| 2 | `index_buy_hold`  | market      | S&P500 TR (`^SP500TR`)                    | none                          |
| 3 | `mean_variance`   | classical   | Markowitz (1952)                          | prices                       |
| 4 | `ml_forecast`     | ML          | Gu, Kelly & Xiu (2020) + Ma et al. (2021) | technical, fundamental, behavioral |
| 5 | `black_litterman` | econometric | Kolm & Ritter (2021)                      | technical, fundamental, behavioral |

Equivalence guarantees — the central design decision:

- one shared backtest engine (`eval/backtest.py`); the trained RL policy is
  evaluated as just another weight-provider through it (`models/rl/policy.py`)
- identical transaction costs: 10 bps per side on turnover (median
  implementation shortfall of Frazzini, Israel & Moskowitz; Lesmond et al.
  1999 and Bikker et al. 2004 as sensitivity bounds), `eval.yaml: fees_bps`
- identical dynamic universe: quarterly top-50 reconstitution; any exit
  (rank drop, delisting) → forced liquidation to cash at last available
  price (costed)
- identical accounting granularity: the engine steps daily; rebalance
  frequency is a model property (config; benchmarks monthly, RL daily)

## 2. Prerequisites (data phase — separate work)

1. Panel file (implemented; `clean.out`, `data/processed/panel.parquet`):
   long-tidy `(date, ric, permid, close, ret, rf, mkt_ret, vix, *features)` for every universe member
   on every trading day of its quarter, 1998–2025 — technical, fundamental (next
   trading day after availability, ≤365 days), behavioral (28-day sentiment, 7-day attention); features
   ranked per date to [-1, 1], NaN → 0 (`fund_date` raw days, NaN kept); market columns raw (`rf` daily cash
   return from `^IRX`, `mkt_ret` from `^SP500TR`, `vix`); model inputs `ret_n`, `fund_date_n`,
   `mkt_ret_n`, `rf_n`, `vix_n` in [-1, 1] (`docs/features.md`); raw version `align.out`.
2. `data/interim/extra_prices.parquet` (implemented): `^SP500TR`, `^VIX`, `^IRX`
   from `yahoo.extra_symbols` in `config/data.yaml`. `^IRX` is a 13-week T-bill
   annualized YIELD, not a price — the engine converts it to a daily cash
   return (yield / 100 / 252).
3. Built by the data pipeline: `data/interim/universe.parquet` (quarter_end, ric,
   ticker, delisted, marketcap, rank), `prices.parquet` (daily OHLCV),
   `technical.parquet`, `fundamental.parquet`, `behavioral.parquet`.

## 3. Architecture

```
src/factor_weaver/
├── cli.py, config.py
├── workflows/              # data, train, evaluate, report
├── data/                   # MODULE 1: raw sources -> panel file
│   ├── pipeline.py         # step manifest + dependency-aware runner
│   ├── fetch/              # external I/O -> data/raw/
│   └── build/              # data/raw -> data/interim|processed/
├── models/                 # MODULE 2: ALL weight-producing models
│   ├── __init__.py         # weight-provider interface + registry (name -> factory)
│   ├── simple.py           # equal_weight (1/N), index_buy_hold (^SP500TR)
│   ├── optimize.py         # shared tangency(mu, cov, rf, cap) via PyPortfolioOpt
│   ├── mean_variance.py    # rolling mu + Ledoit-Wolf cov -> tangency
│   ├── black_litterman.py # Kolm & Ritter (2021) BLB
│   ├── ml_forecast.py     # GKX GBRT -> shared tangency
│   └── rl/                 # RL model
│       ├── env.py          # Gymnasium environment
│       ├── model.py        # cross-stock transformer + actor-critic
│       ├── ppo.py          # training loop
│       └── policy.py       # trained-policy adapter (weight-provider)
└── eval/                   # MODULE 3: evaluation only
    └── backtest.py         # shared daily engine + metrics
```

A model is a pure function: `(t, universe members, panel history ≤ t) →
{ric: weight}` with Σweights = 1, long-only; cash is engine-only (forced
liquidation). `models/rl/`
absorbs the previous top-level `rl/` module so that everything producing
weights lives under `models/`.

Configs: `config/eval.yaml` (engine: fees, window, rebalance default, rf,
panel path, MLflow) + `config/models.yaml` (per-model params).

## 4. Shared backtest engine — `eval/backtest.py`

- daily order
  1. liquidate delisted positions (member day with `close.isna()`) to cash at last
     available price, costed
  2. mark risky positions to close; accrue the `^IRX`-derived daily return on cash
  3. quarter boundary: members exiting the top-50 → forced sale to cash at
     close, costed at the same rate; entrants receive weight at the next rebalance
  4. rebalance date (per-model config; benchmarks monthly, RL daily): model →
     target weights over current members, Σw = 1, long-only; cost =
     `fees_bps`/1e4 × Σ|w_target − w_drift| over risky assets + cash
- weights drift with prices between rebalances
- walk-forward folds (`eval.yaml: window`, `walk_forward`;
  [gu-2020-empirical-asset-pricing-ml]): one fold per test year 2013–2025,
  expanding training from 1998, 3-year rolling validation, yearly refit; test
  years stitched into one out-of-sample record shared by all models
  (`docs/methodology.md`)
- any exit (rank drop, delisting) is a forced liquidation to cash at last
  available price; cash is engine-only (models cannot choose it)
- metrics: CAGR, annualized volatility, Sharpe, Sortino, max drawdown,
  Calmar, average turnover; outputs: equity curve, weights history, metrics

## 5. Models

### 5.1 `simple.py` — equal_weight, index_buy_hold

- **equal_weight**: 1/N over current universe members at each rebalance; the
  hardest naive baseline (DeMiguel et al. 2009).
- **index_buy_hold**: single `^SP500TR` purchase at window start (single cost
  event), never rebalanced. Total-return index, consistent with the
  dividend-adjusted stock prices.

### 5.2 `optimize.py` — shared tangency optimizer

`max_sharpe` long-only with per-name weight cap via PyPortfolioOpt, used
unchanged by `mean_variance`, `ml_forecast`, `black_litterman` — optimizer
equivalence across the family.

### 5.3 `mean_variance.py` — Markowitz (1952)

Rolling lookback (default 5y daily) → sample mean μ, Ledoit–Wolf covariance Σ
→ shared tangency. Classical baseline; same optimizer inputs shape as the
other optimizer-based models, differing only in how μ (and Σ) is produced.

### 5.4 `ml_forecast.py` — Gu, Kelly & Xiu (2020) GBRT + Ma et al. (2021) MV

Replicates the GKX forecasting methodology on our panel characteristics:

- monthly horizon; target = next-month excess return
- features = panel characteristics (technical, fundamental, behavioral
  composites); GKX cross-sectional rank standardization each month
- GBRT = `sklearn.GradientBoostingRegressor` (depth L, shrinkage ν, trees B)
  per GKX Algorithm 4/Internet Appendix Table A.5, tuned on the walk-forward
  validation window; annual refit, monthly predictions
- predicted returns → shared tangency optimizer (Ma et al. forecast→MV
  pipeline, evaluated net of transaction fees)
- no look-ahead: training rows strictly < t (report-date-anchored panel)
- note: GKX predictability is strongest in microcaps (Jo et al. 2026); the
  top-50 large-cap universe makes this a conservative test

### 5.5 `black_litterman.py` — Kolm & Ritter (2021) Black-Litterman-Bayes

Single-paper replication of the BLB framework (derivation: Kolm & Ritter,
2017) on US cross-sectional equity factor views:

- APT: r = Xf + ε, ε ~ N(0, D); loadings X = standardized panel composites —
  momentum (technical), value + quality (fundamental), sentiment/attention
  (behavioral); D = winsorized rolling residual variances
- factor returns: cross-sectional OLS f̂ = (X'X)⁻¹X'r (paper's data-driven route)
- prior: π_f ~ N(ξ, V); ξ = expanding mean of f̂, V = factor covariance
- views: q = one-period-ahead AR(1) forecast of each factor premium on an
  expanding window; Ω = diag(v_ii) (paper eq. 24; paper uses AICc ARIMA)
- posterior: paper eqs. 25–27 → E[r], Cov[r] (numpy; formulas replicated)
- weights: posterior → shared tangency, long-only + cap (paper eq. 29)
- no τ; shrinkage controlled by V and Ω — config: `factors`, `prior`,
  `view_uncertainty`, `risk_aversion`, `winsorize`, `weight_cap`

### 5.6 `models/rl/` — the thesis model

Gymnasium env, cross-stock transformer encoder, Dirichlet policy head,
hand-rolled PPO (per `docs/methodology.md`); `policy.py` exposes the trained
policy through the same weight-provider interface, so the engine treats it
identically to benchmarks.

## 6. Workflow & tracking — `workflows/{train,evaluate,report}.py`

`factor-weaver eval [MODEL ...] [--start --end] [--checkpoint PATH]` — loads
configs, panel, prices, universe, rf; runs each selected registered model
(default all) through the shared engine. Bare `eval` skips `rl` with a warning
when no checkpoint is configured. `factor-weaver train [MODEL]` (default `rl`)
trains a `models.TRAINERS` entry and logs its checkpoint artifact;
`factor-weaver report [--experiment NAME] [--out PATH]` queries the shared
experiment into the comparison table.
MLflow: one run per model/window — params (model, fees, window, key
hyperparams), tags (`kind=train|eval`, `model`), metrics (engine metrics),
artifacts (equity curve, weights history, config snapshot, checkpoint) — under
a shared experiment, so the final comparison table is one query.

## 7. Dependencies

Added to `pyproject.toml`: `scikit-learn` (GBRT, Ledoit–Wolf),
`PyPortfolioOpt` (tangency optimizer, risk models), `mlflow` (tracking —
already in the tentative stack). RL training deps (torch, gymnasium) are
added with `models/rl/` (Phase 3).

## 8. Tests

- `tests/test_backtest.py` (synthetic): cost math, forced exit at quarter
  boundary, costed delisting liquidation, `^IRX` yield conversion, 1/N sums
- `tests/test_models.py` (synthetic panel): providers return valid simplex
  weights; tangency respects long-only + cap; BLB posterior sanity (zero
  views → prior); `ml_forecast` training cutoff strictly < t, rank
  preprocessing correctness

## 9. Phases

- **Phase 0 (data, separate)**: complete the data pipeline → panel file +
  `^IRX` in `extra_prices.parquet`.
- **Phase 1** (needs only prices/universe/extra_prices): engine + `simple` +
  `mean_variance` + `optimize` + workflow + MLflow + tests.
- **Phase 2** (blocked on panel): `ml_forecast` + `black_litterman` + tests.
- **Phase 3** (blocked on RL training): `models/rl/` env/model/ppo +
  `policy.py` adapter; final comparison table.

## 10. References

Full citations in `docs/literature.md` (Sources). Replication targets and
cost sources: DeMiguel et al. (2009); Markowitz (1952); Gu, Kelly & Xiu
(2020); Ma et al. (2021); Kolm & Ritter (2021); Kolm & Ritter (2017); He & Litterman
(2002); Frazzini, Israel & Moskowitz (2018); Lesmond et al. (1999); Bikker
et al. (2004); Jo et al. (2026); Drobetz et al. (2020).
