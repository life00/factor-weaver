# Methodology

## Environment

- total data
  - ~1998-2026 daily (universe start 1997-12-31, see `config/data.yaml`)
  - $250 \times 32 \approx 8000$ steps
- initial state
  - in $t=0$ everything is in cash
- tradable assets
  - the universe stocks only; the risk-free asset and the S&P500 are not tradable
  - cash earns no interest; the risk-free rate enters only the Sharpe and Sortino ratios and the tangency optimizer
- stock selection
  - dynamic equity universe construction
  - top ranked 50 companies in S&P500 in each period
    - periodic market-cap-rank reconstitution, as in the Russell indexes (Micheli & Neuman, 2020)
    - if company falls below rank 50 $\to$ position sold to cash
  - any exit (rank drop, delisting) $\to$ forced sale to cash at the
    last available price, with transaction cost; data only records presence/absence
- portfolio constraints, the same for the RL model and all benchmarks
  - no short-selling, fully invested at each rebalance
  - at most 10% per stock for the optimizer benchmarks `mean_variance` and `blb` (`models.yaml: weight_cap`)
- timing
  - a decision at the close of day $t$ trades at that close and earns from $t+1$
  - rebalance days are the first trading day of the period (benchmarks monthly, RL daily), so the monthly rebalance coincides with the quarterly reconstitution
- transaction costs
  - fixed fee per side on traded value, forced sales included: 10 bps (mean implementation shortfall per trade, 11.0 bps over all trades, 9.9 bps for large caps; Frazzini, Israel & Moskowitz, 2018)
  - sensitivity bounds: Lesmond et al. (1999), Bikker et al. (2004)
  - identical accounting for the RL model and all benchmarks via the shared engine (see `docs/models.md`)
- stack (tentative)
  - RL environment: Gymnasium gives full control over step logic compared to FinRL
  - Deep learning: PyTorch has strong RL ecosystem support and provides MultiheadAttention and Dirichlet distributions
  - PPO: hand-rolled with CleanRL as reference since we need custom encoder and policy heads
  - Encoder: cross-stock transformer with MultiheadAttention over the stock dimension
  - Policy head: Dirichlet to enforce the simplex constraint (no short-selling), as described in Andre & Coqueret (2020)
  - Benchmarks: scikit-learn (GBRT, Ledoit-Wolf covariance) and PyPortfolioOpt (tangency optimizer) for the non-RL models (see `docs/models.md`)
  - Data: pandas with parquet storage
  - Config: YAML files
  - Tracking: MLflow for experiment tracking and resumption
  - Linting and typing: ruff and pyright

## Model architecture

- encoder
  - transformer or convolutional NN or autoencoder or deep belief network
- output
  - vector of 50 weights $\sum w_i = 1$, no short-selling
- RL type
  - actor-critic model
  - proximal policy optimization (PPO) training
- explainable architecture
  - attention
- crucial features
  - transformer cross-stock attention
  - regularization
    - dropout
- reward function
  - maximize sharpe or sortino ratio
  - accounts for transaction costs and slippage costs
  - requires minimum $r_f+$ excess return requirement (based on risk preference)
    - otherwise penalizes

## Evaluation

- metrics
  - RL-specific
  - financial
    - return, sharpe, sortino
    - train and test periods
- walk-forward evaluation (recursive scheme of [gu-2020-empirical-asset-pricing-ml], Section 2.1)
  - one fold per test year 2013–2025, refit yearly
    - training: expanding window from 1998-01-01
    - validation: the 3 years before the test year, rolled forward; checkpoint selection and hyperparameters
    - test: the year itself; never used for estimation or tuning
  - first fold: train 1998–2009, validate 2010–2012, test 2013; last fold: train 1998–2021, validate 2022–2024, test 2025
  - test years stitched into one 2013–2025 out-of-sample record, identical for all models (`eval.yaml: window`, `walk_forward`)
  - why
    - expanding: RL needs as much history as possible (~7,000 daily steps in total)
    - the first training window covers the dot-com bust and the 2008 crisis; the test years still contain 2018 Q4, COVID 2020 and the 2022 bear market
    - validation and test windows avoid the sparse 1998–2002 feature coverage
  - no look-ahead: the panel is point-in-time (availability-dated fundamentals, per-date ranks), so folds are date slices; a training target or reward must fall inside its own segment
  - a window cannot start before `clean.fit_end` (2010): the market inputs are scaled with percentiles fitted up to then
  - implemented in `eval/folds.py`; `train` fits one model per fold, `eval` runs one provider per test year and carries the portfolio across years; a model is handed the market only up to its last validation day
- benchmarks (see `docs/models.md`)
  - all models evaluated through one shared engine (`engine/`): identical costs, dynamic universe, constraints and accounting
  - standard: mean-variance (max-Sharpe tangency), 1/N, S&P500 buy and hold (a reference series, not a tradable asset)
  - factor-based: gbrt (gradient-boosted regression trees; Gu, Kelly & Xiu, 2020, equal-weighted top decile of the forecasts), blb (Black-Litterman-Bayes; Kolm & Ritter, 2021)
  - common objective: the optimizer benchmarks (`mean_variance`, `blb`) maximize the Sharpe ratio (tangency), always
  - MLflow tracking shared with the RL runs
  - compare metrics with other papers
