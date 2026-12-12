# Models

- all weight-producing models live in `src/factor_weaver/models/`: the benchmarks in `benchmarks/`, the thesis model in `rl/`
- implemented: `equal_weight`, `mean_variance`, `gbrt`, `blb`, the S&P 500 reference; placeholder with its final interface: `rl`
- interface (`models/__init__.py`)
  - `make(spec, market, fold, path) → provider`: the weight provider of one walk-forward fold, used by `eval`
  - `fit(spec, market, fold, path)`, optional: learn from the fold's training and validation years and save under `path`, run by `train`
  - provider: `(market up to today, weights held) → target weights` over the universe RICs
  - scored provider (`models.Scored`): a provider that allocates on a per-stock score of today's inputs
    - `decide(market, held) → (scorer, allocate)`: what depends on the history is fitted once per decision day; the scorer maps today's inputs `[N, F]` to the score `[N]` (NaN where none), allocate maps the score to the target
    - scores: gbrt its forecast, blb its posterior mean, mean_variance its window mean, rl (planned) its mean policy weight; 1/N has none
    - `eval` reads the score for the Rank IC and the feature importance (Shared engine → diagnostics)
  - both `make` and `fit` get a market that ends on the last validation day; the provider gets the market up to the decision day
  - a target is long-only, sums to 1, holds today's members only, at most `weight_cap` per name when the model sets one (`mean_variance`, `blb`); cash is engine-only
  - `spec`: the shared engine settings (`eval.yaml`) overlaid with the model's entry in `models.yaml`
  - registered by name (`models.REGISTRY`); `models.yaml: models` lists what is run
  - evaluated through ONE shared engine (`engine/backtest.py`): identical costs, universe exits, delistings and accounting for every model, including the RL policy

```mermaid
flowchart LR
  subgraph providers["weight providers — Σw = 1, long-only"]
    ew["equal_weight<br/>1/N"]
    opt["optimize<br/>tangency"]
    mv["mean_variance<br/>window · Ledoit-Wolf covariance"] --> opt
    gbrt["gbrt<br/>trained GBRT · top decile"]
    blb["blb<br/>skfolio BLB posterior"] --> opt
    rl["rl/policy (placeholder)<br/>trained PPO"]
  end
  panel[("panel")] --> market["engine/market.py<br/>Market · upto(t)"]
  market --> providers
  providers --> engine["engine/backtest.py<br/>forced exits · returns · rebalance"]
  market --> engine
  market --> ref["index_buy_hold<br/>mkt_ret reference"]
  engine --> results["daily record · weights · metrics"]
  ref --> results
  results --> mlflow[("MLflow run")]
  mlflow --> report["factor-weaver report"]
```

## Shared engine (`engine/`)

- market (`engine/market.py`)
  - the processed panel as arrays over trading days × universe RICs: `ret`, `member`, model inputs `x`, plus `rf` and `mkt` per day
  - `member`: in the top 50 and priced that day, i.e. can be held
  - `ret` also covers the days a stock is not a member: history for the current members (covariances), never a cross-section to train on, since a RIC is in the panel only if it becomes a member at some point
  - `upto(t)`: views cut at day `t`; models never see later rows
- one day, in order (`engine/backtest.py`)
  1. forced exits: a holding that is not a member today (rank drop at the quarter boundary, or a delisting = member day with `close.isna()`) was sold at yesterday's close, its last available price
  2. returns: held stocks earn the day's return, weights drift; cash earns nothing
  3. rebalance, on the model's schedule: target weights at today's close
- timing
  - a decision at the close of `t` uses data up to `t` and earns from `t+1`
  - schedules: the first trading day of each D / W / M / Q period (`eval.yaml: rebalance`, per-model override in `models.yaml`; benchmarks monthly = GKX horizon, RL daily)
  - the monthly rebalance coincides with the quarterly reconstitution, so exit proceeds wait in cash for one day; entrants get weight on their first member day
  - a mid-quarter delisting leaves its proceeds in cash until the model's next rebalance
  - the first day of an evaluation record always trades (all models start from cash)
- costs
  - fixed 10 bps per side on traded value (`eval.yaml: fees_bps`): forced sales and rebalance trades alike, cash legs are not charged
  - net return of a day: `(1 − fee·sold) · (1 + growth) · (1 − fee·traded) − 1`; turnover = `sold + traded`, cost = fee × turnover
  - mean implementation shortfall per trade: 11.0 bps over all trades, 9.9 bps for large caps (median 8.6 and 7.9), [frazzini-2018-trading-costs] Table II; sensitivity bounds: Lesmond et al. (1999), Bikker et al. (2004)
  - no-trade band (`eval.yaml: no_trade_band`, 1 percentage point, half of an equal weight in a 50-stock portfolio): per name, a weight change within the band is not traded and the name keeps its drifted weight (unless above the model's `weight_cap`)
    - the traded names go to their targets and absorb the difference, so the portfolio stays fully invested: scaled down when above 1; when below 1, filled in proportion to each name's room under the model's `weight_cap` (1 without one), never into a name being sold out
    - kept names never trade, so the turnover is at most that of trading the full target; when the traded names lack the room, the full target is traded that day
    - all models
- constraints
  - `models.yaml: weight_cap` (10%) is a setting of the optimizer benchmarks (`mean_variance`, `blb`), enforced by the engine on their targets; the other models (1/N, gbrt, rl) are uncapped
  - weights drift between rebalances and can exceed the cap until the next one
  - a target that breaks a rule stops the run with the offending numbers; the engine never repairs it
- window and folds (`eval/folds.py`)
  - every model is evaluated on the same walk-forward test years 2013–2025 (`eval.yaml: window`, `walk_forward`; `docs/methodology.md`)
  - one provider per test year, the portfolio carried from year to year
  - a window may not start before `clean.fit_end`: the market inputs are scaled with percentiles fitted up to then
- metrics (`eval/metrics.py`)
  - CAGR, annualized volatility, Sharpe and Sortino (excess over `rf`), max drawdown, Calmar, average turnover per year
  - 252 trading days per year; standard deviations with `ddof=1`
- diagnostics of a scored model (`eval/metrics.py`, computed in the same walk-forward pass)
  - Rank IC: at each decision day, the Spearman correlation over today's members between the score and the realized excess return to the model's next decision day (`market.forward`; the holding period, monthly for the benchmarks); the last decision of the window has no next one and is left out
  - `rank_ic`: mean over the decision days; `rank_ic_t`: mean / std · √days
  - feature importance, per input column (not per group): `importance.<input>` = mean drop of the Rank IC when that input is set to 0 on today's members, the model held fixed
    - the first GKX measure ("setting all values of predictor j to zero, while holding the remaining model estimates fixed", [gu-2020-empirical-asset-pricing-ml] Sec. 1.9) with the Rank IC for the R², so one scale-free number for a forecast, a posterior mean or a policy weight
    - out of sample (test years): it measures what generalizes, unlike in-sample impurity importance, which favours overfit splits
    - 0 is the cross-sectional median of a ranked input, the value `clean` gives a missing one: the information leaves without moving the input off its distribution; deterministic, no permutation repeats
    - one extra score per input per decision day, no refit
    - negative: the score ranks better without the input
    - correlated inputs share credit (`ret_n`, `short_term_reversal`, `momentum`): zeroing one understates what the group carries
- significance (`report`)
  - Sharpe difference test of Ledoit & Wolf (2008) [ledoit-2008-robust-sharpe-ratio-testing] Sec. 3.1, HAC version (financetoolkit `get_sharpe_ratio_difference`, Newey–West kernel), on the paired daily excess returns
  - pairs follow `models.yaml`: each model vs `equal_weight` and the S&P500 (`vs reference`), each variant vs the entry its `model` key names (`variant vs base`)
  - plain p-value per pair, as in the portfolio-comparison literature: few comparisons, fixed in advance
- outputs
  - daily record (`ret` net of costs, `turnover`, `cost`, `invested`) and the weights after each trade → MLflow run (`experiments/mlruns`)
  - scored models: `ic.parquet` (Rank IC per decision day: `score`, then one column per zeroed input) and the metrics `rank_ic`, `rank_ic_t`, `importance.<input>`; `report` adds the IC columns and a feature × model importance table

## Training and evaluation

- `factor-weaver train [MODEL ...]`
  - for every model with a `fit` and every fold: fit into `experiments/models/<name>/<year>/`
  - `state.json`: the panel hash, spec and fold scheme the fit depends on; `done`: the fit finished
  - only the spec keys `fit` reads must match the current config (`Model.fit_keys`, default the whole spec): gbrt is not refitted for a new `fees_bps`, rl is (costs enter its reward)
  - a finished fold is skipped; an unfinished one is fitted again in place, so a model can continue from what it saved
  - a fold fitted with another panel or config is never reused or deleted silently: `--refresh` refits it
  - the folds of all named models are fitted in parallel, one process per core (joblib); they are independent
- `factor-weaver eval [MODEL ...]`
  - never trains; a trainable model that is not trained on the current panel and config is an error when named, skipped with a warning otherwise
  - models run in parallel, one process each; MLflow runs are logged from the main process as each finishes, in order
- models without a `fit` (1/N, mean-variance, blb) have nothing to train: they estimate from the data up to each rebalance
- inputs and variants
  - `inputs`: groups of `engine.market.INPUTS` — `ret`, `technical`, `fundamental`, `fund_date`, `behavioral`, `market`; every feature model (gbrt, blb, rl) defaults to the same 12 stock characteristics, `technical`, `fundamental` and `behavioral`
    - no `market` (one value per day: gbrt would time the market, blb's ranked exposure is zero for every stock)
    - no `ret` (today's return) or `fund_date` (age of the report in force): not predictors in GKX or Kolm–Ritter, state signals for the RL policy at most; dropping them changed the Sharpe of gbrt and blb in opposite directions in 2010–2012 and 2013–2025
  - a variant is a `models.yaml` entry whose `model` names a base entry: it inherits that entry and overrides only the keys it sets, engine keys included (`fees_bps`, `rebalance`, `no_trade_band`); its own fitted folds and MLflow run, under its own name
  - `mean_variance_Q`, `gbrt_Q`, `blb_Q`: quarterly rebalance, the cost and turnover sensitivity; the monthly entries are the replications (GKX horizon)
    - in a scratch sweep (2010–2012 development window, 2013–2025 test window) quarterly trading cut gbrt and blb turnover from 17–19 to about 5.5 per year (cost about 1.8% → 0.5% per year), with Sharpe changes inside the noise
  - `mean_variance_no_fees`, `gbrt_no_fees`, `blb_no_fees`: `fees_bps: 0`, the signal before costs
  - `gbrt_no_behavioral`, `blb_no_behavioral`: `technical` and `fundamental` only, the value of attention and sentiment (the research question)
  - `gbrt_*_only`, `blb_*_only` (`technical`, `fundamental`, `ret`): one input group alone, what each carries on its own; `ret` alone is the one-day return rank, a short-term reversal or momentum bet, not a GKX or Kolm–Ritter predictor
  - `rl_market`: the default inputs plus `market`
  - selection: variants were kept for a reason that holds in both windows, never for the test-window Sharpe (13 years: standard error about 0.28)
    - dropped as noise or worse in both windows: mean_variance lookback 252/756 days and caps 5%/20%, a gbrt top-quintile portfolio, blb view confidence 0.1 (turnover 17 → 16 per year; `tau` scales V and Ω alike, so it leaves the posterior mean unchanged)

## equal_weight — 1/N

- naive diversification baseline; the natural benchmark for optimizing models: none of 14 consistently beats it out of sample
- replicates [demiguel-2009-optimal-vs-naive-diversification] (1/N, rebalanced monthly)
- 1/N on each current member at each rebalance; no inputs
- config (`models.yaml`): none
- deviations: individual stocks of the top-50 quarterly universe vs diversified portfolios and indices; net-of-cost engine with no-trade band vs gross Sharpe ratios (50 bps only in the paper's return-loss measure)

## index_buy_hold — S&P500

- passive market reference; not a weight provider, since the index is not a tradable asset of the engine
- `mkt_ret` (`^SP500TR`) over the same days, one 10 bps purchase on the first day, never traded again
- `^SP500TR` is the total-return index (dividends reinvested), consistent with the dividend-adjusted stock prices
- needs no `models.yaml` entry; evaluated and reported like a model

## mean_variance

- classical optimization baseline; inherits the estimation-error sensitivity that 1/N exploits
- long-only mean-variance of [markowitz-1952-portfolio-selection] (X_i ≥ 0, ΣX_i = 1); of its efficient set it holds the max-Sharpe (tangency) point at that day's risk-free rate, which is not in Markowitz (1952): the paper has no riskless asset and leaves the choice on the frontier to the investor
- window: the last `lookback_days` (5y daily) of returns of today's members, including the days before they entered the universe
- eligibility: a stock needs `min_history` (252) returns in the window, the year of history momentum and volatility already require; otherwise its weight is 0
  - at entry DD (2017-10) had 20 days of history, KHC (2015-10) 62, ABBV (2013-04) 75
- moments: sample mean and Ledoit-Wolf covariance (sklearn) on the days all eligible stocks have a return
  - one recent listing therefore shortens the window for all: 83 of the 156 monthly problems of 2013–2025 use fewer than 1,260 days, the shortest 252
- risk-free rate: that day's `rf`, annualized
- optimizer: shared `optimize.tangency` under its `weight_cap`
  - max-Sharpe always, no fallback objective: if no stock beats the risk-free rate or the cap cannot be met, PyPortfolioOpt raises and the run stops
  - solver noise outside `[0, weight_cap]` (up to ~4e-6 over the cap) is clipped and the uncapped names absorb the difference
  - all 156 monthly problems of 2013–2025 solve
- score: the window mean return of each eligible member; no inputs, so a Rank IC and no feature importance
- config: `lookback_days`, `min_history`, `weight_cap`
- deviations: top-50 quarterly universe; tangency point and `weight_cap`; Ledoit-Wolf covariance [ledoit-2004-well-conditioned-covariance] (sklearn `LedoitWolf`); monthly rebalance; net-of-cost engine

## blb — Black-Litterman-Bayes

- econometric benchmark: factor views integrated into an APT model; Bayesian updating of the factor premia instead of raw estimates
- replicates [kolm-2021-factor-investing-black-litterman-bayes]; derivation [kolm-2017-bayesian-black-litterman]; background [black-1992-global-portfolio-optimization], [he-2002-intuition-black-litterman]
- statistics by skfolio (`CharacteristicsFactorModel` with a `BlackLitterman` factor prior); `blb.py` picks the pieces, forms the views and feeds the shared tangency
- method, at each rebalance day on the market up to it (nothing to fit per fold)
  - APT: r = Xf + ε, ε ~ N(0, D), r = excess returns
  - loadings X: a market intercept plus every stock-level input (`inputs`, the gbrt groups), one factor each, Gaussian-ranked per date over the members (rank → Φ⁻¹, centred; 2021: "Gaussian and centered")
  - factor returns: daily cross-sectional OLS on the previous day's loadings (2017 eq. 27), member rows only; an entrant misses its first day
  - D: exponentially weighted residual variances, `idio_half_life` 175 days, the average data age of the 2017 example's 2-year window
  - F: sample covariance of the factor returns over the expanding history (from 1998)
  - prior: π_f ~ N(ξ, V), V = τF; benchmark-optimal for 1/N (2017 Def. 3 and eq. 20, 2021 eq. 29, least squares)
    - 1/N has exposure 1 to the market factor and 0 to the centred styles, so ξ = δ·F·e_market with δ = mean / variance of the market factor: each premium = its market beta × the historical market premium
    - with views equal to the prior, the tangency is close to 1/N; the residual-risk part D·1/N lies outside the factor span, so it is not exact (least squares, as 2021 allows): a slight tilt toward low residual risk
    - no positive market premium (δ ≤ 0): the run stops, no fallback
  - views: one per factor, market included; a one-month-ahead ARIMA forecast chosen by AICc (pmdarima `auto_arima`) on monthly sums of the factor returns, divided by the mean trading days per month
    - the 2017 procedure (ARIMA, AICc, one step ahead, data known at t) with one step = one holding month
    - AICc often picks a zero-mean model when a monthly premium is not significant: that view is 0
  - Ω = τ·diag(F); τ = 1 gives the 2017 example V = F, ω²ᵢ = vᵢᵢ
  - posterior predictive moments: E[r] = Xξ̃, Cov[r] = D + X(F + Ṽ)X′, Ṽ = (V⁻¹ + Ω⁻¹)⁻¹, ξ̃ = Ṽ(V⁻¹ξ + Ω⁻¹q) (2017 eqs. 22–23 with the minus sign; the printed plus is an error, see the paper notes)
  - weights: today's members with finite moments, annualized, into the shared `optimize.tangency` with rf = 0 (excess returns); a member without a residual variance yet gets 0
- score: the posterior mean Xξ̃ of each member (skfolio `return_distribution_.mu`)
  - an input set to 0 for every member (feature importance) has no exposure after the Gaussian ranking and centring, so its term X_k ξ̃_k (skfolio `factor_model_.loading_matrix`, `factor_mu`) leaves the score; the posterior stays fixed, no refit (a refit per input would cost about 15 × 10.5 min)
  - the factor returns use the previous day's loadings, so today's inputs enter only the forecast: dropping the term is exactly zeroing today's input
- two skfolio fits per rebalance (factor returns for δ and the views, then the posterior; regressions in parallel, `n_jobs`) plus one ARIMA search per factor (in parallel processes, one BLAS thread each): about 10.5 min for 2013–2025 (30 min serial), same numbers
- config: `inputs`, `tau`, `idio_half_life`, `weight_cap`
- deviations
  - top-50 quarterly universe, no industry factors vs 1,800–2,000 stocks with industries
  - views from monthly ARIMA forecasts vs daily (2017) or fixed hindsight views (2021)
  - D exponentially weighted, no floor, vs 2-year windows (2017) or implied-vol blends (2021)
  - 1/N benchmark prior, approximate, vs a zero (2021) or hand-set (2017) prior mean
  - long-only capped tangency vs unconstrained dollar holdings; monthly rebalance; net of costs vs pre-cost
- rejected alternatives
  - de la Torre-Torres et al. (2022): stock-level US, but price-history-only views
  - Dewandaru et al. (2015): US stock-level BL, but Islamic-universe style rotation
  - Soltanabadi et al. (2026): factor views at stock level, but Tehran market
  - Punyaleadtip et al. (2023): ML views — overlaps gbrt's role

## gbrt — gradient-boosted regression trees

- ML benchmark on the RL model's stock-level features; tests whether RL adds value over supervised ML + optimization
- replicates Gu, Kelly & Xiu (2020) GBRT+H (Algorithm 4, Internet Appendix B.2; hyperparameters Internet Appendix Table A.5) and its prediction-sorted decile portfolios (Section 2.4)
- samples (`gbrt.samples`)
  - one per member and rebalance day; inputs = the `Market.x` columns of the `inputs` groups, already rank-normalized per date by `clean` (the GKX standardization)
  - no market group (`rf_n`, `mkt_ret_n`, `vix_n`): the same for every stock on a day, so trees split on it to time the market and every member gets one forecast (the first fit did this in 12 of 13 folds), which a decile sort cannot rank; GKX use macro predictors only interacted with characteristics, never alone
  - target = the stock's return from the close of the rebalance day to the close of the next one, minus the risk-free return over the same days; days without a return after a delisting count as cash at 0%, as in the engine
  - a target must end inside its own segment (training or validation), so the last month of each is dropped
- model: sklearn `GradientBoostingRegressor` = GKX Algorithm 4 (start from 0, depth-L trees on the loss gradient, step ν, no subsampling), Huber loss with ξ = the 99.9% quantile
- tuning (`train`, once per fold)
  - grid per Table A.5: depth L ∈ {1, 2}, learning rate ν ∈ {0.01, 0.1}, B ≤ 1000 trees
  - each (L, ν) is estimated on the training years once; every B is scored on the validation years with staged predictions; lowest validation MSE wins
  - the winner is refitted on the training years with its B; never on training + validation (GKX)
  - saved per fold: `model.pkl` and `tuning.json` (validation MSE of each (L, ν) at its best B, the choice, validation R²oos against a zero forecast, target length, row counts)
- portfolio (`make`), GKX Section 2.4
  - at each rebalance, today's members are sorted on their forecasts; the top decile (forecast at or above the 90th percentile: 5 of 49 or 50 names, ties at the breakpoint included) is held equally weighted
  - every member is sorted, as GKX sort every stock with a forecast: no return history needed
  - score: the forecast of each member
  - equal weights (GKX Internet Appendix Table A.9, "perhaps more natural" since the loss weights every stock's error equally); no `weight_cap`
- config: `depth`, `learning_rate`, `trees`, `huber_quantile`, `inputs`
- deviations: composites vs GKX's 94 characteristics; no macro predictors (GKX: 8, interacted with every characteristic); top-50 large-cap vs all CRSP; 3 vs 12 validation years; sklearn vs GKX's Bühlmann & Hothorn (2007) implementation, and sklearn re-sets the Huber threshold each stage; long-only equal-weighted top decile vs GKX's value-weighted (Table 7; equal-weighted Table A.9) top-minus-bottom decile spread; costs net (GKX gross, GBRT spread turnover 143.5% per month, Table 8)
- GKX predictability is strongest in microcaps (Jo et al., 2026; [avramov-2023-machine-learning-economic-restrictions]: NN3 value-weighted spread alpha 0.92% → 0.31% per month without microcaps); the top-50 large-cap universe makes this a conservative test

## rl (placeholder)

- the thesis model; training machinery in `models/rl/` (env, model, ppo) per `docs/methodology.md`
- rebalances daily (native cadence; benchmarks monthly): monthly steps leave ~200 training decisions, too few for PPO; costs enter the reward
- `models/rl/env.py`: a loop over the engine functions (`rebalance`, then `mark` and `net` of the next day), so training pays exactly what evaluation pays
- `models/rl/ppo.py` (`fit`): one policy per fold, each warm-started from the previous fold's selected checkpoint; resumable mid-fold (`last.pt`); the checkpoint is selected on the validation years through `engine.backtest.run` (`best.pt`)
- `models/rl/policy.py` (`make`): the trained policy as a provider — the mean of its Dirichlet → the engine treats it identically to the benchmarks
  - a `Scored` provider: the score is the mean Dirichlet weight given the observation (held weights included), allocate is the identity; Rank IC (daily, to the next decision) and feature importance as for the benchmarks
- config: `inputs`, `rebalance`, `seed` (several seeds are optional: one more `models.yaml` entry each)
