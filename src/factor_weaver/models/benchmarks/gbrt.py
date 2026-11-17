"""GBRT (gradient-boosted regression trees) benchmark: the GBRT+H return forecasts of
[gu-2020-empirical-asset-pricing-ml] as the expected returns of the shared tangency.

Uses the same inputs as the RL policy, so it tests whether RL adds value over supervised
forecasting plus optimization on an identical information set. scikit-learn's
GradientBoostingRegressor is GKX Algorithm 4 (Internet Appendix B.2: start from 0, depth-L
trees on the loss gradient, step ν, no subsampling) with their Huber loss (ξ = 99.9% quantile,
Table A.5); this module only builds the samples, picks (L, ν, B) on validation and feeds the
optimizer.
"""

from __future__ import annotations

import itertools
import json
import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from factor_weaver.engine.market import INPUTS, YEAR, Market, schedule
from factor_weaver.eval.folds import Fold
from factor_weaver.models.benchmarks.optimize import covariance, tangency, window

if TYPE_CHECKING:
    from factor_weaver.models import Provider


def features(spec: dict[str, Any], market: Market) -> list[int]:
    """The Market.x columns of the <inputs> groups (engine.market.INPUTS).

    The market group (rf, market return, VIX) is left out by default: it is the same for
    every stock on a day, so trees that split on it forecast the market, not the cross-section,
    and the tangency gets one return for all members. GKX use macro predictors only
    interacted with characteristics, never alone [gu-2020-empirical-asset-pricing-ml].
    """
    wanted = {c for group in spec["inputs"] for c in INPUTS[group]}
    return [i for i, c in enumerate(market.inputs) if c in wanted]


def samples(
    market: Market, days: range, rebalance: str, cols: list[int]
) -> tuple[np.ndarray, np.ndarray, float]:
    """Member rows of each rebalance day in `days` whose target ends inside `days`.

    Target: the stock's return from the close of the rebalance day to the close of the next
    one (when the engine trades again), in excess of the risk-free return over the same days.
    Days without a return after a delisting count as cash at 0%, as in the engine. Returns
    the inputs X [n, len(cols)], the targets y [n] and the mean target length in trading days.
    """
    starts = np.flatnonzero(schedule(market.dates, rebalance))
    pairs = [(t, end) for t, end in zip(starts, starts[1:]) if t in days and end in days]
    xs, ys = [], []
    for t, end in pairs:
        members = np.flatnonzero(market.member[t])
        growth = np.nanprod(1 + market.ret[t + 1 : end + 1, members], axis=0)
        xs.append(market.x[t, members][:, cols])
        ys.append(growth - np.prod(1 + market.rf[t + 1 : end + 1]))
    return np.concatenate(xs), np.concatenate(ys), float(np.mean([e - t for t, e in pairs]))


def _model(spec: dict[str, Any], depth: int, rate: float, trees: int) -> Any:
    from sklearn.ensemble import GradientBoostingRegressor  # lazy: slow import

    return GradientBoostingRegressor(
        loss="huber",
        alpha=spec["huber_quantile"],
        init="zero",
        max_depth=depth,
        learning_rate=rate,
        n_estimators=trees,
        random_state=0,
    )


# spec keys fit reads (models.Model.fit_keys): changing any other key needs no refit
FIT_KEYS = ("rebalance", "inputs", "depth", "learning_rate", "trees", "huber_quantile")


def fit(spec: dict[str, Any], market: Market, fold: Fold, path: Path) -> None:
    """Estimate on the training years, choose depth, learning rate and number of trees by
    validation MSE (GKX Sec. 1.1, Appendix E), and save the model under `path`.

    Every ensemble size up to <trees> is scored with staged predictions, so the grid costs
    one fit per (depth, learning rate). The chosen setting is refitted with its number of
    trees (same trees: deterministic).
    """
    cols = features(spec, market)
    x, y, horizon = samples(market, fold.train, spec["rebalance"], cols)
    xv, yv, _ = samples(market, fold.valid, spec["rebalance"], cols)
    grid = []
    for depth, rate in itertools.product(spec["depth"], spec["learning_rate"]):
        staged = _model(spec, depth, rate, spec["trees"]).fit(x, y).staged_predict(xv)
        mse = [float(np.mean((yv - p) ** 2)) for p in staged]
        trees = int(np.argmin(mse)) + 1
        grid.append({"depth": depth, "learning_rate": rate, "trees": trees, "mse": mse[trees - 1]})
    best = min(grid, key=lambda s: s["mse"])
    model = _model(spec, best["depth"], best["learning_rate"], best["trees"]).fit(x, y)
    (path / "model.pkl").write_bytes(pickle.dumps(model))
    tuning = {
        "chosen": best,
        "valid_r2": 1 - best["mse"] / float(np.mean(yv**2)),  # GKX R²oos: against a zero forecast
        "horizon_days": horizon,
        "rows": {"train": len(y), "valid": len(yv)},
        "grid": grid,
    }
    (path / "tuning.json").write_text(json.dumps(tuning, indent=2))


def make(spec: dict[str, Any], market: Market, fold: Fold, path: Path) -> Provider:
    """The fold's forecasts, annualized, as expected returns in the shared tangency, with the
    covariance window of mean_variance (optimize.window)."""
    model = pickle.loads((path / "model.pkl").read_bytes())
    scale = YEAR / json.loads((path / "tuning.json").read_text())["horizon_days"]
    lookback, min_history, cap = spec["lookback_days"], spec["min_history"], spec["weight_cap"]
    inputs = features(spec, market)

    def weights(market: Market, held: np.ndarray) -> np.ndarray:
        cols, returns = window(market, lookback, min_history)
        rf = market.rf[-1] * YEAR
        mu = model.predict(market.x[-1, cols][:, inputs]) * scale + rf
        w = np.zeros(len(market.assets))
        w[cols] = tangency(mu, covariance(returns), rf, cap)
        return w

    return weights
