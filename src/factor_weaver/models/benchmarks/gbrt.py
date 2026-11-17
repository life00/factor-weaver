"""GBRT (gradient-boosted regression trees) benchmark: the return forecasts of Gu, Kelly &
Xiu (2020) fed into the mean-variance step of Ma et al. (2021). Placeholder: interface only.

Uses the same inputs as the RL policy, so it tests whether RL adds value over supervised
forecasting plus optimization on an identical information set.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from factor_weaver.engine.market import Market
from factor_weaver.eval.folds import Fold

if TYPE_CHECKING:
    from factor_weaver.models import Provider


def fit(spec: dict[str, Any], market: Market, fold: Fold, path: Path) -> None:
    """Fit and tune the forecaster of one fold and save it under `path`.

    Planned method [gu-2020-empirical-asset-pricing-ml]: monthly cross-sections of member
    rows (Market.x, already rank-normalized by `clean`); target = the stock's excess return
    until the next rebalance, kept only when it ends inside its own segment; sklearn
    GradientBoostingRegressor estimated on the training years, with depth, shrinkage and
    number of trees chosen on the validation years.
    """
    raise NotImplementedError("gbrt")


def make(spec: dict[str, Any], market: Market, fold: Fold, path: Path) -> Provider:
    """Load the fold's forecaster: predicted returns and the shared covariance into the
    shared tangency (benchmarks/optimize.py)."""
    raise NotImplementedError("gbrt")
