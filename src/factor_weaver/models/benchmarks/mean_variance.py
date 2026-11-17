"""Mean-variance: Markowitz (1952) max-Sharpe tangency from historical moments."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from factor_weaver.engine.market import YEAR, Market
from factor_weaver.eval.folds import Fold
from factor_weaver.models.benchmarks.optimize import covariance, tangency, window

if TYPE_CHECKING:
    from factor_weaver.models import Provider


def make(spec: dict[str, Any], market: Market, fold: Fold, path: Path) -> Provider:
    """Rolling sample mean and Ledoit-Wolf covariance into the shared tangency; nothing to fit.

    The window is the last <lookback_days> days of the members with <min_history> returns in
    it (optimize.window); the others get weight 0.
    """
    lookback, min_history, cap = spec["lookback_days"], spec["min_history"], spec["weight_cap"]

    def weights(market: Market, held: np.ndarray) -> np.ndarray:
        cols, returns = window(market, lookback, min_history)
        w = np.zeros(len(market.assets))
        w[cols] = tangency(returns.mean(0) * YEAR, covariance(returns), market.rf[-1] * YEAR, cap)
        return w

    return weights
