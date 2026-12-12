"""Mean-variance: max-Sharpe point of the long-only Markowitz (1952) frontier from past moments."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from factor_weaver.engine.market import YEAR, Market
from factor_weaver.eval.folds import Fold
from factor_weaver.models.benchmarks.optimize import covariance, tangency, window

if TYPE_CHECKING:
    from factor_weaver.models import Decision, Provider


def make(spec: dict[str, Any], market: Market, fold: Fold, path: Path) -> Provider:
    """Rolling sample mean and Ledoit-Wolf covariance into the shared tangency; nothing to fit.

    The window is the last <lookback_days> days of the members with <min_history> returns in
    it (optimize.window); the others get weight 0. The score is the daily mean return of each
    eligible member over the window: no inputs.
    """
    from factor_weaver.models import Scored  # lazy: models imports this module

    lookback, min_history, cap = spec["lookback_days"], spec["min_history"], spec["weight_cap"]

    def decide(market: Market, held: np.ndarray) -> Decision:
        cols, returns = window(market, lookback, min_history)
        mean = np.full(len(market.assets), np.nan)
        mean[cols] = returns.mean(0)

        def allocate(s: np.ndarray) -> np.ndarray:
            w = np.zeros(len(market.assets))
            w[cols] = tangency(s[cols] * YEAR, covariance(returns), market.rf[-1] * YEAR, cap)
            return w

        return lambda x: mean, allocate

    return Scored(decide)
