"""Mean-variance: Markowitz (1952) max-Sharpe tangency from historical moments."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from factor_weaver.engine.market import YEAR, Market
from factor_weaver.eval.folds import Fold
from factor_weaver.models.benchmarks.optimize import covariance, tangency

if TYPE_CHECKING:
    from factor_weaver.models import Provider


def make(spec: dict[str, Any], market: Market, fold: Fold, path: Path) -> Provider:
    """Rolling sample mean and Ledoit-Wolf covariance into the shared tangency; nothing to fit.

    The window is the last <lookback_days> days. A stock needs <min_history> returns in it
    to be eligible, the year of history momentum and volatility already require; otherwise
    its weight is 0. The moments use the days on which every eligible stock has a return,
    so one recent listing shortens the window for all of them.
    """
    lookback, min_history, cap = spec["lookback_days"], spec["min_history"], spec["weight_cap"]

    def weights(market: Market, held: np.ndarray) -> np.ndarray:
        cols = np.flatnonzero(market.member[-1])
        window = market.ret[-lookback:, cols]
        eligible = (~np.isnan(window)).sum(0) >= min_history
        window = window[:, eligible]
        window = window[~np.isnan(window).any(1)]
        w = np.zeros(len(market.assets))
        w[cols[eligible]] = tangency(
            window.mean(0) * YEAR, covariance(window), market.rf[-1] * YEAR, cap
        )
        return w

    return weights
