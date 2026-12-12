"""Portfolio construction of the optimizer benchmarks: the return window and Ledoit-Wolf
covariance of mean_variance, and the long-only capped tangency it shares with blb (whose
moments come from its own factor model)."""

import numpy as np

from factor_weaver.engine.market import YEAR, Market


def window(market: Market, lookback: int, min_history: int) -> tuple[np.ndarray, np.ndarray]:
    """Today's eligible members and their complete daily returns over the last `lookback` days.

    A member needs `min_history` returns in the window to be eligible, the year of history
    momentum and volatility already require; otherwise its weight is 0. The returns keep the
    days on which every eligible member has one, so one recent listing shortens the window
    for all of them.
    """
    cols = np.flatnonzero(market.member[-1])
    returns = market.ret[-lookback:, cols]
    eligible = (~np.isnan(returns)).sum(0) >= min_history
    returns = returns[:, eligible]
    return cols[eligible], returns[~np.isnan(returns).any(1)]


def covariance(returns: np.ndarray) -> np.ndarray:
    """Annualized Ledoit-Wolf shrinkage covariance of complete daily returns [T, n]."""
    from sklearn.covariance import LedoitWolf  # lazy: slow import

    return LedoitWolf().fit(returns).covariance_ * YEAR


def tangency(mu: np.ndarray, cov: np.ndarray, rf: float, cap: float) -> np.ndarray:
    """Long-only max-Sharpe (tangency) weights with a per-name cap, annualized inputs.

    Max-Sharpe always, no fallback objective: when no asset beats `rf` or the cap cannot be
    met, PyPortfolioOpt raises and the run stops.
    """
    from pypfopt import EfficientFrontier  # lazy: slow import

    frontier = EfficientFrontier(mu, cov, weight_bounds=(0, cap))
    frontier.max_sharpe(risk_free_rate=rf)
    # solver noise outside [0, cap] (up to ~4e-6 over the cap): clip, and the uncapped names
    # absorb the difference, so the target passes the engine's validation
    w = np.clip(frontier.weights, 0, cap)
    free = w < cap
    if w[free].sum() > 0:
        w[free] *= (1 - w[~free].sum()) / w[free].sum()
    return w / w.sum()
