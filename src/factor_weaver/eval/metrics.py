"""Performance metrics of a daily record from the shared engine."""

import numpy as np
import pandas as pd

from factor_weaver.engine.market import YEAR

METRICS = ("cagr", "volatility", "sharpe", "sortino", "max_drawdown", "calmar", "avg_turnover")


def metrics(daily: pd.DataFrame, rf: np.ndarray) -> dict[str, float]:
    """Metrics of net daily returns `daily.ret`, with `rf` the risk-free return on the same days.

    - cagr: prod(1 + r) ** (YEAR / T) - 1
    - volatility: std(r, ddof=1) * sqrt(YEAR)
    - sharpe: mean(r - rf) / std(r - rf, ddof=1) * sqrt(YEAR)
    - sortino: mean(r - rf) / sqrt(mean(min(r - rf, 0) ** 2)) * sqrt(YEAR)
    - max_drawdown: largest fall of wealth below its running peak, negative
    - calmar: cagr / |max_drawdown|
    - avg_turnover: value traded per year as a fraction of wealth, forced sales included
    """
    r = daily["ret"].to_numpy()
    excess = r - rf
    wealth = np.r_[1.0, np.cumprod(1 + r)]
    cagr = wealth[-1] ** (YEAR / len(r)) - 1
    drawdown = (wealth / np.maximum.accumulate(wealth) - 1).min()
    scale = np.sqrt(YEAR)
    out = {
        "cagr": cagr,
        "volatility": r.std(ddof=1) * scale,
        "sharpe": excess.mean() / excess.std(ddof=1) * scale,
        "sortino": excess.mean() / np.sqrt((np.minimum(excess, 0) ** 2).mean()) * scale,
        "max_drawdown": drawdown,
        "calmar": cagr / -drawdown,
        "avg_turnover": daily["turnover"].sum() * YEAR / len(r),
    }
    return {k: float(v) for k, v in out.items()}
