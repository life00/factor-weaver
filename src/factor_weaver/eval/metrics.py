"""Performance metrics of a daily record from the shared engine, and the signal metrics of a
model's score (models.Scored)."""

import numpy as np
import pandas as pd

from factor_weaver.engine.market import YEAR

METRICS = ("cagr", "volatility", "sharpe", "sortino", "max_drawdown", "calmar", "avg_turnover")
SIGNAL = ("rank_ic", "rank_ic_t")  # plus importance.<input> per model input


def rank_ic(scores: np.ndarray, realized: np.ndarray) -> np.ndarray:
    """Spearman correlation of each score row [K, N] with the realized returns [N], over the
    stocks that have both."""
    return pd.DataFrame(scores.T).corrwith(pd.Series(realized), method="spearman").to_numpy()


def signal(ic: pd.DataFrame) -> dict[str, float]:
    """Signal metrics from the Rank IC of each decision day: column `score` for the model's
    score, one column per input for the score with that input set to 0.

    - rank_ic: mean IC of the score
    - rank_ic_t: rank_ic / std(IC, ddof=1) * sqrt(days)
    - importance.<input>: mean drop of the IC when the input is 0 (its cross-sectional median)
      on the decision day, the model held fixed; negative when the input hurts out of sample
      ([gu-2020-empirical-asset-pricing-ml] Sec. 1.9, with the Rank IC for the R²)
    """
    s = ic["score"]
    out = {"rank_ic": s.mean(), "rank_ic_t": s.mean() / s.std(ddof=1) * np.sqrt(s.count())}
    out |= {f"importance.{c}": (s - ic[c]).mean() for c in ic.columns.drop("score")}
    return {k: float(v) for k, v in out.items()}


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
