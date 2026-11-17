"""Shared accounting for training and evaluation: the only place money moves.

One day, in order:
1. forced exits: a holding that is not a member today (rank drop or delisting) was sold at
   yesterday's close, its last available price; the proceeds are cash, which earns nothing;
2. returns: held stocks earn the day's return and their weights drift;
3. rebalance, on the model's schedule: the provider sees the market up to today and the
   held weights, returns target weights, and the trade happens at today's close.

A decision at the close of t earns from t+1. Every trade pays `fee` on its value, forced
sales included, so cost = fee * turnover. Weights are fractions of wealth over Market.assets;
cash is 1 - weights.sum() and no model can choose it. Targets are validated, never repaired.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from factor_weaver.engine.market import Market

COLUMNS = ["ret", "turnover", "cost", "invested"]  # daily record: net return, traded, paid, held


def mark(w: np.ndarray, ret_t: np.ndarray, member_t: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Steps 1-2: (drifted weights, growth of wealth, weight force-sold at yesterday's close)."""
    sold = float(w[~member_t].sum())
    w = np.where(member_t, w, 0.0)
    held = w > 0  # ret_t is NaN for most assets that are not held
    growth = float(w[held] @ ret_t[held])
    if np.isnan(growth):
        raise ValueError("a held stock has no return")
    return np.where(held, w * (1 + ret_t), 0.0) / (1 + growth), growth, sold


def rebalance(
    w: np.ndarray, target: np.ndarray, member_t: np.ndarray, cap: float, band: float
) -> tuple[np.ndarray, float]:
    """Step 3: (weights, value traded), with a per-name no-trade band.

    A name whose weight would change by at most `band` (and is within the cap) keeps its
    drifted weight; the others trade to the target and absorb the difference, so the
    portfolio stays fully invested: scaled down when above 1, or filled in proportion to
    each name's room under the cap when below 1, never past the cap and never into a name
    being sold out. Kept names never trade, so the turnover is at most that of the full
    target. When the traded names lack the room, the whole target is traded.
    """
    if not (
        np.isfinite(target).all()
        and target.min() >= 0
        and abs(target.sum() - 1) <= 1e-9
        and not target[~member_t].any()
        and target.max() <= cap + 1e-6
    ):
        raise ValueError(
            "target weights must be long-only, sum to 1, hold today's members only and respect "
            f"the cap: min {target.min():.3g}, sum {target.sum():.9f}, max {target.max():.4f} "
            f"(cap {cap}), off-member {target[~member_t].sum():.3g}"
        )
    keep = (np.abs(target - w) <= band) & (target != w) & (w <= cap)
    new = np.where(keep, w, target)
    gap = 1 - new.sum()  # within 1e-9, as for targets: rounding, nothing to absorb
    if gap < -1e-9:
        new[~keep] *= (1 - new[keep].sum()) / new[~keep].sum()
    elif gap > 1e-9:
        room = np.where(~keep & (target > 0), cap - new, 0)
        new = new + gap * room / room.sum() if room.sum() >= gap else target
    traded = float(np.abs(new - w).sum())
    return (new, traded) if traded else (w, 0.0)


def net(growth: float, sold: float, traded: float, fee: float) -> float:
    """Net return of one day: fee on the forced sales, the day's growth, fee on the rebalance."""
    return (1 - fee * sold) * (1 + growth) * (1 - fee * traded) - 1


def run(
    market: Market,
    provider: Callable[[Market, np.ndarray], np.ndarray],
    days: range,
    when: np.ndarray,
    w: np.ndarray,
    *,
    fee: float,
    cap: float,
    band: float,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Run a provider over `days`, rebalancing where `when` is set, starting from weights `w`.

    Returns the daily record (ret net of costs, turnover, cost, invested), the weights after
    each trade and the final weights.
    """
    rows, trades = [], {}
    for t in days:
        try:
            w, growth, sold = mark(w, market.ret[t], market.member[t])
            traded = 0.0
            if when[t]:
                target = provider(market.upto(t), w)
                w, traded = rebalance(w, target, market.member[t], cap, band)
                if traded:
                    trades[market.dates[t]] = w
        except Exception as e:
            raise RuntimeError(f"backtest failed on {market.dates[t]:%Y-%m-%d}: {e}") from e
        turnover = sold + traded
        rows.append((net(growth, sold, traded, fee), turnover, fee * turnover, w.sum()))
    index = market.dates[days.start : days.stop]
    daily = pd.DataFrame(rows, index=index, columns=pd.Index(COLUMNS))
    weights = pd.DataFrame(trades, index=market.assets).T
    return daily, weights.loc[:, (weights != 0).any()], w


def buy_and_hold(ret: np.ndarray, fee: float) -> np.ndarray:
    """Net daily returns of buying one series at the first close and never trading again."""
    return np.r_[-fee, ret[1:]]
