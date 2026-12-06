"""Performance metrics against hand-computed values."""

import numpy as np
import pandas as pd
import pytest

from factor_weaver.eval.metrics import METRICS, metrics, rank_ic, signal


def test_metrics_follow_the_documented_conventions():
    r = np.array([0.10, -0.05, 0.02, -0.10])
    daily = pd.DataFrame({"ret": r, "turnover": [1.0, 0, 0.5, 0]})
    m = metrics(daily, np.full(4, 0.01))
    assert tuple(m) == METRICS
    wealth = 0.95931  # 1.1 * 0.95 * 1.02 * 0.9
    excess = np.array([0.09, -0.06, 0.01, -0.11])
    assert m["cagr"] == pytest.approx(wealth**63 - 1)  # 252 / 4 days
    assert m["volatility"] == pytest.approx(r.std(ddof=1) * 252**0.5)
    assert m["sharpe"] == pytest.approx(excess.mean() / excess.std(ddof=1) * 252**0.5)
    downside = ((0.06**2 + 0.11**2) / 4) ** 0.5
    assert m["sortino"] == pytest.approx(excess.mean() / downside * 252**0.5)
    assert m["max_drawdown"] == pytest.approx(wealth / 1.1 - 1)  # from the peak after day 1
    assert m["calmar"] == pytest.approx(m["cagr"] / -m["max_drawdown"])
    assert m["avg_turnover"] == pytest.approx(1.5 * 63)


def test_a_loss_on_the_first_day_is_a_drawdown():
    daily = pd.DataFrame({"ret": [-0.10, 0.05], "turnover": 0.0})
    assert metrics(daily, np.zeros(2))["max_drawdown"] == pytest.approx(-0.10)


def test_rank_ic_is_spearman_over_the_stocks_with_both():
    realized = np.array([0.03, -0.01, 0.02, np.nan, 0.00])
    scores = np.array(
        [
            [3.0, 1.0, 2.0, 9.0, np.nan],  # same order on the 3 complete stocks
            [-30, 10, -20, 0, 0],  # reversed, in other units
            [1.0, 2.0, 3.0, 4.0, 5.0],  # ranks 1 3 2 4 vs 5 2 4 3 over 0, 1, 2, 4
        ]
    )
    assert rank_ic(scores, realized) == pytest.approx([1, -1, -0.4])


def test_signal_averages_the_ic_and_its_drop_per_input():
    ic = pd.DataFrame({"score": [0.1, 0.3], "momentum": [0.0, 0.1], "size": [0.2, 0.3]})
    s = signal(ic)
    assert s["rank_ic"] == pytest.approx(0.2)
    assert s["rank_ic_t"] == pytest.approx(0.2 / np.std([0.1, 0.3], ddof=1) * 2**0.5)
    assert s["importance.momentum"] == pytest.approx(0.15)
    assert s["importance.size"] == pytest.approx(-0.05)  # the score is better without it
