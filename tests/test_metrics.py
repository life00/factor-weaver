"""Performance metrics against hand-computed values."""

import numpy as np
import pandas as pd
import pytest

from factor_weaver.eval.metrics import METRICS, metrics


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
