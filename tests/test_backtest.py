"""Shared accounting: forced exits, costs, drift, schedules (synthetic, hand-computed)."""

import numpy as np
import pandas as pd
import pytest

from factor_weaver.engine import backtest
from factor_weaver.engine.market import Market, schedule

FEE = 0.001


def equal(market: Market, held: np.ndarray) -> np.ndarray:
    return market.member[-1] / market.member[-1].sum()


def test_mark_drifts_weights_and_sells_leavers_at_yesterdays_close():
    w = np.array([0.5, 0.3, 0.0])  # 0.2 in cash
    ret = np.array([0.10, -0.50, np.nan])  # S1 left: its -50% is not earned; S2 has no price
    w, growth, sold = backtest.mark(w, ret, np.array([True, False, False]))
    assert sold == pytest.approx(0.3)
    assert growth == pytest.approx(0.05)  # only S0 earns; cash and the proceeds earn nothing
    assert w == pytest.approx([0.55 / 1.05, 0, 0])


def test_mark_rejects_a_held_stock_without_a_return():
    with pytest.raises(ValueError, match="no return"):
        backtest.mark(np.array([1.0]), np.array([np.nan]), np.array([True]))


def test_rebalance_trades_one_side_from_cash_and_respects_the_band():
    member = np.array([True, True, False])
    w, traded = backtest.rebalance(np.zeros(3), np.array([0.5, 0.5, 0]), member, 0.5, 0.0)
    assert traded == pytest.approx(1.0)  # buying from cash is one side, not two
    held = np.array([0.52, 0.48, 0])
    w, traded = backtest.rebalance(held, np.array([0.5, 0.5, 0]), member, 0.6, 0.05)
    assert traded == 0 and w is held  # every change is inside the band


def test_band_holds_small_changes_and_traded_names_absorb_the_difference():
    member, target = np.ones(4, bool), np.array([0.40, 0.30, 0.20, 0.10])
    held = np.array([0.34, 0.27, 0.17, 0.22])  # 1 and 2 within 0.05 of target: held
    w, traded = backtest.rebalance(held, target, member, 0.4, 0.05)
    assert w == pytest.approx([0.40, 0.27, 0.17, 0.16])  # 0 is at the cap: 3 gets the 0.06
    assert traded == pytest.approx(0.12) and traded < np.abs(target - held).sum()
    target, held = np.array([0.32, 0.30, 0.30, 0.08]), np.array([0.20, 0.33, 0.32, 0.15])
    w, _ = backtest.rebalance(held, target, member, 0.5, 0.05)
    assert w == pytest.approx([0.28, 0.33, 0.32, 0.07])  # above 1: traded names scaled down
    target, held = np.array([0.40, 0.40, 0.20, 0]), np.array([0.30, 0.37, 0.18, 0.15])
    w, _ = backtest.rebalance(held, target, member, 0.4, 0.05)
    assert w == pytest.approx(target)  # no room: 0 is capped, 3 is sold out
    held = np.array([0.42, 0.38, 0.20, 0])  # 0 drifted above the cap: traded despite the band
    w, _ = backtest.rebalance(held, target, member, 0.4, 0.05)
    assert w == pytest.approx([0.40, 0.38, 0.22, 0])  # 1 held, 2 absorbs the 0.02
    held = np.full(10, 0.1) + np.r_[0.004, -0.004, np.zeros(8)] + 1e-17  # all inside the band
    w, traded = backtest.rebalance(held, np.full(10, 0.1), np.ones(10, bool), 0.2, 0.01)
    assert traded == 0 and w is held  # rounding in the sum is not a gap to fill


@pytest.mark.parametrize(
    "target",
    [
        [0.6, 0.4, 0],  # above the cap
        [0.5, 0.4, 0],  # does not sum to 1
        [0.5, 0, 0.5],  # weight on a non-member
        [1.5, -0.5, 0],  # short
        [np.nan, 0.5, 0],
    ],
)
def test_rebalance_rejects_invalid_targets(target):
    with pytest.raises(ValueError, match="target weights"):
        backtest.rebalance(np.zeros(3), np.array(target), np.array([True, True, False]), 0.5, 0.0)


def test_net_charges_the_fee_on_forced_sales_and_on_the_rebalance():
    assert backtest.net(0.05, 0.3, 0.2, FEE) == pytest.approx(0.9997 * 1.05 * 0.9998 - 1)


def test_run_monthly_across_a_forced_exit(toy_market):
    nan = np.nan
    ret = [
        [0, 0, 0],  # day 0: buy 1/3 each at the close
        [0.10, 0, -0.10],
        [0, 0, 0],
        [0, 0, nan],  # S2 is gone: sold at the close of day 2
        [0, 0.20, nan],  # rebalance into the two members left
        [0, 0, nan],
    ]
    when = np.array([True, False, False, False, True, False])
    daily, weights, w = backtest.run(
        toy_market(ret), equal, range(6), when, np.zeros(3), fee=FEE, cap=0.5, band=0.0
    )
    assert daily["turnover"].tolist() == pytest.approx([1, 0, 0, 0.3, 0.28125, 0])
    assert daily["cost"].tolist() == pytest.approx((FEE * daily["turnover"]).tolist())
    assert daily["ret"].iloc[0] == pytest.approx(-FEE)
    assert daily["ret"].iloc[3] == pytest.approx(-FEE * 0.3)
    assert daily["invested"].iloc[3] == pytest.approx(0.7)  # the proceeds wait in cash
    assert daily["ret"].iloc[4] == pytest.approx((1 + 0.2 / 3) * (1 - FEE * 0.28125) - 1)
    assert weights.index.tolist() == [daily.index[0], daily.index[4]]  # trade days only
    assert w == pytest.approx([0.5, 0.5, 0])


def test_run_shows_the_provider_only_the_past_and_the_weights_held(toy_market):
    seen = []

    def provider(market: Market, held: np.ndarray) -> np.ndarray:
        seen.append((len(market.dates), held))
        return equal(market, held)

    market = toy_market(np.full((4, 2), 0.01))
    backtest.run(market, provider, range(1, 4), np.ones(4, bool), np.zeros(2), fee=0, cap=1, band=0)
    assert [n for n, _ in seen] == [2, 3, 4]  # on day t the market has t + 1 rows
    assert seen[0][1].sum() == 0 and seen[1][1] == pytest.approx([0.5, 0.5])


def test_zero_fee_daily_equal_weight_earns_the_mean_member_return(toy_market):
    ret = np.random.default_rng(0).normal(0, 0.01, (30, 5))
    ret[:, 4] = np.nan  # never priced, never a member: its NaN must not leak
    daily, _, _ = backtest.run(
        toy_market(ret), equal, range(30), np.ones(30, bool), np.zeros(5), fee=0, cap=1, band=0
    )
    assert daily["ret"].iloc[0] == 0  # in cash until the first close
    assert daily["ret"].iloc[1:].to_numpy() == pytest.approx(ret[1:, :4].mean(1))


def test_run_reports_the_day_of_a_failure(toy_market):
    def short(market: Market, held: np.ndarray) -> np.ndarray:
        return np.array([2.0, -1.0])

    with pytest.raises(RuntimeError, match="2020-01-01.*target weights"):
        backtest.run(
            toy_market(np.zeros((3, 2))), short, range(3), np.ones(3, bool), np.zeros(2),
            fee=0, cap=1, band=0,
        )  # fmt: skip


def test_buy_and_hold_pays_once():
    assert backtest.buy_and_hold(np.array([0.5, 0.01, -0.02]), FEE).tolist() == [-FEE, 0.01, -0.02]


def test_schedule_marks_the_first_trading_day_of_each_period():
    dates = pd.bdate_range("2020-01-01", "2020-07-10")
    assert schedule(dates, "D").all()
    assert dates[schedule(dates, "M")].strftime("%m-%d").tolist() == [
        "01-01", "02-03", "03-02", "04-01", "05-01", "06-01", "07-01",
    ]  # fmt: skip
    assert dates[schedule(dates, "Q")].strftime("%m-%d").tolist() == ["01-01", "04-01", "07-01"]
    week = dates[schedule(dates, "W")]
    assert week[0] == dates[0] and (week[1:].dayofweek == 0).all()
