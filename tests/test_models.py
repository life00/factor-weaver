"""Walk-forward folds, the model contract and the basic benchmarks (synthetic)."""

import dataclasses
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_weaver import config, models
from factor_weaver.engine import backtest
from factor_weaver.engine import market as mkt
from factor_weaver.eval import folds
from factor_weaver.eval.folds import Fold
from factor_weaver.models.benchmarks import blb, equal_weight, gbrt, mean_variance, optimize

CFG = {
    "window": {"start": "2013-01-01", "end": "2026-01-01"},
    "walk_forward": {"train_start": "1998-01-01", "valid_years": 3, "refit": "Y"},
    "clean": {"fit_end": "2010-01-01"},
}
DATES = pd.bdate_range("1998-01-01", "2025-12-31")
FOLD = Fold(2020, range(0), range(0), range(0))  # the basic benchmarks ignore the fold


def test_folds_follow_the_walk_forward_scheme():
    fs = folds.folds(CFG, DATES)
    assert [f.year for f in fs] == list(folds.years(CFG)) == list(range(2013, 2026))
    first = fs[0]
    assert (DATES[first.train.start].year, DATES[first.train.stop - 1].year) == (1998, 2009)
    assert (DATES[first.valid.start].year, DATES[first.valid.stop - 1].year) == (2010, 2012)
    assert (DATES[first.test.start].year, DATES[first.test.stop - 1].year) == (2013, 2013)
    for f in fs:  # ordered and disjoint: train, then validation, then the test year
        assert f.train.start == 0 and f.train.stop == f.valid.start
        assert f.valid.stop == f.test.start and len(f.test) > 200
    assert all(a.test.stop == b.test.start for a, b in zip(fs, fs[1:]))  # test years tile


def test_folds_clip_to_the_window_and_reject_a_start_before_fit_end():
    fs = folds.folds(CFG | {"window": {"start": "2014-07-01", "end": "2015-03-01"}}, DATES)
    assert [f.year for f in fs] == [2014, 2015]
    assert DATES[fs[0].test.start] == pd.Timestamp("2014-07-01")
    assert DATES[fs[0].valid.stop - 1].year == 2013  # validation does not follow the window
    assert DATES[fs[1].test.stop - 1] == pd.Timestamp("2015-02-27")
    with pytest.raises(SystemExit, match="clean.fit_end"):
        folds.years(CFG | {"window": {"start": "2009-06-01", "end": "2011-01-01"}})
    cfg = CFG | {"window": CFG["window"].copy()}
    folds.set_window(cfg, None, "2014-01-01")
    assert list(folds.years(cfg)) == [2013] and CFG["window"]["end"] == "2026-01-01"


def test_equal_weight_splits_evenly_over_todays_members(toy_market):
    member = [[True, True, False], [True, False, True]]
    market = toy_market(np.zeros((2, 3)), member)
    weights = equal_weight.make({}, market, FOLD, Path())
    assert weights(market, np.zeros(3)).tolist() == [0.5, 0, 0.5]
    assert weights(market.upto(0), np.zeros(3)).tolist() == [0.5, 0.5, 0]


def test_tangency_is_long_only_capped_and_never_falls_back():
    mu, cov = np.array([0.10, 0.08, 0.02]), np.diag([0.04, 0.03, 0.02])
    w = optimize.tangency(mu, cov, 0.01, 0.5)
    assert w.sum() == pytest.approx(1) and w.min() >= 0 and w.max() <= 0.5 + 1e-6
    assert w[0] > w[2]
    with pytest.raises(ValueError, match="risk-free rate"):  # no asset beats rf: the run stops
        optimize.tangency(mu - 1, cov, 0.01, 0.5)


def test_mean_variance_gives_short_histories_no_weight(toy_market):
    ret = np.random.default_rng(1).normal(0.001, 0.01, (120, 5))
    ret[:40, 3] = np.nan  # 80 returns in the window: eligible
    ret[:110, 4] = np.nan  # listed 10 days ago: below min_history
    market = toy_market(ret, np.ones((120, 5), bool))
    spec = {"lookback_days": 100, "min_history": 60, "weight_cap": 0.5}
    provider = mean_variance.make(spec, market, FOLD, Path())
    w = provider(market, np.zeros(5))
    assert w[4] == 0 and w[:4].max() > 0
    backtest.rebalance(np.zeros(5), w, market.member[-1], 0.5, 0.0)  # a valid target
    score, _ = provider.decide(market, np.zeros(5))  # the window mean, on complete days
    assert score(market.x[-1])[:4] == pytest.approx(ret[40:, :4].mean(0))
    assert np.isnan(score(market.x[-1])[4])


def test_spec_overlays_the_model_entry_and_every_entry_is_registered():
    cfg = config.load("eval", "models")  # the real config files
    engine = {k: cfg[k] for k in models.ENGINE}
    assert models.spec(cfg, "equal_weight") == engine and engine["rebalance"] == "M"
    assert models.spec(cfg, "rl")["rebalance"] == "D"  # the entry wins
    assert models.spec(cfg, "index_buy_hold") == engine  # the reference has no entry
    for name, entry in cfg["models"].items():
        assert models.get(cfg, name) is models.REGISTRY[(entry or {}).get("model", name)]


def test_a_variant_inherits_its_base_entry_and_overrides_its_own_keys():
    cfg = {
        "fees_bps": 10, "no_trade_band": 0.01, "rebalance": "M",
        "models": {
            "gbrt": {"trees": 1000, "inputs": ["ret", "behavioral"]},
            "gbrt_lean": {"model": "gbrt", "inputs": ["ret"], "fees_bps": 0},
        },
    }  # fmt: skip
    assert models.spec(cfg, "gbrt_lean") == {
        "fees_bps": 0, "no_trade_band": 0.01, "rebalance": "M",
        "model": "gbrt", "trees": 1000, "inputs": ["ret"],
    }  # fmt: skip
    assert models.get(cfg, "gbrt_lean") is models.REGISTRY["gbrt"]


def test_features_select_input_groups_in_market_order(toy_market):
    market = dataclasses.replace(
        toy_market(np.zeros((1, 1))), inputs=("ret_n", "momentum", "fund_date_n", "vix_n")
    )
    assert mkt.features(["fund_date", "ret"], market) == [0, 2]
    with pytest.raises(SystemExit, match="unknown input group 'price'"):
        mkt.features(["price"], market)


def _with_inputs(market, x, rf=0.0):
    t = len(market.dates)
    return dataclasses.replace(
        market,
        x=np.asarray(x, np.float32),
        inputs=("momentum", "vix_n")[: x.shape[2]],
        rf=np.full(t, rf),
    )


def test_gbrt_targets_are_excess_returns_to_the_next_rebalance_inside_the_segment(toy_market):
    ret = np.full((70, 2), 0.01)  # Jan-Apr 2020 business days
    market = toy_market(ret)
    starts = np.flatnonzero(mkt.schedule(market.dates, "M"))  # Jan, Feb, Mar, Apr
    ret[starts[1] + 5 :, 1] = np.nan  # S1 delisted after 4 Feb returns: then cash
    market = _with_inputs(toy_market(ret, np.ones((70, 2), bool)), np.ones((70, 2, 1)), 0.001)
    x, y, horizon = gbrt.samples(market, range(starts[3]), "M", [0])
    jan, feb = starts[1] - starts[0], starts[2] - starts[1]
    assert len(x) == len(y) == 4  # Jan and Feb; Mar ends on Apr's first day, outside the segment
    assert y == pytest.approx(
        [1.01**jan - 1.001**jan] * 2 + [1.01**feb - 1.001**feb, 1.01**4 - 1.001**feb]
    )
    assert horizon == (jan + feb) / 2


def test_gbrt_fits_on_training_tunes_on_validation_and_holds_the_top_decile(toy_market, tmp_path):
    rng = np.random.default_rng(2)
    t, n = 750, 30  # three years of business days from 2020
    signal = rng.uniform(-1, 1, n)
    ret = 0.0005 + 0.001 * signal + rng.normal(0, 0.01, (t, n))
    x = np.broadcast_to(np.stack([signal, rng.uniform(-1, 1, n)], 1), (t, n, 2))
    market = _with_inputs(toy_market(ret), x)
    fold = Fold(2023, range(0, 500), range(500, t), range(0))
    spec = {
        "rebalance": "M", "depth": [1], "learning_rate": [0.1], "trees": 20,
        "inputs": ["technical"], "huber_quantile": 0.999,
    }  # fmt: skip
    gbrt.fit(spec, market, fold, tmp_path)
    tuning = json.loads((tmp_path / "tuning.json").read_text())
    assert 1 <= tuning["chosen"]["trees"] <= 20 and tuning["rows"]["train"] > 0
    assert mkt.features(spec["inputs"], market) == [0]  # momentum only: no market group
    provider = gbrt.make(spec, market, fold, tmp_path)
    w = provider(market, np.zeros(n))
    held = np.flatnonzero(w)
    assert len(held) >= 3 and w[held] == pytest.approx(1 / len(held))  # top decile of 30, 1/k
    assert signal[held].min() > np.median(signal)  # the forecasts follow the signal
    backtest.rebalance(np.zeros(n), w, market.member[-1], 1.0, 0.0)  # a valid uncapped target
    score, _ = provider.decide(market, np.zeros(n))  # the score is the forecast
    model = pickle.loads((tmp_path / "model.pkl").read_bytes())
    assert np.array_equal(score(market.x[-1]), model.predict(market.x[-1][:, [0]]))


BLB = {"inputs": ["technical"], "tau": 1.0, "idio_half_life": 175, "weight_cap": 0.1}
BLB_INPUTS = ("momentum", "volatility", "size")


def _apt_market(toy_market, seed, idio, t=700, n=60):
    """Excess returns from an intercept plus three characteristics; every stock a member."""
    rng = np.random.default_rng(seed)
    x = np.clip(rng.uniform(-1, 1, (n, 3)) + rng.normal(0, 0.05, (t, n, 3)), -1, 1)
    f = rng.normal([4e-4, 2e-4, -1e-4, 1e-4], 3e-3, (t, 4))
    loads = np.concatenate([np.ones((t, n, 1)), x], 2)
    ret = np.vstack([np.zeros(n), np.einsum("tnk,tk->tn", loads[:-1], f[1:])])
    market = toy_market(ret + rng.normal(0, 1, (t, n)) * idio, start="2019-01-01")
    return dataclasses.replace(market, x=x.astype(np.float32), inputs=BLB_INPUTS)


@pytest.mark.filterwarnings("ignore")
def test_blb_moments_match_the_closed_form(toy_market):
    market = _apt_market(toy_market, 0, np.random.default_rng(9).uniform(0.005, 0.02, 60))
    q = np.array([3e-4, 1e-4, -2e-4, 0.0])
    model = blb.posterior(BLB, market, views=q)
    fm, prior = model.factor_model_, model.factor_prior_estimator_.prior_estimator_
    factors = ["market", *BLB_INPUTS]
    xi, cov_f = prior.return_distribution_.mu, prior.return_distribution_.covariance
    mkt = fm.factor_returns_df[factors].dropna()["market"]
    assert xi == pytest.approx(mkt.mean() / mkt.var() * cov_f[:, 0])  # 1/N prior: delta F e_mkt
    inv = np.linalg.inv
    v, omega = BLB["tau"] * cov_f, np.diag(np.diag(BLB["tau"] * cov_f))
    v_post = inv(inv(v) + inv(omega))
    xi_post = v_post @ (inv(v) @ xi + inv(omega) @ q)
    x = np.stack([fm.exposures_df[k].iloc[-1].to_numpy() for k in factors], 1)
    d = np.asarray(fm.idio_variances)[-1]
    rd = model.return_distribution_  # posterior predictive, 2017 eqs. 22-23 with the minus sign
    assert rd.mu == pytest.approx(x @ xi_post, rel=1e-8, abs=1e-14)
    cov = x @ (cov_f + v_post) @ x.T + np.diag(d)
    assert rd.covariance == pytest.approx(cov, rel=1e-8, abs=1e-16)


@pytest.mark.filterwarnings("ignore")
def test_blb_views_equal_to_the_prior_hold_about_equal_weights(toy_market):
    market = _apt_market(toy_market, 1, 0.01)  # equal residual risk: 1/N is a priori optimal
    model = blb.posterior(BLB, market, views=np.zeros(4))
    xi = model.factor_prior_estimator_.prior_estimator_.return_distribution_.mu
    rd = blb.posterior(BLB, market, views=xi).return_distribution_
    w = optimize.tangency(rd.mu * mkt.YEAR, rd.covariance * mkt.YEAR, 0.0, BLB["weight_cap"])
    assert np.abs(w - 1 / 60).max() < 0.25 / 60


def test_blb_views_are_monthly_forecasts_in_daily_units():
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2015-01-01", "2021-03-10")  # March 2021 is incomplete
    c = np.array([4e-4, -2e-4])
    f = pd.DataFrame(c + rng.normal(0, 2e-4, (len(dates), 2)), dates, ["market", "momentum"])
    f.loc["2021-03"] = 1.0  # the incomplete month must not enter the forecast
    assert blb._views(f) == pytest.approx(c, abs=3e-5)


@pytest.mark.filterwarnings("ignore")
def test_blb_provider_returns_a_valid_target_and_parallel_equals_serial(toy_market, monkeypatch):
    market = _apt_market(toy_market, 2, 0.01, t=400)
    w = blb.make(BLB, market, FOLD, Path())(market, np.zeros(60))
    backtest.rebalance(np.zeros(60), w, market.member[-1], 0.1, 0.0)  # long-only, sum 1, cap
    monkeypatch.setattr(blb, "JOBS", 1)  # skfolio regressions and ARIMA searches in-process
    assert np.array_equal(blb.make(BLB, market, FOLD, Path())(market, np.zeros(60)), w)


@pytest.mark.filterwarnings("ignore")
def test_blb_score_is_the_posterior_mean_and_a_flat_input_drops_its_term(toy_market, monkeypatch):
    market = _apt_market(toy_market, 2, 0.01, t=400)
    monkeypatch.setattr(blb, "_views", lambda f: np.full(f.shape[1], 1e-4))  # no ARIMA
    score, _ = blb.make(BLB, market, FOLD, Path()).decide(market, np.zeros(60))
    model = blb.posterior(BLB, market)
    rd, fm = model.return_distribution_, model.factor_model_
    assert list(fm.factor_names) == ["market", *BLB_INPUTS]
    assert np.array_equal(score(market.x[-1]), rd.mu)  # exact: the weights do not change
    x = market.x[-1].copy()
    x[:, 1] = 0.0  # volatility zeroed: its factor (market first) leaves the posterior mean
    term = fm.loading_matrix[:, 2] * fm.factor_mu[2]
    assert np.abs(term).max() > 0 and score(x) == pytest.approx(rd.mu - term, abs=1e-15)
