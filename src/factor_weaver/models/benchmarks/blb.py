"""BLB (Black-Litterman-Bayes) benchmark: [kolm-2021-factor-investing-black-litterman-bayes],
derivation in [kolm-2017-bayesian-black-litterman], computed with skfolio.

Econometric benchmark: factor views enter an APT model r = Xf + e through Bayesian updating of
the factor premia instead of raw moment estimates. skfolio does the statistics; this module
picks the pieces, forms the views and feeds the shared tangency:
- loadings X: an intercept (market) plus every stock-level input, Gaussian-ranked per date over
  the members (2021: "Gaussian and centered");
- factor returns: daily cross-sectional OLS on the previous day's loadings (2017 eq. 27);
- residual variances D: exponentially weighted, half-life chosen to match the average data age
  of the 2017 example's 2-year window;
- prior on the premia: benchmark-optimal for 1/N (2017 Def. 3 and eq. 20, 2021 eq. 29, least
  squares): xi = delta * F * e_market, delta = mean / variance of the market factor; V = tau * F;
- views: one per factor, a one-month-ahead ARIMA forecast chosen by AICc on monthly factor
  returns (2017 Sec. 3.3 with one step = one holding month), Omega = tau * diag(F);
- posterior predictive moments X xi~ and D + X(F + V~)X' (2017 eqs. 22-23 with the minus sign,
  2021 eqs. 24-25).
Every estimate uses data up to the rebalance day; nothing is fitted per fold.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from factor_weaver.engine.market import YEAR, Market, features
from factor_weaver.eval.folds import Fold
from factor_weaver.models.benchmarks.optimize import tangency

if TYPE_CHECKING:
    from factor_weaver.models import Decision, Provider

JOBS = -1  # parallel skfolio regressions and ARIMA searches; the numbers equal a serial run
ARIMA = {  # pmdarima auto_arima: order chosen by AICc (2017 Sec. 3.3)
    "information_criterion": "aicc",
    "seasonal": False,
    "suppress_warnings": True,
    "error_action": "ignore",
}


def _model(spec: dict[str, Any], names: list[str], prior: Any) -> Any:
    """The factor model: market intercept first, then one Gaussian-ranked factor per input."""
    from skfolio.descriptor import Passthrough  # lazy: slow imports
    from skfolio.factor_exposure import FixedWeightedFactor, GlobalFactor
    from skfolio.moments import EWVariance
    from skfolio.preprocessing import CSGaussianRankScaler
    from skfolio.prior import CharacteristicsFactorModel

    styles = [
        (
            c,
            FixedWeightedFactor(
                descriptors=[(c, Passthrough(c))],
                outlier_transformer="passthrough",
                scoring_transformer=CSGaussianRankScaler(),
            ),
        )
        for c in names
    ]
    return CharacteristicsFactorModel(
        factors=[("market", GlobalFactor()), *styles],
        regression_mcap_power=0.0,  # OLS
        benchmark_mcap_power=0.0,  # exposures centred on 1/N
        idio_variance_estimator=EWVariance(half_life=spec["idio_half_life"]),
        factor_prior_estimator=prior,
        n_jobs=JOBS,
    )


def _arima(y: np.ndarray) -> float:
    """One-step-ahead forecast of the ARIMA model chosen by AICc."""
    import pmdarima  # lazy: slow import

    return pmdarima.auto_arima(y, **ARIMA).predict(1)[0]


def _views(f: pd.DataFrame) -> np.ndarray:
    """One-month-ahead ARIMA (AICc) forecast of each factor's return, in daily units.

    `f` holds daily factor returns; the current month is incomplete and left out. One process
    per factor, each with one BLAS thread (more oversubscribe the cores).
    """
    from joblib import Parallel, delayed, parallel_config  # lazy, as the other packages

    month = pd.DatetimeIndex(f.index).to_period("M")
    done = month != month[-1]
    monthly = f[done].groupby(month[done]).sum()
    days = pd.Series(1, index=month[done]).groupby(level=0).sum().mean()
    with parallel_config(backend="loky", n_jobs=JOBS, inner_max_num_threads=1):
        q = Parallel()(delayed(_arima)(y.to_numpy()) for _, y in monthly.items())
    return np.asarray(q) / days


def posterior(spec: dict[str, Any], market: Market, views: np.ndarray | None = None) -> Any:
    """The factor model fitted with the BLB factor prior on everything up to today.

    Fitted twice: first for the factor returns behind delta and the views, then with the
    Black-Litterman prior. `views` (daily, one per factor, market first) replaces the ARIMA
    forecasts.
    """
    from skfolio.containers import AssetPanel, Field2D  # lazy: slow imports
    from skfolio.moments import EmpiricalCovariance, EmpiricalMu, EquilibriumMu
    from skfolio.prior import BlackLitterman, EmpiricalPrior

    cols = features(spec["inputs"], market)
    names = [market.inputs[i] for i in cols]
    panel = AssetPanel(
        fields={
            "returns": Field2D(market.ret - market.rf[:, None]),
            **{c: Field2D(market.x[..., i].astype(float)) for c, i in zip(names, cols)},
        },
        observations=market.dates.to_numpy(),
        asset_names=market.assets.to_numpy(dtype=str),
        estimation_mask=market.member,
    )
    empirical = EmpiricalPrior(
        mu_estimator=EmpiricalMu(), covariance_estimator=EmpiricalCovariance()
    )
    first = _model(spec, names, empirical).fit(characteristics=panel)
    f = first.factor_model_.factor_returns_df.dropna()
    delta = f["market"].mean() / f["market"].var()
    if delta <= 0:  # no fallback, as in optimize.tangency
        raise ValueError(f"no positive market premium for the 1/N prior (delta = {delta:.3g})")
    q = _views(f) if views is None else views
    prior = EmpiricalPrior(
        # 1/N has exposure 1 to the market factor and 0 to the centred styles
        mu_estimator=EquilibriumMu(
            risk_aversion=delta,
            weights=np.eye(len(f.columns))[0],
            covariance_estimator=EmpiricalCovariance(),
        ),
        covariance_estimator=EmpiricalCovariance(),
    )
    bl = BlackLitterman(
        views=[f"{c} = {v:.12f}" for c, v in zip(f.columns, q)],
        tau=spec["tau"],
        prior_estimator=prior,
    )
    return _model(spec, names, bl).fit(characteristics=panel)


def make(spec: dict[str, Any], market: Market, fold: Fold, path: Path) -> Provider:
    """Today's members' posterior moments into the shared tangency (rf = 0: excess returns).

    A member without moments (no residual variance yet) gets no weight. The score is the
    posterior mean X ξ̃ of each member. An input made constant across today's members (eval
    zeroing a feature) has no exposure after the Gaussian ranking and centring, so its term
    X_k ξ̃_k leaves the score: the posterior held fixed, no refit.
    """
    from factor_weaver.models import Scored  # lazy: models imports this module

    cols = features(spec["inputs"], market)

    def decide(market: Market, held: np.ndarray) -> Decision:
        model = posterior(spec, market)
        rd, fm = model.return_distribution_, model.factor_model_
        members = np.flatnonzero(market.member[-1])
        terms = fm.loading_matrix[members] * fm.factor_mu  # [n, factors], market first

        def flat(x: np.ndarray) -> np.ndarray:
            return np.r_[False, np.ptp(x[members][:, cols], axis=0) == 0]

        today = flat(market.x[-1])  # already constant: skfolio's exposure stands

        def score(x: np.ndarray) -> np.ndarray:
            s = np.full(len(market.assets), np.nan)
            s[members] = rd.mu[members] - terms[:, flat(x) & ~today].sum(1)
            return s

        def allocate(s: np.ndarray) -> np.ndarray:
            mu, cov = s[members], rd.covariance[np.ix_(members, members)]
            ok = np.isfinite(mu) & np.isfinite(cov).all(1)
            w = np.zeros(len(market.assets))
            w[members[ok]] = tangency(
                mu[ok] * YEAR, cov[np.ix_(ok, ok)] * YEAR, 0.0, spec["weight_cap"]
            )
            return w

        return score, allocate

    return Scored(decide)
