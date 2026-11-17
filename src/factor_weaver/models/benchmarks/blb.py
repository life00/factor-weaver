"""BLB (Black-Litterman-Bayes) benchmark: Kolm & Ritter (2021), derivation in Kolm & Ritter
(2017). Placeholder: interface only.

Econometric benchmark: factor views enter an APT model through Bayesian updating instead
of raw moment estimates.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from factor_weaver.engine.market import Market
from factor_weaver.eval.folds import Fold

if TYPE_CHECKING:
    from factor_weaver.models import Provider


def make(spec: dict[str, Any], market: Market, fold: Fold, path: Path) -> Provider:
    """Posterior moments into the shared tangency (benchmarks/optimize.py); nothing to fit.

    Planned method (paper eqs. 24-27, 29): APT r = Xf + e, e ~ N(0, D); loadings X = panel
    composites per theme (docs/features.md): momentum, value, quality, sentiment, attention.
    Factor returns by cross-sectional OLS on member rows; prior from their expanding mean
    and covariance; views = AR(1) one-step forecasts with Omega = diag(v_ii); posterior
    E[r] and Cov[r]. Every estimate uses data up to the rebalance day only.
    """
    raise NotImplementedError("blb")
