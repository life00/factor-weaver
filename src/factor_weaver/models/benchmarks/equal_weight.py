"""Equal weight (1/N): the naive diversification benchmark of DeMiguel et al. (2009)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from factor_weaver.engine.market import Market
from factor_weaver.eval.folds import Fold

if TYPE_CHECKING:
    from factor_weaver.models import Provider


def make(spec: dict[str, Any], market: Market, fold: Fold, path: Path) -> Provider:
    """1/N over today's members at each rebalance; nothing to fit, no inputs."""

    def weights(market: Market, held: np.ndarray) -> np.ndarray:
        member = market.member[-1]
        return member / member.sum()

    return weights
