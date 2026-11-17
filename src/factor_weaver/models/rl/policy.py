"""Trained-policy adapter: the RL policy as a weight provider. Placeholder (todo.md)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from factor_weaver.engine.market import Market
from factor_weaver.eval.folds import Fold

if TYPE_CHECKING:
    from factor_weaver.models import Provider


def make(spec: dict[str, Any], market: Market, fold: Fold, path: Path) -> Provider:
    """Load the fold's `best.pt` and return its provider.

    The provider builds the observation the environment builds, takes the mean of the
    policy's Dirichlet (no sampling), projects it under <weight_cap> and renormalizes in
    float64, so the target passes the engine's validation like any benchmark's.
    """
    raise NotImplementedError("rl")
