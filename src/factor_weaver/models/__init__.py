"""Weight-producing models: the contract, the registry, and where fitted state lives.

A model is `make`, which builds the weight provider for one walk-forward fold (used by
`eval`), plus an optional `fit`, which learns from the fold's training and validation years
and saves the result under the fold directory (run by `train`). Both receive a market that
ends on the last validation day, so the test year is out of reach.

A provider maps (market up to today, weights held) to target weights over Market.assets:
long-only, summing to 1, on today's members only, at most <weight_cap> each when the
model sets one (the optimizer benchmarks). Cash is engine-only. Every model goes through
engine/backtest.py, so costs, universe exits and delistings are identical for the
benchmarks and the RL policy.

A provider that allocates on a per-stock score of today's inputs is a `Scored`: eval also
reads the score, for its Rank IC and feature importance (eval/metrics.py).
"""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from factor_weaver.engine import market
from factor_weaver.engine.market import Market
from factor_weaver.eval.folds import Fold
from factor_weaver.models.benchmarks import blb, equal_weight, gbrt, mean_variance

log = logging.getLogger(__name__)

Provider = Callable[[Market, np.ndarray], np.ndarray]
Scorer = Callable[[np.ndarray], np.ndarray]  # today's inputs x [N, F] -> score [N], NaN if none
Decision = tuple[Scorer, Callable[[np.ndarray], np.ndarray]]  # (scorer, score -> weights)


@dataclass(frozen=True)
class Scored:
    """A provider that allocates on a per-stock score of today's inputs: the expected excess
    return of the forecasting benchmarks, the mean policy weight of rl.

    `decide(market, held)` does what depends on the history once per decision day and returns
    (scorer, allocate): the scorer maps today's inputs to the score, allocate maps the score to
    target weights. eval re-applies the scorer to perturbed inputs, the model held fixed. The
    benchmarks import it inside `make`, as this module imports them.
    """

    decide: Callable[[Market, np.ndarray], Decision]

    def __call__(self, market: Market, held: np.ndarray) -> np.ndarray:
        score, allocate = self.decide(market, held)
        return allocate(score(market.x[-1]))


@dataclass(frozen=True)
class Model:
    make: Callable[[dict[str, Any], Market, Fold, Path], Provider]
    fit: Callable[[dict[str, Any], Market, Fold, Path], None] | None = None
    fit_keys: tuple[str, ...] | None = None  # spec keys `fit` reads; None: the whole spec


def _rl_make(*args: Any) -> Provider:
    from factor_weaver.models.rl import policy  # lazy: torch comes with the RL model

    return policy.make(*args)


def _rl_fit(*args: Any) -> None:
    from factor_weaver.models.rl import ppo

    ppo.fit(*args)


# implementation name -> model. <models> in config/models.yaml lists what is run.
REGISTRY: dict[str, Model] = {
    "equal_weight": Model(equal_weight.make),
    "mean_variance": Model(mean_variance.make),
    "gbrt": Model(gbrt.make, gbrt.fit, gbrt.FIT_KEYS),
    "blb": Model(blb.make),
    "rl": Model(_rl_make, _rl_fit),
}
ENGINE = ("fees_bps", "no_trade_band", "rebalance")  # shared settings in eval.yaml


def select(cfg: dict[str, Any], names: list[str], also: tuple[str, ...] = ()) -> list[str]:
    """The names to run: the given ones, else every <models> entry followed by `also`."""
    available = [*cfg["models"], *also]
    unknown = [n for n in names if n not in available]
    if unknown:
        raise SystemExit(f"unknown model '{unknown[0]}'; available: {', '.join(available)}")
    return list(names) or available


def skip(name: str, named: bool, why: str) -> None:
    """A model that cannot run: an error when it was asked for by name, else a warning."""
    if named:
        raise SystemExit(f"{name}: {why}")
    log.warning("skipping %s: %s", name, why)


def spec(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    """The shared engine settings, overlaid with the base entry a variant names in its `model`
    key, overlaid with the <models.name> entry itself: a variant overrides only what changes."""
    entry = cfg["models"].get(name) or {}
    base = cfg["models"].get(entry.get("model", name)) or {}
    return {k: cfg[k] for k in ENGINE} | base | entry


def get(cfg: dict[str, Any], name: str) -> Model:
    """The implementation behind a <models> entry: its `model` key, by default its own name."""
    impl = spec(cfg, name).get("model", name)
    if impl not in REGISTRY:
        raise SystemExit(f"{name}: no model '{impl}'; registered: {', '.join(REGISTRY)}")
    return REGISTRY[impl]


def state(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    """What a fitted fold depends on: the panel, the model's spec and the fold scheme."""
    return {
        "panel": market.fingerprint(cfg),
        "spec": spec(cfg, name),
        "walk_forward": cfg["walk_forward"],
    }


def saved(path: Path) -> dict[str, Any] | None:
    """The state a fold directory was fitted with, None when it has none."""
    file = path / "state.json"
    return json.loads(file.read_text()) if file.exists() else None


def current(cfg: dict[str, Any], name: str, have: dict[str, Any] | None) -> bool:
    """A saved state matches the current panel, fold scheme and the spec keys `fit` reads."""
    want, keys = state(cfg, name), get(cfg, name).fit_keys
    if have is None or keys is None:
        return have == want
    return have | {"spec": {k: have["spec"].get(k) for k in keys}} == want | {
        "spec": {k: want["spec"].get(k) for k in keys}
    }


def ready(cfg: dict[str, Any], name: str, years: range) -> bool:
    """Every fold of a trainable model is fitted with the current panel and config."""
    dirs = [Path(cfg["models_out"]) / name / str(year) for year in years]
    if not all((d / "done").exists() for d in dirs):
        return False
    return all(current(cfg, name, saved(d)) for d in dirs)
