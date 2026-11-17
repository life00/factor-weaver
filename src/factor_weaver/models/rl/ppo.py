"""Hand-rolled PPO training loop (CleanRL reference). Placeholder (todo.md)."""

from pathlib import Path
from typing import Any

from factor_weaver.engine.market import Market
from factor_weaver.eval.folds import Fold


def fit(spec: dict[str, Any], market: Market, fold: Fold, path: Path) -> None:
    """Train the policy of one fold on `fold.train` and save it under `path`.

    Planned design:
    - resumable: `last.pt` holds the full training state (network, optimizer, counters,
      random state) and is written atomically every few updates; calling `fit` again on the
      same directory continues from it
    - selection: the policy is scored on `fold.valid` through engine.backtest.run, the
      metric evaluation uses; `best.pt` is the best one so far and what `policy.make` loads
    - warm start: the previous year's `best.pt` next to `path`, when present
    - seed: <models.rl.seed>
    """
    raise NotImplementedError("rl")
