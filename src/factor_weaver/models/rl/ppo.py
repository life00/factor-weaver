"""Hand-rolled PPO training loop (CleanRL reference). See docs/methodology.md."""

import logging
from typing import Any

log = logging.getLogger(__name__)


def train(cfg: dict[str, Any], args: Any) -> None:
    """Train one RL policy per walk-forward fold (PLAN.md Phase 3).

    Reads: panel, fold bounds and env params (`config/eval.yaml: walk_forward`);
    the fold's validation window selects the checkpoint
    Writes: checkpoint artifact to the shared MLflow experiment
    """
    log.warning("RL training not yet implemented (PLAN.md Phase 3)")
