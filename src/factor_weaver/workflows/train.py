"""Training workflow: `factor-weaver train [MODEL ...]` fits models on each walk-forward fold.

One unit of work per model and test year, all fitted in parallel, in <models_out>/<name>/<year>/:
- state.json: the panel, spec and fold scheme of the fit, written before fitting; only the
  spec keys `fit` reads (Model.fit_keys) must match the current config
- done: the fit finished
A finished fold is skipped and an unfinished one is fitted again in place, so the model can
continue from what it saved. A fold fitted with another panel or config is reported, never
reused or deleted silently; --refresh refits it.
"""

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Any

from factor_weaver import models
from factor_weaver.engine import market as mkt
from factor_weaver.eval import folds

log = logging.getLogger(__name__)


def add_arguments(sub: Any) -> None:
    parser = sub.add_parser("train", help="Fit models on each walk-forward fold")
    parser.add_argument(
        "models", nargs="*", metavar="MODEL", help="models to train (default: all configured)"
    )
    parser.add_argument("--start", metavar="DATE", help="override eval.yaml window.start")
    parser.add_argument("--end", metavar="DATE", help="override eval.yaml window.end")
    parser.add_argument("--refresh", action="store_true", help="refit folds already trained")
    parser.set_defaults(func=run, configs=("data", "eval", "models"))


def _status(cfg: dict[str, Any], name: str, path: Path, refresh: bool) -> str:
    have = models.saved(path)
    if refresh or have is None:
        return "fresh"
    if not models.current(cfg, name, have):
        return "stale"
    return "done" if (path / "done").exists() else "resume"


def _fit(fit: Any, spec: dict[str, Any], market: mkt.Market, fold: folds.Fold, path: Path) -> bool:
    """One fold, in a worker process; False if the model cannot train yet."""
    try:
        fit(spec, market.upto(fold.valid.stop - 1), fold, path)
    except NotImplementedError:
        shutil.rmtree(path)
        return False
    (path / "done").touch()
    return True


def run(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    from joblib import Parallel, delayed  # lazy, as the model packages

    folds.set_window(cfg, args.start, args.end)
    years = folds.years(cfg)
    market, jobs = None, []
    for name in models.select(cfg, args.models):
        model, named = models.get(cfg, name), name in args.models
        if model.fit is None:
            log.info("%s: nothing to train", name)
            continue
        want, root = models.state(cfg, name), Path(cfg["models_out"]) / name
        status = {year: _status(cfg, name, root / str(year), args.refresh) for year in years}
        if "stale" in status.values():
            models.skip(name, named, "fitted with another panel or config; --refresh refits")
            continue
        if set(status.values()) == {"done"}:
            log.info("%s: already trained", name)
            continue
        market = market or mkt.load(cfg)
        for fold in folds.folds(cfg, market.dates):
            path = root / str(fold.year)
            if status[fold.year] == "done":
                continue
            if status[fold.year] == "fresh":
                shutil.rmtree(path, ignore_errors=True)
                path.mkdir(parents=True)
                (path / "state.json").write_text(json.dumps(want))
            jobs.append((name, named, model.fit, want["spec"], fold, path))
    if not jobs:
        return
    # every fold of every model at once, one process per core; folds are independent
    log.info("fitting %d folds in parallel", len(jobs))
    fits = (delayed(_fit)(fit, spec, market, fold, path) for _, _, fit, spec, fold, path in jobs)
    failed = {}
    for (name, named, _, _, fold, _), ok in zip(jobs, Parallel(-1, return_as="generator")(fits)):
        if ok:
            log.info("%s: fitted %d", name, fold.year)
        else:
            failed[name] = named
    for name, named in failed.items():
        root = Path(cfg["models_out"]) / name
        if not any(root.iterdir()):
            root.rmdir()
        models.skip(name, named, "training is not implemented yet")
