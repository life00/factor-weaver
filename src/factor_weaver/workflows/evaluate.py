"""Evaluation workflow: `factor-weaver eval [MODEL ...]` through the shared engine.

Each model is run walk-forward over the test years of <window>: one provider per fold, the
portfolio carried from year to year. The result is tracked as one MLflow run. Models run in
parallel, one process each.
"""

import argparse
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from factor_weaver import models
from factor_weaver.engine import backtest
from factor_weaver.engine import market as mkt
from factor_weaver.engine.market import Market
from factor_weaver.eval import folds
from factor_weaver.eval.metrics import metrics, rank_ic, signal

log = logging.getLogger(__name__)

REFERENCE = "index_buy_hold"  # S&P 500 total return bought on day one: a series, not a model


def add_arguments(sub: Any) -> None:
    parser = sub.add_parser("eval", help="Evaluate models through the shared backtest engine")
    parser.add_argument(
        "models", nargs="*", metavar="MODEL", help="models to evaluate (default: all configured)"
    )
    parser.add_argument("--start", metavar="DATE", help="override eval.yaml window.start")
    parser.add_argument("--end", metavar="DATE", help="override eval.yaml window.end")
    parser.set_defaults(func=run, configs=("data", "eval", "models"))


def _folds(cfg: dict[str, Any], market: Market) -> list[folds.Fold]:
    out = folds.folds(cfg, market.dates)
    if not out:
        raise SystemExit(f"no trading days in window {cfg['window']}")
    return out


def _recorded(
    provider: models.Scored, cols: list[int], scores: dict[int, np.ndarray]
) -> models.Provider:
    """The same provider, recording at each decision day t the score and, for each input
    column in `cols`, the score with that input set to 0 on today's members: scores[t] [K, N]."""

    def weights(market: Market, held: np.ndarray) -> np.ndarray:
        score, allocate = provider.decide(market, held)
        x, zeroed = market.x[-1], []
        for j in cols:
            xj = x.copy()
            xj[market.member[-1], j] = 0.0
            zeroed.append(score(xj))
        s = score(x)
        scores[len(market.dates) - 1] = np.stack([s, *zeroed])
        return allocate(s)

    return weights


def walk_forward(
    cfg: dict[str, Any], market: Market, name: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Stitched out-of-sample record of one model: (daily record, weights after each trade,
    Rank IC per decision day or None).

    The Rank IC rows are the decision days of a Scored model with a later one in the window;
    the realized return runs to that next decision. Columns: `score`, then one per input with
    that input set to 0 (metrics.signal).
    """
    spec, model, test = models.spec(cfg, name), models.get(cfg, name), _folds(cfg, market)
    when = mkt.schedule(market.dates, spec["rebalance"])
    when[test[0].test.start] = True  # the first day of the record always trades
    cols = mkt.features(spec["inputs"], market) if "inputs" in spec else []
    w, parts, scores = np.zeros(len(market.assets)), [], {}
    for fold in test:
        path = Path(cfg["models_out"]) / name / str(fold.year)
        provider = model.make(spec, market.upto(fold.valid.stop - 1), fold, path)
        if isinstance(provider, models.Scored):
            provider = _recorded(provider, cols, scores)
        daily, weights, w = backtest.run(
            market,
            provider,
            fold.test,
            when,
            w,
            fee=spec["fees_bps"] / 1e4,
            cap=spec.get("weight_cap", 1.0),  # 1: uncapped
            band=spec["no_trade_band"],
        )
        parts.append((daily, weights))
    days = np.flatnonzero(when[: test[-1].test.stop])
    ic = {
        market.dates[t]: rank_ic(s, mkt.forward(market, t, int(days[days > t][0])))
        for t, s in scores.items()
        if t < days[-1]
    }
    names = pd.Index(["score", *(market.inputs[j] for j in cols)])
    return (
        pd.concat([d for d, _ in parts]),
        pd.concat([x for _, x in parts]).fillna(0.0),
        pd.DataFrame.from_dict(ic, orient="index", columns=names) if scores else None,
    )


def reference(cfg: dict[str, Any], market: Market) -> pd.DataFrame:
    """The S&P 500 over the same days in the daily-record shape: one purchase, then mkt_ret."""
    test = _folds(cfg, market)
    days, fee = slice(test[0].test.start, test[-1].test.stop), cfg["fees_bps"] / 1e4
    daily = pd.DataFrame(0.0, index=market.dates[days], columns=pd.Index(backtest.COLUMNS))
    daily["ret"], daily["invested"] = backtest.buy_and_hold(market.mkt[days], fee), 1.0
    daily.iloc[0, 1:3] = 1.0, fee  # turnover and cost of the purchase
    return daily


def _git() -> str:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()

    return git("rev-parse", "--short", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")


def track(
    cfg: dict[str, Any],
    name: str,
    daily: pd.DataFrame,
    weights: pd.DataFrame | None,
    ic: pd.DataFrame | None,
    result: dict[str, float],
) -> None:
    """Log one eval run to MLflow: tags, params, metrics, daily record, weights and Rank IC."""
    import mlflow

    m = cfg["mlflow"]
    mlflow.set_tracking_uri(m["tracking_uri"])
    if mlflow.get_experiment_by_name(m["experiment"]) is None:
        # set_experiment alone would put the artifacts in ./mlruns of the working directory
        location = Path(m["artifacts"]).resolve().as_uri()
        mlflow.create_experiment(m["experiment"], artifact_location=location)
    mlflow.set_experiment(m["experiment"])
    with mlflow.start_run(run_name=name), tempfile.TemporaryDirectory() as tmp:
        mlflow.set_tags(
            {
                "kind": "eval",
                "model": name,
                "window": f"{cfg['window']['start']}..{cfg['window']['end']}",
                "git": _git(),
                "panel": mkt.fingerprint(cfg),
            }
        )
        mlflow.log_params(models.spec(cfg, name))
        mlflow.log_metrics(result)
        daily.to_parquet(Path(tmp) / "daily.parquet")
        if weights is not None:
            weights.to_parquet(Path(tmp) / "weights.parquet")
        if ic is not None:
            ic.to_parquet(Path(tmp) / "ic.parquet")
        mlflow.log_artifacts(tmp)


def _record(cfg: dict[str, Any], market: Market, name: str) -> tuple | None:
    """walk_forward (or the reference) in a worker process; None if not implemented."""
    if name == REFERENCE:
        return reference(cfg, market), None, None
    try:
        return walk_forward(cfg, market, name)
    except NotImplementedError:
        return None


def run(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    from joblib import Parallel, delayed  # lazy, as the model packages

    folds.set_window(cfg, args.start, args.end)
    years = folds.years(cfg)
    names = []
    for name in models.select(cfg, args.models, also=(REFERENCE,)):
        if name != REFERENCE and models.get(cfg, name).fit and not models.ready(cfg, name, years):
            why = f"not trained on this panel and config; run `train {name}`"
            models.skip(name, name in args.models, why)
            continue
        names.append(name)
    if not names:
        return
    market = mkt.load(cfg)
    # one process per model, tracked here as each finishes in order (one MLflow writer)
    runs = (delayed(_record)(cfg, market, name) for name in names)
    for name, record in zip(names, Parallel(len(names), return_as="generator")(runs)):
        if record is None:
            models.skip(name, name in args.models, "not implemented yet")
            continue
        daily, weights, ic = record
        result = metrics(daily, market.rf[market.dates.get_indexer(daily.index)])
        if ic is not None:
            result |= signal(ic)
        track(cfg, name, daily, weights, ic, result)
        log.info(
            "%s: CAGR %.2f%%, Sharpe %.3f, max drawdown %.1f%%, turnover %.2f/yr%s",
            name,
            result["cagr"] * 100,
            result["sharpe"],
            result["max_drawdown"] * 100,
            result["avg_turnover"],
            f", Rank IC {result['rank_ic']:.3f}" if ic is not None else "",
        )
