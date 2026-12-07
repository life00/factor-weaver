"""Report workflow: `factor-weaver report` — compare tracked eval runs (MLflow)."""

import argparse
import logging
import math
from pathlib import Path
from typing import Any, cast

import pandas as pd
from rich import box
from rich.table import Table

from factor_weaver import models
from factor_weaver.engine import market as mkt
from factor_weaver.engine.market import YEAR
from factor_weaver.eval.metrics import METRICS, SIGNAL
from factor_weaver.output import out
from factor_weaver.workflows.evaluate import REFERENCE

log = logging.getLogger(__name__)

# printed precision per metric (the CSV keeps full precision); default {:.2f}
FORMAT = {
    "cagr": "{:.1%}",
    "volatility": "{:.1%}",
    "max_drawdown": "{:.1%}",
    "avg_turnover": "{:.1f}",
    "rank_ic": "{:.3f}",
}


def add_arguments(sub: Any) -> None:
    parser = sub.add_parser("report", help="Compare tracked eval runs (MLflow) in a table")
    parser.add_argument("--experiment", metavar="NAME", help="override eval.yaml experiment")
    parser.add_argument("--out", metavar="PATH", help="write the table as CSV")
    parser.set_defaults(func=run, configs=("data", "eval", "models"))


def _print(title: str, block: pd.DataFrame, fmt: dict[str, str], default: str) -> None:
    table = Table(title=title, box=box.SIMPLE_HEAD)
    for col in block.columns:
        first = col == block.columns[0]
        table.add_column(col.replace("_", " "), no_wrap=first, justify="left" if first else "right")
    for _, row in block.iterrows():
        cells = [str(row.iloc[0])]
        for col, value in row.iloc[1:].items():
            nan = isinstance(value, float) and math.isnan(value)
            text = value if isinstance(value, str) else fmt.get(str(col), default).format(value)
            cells.append("" if nan else text)
        table.add_row(*cells)
    out.print(table)


def _provenance(cfg: dict[str, Any], runs: pd.DataFrame) -> None:
    """Warn when the reported runs are not from the current panel or from one code version."""
    panel = Path(cfg["clean"]["out"])
    if panel.exists():
        stale = runs.loc[runs["tags.panel"] != mkt.fingerprint(cfg), "tags.model"]
        if not stale.empty:
            log.warning("evaluated on another panel, re-run eval: %s", ", ".join(stale.unique()))
    by_git = runs.groupby("tags.git", sort=False)["tags.model"].unique()
    if len(by_git) > 1:
        log.warning(
            "runs from %d code versions: %s",
            len(by_git),
            "; ".join(f"{git}: {', '.join(names)}" for git, names in by_git.items()),
        )


def _tests(cfg: dict[str, Any], runs: pd.DataFrame, rf: pd.Series) -> pd.DataFrame:
    """Sharpe difference tests of one window's runs: each model against each reference
    (`equal_weight`, the S&P 500), each variant against its base entry. HAC test on the daily
    excess returns ([ledoit-2008-robust-sharpe-ratio-testing] Sec. 3.1)."""
    from financetoolkit.performance.performance_model import get_sharpe_ratio_difference
    from mlflow.artifacts import download_artifacts

    excess = {}
    for name, run_id in zip(runs["tags.model"], runs["run_id"]):
        path = download_artifacts(run_id=run_id, artifact_path="daily.parquet")
        daily = pd.read_parquet(path)
        excess[name] = daily["ret"] - rf.loc[daily.index]
    rows = []
    for name in excess:
        base = models.spec(cfg, name).get("model", name)
        if base != name:
            pairs = [("variant vs base", base)] if base in excess else []
        else:
            refs = ("equal_weight", REFERENCE)
            pairs = [("vs reference", r) for r in refs if r in excess and r != name != REFERENCE]
        for family, other in pairs:
            t = get_sharpe_ratio_difference(excess[name], excess[other], method="ledoit_wolf")
            diff = t["Sharpe Difference"] * YEAR**0.5
            rows.append((family, name, other, diff, t["P-Value"]))
    return pd.DataFrame(rows, columns=pd.Index(["family", "model", "against", "sharpe_diff", "p"]))


def run(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    import mlflow
    from mlflow.exceptions import MlflowException

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    experiment = args.experiment or cfg["mlflow"]["experiment"]
    try:
        runs = mlflow.search_runs(experiment_names=[experiment], filter_string="tags.kind = 'eval'")
    except MlflowException as exc:
        log.warning("cannot read MLflow experiment '%s': %s", experiment, exc)
        return
    if runs.empty:
        log.warning("no eval runs in experiment '%s'", experiment)
        return
    # the configured models only, in models.yaml order; runs of removed entries are left out
    order = {name: i for i, name in enumerate(models.select(cfg, [], also=(REFERENCE,)))}
    gone = runs.loc[~runs["tags.model"].isin(order), "tags.model"].unique()
    if len(gone):
        log.info("not in models.yaml, left out: %s", ", ".join(gone))
    runs = cast(pd.DataFrame, runs[runs["tags.model"].isin(order)])
    if runs.empty:
        log.warning("no eval runs of a configured model in experiment '%s'", experiment)
        return
    # the latest run of each model per evaluation window; windows are not comparable
    keys = ["tags.window", "tags.model"]
    runs = runs.sort_values("start_time").drop_duplicates(keys, keep="last")
    runs = runs.assign(order=runs["tags.model"].map(order.get)).sort_values(
        ["tags.window", "order"]
    )
    runs = runs.dropna(axis=1, how="all")  # metrics only older runs have, e.g. removed inputs
    _provenance(cfg, runs)
    importance = [c for c in runs.columns if c.startswith("metrics.importance.")]
    wanted = [*(f"metrics.{m}" for m in (*METRICS, *SIGNAL)), *importance]
    metric_cols = [c for c in wanted if c in runs.columns]
    table = cast(pd.DataFrame, runs[[*keys, *metric_cols]])
    table.columns = ["window", "model", *(c.removeprefix("metrics.") for c in metric_cols)]
    if args.out:
        table.to_csv(args.out, index=False)
    market = mkt.load(cfg)
    rf = pd.Series(market.rf, market.dates)
    for window, block in table.groupby("window", sort=False):
        imp = block.set_index("model").filter(like="importance.").dropna(how="all")
        _print(
            f"test window {window}", block.drop(columns=["window", *imp.columns]), FORMAT, "{:.2f}"
        )
        if not imp.empty:  # inputs as rows, most important across models first; models as columns
            imp = imp.T.rename(index=lambda c: c.removeprefix("importance.")).rename_axis("input")
            imp = imp.loc[cast(pd.Series, imp.mean(axis=1)).sort_values(ascending=False).index]
            _print(f"feature importance (ΔRank IC), {window}", imp.reset_index(), {}, "{:.3f}")
        tests = _tests(cfg, cast(pd.DataFrame, runs[runs["tags.window"] == window]), rf)
        p = {"p": "{:.3f}"}
        for family, group in tests.groupby("family", sort=False):
            title = f"Sharpe difference {family} (Ledoit-Wolf HAC), {window}"
            _print(title, group.drop(columns="family"), p, "{:+.2f}")
