"""Report workflow: `factor-weaver report` — compare tracked eval runs (MLflow)."""

import argparse
import logging
import math
from typing import Any, cast

import pandas as pd
from rich.table import Table

from factor_weaver.eval.metrics import METRICS, SIGNAL
from factor_weaver.output import out

log = logging.getLogger(__name__)


def add_arguments(sub: Any) -> None:
    parser = sub.add_parser("report", help="Compare tracked eval runs (MLflow) in a table")
    parser.add_argument("--experiment", metavar="NAME", help="override eval.yaml experiment")
    parser.add_argument("--out", metavar="PATH", help="write the table as CSV")
    parser.set_defaults(func=run, configs=("eval",))


def _label(value: Any) -> str:
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.3f}"
    return str(value)


def _print(title: str, block: pd.DataFrame) -> None:
    table = Table(title=title)
    for col in block.columns:
        table.add_column(col.replace("_", " "), no_wrap=col == block.columns[0])
    for _, row in block.iterrows():
        table.add_row(*(_label(value) for value in row))
    out.print(table)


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
    # the latest run of each model per evaluation window; windows are not comparable
    keys = ["tags.window", "tags.model"]
    runs = runs.sort_values("start_time").drop_duplicates(keys, keep="last")
    importance = [c for c in runs.columns if c.startswith("metrics.importance.")]
    wanted = [*(f"metrics.{m}" for m in (*METRICS, *SIGNAL)), *importance]
    metric_cols = [c for c in wanted if c in runs.columns]
    cols = [*keys, *metric_cols]
    table = cast(pd.DataFrame, runs.sort_values(["tags.window", "start_time"])[cols])
    table.columns = ["window", "model", *(c.removeprefix("metrics.") for c in metric_cols)]
    if args.out:
        table.to_csv(args.out, index=False)
    for window, block in table.groupby("window", sort=False):
        imp = block.set_index("model").filter(like="importance.").dropna(how="all")
        _print(f"test window {window}", block.drop(columns=["window", *imp.columns]))
        if not imp.empty:  # inputs as rows, most important across models first; models as columns
            imp = imp.T.rename(index=lambda c: c.removeprefix("importance.")).rename_axis("input")
            imp = imp.loc[cast(pd.Series, imp.mean(axis=1)).sort_values(ascending=False).index]
            _print(f"feature importance (ΔRank IC), {window}", imp.reset_index())
