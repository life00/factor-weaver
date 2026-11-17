"""Report workflow: `factor-weaver report` — compare tracked eval runs (MLflow)."""

import argparse
import logging
from typing import Any

from rich.table import Table

from factor_weaver.eval.metrics import METRICS
from factor_weaver.output import out

log = logging.getLogger(__name__)


def add_arguments(sub: Any) -> None:
    parser = sub.add_parser("report", help="Compare tracked eval runs (MLflow) in a table")
    parser.add_argument("--experiment", metavar="NAME", help="override eval.yaml experiment")
    parser.add_argument("--out", metavar="PATH", help="write the table as CSV")
    parser.set_defaults(func=run, configs=("eval",))


def _label(value: Any) -> str:
    return f"{value:.3f}" if isinstance(value, float) else str(value)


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
    metric_cols = [f"metrics.{m}" for m in METRICS if f"metrics.{m}" in runs.columns]
    table = runs.sort_values(["tags.window", "start_time"])[[*keys, *metric_cols]]
    table.columns = ["window", "model", *(c.removeprefix("metrics.") for c in metric_cols)]
    if args.out:
        table.to_csv(args.out, index=False)
    for window, block in table.groupby("window", sort=False):
        rich_table = Table(title=f"test window {window}")
        for col in block.columns[1:]:
            rich_table.add_column(col.replace("_", " "), no_wrap=col == "model")
        for _, row in block.iterrows():
            rich_table.add_row(*(_label(value) for value in row.iloc[1:]))
        out.print(rich_table)
