"""Walk-forward folds, the recursive scheme of [gu-2020-empirical-asset-pricing-ml] Sec. 2.1.

One fold per test year of <window>: training expands from <walk_forward.train_start>,
validation is the <walk_forward.valid_years> years before the test year, and the test year
itself is never used for estimation or tuning. The test years stitched together are the
out-of-sample record shared by all models.
"""

from datetime import date, timedelta
from typing import Any, NamedTuple

import pandas as pd


class Fold(NamedTuple):
    year: int  # test year
    train: range  # day indices into Market.dates
    valid: range
    test: range


def _day(value: Any) -> date:
    return date.fromisoformat(str(value))


def set_window(cfg: dict[str, Any], start: str | None, end: str | None) -> None:
    """Apply the --start/--end overrides to <window>."""
    cfg["window"] = cfg["window"] | {k: v for k, v in (("start", start), ("end", end)) if v}


def years(cfg: dict[str, Any]) -> range:
    """Test years of <window> (end exclusive); needs no market."""
    start, end = _day(cfg["window"]["start"]), _day(cfg["window"]["end"])
    if start < _day(cfg["clean"]["fit_end"]):
        raise SystemExit(
            f"window starts {start}, before clean.fit_end {cfg['clean']['fit_end']}: "
            "the market inputs are scaled with percentiles fitted up to then"
        )
    return range(start.year, (end - timedelta(days=1)).year + 1)


def folds(cfg: dict[str, Any], dates: pd.DatetimeIndex) -> list[Fold]:
    """The folds of <window> on a trading calendar; years without test days are dropped."""
    wf = cfg["walk_forward"]
    if wf["refit"] != "Y":
        raise SystemExit("walk_forward.refit: only Y (one fold per test year) is supported")
    start, end = _day(cfg["window"]["start"]), _day(cfg["window"]["end"])

    def at(day: date) -> int:
        return int(dates.searchsorted(pd.Timestamp(day)))

    out = []
    for year in years(cfg):
        jan, valid = date(year, 1, 1), at(date(year - wf["valid_years"], 1, 1))
        test = range(at(max(start, jan)), at(min(end, date(year + 1, 1, 1))))
        if test:
            train = range(at(_day(wf["train_start"])), valid)
            out.append(Fold(year, train, range(valid, at(jan)), test))
    return out
