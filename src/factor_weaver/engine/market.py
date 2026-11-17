"""The market as every model and the engine see it: the processed panel as dense arrays.

Models never read the panel file. They get a Market cut at the decision time (`upto`),
so they cannot look ahead.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from factor_weaver.data.build.behavioral import FEATURES as BEHAVIORAL_FEATURES
from factor_weaver.data.build.fundamental import FUNDAMENTAL_FEATURES
from factor_weaver.data.build.technical import TECHNICAL_FEATURES

YEAR = 252  # trading days per year
# model-input columns of <clean.out> by group (feature-group variants select groups)
INPUTS: dict[str, list[str]] = {
    "price": ["ret_n"],
    "technical": TECHNICAL_FEATURES,
    "fundamental": [*FUNDAMENTAL_FEATURES, "fund_date_n"],
    "behavioral": BEHAVIORAL_FEATURES,
    "market": ["rf_n", "mkt_ret_n", "vix_n"],
}


@dataclass(frozen=True)
class Market:
    dates: pd.DatetimeIndex  # T trading days
    assets: pd.Index  # N universe RICs
    # [T, N] daily return wherever the stock has a price, NaN otherwise. A RIC is in the panel
    # only if it is a member at some point: returns outside membership are history for the
    # current members, never a cross-section to train on.
    ret: np.ndarray
    member: np.ndarray  # [T, N] bool: in the top 50 and priced that day (can be held)
    x: np.ndarray  # [T, N, F] float32 model inputs on member days, NaN elsewhere
    inputs: tuple[str, ...]  # the F column names, in INPUTS order
    rf: np.ndarray  # [T] daily risk-free return: Sharpe and tangency only, never earned
    mkt: np.ndarray  # [T] S&P 500 total return: reference series only, never held

    def upto(self, t: int) -> "Market":
        """Everything known at the close of day t (array views, no copy)."""
        n = t + 1
        return Market(
            cast(pd.DatetimeIndex, self.dates[:n]),
            self.assets,
            self.ret[:n],
            self.member[:n],
            self.x[:n],
            self.inputs,
            self.rf[:n],
            self.mkt[:n],
        )


def load(cfg: dict[str, Any]) -> Market:
    """Read <clean.out> into a Market."""
    path = Path(cfg["clean"]["out"])
    if "member" not in pq.read_schema(path).names:
        raise RuntimeError(
            f"{path} has no `member` column; run `factor-weaver data build align clean`"
        )
    inputs = [c for group in INPUTS.values() for c in group]
    cols = ["date", "ric", "member", "close", "ret", "rf", "mkt_ret", *inputs]
    df = pd.read_parquet(path, columns=cols)
    dates = pd.DatetimeIndex(np.sort(df["date"].unique()), name="date")
    assets = pd.Index(np.sort(df["ric"].unique()), name="ric")
    i, j = dates.get_indexer(df["date"]), assets.get_indexer(df["ric"])
    shape = (len(dates), len(assets))
    ret = np.full(shape, np.nan)
    ret[i, j] = df["ret"]
    member = np.zeros(shape, bool)
    member[i, j] = df["member"] & df["close"].notna()
    x = np.full((*shape, len(inputs)), np.nan, np.float32)
    x[i, j] = df[inputs]
    x[~member] = np.nan  # the file holds fills on delisting tails and market inputs on history rows
    day = df.drop_duplicates("date").set_index("date").loc[dates]  # market columns are per date
    rf, mkt = day["rf"].to_numpy(), day["mkt_ret"].to_numpy()
    return Market(dates, assets, ret, member, x, tuple(inputs), rf, mkt)


def fingerprint(cfg: dict[str, Any]) -> str:
    """Short hash of <clean.out>: ties fitted models and tracked runs to the panel they used."""
    return hashlib.md5(Path(cfg["clean"]["out"]).read_bytes()).hexdigest()[:12]


def schedule(dates: pd.DatetimeIndex, freq: str) -> np.ndarray:
    """Rebalance days, bool [T]: the first trading day of each D, W, M or Q period."""
    if freq == "D":
        return np.ones(len(dates), bool)
    period = dates.to_period(freq).asi8
    return np.r_[True, period[1:] != period[:-1]]
