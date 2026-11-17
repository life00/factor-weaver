"""Synthetic markets shared by the engine, model and workflow tests (no data files)."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from factor_weaver.engine.market import INPUTS, Market

INPUT_COLS = [c for group in INPUTS.values() for c in group]


def _market(ret: Any, member: Any = None, start: str = "2020-01-01") -> Market:
    """A Market from [T, N] returns; every priced stock is a member unless `member` is given."""
    ret = np.asarray(ret, float)
    t, n = ret.shape
    member = ~np.isnan(ret) if member is None else np.asarray(member, bool)
    return Market(
        pd.bdate_range(start, periods=t, name="date"),
        pd.Index([f"S{i}" for i in range(n)], name="ric"),
        ret,
        member,
        np.zeros((t, n, 0), np.float32),
        (),
        np.zeros(t),
        np.zeros(t),
    )


@pytest.fixture
def toy_market() -> Any:
    return _market


@pytest.fixture
def panel(tmp_path: Path) -> Path:
    """A processed panel on disk: 4 stocks, always members, business days of 2015-2021."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2015-01-01", "2021-12-31")
    df = pd.DataFrame(
        {
            "date": np.repeat(dates, 4),
            "ric": np.tile(list("ABCD"), len(dates)),
            "member": True,
            "close": 1.0,
            "ret": rng.normal(0.0005, 0.01, 4 * len(dates)),
            "rf": 1e-5,
            "mkt_ret": np.repeat(rng.normal(0.0004, 0.01, len(dates)), 4),
        }
    )
    for col in INPUT_COLS:
        df[col] = 0.0
    path = tmp_path / "panel.parquet"
    df.to_parquet(path)
    return path
