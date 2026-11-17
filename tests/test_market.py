"""Market view of the processed panel (synthetic panel file)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import INPUT_COLS

from factor_weaver.engine import market


def test_load_scatters_the_panel_and_masks_everything_but_tradable_members(tmp_path: Path):
    nan = np.nan
    df = pd.DataFrame(
        [  # A: member; B: member, delisted on day 2 (no close); C: priced, never a member
            ("2020-01-02", "A", True, 10.0, 0.01),
            ("2020-01-02", "B", True, 20.0, 0.02),
            ("2020-01-02", "C", False, 30.0, 0.03),
            ("2020-01-03", "A", True, 10.1, 0.04),
            ("2020-01-03", "B", True, nan, nan),
            ("2020-01-03", "C", False, 30.3, 0.05),
        ],
        columns=["date", "ric", "member", "close", "ret"],
    )
    df["date"] = pd.to_datetime(df["date"])
    df["rf"] = [1e-4] * 3 + [2e-4] * 3
    df["mkt_ret"] = [0.001] * 3 + [0.002] * 3
    for col in INPUT_COLS:
        df[col] = 0.5  # as in the file: fills on delisting tails, market inputs on history rows
    cfg = {"clean": {"out": str(tmp_path / "panel.parquet")}}
    df.to_parquet(cfg["clean"]["out"])

    m = market.load(cfg)
    assert list(m.assets) == ["A", "B", "C"]
    assert list(m.dates) == [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")]
    assert m.member.tolist() == [[True, True, False], [True, False, False]]
    assert m.ret[0].tolist() == [0.01, 0.02, 0.03] and m.ret[1, 2] == 0.05  # C's history kept
    assert np.isnan(m.ret[1, 1])
    assert m.x.shape == (2, 3, 17) and m.inputs == tuple(INPUT_COLS)
    assert (m.x[m.member] == 0.5).all() and np.isnan(m.x[~m.member]).all()
    assert m.rf.tolist() == [1e-4, 2e-4] and m.mkt.tolist() == [0.001, 0.002]

    cut = m.upto(0)
    assert len(cut.dates) == 1 and cut.x.shape == (1, 3, 17) and len(cut.rf) == 1
    assert np.shares_memory(cut.ret, m.ret)  # a view, not a copy

    before = market.fingerprint(cfg)
    df.assign(ret=0.0).to_parquet(cfg["clean"]["out"])
    assert market.fingerprint(cfg) != before

    df.drop(columns="member").to_parquet(cfg["clean"]["out"])  # panel built before `member`
    with pytest.raises(RuntimeError, match="no `member` column"):
        market.load(cfg)
