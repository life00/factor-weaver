"""Member-day panel: align the feature builds on one calendar, then normalize them.

align → <align.out>: one row per (trading day, universe member), every member on every
trading day of its quarter, missing values kept as NaN.
- calendar: the <CALENDAR_SYMBOL> index dates, i.e. exchange trading days (prices are
  already on it, see build/prices.py)
- membership: the snapshot at quarter-end q (ranked on q's market cap) holds on the
  trading days after q up to and including the next quarter-end
- close, ret: adjusted close and its total return over the previous trading day, from
  <prices.out>; NaN on member days without a price (delisting tails)
- market columns, the same for every member on a date (not features):
  - rf: daily cash return over (t-1, t], <RF_SYMBOL>[t-1] / 100 / 252; the yield is
    carried over bond-market holidays (rate unchanged while the market is closed)
  - mkt_ret: <CALENDAR_SYMBOL> (S&P 500 total return) daily return
  - vix: <VIX_SYMBOL> close of day d
- technical, behavioral: values of day d (both known at the close of d)
- fundamental: the latest report from the trading day after its availability date (an
  after-close filing is first tradable the next day), NaN once older than
  <align.fundamental_max_age_days>; fund_date: days since its availability date

clean → <clean.out>: each feature ranked per date across that date's tradable members
and mapped to [-1, 1] (ties averaged) [kelly-2019-characteristics-are-covariances,
freyberger-2020-dissecting-characteristics], missing → 0, the cross-sectional median
[gu-2020-empirical-asset-pricing-ml]. A member without a close (delisted mid-quarter)
is not tradable: left out of the ranks, all its ranked features 0. fund_date (raw days,
NaN = no report in force), close, ret and the market columns pass through untouched;
the engine reads close.isna() as delisted. Model inputs beside them, all in [-1, 1]:
- ret_n: ret ranked the same way, missing → 0
- fund_date_n: fund_date ranked the same way (1 = stalest), missing → 1 (no report in
  force is staler than any report)
- rf_n, mkt_ret_n, vix_n: tanh(alpha * (x - mean) / sd), the Wasserstein
  tanh-estimator [guimera-cuevas-2024-adaptive-tanh-estimators] eq. 9; mean and sd over
  an expanding window of the full <extra_prices.out> history, at least <NORM_MIN_DAYS>
  days (Kelly, Malamud & Zhou 2024, sec. 6.1); alpha per column, fitted once on the
  panel dates before <clean.spread_end> (the first walk-forward training window)
"""

import logging
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from factor_weaver.data import store
from factor_weaver.data.build.behavioral import FEATURES as BEHAVIORAL_FEATURES
from factor_weaver.data.build.fundamental import FUNDAMENTAL_FEATURES
from factor_weaver.data.build.prices import CALENDAR_SYMBOL
from factor_weaver.data.build.technical import TECHNICAL_FEATURES

log = logging.getLogger(__name__)

RF_SYMBOL, VIX_SYMBOL = "^IRX", "^VIX"
MARKET = ["rf", "mkt_ret", "vix"]
FEATURES = [*TECHNICAL_FEATURES, *FUNDAMENTAL_FEATURES, "fund_date", *BEHAVIORAL_FEATURES]
RANKED = [f for f in FEATURES if f != "fund_date"]
COLS = ["date", "ric", "permid", "close", "ret", *MARKET, *FEATURES]
NORM_MIN_DAYS = 756  # 36 months of trading days (Kelly, Malamud & Zhou 2024)
SPREAD_Q = 0.001  # Gaussian target truncated at q [guimera-cuevas-2024-adaptive-tanh-estimators]


def _read(path: str, columns: list[str] | None = None) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"run earlier data steps first; missing: {path}")
    df = pd.read_parquet(path, columns=columns)
    for col in ("ric", "permid"):
        if col in df:
            df[col] = df[col].astype(str)
    return df


def _market(cfg: dict[str, Any]) -> pd.DataFrame:
    """rf, mkt_ret, vix on every <CALENDAR_SYMBOL> date of <extra_prices.out>, indexed by date."""
    extra = _read(cfg["extra_prices"]["out"], ["date", "symbol", "close"])
    wide = extra.pivot(index="date", columns="symbol", values="close")
    absent = {CALENDAR_SYMBOL, RF_SYMBOL, VIX_SYMBOL} - set(wide.columns)
    if absent:
        raise RuntimeError(f"extra prices lack {sorted(absent)}; check yahoo.extra_symbols")
    wide = wide.loc[wide[CALENDAR_SYMBOL].notna()].sort_index()  # rows = full calendar
    return pd.DataFrame(
        {
            "rf": wide[RF_SYMBOL].ffill().shift(1) / 100 / 252,
            "mkt_ret": wide[CALENDAR_SYMBOL].pct_change(fill_method=None),
            "vix": wide[VIX_SYMBOL],
        }
    )


def _spread(z: np.ndarray) -> float:
    """Spread alpha minimizing the 1-Wasserstein distance between tanh(alpha * z) and a
    standard Gaussian truncated at SPREAD_Q, rescaled to [-1, 1] (eq. 7-8, bounded Brent).
    """
    t = np.linspace(-1, 1, 2001)
    target = (norm.cdf(t * norm.ppf(1 - SPREAD_Q)) - SPREAD_Q) / (1 - 2 * SPREAD_Q)
    z = np.sort(z)

    def loss(a: float) -> float:
        cdf = np.searchsorted(np.tanh(a * z), t, side="right") / len(z)
        return float(np.abs(target - cdf).mean() * 2)  # integral over [-1, 1]

    return float(cast(Any, minimize_scalar(loss, bounds=(0.01, 5), method="bounded")).x)


def align_panel(cfg: dict[str, Any]) -> None:
    """Write <align.out> (columns: date, ric, permid, close, ret, rf, mkt_ret, vix, *features).

    Reads: <universe.universe_out>, <prices.out>, <extra_prices.out>,
           <technical.out>, <fundamental.out>, <behavioral.out>
    """
    u = cfg["universe"]
    start, end = pd.Timestamp(u["start"]), pd.Timestamp(u["end"])
    market = _market(cfg)
    cal = pd.DatetimeIndex(market.index)
    cal = cal[(cal >= start) & (cal < end)]
    market = market.reset_index()
    if cal.empty:
        raise RuntimeError(f"no {CALENDAR_SYMBOL} dates in [{start}, {end}); run extra-prices")

    universe = _read(u["universe_out"], ["quarter_end", "ric", "permid"])
    snapshots = pd.DataFrame({"quarter_end": np.sort(universe["quarter_end"].unique())})
    days = pd.merge_asof(
        pd.DataFrame({"date": cal}),
        snapshots,
        left_on="date",
        right_on="quarter_end",
        allow_exact_matches=False,
    ).dropna(subset=["quarter_end"])
    grid = days.merge(universe, on="quarter_end").drop(columns="quarter_end")

    px = _read(cfg["prices"]["out"], ["date", "ric", "close", "ret"])
    px[["close", "ret"]] = px[["close", "ret"]].astype("float64")
    tech = _read(cfg["technical"]["out"], ["date", "ric", *TECHNICAL_FEATURES])
    beh = _read(cfg["behavioral"]["out"], ["date", "ric", *BEHAVIORAL_FEATURES])
    panel = grid
    for df in (px, tech, beh):
        panel = panel.merge(df, on=["date", "ric"], how="left")
    panel = panel.merge(market, on="date", how="left")

    fund = _read(cfg["fundamental"]["out"], ["date", "ric", *FUNDAMENTAL_FEATURES])
    pos = cal.searchsorted(fund["date"].to_numpy(), side="right")
    fund = fund.loc[pos < len(cal)].rename(columns={"date": "fund_date"})
    fund["date"] = cal[pos[pos < len(cal)]].to_numpy()
    # filings on Friday and Saturday both enter on Monday: keep the later report
    fund = fund.sort_values("fund_date").drop_duplicates(["ric", "date"], keep="last")
    panel = pd.merge_asof(panel.sort_values("date"), fund.sort_values("date"), on="date", by="ric")
    age = (panel["date"] - panel["fund_date"]).dt.days
    stale = age > cfg["align"]["fundamental_max_age_days"]
    panel.loc[stale, FUNDAMENTAL_FEATURES] = np.nan
    panel["fund_date"] = age

    panel = panel.loc[:, COLS].sort_values(["date", "ric"]).reset_index(drop=True)
    if len(panel) != len(grid) or panel.duplicated(["date", "ric"]).any():
        raise ValueError("panel rows differ from the member-day grid; duplicate input keys?")
    path = Path(cfg["align"]["out"])
    store.write_parquet(panel, path)
    members = panel.groupby("date").size()
    log.info(
        "wrote %s (%d rows, %d days %s..%s, %d-%d members/day)",
        path,
        len(panel),
        len(members),
        panel["date"].min().date(),
        panel["date"].max().date(),
        members.min(),
        members.max(),
    )
    nan = panel[["close", "ret", *MARKET, *FEATURES]].isna().mean() * 100
    log.info("NaN %%: %s", ", ".join(f"{k} {v:.1f}" for k, v in nan.items()))


def clean_panel(cfg: dict[str, Any]) -> None:
    """Write <clean.out>: <align.out> with features ranked to [-1, 1] per date, NaN → 0.

    fund_date stays raw. Rows without a close (delisting tails) are masked: unranked,
    ranked features 0. Adds the model inputs ret_n, fund_date_n, rf_n, mkt_ret_n, vix_n.
    Reads: <align.out>, <extra_prices.out>
    """
    df = _read(cfg["align"]["out"])
    df["ret_n"], df["fund_date_n"] = df["ret"], df["fund_date"]
    ranked = [*RANKED, "ret_n", "fund_date_n"]
    df.loc[df["close"].isna(), ranked] = np.nan  # delisted: not in the cross-section
    for f in ranked:
        by_date = df.groupby("date")[f]
        rank = cast(pd.Series, by_date.rank(method="average"))
        n = cast(pd.Series, by_date.transform("count"))
        fill = 1.0 if f == "fund_date_n" else 0.0  # no report in force: stalest
        df[f] = (rank - 1).div(n - 1).mul(2).sub(1).fillna(fill)  # n == 1 → 0/0 → fill

    m = _market(cfg)
    w = m.expanding(min_periods=NORM_MIN_DAYS)
    z = (m - w.mean()) / w.std()
    start, end = pd.Timestamp(cfg["universe"]["start"]), pd.Timestamp(cfg["clean"]["spread_end"])
    fit = z.loc[(z.index >= start) & (z.index < end)]
    alpha = pd.Series({c: _spread(fit[c].dropna().to_numpy()) for c in z})
    log.info("tanh spreads: %s", ", ".join(f"{c} {a:.3f}" for c, a in alpha.items()))
    z = cast(pd.DataFrame, np.tanh(z * alpha)).add_suffix("_n")
    df = df.merge(z, left_on="date", right_index=True, how="left")
    if df[z.columns].isna().to_numpy().any():
        raise RuntimeError(f"market inputs need {NORM_MIN_DAYS} extra-price days before the panel")
    path = Path(cfg["clean"]["out"])
    store.write_parquet(df, path)
    log.info("wrote %s (%d rows, %d features ranked)", path, len(df), len(RANKED))
