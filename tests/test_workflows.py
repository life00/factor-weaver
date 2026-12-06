"""train / eval / report workflows on a synthetic panel and a temporary MLflow store."""

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from factor_weaver import models
from factor_weaver.engine import market as mkt
from factor_weaver.engine.market import Market
from factor_weaver.eval.folds import Fold
from factor_weaver.models.benchmarks import equal_weight
from factor_weaver.workflows import evaluate, report, train

YEARS = range(2020, 2022)


@pytest.fixture(autouse=True)
def serial():
    """train and eval in this process: the fake models below are monkeypatched in."""
    from joblib import parallel_config

    with parallel_config(backend="sequential"):
        yield


def _cfg(tmp_path: Path, **entries: Any) -> dict[str, Any]:
    return {
        "clean": {"out": str(tmp_path / "panel.parquet"), "fit_end": "2016-01-01"},
        "window": {"start": "2020-01-01", "end": "2022-01-01"},
        "walk_forward": {"train_start": "2015-01-01", "valid_years": 2, "refit": "Y"},
        "fees_bps": 10,
        "no_trade_band": 0,
        "rebalance": "M",
        "models": {"equal_weight": {}, **entries},
        "models_out": str(tmp_path / "models"),
        "mlflow": {
            "experiment": "test",
            "tracking_uri": (tmp_path / "mlruns").as_uri(),
            "artifacts": str(tmp_path / "artifacts"),
        },
    }


def _todo(*args: Any) -> models.Provider:
    raise NotImplementedError("todo")  # a placeholder model without a fit


def _args(*names: str, **flags: Any) -> argparse.Namespace:
    return argparse.Namespace(**{"models": list(names), "start": None, "end": None, **flags})


def test_unknown_models_are_rejected(tmp_path: Path):
    for workflow in (train, evaluate):
        with pytest.raises(SystemExit, match="unknown model 'mystery'"):
            workflow.run(_cfg(tmp_path), _args("mystery", refresh=False))


def test_default_selection_is_the_configured_models_then_the_reference(tmp_path: Path):
    cfg = _cfg(tmp_path, rl={})
    names = models.select(cfg, [], also=(evaluate.REFERENCE,))
    assert names == ["equal_weight", "rl", "index_buy_hold"]
    assert models.select(cfg, ["rl"]) == ["rl"]


def test_train_fits_each_fold_once_resumes_and_never_reuses_a_stale_fit(
    tmp_path: Path, panel: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    fitted = []

    def fit(spec: dict[str, Any], market: Market, fold: Fold, path: Path) -> None:
        assert len(market.dates) == fold.valid.stop  # the market ends on the last validation day
        fitted.append(fold.year)

    monkeypatch.setitem(models.REGISTRY, "fake", models.Model(equal_weight.make, fit))
    cfg, root = _cfg(tmp_path, fake={"depth": 2}), tmp_path / "models" / "fake"

    train.run(cfg, _args(refresh=False))  # equal_weight has nothing to train
    assert fitted == [2020, 2021] and models.ready(cfg, "fake", YEARS)
    assert not (tmp_path / "models" / "equal_weight").exists()
    train.run(cfg, _args(refresh=False))
    assert fitted == [2020, 2021]  # finished folds are skipped

    (root / "2021" / "done").unlink()  # interrupted mid-fold, with a partial save
    (root / "2021" / "last.pt").write_text("partial")
    train.run(cfg, _args(refresh=False))
    assert fitted == [2020, 2021, 2021] and (root / "2021" / "last.pt").exists()  # in place

    cfg["models"]["fake"]["depth"] = 3  # the config changed: the fits are stale
    assert not models.ready(cfg, "fake", YEARS)  # eval refuses them
    with pytest.raises(SystemExit, match="another panel or config"):
        train.run(cfg, _args("fake", refresh=False))
    with caplog.at_level(logging.WARNING):
        train.run(cfg, _args(refresh=False))
    assert "skipping fake" in caplog.text and len(fitted) == 3
    train.run(cfg, _args(refresh=True))
    assert fitted[3:] == [2020, 2021] and models.ready(cfg, "fake", YEARS)
    assert not (root / "2021" / "last.pt").exists()  # --refresh starts the fold from scratch


def test_placeholders_error_when_named_and_are_skipped_otherwise(
    tmp_path: Path, panel: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setitem(models.REGISTRY, "todo", models.Model(_todo))
    cfg = _cfg(tmp_path, todo={}, rl={})
    with pytest.raises(SystemExit, match="rl: training is not implemented yet"):
        train.run(cfg, _args("rl", refresh=False))
    with pytest.raises(SystemExit, match="rl: not trained"):
        evaluate.run(cfg, _args("rl"))
    with pytest.raises(SystemExit, match="todo: not implemented yet"):  # nothing to fit
        evaluate.run(cfg, _args("todo"))
    with caplog.at_level(logging.INFO):
        train.run(cfg, _args(refresh=False))
    assert "skipping rl" in caplog.text
    assert "todo: nothing to train" in caplog.text
    assert not list((tmp_path / "models").iterdir())  # a placeholder leaves nothing behind


def test_walk_forward_carries_the_portfolio_across_test_years(
    tmp_path: Path, panel: Path, monkeypatch: pytest.MonkeyPatch
):
    made = []

    def make(spec: dict[str, Any], market: Market, fold: Fold, path: Path) -> models.Provider:
        made.append((fold.year, len(market.dates) == fold.valid.stop, path.name))
        return equal_weight.make(spec, market, fold, path)

    monkeypatch.setitem(models.REGISTRY, "fake", models.Model(make))
    cfg = _cfg(tmp_path, fake={})
    cfg["window"]["start"] = "2020-01-15"  # not a rebalance day: the record still starts invested
    daily, weights, ic = evaluate.walk_forward(cfg, mkt.load(cfg), "fake")
    assert made == [(2020, True, "2020"), (2021, True, "2021")]  # one provider per test year
    assert daily.index[0] == pd.Timestamp("2020-01-15") and daily.index[-1].year == 2021
    assert daily.index.is_monotonic_increasing and daily.index.is_unique
    assert daily["turnover"].iloc[0] == pytest.approx(1)  # the one full purchase
    assert daily["invested"].iloc[1:].min() == pytest.approx(1)  # never sold at the year boundary
    assert 0 < daily["turnover"].loc["2021-01-01":].iloc[0] < 0.1  # January: a drift rebalance
    assert weights.index[0] == daily.index[0] and weights.shape[1] == 4
    assert ic is None  # 1/N has no score


def _foresight(full: Market) -> models.Model:
    """A scored 1/N whose score is the realized return to the next monthly rebalance,
    reversed when the ret_n input is zeroed (set it to 1 in the panel)."""
    days = np.flatnonzero(mkt.schedule(full.dates, "M"))

    def make(spec: dict[str, Any], market: Market, fold: Fold, path: Path) -> models.Provider:
        plain = equal_weight.make(spec, market, fold, path)

        def decide(market: Market, held: np.ndarray) -> models.Decision:
            t = len(market.dates) - 1
            later = days[days > t]
            future = mkt.forward(full, t, int(later[0])) if len(later) else np.zeros(4)
            return lambda x: future * np.sign(x[:, 0] - 0.5), lambda _: plain(market, held)

        return models.Scored(decide)

    return models.Model(make)


def test_walk_forward_records_the_rank_ic_of_a_scored_model(
    tmp_path: Path, panel: Path, monkeypatch: pytest.MonkeyPatch
):
    pd.read_parquet(panel).assign(ret_n=1.0).to_parquet(panel)
    cfg = _cfg(tmp_path, fake={"inputs": ["ret", "behavioral"]})
    full = mkt.load(cfg)
    monkeypatch.setitem(models.REGISTRY, "fake", _foresight(full))
    daily, weights, ic = evaluate.walk_forward(cfg, full, "fake")
    assert ic is not None and list(ic.columns) == ["score", "ret_n", "sentiment", "attention"]
    assert ic.index[0] == pd.Timestamp("2020-01-01") and len(ic) == 23  # the last month: no next
    assert (ic["score"] == 1).all() and (ic["ret_n"] == -1).all()
    plain = evaluate.walk_forward(cfg, full, "equal_weight")
    pd.testing.assert_frame_equal(daily, plain[0])  # the recording changes no weight
    pd.testing.assert_frame_equal(weights, plain[1])


@pytest.mark.filterwarnings("ignore:divide by zero")  # foresight: IC 1 every day, rank_ic_t inf
def test_eval_tracks_each_model_and_report_shows_its_latest_run(
    tmp_path: Path,
    panel: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    # ponytail: MLflow's file store, which needs this opt-in since 3.x; a fresh sqlite store
    # (what eval.yaml uses) runs its migrations and costs 7 s. Switch if the file store goes.
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setitem(models.REGISTRY, "todo", models.Model(_todo))
    pd.read_parquet(panel).assign(ret_n=1.0).to_parquet(panel)
    cfg = _cfg(tmp_path, gbrt={}, todo={}, fake={"inputs": ["ret"]})
    monkeypatch.setitem(models.REGISTRY, "fake", _foresight(mkt.load(cfg)))
    with caplog.at_level(logging.WARNING):
        evaluate.run(cfg, _args())
    assert "skipping gbrt" in caplog.text and "skipping todo" in caplog.text
    evaluate.run(cfg, _args())  # a second run reuses the experiment
    out = tmp_path / "report.csv"
    report.run(cfg, argparse.Namespace(experiment=None, out=str(out)))
    table = pd.read_csv(out)
    assert table["model"].tolist() == ["equal_weight", "fake", "index_buy_hold"]  # one row each
    assert table["window"].tolist() == ["2020-01-01..2022-01-01"] * 3
    days = len(pd.bdate_range("2020-01-01", "2021-12-31"))
    assert table["sharpe"].notna().all()
    assert table["avg_turnover"].iloc[2] == pytest.approx(252 / days)  # the one purchase
    assert table["rank_ic"].tolist()[1] == 1 and table["rank_ic"].isna().sum() == 2  # scored only
    assert table["importance.ret_n"].tolist()[1] == 2  # IC 1 -> -1 without ret_n
    assert len(list((tmp_path / "artifacts").rglob("daily.parquet"))) == 6  # not in ./mlruns
    assert len(list((tmp_path / "artifacts").rglob("weights.parquet"))) == 4  # models only
    assert len(list((tmp_path / "artifacts").rglob("ic.parquet"))) == 2  # scored models only
