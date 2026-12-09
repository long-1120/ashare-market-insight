"""快照的回归测试：保证 clone 后不联网也能复现结论。

快照 data/snapshot/prices.csv.gz 是入库文件，这里校验它的结构与覆盖面，
避免以后更新数据时把快照写坏、导致 README 里"离线可复现"的说法失效。
"""

from __future__ import annotations

import pandas as pd

from ashare import config, fetch


def test_snapshot_exists():
    assert config.DATA_SNAPSHOT.exists(), "缺少 data/snapshot/prices.csv.gz"


def test_snapshot_covers_whole_universe():
    snapshot = fetch.load_snapshot()
    assert snapshot is not None
    assert set(snapshot["name"]) == set(config.universe())


def test_snapshot_columns_and_types():
    snapshot = fetch.load_snapshot()
    assert snapshot is not None
    expected = {"date", "name", "open", "close", "high", "low", "volume", "amount", "pct_chg"}
    assert expected.issubset(snapshot.columns)
    assert pd.api.types.is_datetime64_any_dtype(snapshot["date"])
    assert snapshot["close"].gt(0).all(), "收盘价应为正值"
    assert not snapshot.duplicated(["date", "name"]).any(), "同一标的同一交易日不应重复"


def test_snapshot_has_no_gaps_per_index():
    snapshot = fetch.load_snapshot()
    assert snapshot is not None
    min_days = int(config.get("analysis.min_trading_days", 1200))
    counts = snapshot.groupby("name")["date"].count()
    assert counts.min() >= min_days, f"样本过少：{counts.to_dict()}"


def test_fallback_without_raw_cache(tmp_path, monkeypatch):
    """raw 缓存缺失时应自动退回快照。"""
    name = next(iter(config.universe()))
    monkeypatch.setattr(config, "DATA_RAW", tmp_path)
    frame = fetch.load_cached(name)
    assert not frame.empty
    assert "close" in frame.columns
