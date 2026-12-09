"""quality 模块的单元测试：每条检查都能单独复现。"""

from __future__ import annotations

import pandas as pd

from ashare import quality


def make_long(rows: list[dict]) -> pd.DataFrame:
    base = pd.DataFrame(rows)
    if "volume" not in base:
        base["volume"] = 1000.0
    return base


def test_duplicates_detected():
    long = make_long(
        [
            {"date": pd.Timestamp("2024-01-02"), "name": "A", "close": 10.0, "volume": 1.0, "pct_chg": 0.0},
            {"date": pd.Timestamp("2024-01-02"), "name": "A", "close": 10.0, "volume": 1.0, "pct_chg": 0.0},
        ]
    )
    records = quality.check_duplicates(long)
    assert records[0]["level"] == "error"
    assert records[0]["count"] == 2


def test_positive_price_check():
    long = make_long(
        [{"date": pd.Timestamp("2024-01-02"), "name": "A", "close": 0.0, "pct_chg": 0.0}]
    )
    records = quality.check_price_positive(long)
    assert records[0]["level"] == "error"


def test_pct_consistency_flags_mismatch():
    long = make_long(
        [
            {"date": pd.Timestamp("2024-01-02"), "name": "A", "close": 100.0, "pct_chg": 0.0},
            {"date": pd.Timestamp("2024-01-03"), "name": "A", "close": 101.0, "pct_chg": 5.0},
        ]
    )
    records = quality.check_pct_consistency(long)
    assert records[0]["level"] == "warn"
    assert records[0]["count"] == 1


def test_outlier_threshold_from_argument():
    long = make_long(
        [
            {"date": pd.Timestamp("2024-01-02"), "name": "A", "close": 100.0, "pct_chg": 0.0},
            {"date": pd.Timestamp("2024-01-03"), "name": "A", "close": 120.0, "pct_chg": 9.5},
        ]
    )
    hit = quality.check_outliers(long, threshold=8.0)
    miss = quality.check_outliers(long, threshold=12.0)
    assert hit[0]["level"] == "warn"
    assert miss[0]["level"] == "ok"


def test_run_checks_returns_sorted_table():
    long = make_long(
        [
            {"date": pd.Timestamp("2024-01-02"), "name": "A", "close": 100.0, "pct_chg": 0.0},
            {"date": pd.Timestamp("2024-01-03"), "name": "A", "close": 101.0, "pct_chg": 1.0},
        ]
    )
    table = quality.run_checks(long)
    assert list(table.columns) == ["level", "check", "target", "detail", "count"]
    levels = list(table["level"])
    assert levels == sorted(levels, key=lambda v: {"error": 0, "warn": 1, "ok": 2}[v])
    assert set(quality.summary(table)) == {"error", "warn", "ok"}
