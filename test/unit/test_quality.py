"""quality 模块的单元测试：每条检查都能单独复现。"""

from __future__ import annotations

import pandas as pd

from ashare import quality


def make_long(rows: list[dict]) -> pd.DataFrame:
    base = pd.DataFrame(rows)
    if "volume" not in base:
        base["volume"] = 1000.0
    # 默认让开高低收自洽，个别用例再单独覆盖
    if "open" not in base:
        base["open"] = base["close"]
    if "high" not in base:
        base["high"] = base["close"]
    if "low" not in base:
        base["low"] = base["close"]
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
            {"date": pd.Timestamp("2024-01-02"), "name": "A", "close": 100.0, "pct_chg": 0.0, "pct_chg_raw": 0.0},
            {"date": pd.Timestamp("2024-01-03"), "name": "A", "close": 101.0, "pct_chg": 1.0, "pct_chg_raw": 5.0},
        ]
    )
    records = quality.check_pct_consistency(long)
    assert records[0]["level"] == "warn"
    assert records[0]["count"] == 1


def test_pct_consistency_is_skipped_without_raw_values():
    """腾讯源不返回原始涨跌幅时，这一项必须记成"跳过"，而不是假装通过。"""
    long = make_long(
        [
            {"date": pd.Timestamp("2024-01-02"), "name": "A", "close": 100.0, "pct_chg": 0.0},
            {"date": pd.Timestamp("2024-01-03"), "name": "A", "close": 101.0, "pct_chg": 1.0},
        ]
    )
    records = quality.check_pct_consistency(long)
    assert records[0]["level"] == "skip"


def test_ohlc_check_catches_broken_bar():
    good = make_long([{"date": pd.Timestamp("2024-01-02"), "name": "A", "close": 10.0}])
    assert quality.check_ohlc(good)[0]["level"] == "ok"

    broken = make_long(
        [
            {
                "date": pd.Timestamp("2024-01-02"),
                "name": "A",
                "open": 10.0,
                "high": 9.0,
                "low": 8.0,
                "close": 12.0,
            }
        ]
    )
    assert quality.check_ohlc(broken)[0]["level"] == "error"


def test_freshness_warns_on_stale_data():
    old = make_long([{"date": pd.Timestamp("2020-01-02"), "name": "A", "close": 10.0}])
    assert quality.check_freshness(old, max_days=12)[0]["level"] == "warn"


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
    order = {"error": 0, "warn": 1, "skip": 2, "ok": 3}
    assert levels == sorted(levels, key=order.__getitem__)
    assert set(quality.summary(table)) == {"error", "warn", "skip", "ok"}
