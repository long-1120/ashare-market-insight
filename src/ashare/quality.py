"""数据质量检查：把"哪里可能有问题"记成表，而不是靠肉眼扫。

每条记录：level（ok/warn/error）、check、target、detail、count
"""

from __future__ import annotations

import pandas as pd

from . import config


def _record(level: str, check: str, target: str, detail: str, count: int = 0) -> dict:
    return {
        "level": level,
        "check": check,
        "target": target,
        "detail": detail,
        "count": count,
    }


def check_coverage(long: pd.DataFrame, min_days: int | None = None) -> list[dict]:
    """每个标的的交易日数量是否足够。"""
    min_days = min_days or int(config.param("min_trading_days") or 200)
    records = []
    for name, group in long.groupby("name"):
        days = group["date"].nunique()
        if days < min_days:
            records.append(
                _record("warn", "交易日覆盖", name, f"仅 {days} 个交易日，少于阈值 {min_days}", days)
            )
        else:
            records.append(_record("ok", "交易日覆盖", name, f"{days} 个交易日", days))
    return records


def check_duplicates(long: pd.DataFrame) -> list[dict]:
    """同一标的同一日期是否重复。"""
    dup = long.duplicated(subset=["name", "date"], keep=False)
    count = int(dup.sum())
    if count:
        names = ", ".join(sorted(long.loc[dup, "name"].unique()))
        return [_record("error", "重复记录", names, f"{count} 行 (标的, 日期) 重复", count)]
    return [_record("ok", "重复记录", "全部标的", "无重复", 0)]


def check_price_positive(long: pd.DataFrame) -> list[dict]:
    """收盘价必须为正。"""
    bad = long[long["close"] <= 0]
    if len(bad):
        names = ", ".join(sorted(bad["name"].unique()))
        return [_record("error", "价格非正", names, f"{len(bad)} 行收盘价 <= 0", len(bad))]
    return [_record("ok", "价格非正", "全部标的", "无异常", 0)]


def check_pct_consistency(long: pd.DataFrame, tolerance: float = 0.2) -> list[dict]:
    """接口给的涨跌幅与用收盘价重算的涨跌幅是否一致（百分点）。"""
    records = []
    for name, group in long.groupby("name"):
        group = group.sort_values("date")
        recomputed = group["close"].pct_change(fill_method=None) * 100
        diff = (group["pct_chg"] - recomputed).abs()
        bad = diff > tolerance
        bad_count = int(bad.sum())
        if bad_count:
            worst = float(diff.max())
            records.append(
                _record(
                    "warn",
                    "涨跌幅一致性",
                    name,
                    f"{bad_count} 行与重算结果差异超过 {tolerance} 个百分点，最大 {worst:.2f}",
                    bad_count,
                )
            )
        else:
            records.append(_record("ok", "涨跌幅一致性", name, "与重算结果一致", 0))
    return records


def check_zero_volume(long: pd.DataFrame) -> list[dict]:
    """成交量为 0 通常是停牌或接口缺失。"""
    records = []
    for name, group in long.groupby("name"):
        zero = int((group["volume"] <= 0).sum())
        if zero:
            records.append(
                _record("warn", "零成交量", name, f"{zero} 个交易日成交量为 0", zero)
            )
    if not records:
        records.append(_record("ok", "零成交量", "全部标的", "无零成交", 0))
    return records


def check_outliers(long: pd.DataFrame, threshold: float | None = None) -> list[dict]:
    """单日涨跌幅超过阈值，需要回查是否除权或数据错误。"""
    threshold = threshold or float(config.param("outlier_pct") or 8.0)
    records = []
    for name, group in long.groupby("name"):
        extreme = group[group["pct_chg"].abs() > threshold]
        if len(extreme):
            worst = extreme.loc[extreme["pct_chg"].abs().idxmax()]
            records.append(
                _record(
                    "warn",
                    "极端单日涨跌",
                    name,
                    f"{len(extreme)} 次超过 ±{threshold}%，最大 {worst['pct_chg']:.2f}% @ {worst['date']:%Y-%m-%d}",
                    len(extreme),
                )
            )
    if not records:
        records.append(_record("ok", "极端单日涨跌", "全部标的", f"无超过 ±{threshold}% 的记录", 0))
    return records


def run_checks(long: pd.DataFrame) -> pd.DataFrame:
    """执行全部检查，返回一张问题清单。"""
    records: list[dict] = []
    records += check_coverage(long)
    records += check_duplicates(long)
    records += check_price_positive(long)
    records += check_pct_consistency(long)
    records += check_zero_volume(long)
    records += check_outliers(long)

    table = pd.DataFrame(records, columns=["level", "check", "target", "detail", "count"])
    order = {"error": 0, "warn": 1, "ok": 2}
    table["_order"] = table["level"].map(order)
    return table.sort_values(["_order", "check", "target"]).drop(columns="_order").reset_index(drop=True)


def summary(table: pd.DataFrame) -> dict[str, int]:
    """问题清单的计数摘要。"""
    counts = table["level"].value_counts().to_dict()
    return {
        "error": int(counts.get("error", 0)),
        "warn": int(counts.get("warn", 0)),
        "ok": int(counts.get("ok", 0)),
    }
