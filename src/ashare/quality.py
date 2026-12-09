"""数据质量检查：把"哪里可能有问题"记成表，而不是靠肉眼扫。

每条记录：level（error/warn/skip/ok）、check、target、detail、count

skip 表示"这一项在当前数据源上无法校验"，与"通过"分开记，
避免像以前那样拿重算值跟重算值自己比、结果恒为通过。
"""

from __future__ import annotations

import pandas as pd

from . import config

_ORDER = {"error": 0, "warn": 1, "skip": 2, "ok": 3}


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


def check_pct_consistency(long: pd.DataFrame, tolerance: float | None = None) -> list[dict]:
    """接口返回的原始涨跌幅与用收盘价重算的涨跌幅是否一致（百分点）。

    比对的是 pct_chg_raw（接口原值）而不是 pct_chg（本仓库重算值），
    否则等于自己跟自己比，永远通过。
    """
    if tolerance is None:
        tolerance = float(config.param("pct_tolerance") or 0.2)

    has_raw = "pct_chg_raw" in long.columns and long["pct_chg_raw"].notna().any()
    if not has_raw:
        return [
            _record(
                "skip",
                "涨跌幅一致性",
                "全部标的",
                "数据源未返回原始涨跌幅（腾讯接口只给价格），本项无法校验；改由 OHLC 一致性检查",
                0,
            )
        ]

    records = []
    for name, group in long.groupby("name"):
        group = group.sort_values("date")
        recomputed = group["close"].pct_change(fill_method=None) * 100
        diff = (group["pct_chg_raw"] - recomputed).abs()
        bad = diff > tolerance
        bad_count = int(bad.sum())
        if bad_count:
            worst = float(diff.max())
            records.append(
                _record(
                    "warn",
                    "涨跌幅一致性",
                    name,
                    f"{bad_count} 行接口原值与重算结果差异超过 {tolerance} 个百分点，最大 {worst:.2f}",
                    bad_count,
                )
            )
        else:
            records.append(_record("ok", "涨跌幅一致性", name, f"接口原值与重算结果差异均 <= {tolerance}", 0))
    return records


def check_ohlc(long: pd.DataFrame) -> list[dict]:
    """开高低收的内在关系：low <= open/close <= high 且 low <= high。

    这项不依赖接口是否给出涨跌幅，任何数据源上都能真正失败，
    用来发现列错位、复权拼接错误这类会直接毁掉结论的问题。
    """
    records = []
    for name, group in long.groupby("name"):
        bad = (
            (group["high"] < group["low"])
            | (group["close"] > group["high"])
            | (group["close"] < group["low"])
            | (group["open"] > group["high"])
            | (group["open"] < group["low"])
        )
        count = int(bad.sum())
        if count:
            first = group.loc[bad].iloc[0]
            records.append(
                _record(
                    "error",
                    "OHLC 一致性",
                    name,
                    f"{count} 行开高低收关系不成立，例 {first['date']:%Y-%m-%d}",
                    count,
                )
            )
    if not records:
        records.append(_record("ok", "OHLC 一致性", "全部标的", "开高低收关系全部成立", 0))
    return records


def check_freshness(long: pd.DataFrame, max_days: int | None = None) -> list[dict]:
    """最新交易日距今是否过远，防止抓取失败后静默用旧数据出结论。"""
    if max_days is None:
        max_days = int(config.param("max_stale_days") or 12)
    latest = pd.to_datetime(long["date"]).max().normalize()
    today = pd.Timestamp.today().normalize()
    gap = int((today - latest).days)
    detail = f"最新交易日 {latest:%Y-%m-%d}，距今天 {gap} 天（阈值 {max_days} 天）"
    if gap > max_days:
        return [_record("warn", "数据新鲜度", "全部标的", detail + "，数据可能未更新", gap)]
    return [_record("ok", "数据新鲜度", "全部标的", detail, gap)]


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
    records += check_ohlc(long)
    records += check_pct_consistency(long)
    records += check_zero_volume(long)
    records += check_outliers(long)
    records += check_freshness(long)

    table = pd.DataFrame(records, columns=["level", "check", "target", "detail", "count"])
    table["_order"] = table["level"].map(_ORDER)
    return table.sort_values(["_order", "check", "target"]).drop(columns="_order").reset_index(drop=True)


def summary(table: pd.DataFrame) -> dict[str, int]:
    """问题清单的计数摘要。"""
    counts = table["level"].value_counts().to_dict()
    return {
        "error": int(counts.get("error", 0)),
        "warn": int(counts.get("warn", 0)),
        "skip": int(counts.get("skip", 0)),
        "ok": int(counts.get("ok", 0)),
    }
