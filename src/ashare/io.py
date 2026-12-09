"""把缓存拼成分析用的宽表 / 长表。"""

from __future__ import annotations

import pandas as pd

from . import config, fetch

PRICE_FIELDS = ["open", "close", "high", "low", "volume", "amount", "pct_chg", "pct_chg_raw"]


def load_prices(names: list[str] | None = None) -> pd.DataFrame:
    """长表：每行是一个标的某个交易日的行情。

    列：date, name, open, close, high, low, volume, amount, pct_chg, pct_chg_raw
    旧快照没有 pct_chg_raw 列，缺失时补成 NaN，保证下游质检能统一处理。
    """
    targets = names or list(config.universe())
    frames = []
    for name in targets:
        frame = fetch.load_cached(name).copy()
        for column in PRICE_FIELDS:
            if column not in frame.columns:
                frame[column] = float("nan")
        frame = frame[["date", *PRICE_FIELDS]]
        frame.insert(1, "name", name)
        frames.append(frame)
    long = pd.concat(frames, ignore_index=True)
    return long.sort_values(["date", "name"]).reset_index(drop=True)


def close_wide(names: list[str] | None = None) -> pd.DataFrame:
    """宽表：行是交易日，列是各标的收盘价。"""
    long = load_prices(names)
    wide = long.pivot(index="date", columns="name", values="close")
    return wide.sort_index()


def pct_chg_wide(names: list[str] | None = None) -> pd.DataFrame:
    """宽表：行是交易日，列是各标的当日涨跌幅（%）。"""
    long = load_prices(names)
    wide = long.pivot(index="date", columns="name", values="pct_chg")
    return wide.sort_index()


def volume_wide(names: list[str] | None = None) -> pd.DataFrame:
    """宽表：成交量（手）。"""
    long = load_prices(names)
    wide = long.pivot(index="date", columns="name", values="volume")
    return wide.sort_index()


def coverage(names: list[str] | None = None) -> pd.DataFrame:
    """每个标的的起止日期与交易日数量，用于判断样本是否对齐。"""
    long = load_prices(names)
    grouped = long.groupby("name")["date"]
    table = pd.DataFrame(
        {
            "start": grouped.min(),
            "end": grouped.max(),
            "trading_days": grouped.count(),
        }
    )
    return table.sort_values("trading_days", ascending=False)


def common_days(names: list[str] | None = None) -> pd.DatetimeIndex:
    """所有标的都有数据的交易日（交集），用于对比类计算。"""
    wide = close_wide(names).dropna(how="any")
    return wide.index
