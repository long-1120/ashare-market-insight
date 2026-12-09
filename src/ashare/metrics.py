"""把指标汇总成可以直接读的表。"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import config, features


def summary_table(nav: pd.DataFrame, returns: pd.DataFrame, bench: str | None = None) -> pd.DataFrame:
    """一行一个标的：累计收益、年化收益、年化波动、最大回撤、夏普、Beta、相关系数。"""
    bench = bench or config.benchmark()
    bench_returns = returns[bench] if bench in returns.columns else None
    bench_nav = nav[bench] if bench in nav.columns else None

    rows = []
    for name in nav.columns:
        series_nav = nav[name].dropna()
        series_ret = returns[name].dropna()
        if series_nav.empty:
            continue
        dd = features.drawdown_series(series_nav)
        row = {
            "累计收益": float(series_nav.iloc[-1] / series_nav.iloc[0] - 1.0),
            "年化收益": features.annualized_return(series_nav),
            "年化波动": float(series_ret.std() * np.sqrt(features.annual_days())),
            "最大回撤": float(dd.min()),
            "夏普": features.sharpe(series_ret),
            "Beta": np.nan,
            "与基准相关": np.nan,
            "起始日": series_nav.index[0],
            "结束日": series_nav.index[-1],
            "交易日数": int(len(series_nav)),
        }
        if bench_returns is not None and name != bench:
            row["Beta"] = features.beta(series_ret, bench_returns)
            row["与基准相关"] = features.correlation(series_ret, bench_returns)
        elif bench_nav is not None and name == bench:
            row["Beta"] = 1.0
            row["与基准相关"] = 1.0
        rows.append((name, row))

    table = pd.DataFrame({name: row for name, row in rows}).T
    table.index.name = "标的"
    return table.sort_values("年化收益", ascending=False)


def correlation_matrix(returns: pd.DataFrame, window: int | None = None) -> pd.DataFrame:
    """最近 window 个交易日的收益相关矩阵；window 为空则用全样本。"""
    window = window or int(config.param("corr_window") or 250)
    tail = returns.dropna(how="any").tail(window)
    return tail.corr()


def correlation_pairs(matrix: pd.DataFrame, top: int = 5) -> pd.DataFrame:
    """把相关矩阵摊成配对，按相关系数排序（去掉自己和重复对称项）。

    top 会被收紧到"组合数的一半"以内，否则首尾两组会重叠，换小指数池时会少配对。
    """
    rows = []
    for a, b in itertools.combinations(matrix.columns, 2):
        value = matrix.loc[a, b]
        if pd.isna(value):
            continue
        rows.append({"标的A": a, "标的B": b, "相关系数": float(value)})
    table = pd.DataFrame(rows).sort_values("相关系数", ascending=False).reset_index(drop=True)
    if table.empty:
        return table
    top = max(1, min(top, len(table) // 2 or 1))
    head = table.head(top)
    tail = table.tail(top)
    return pd.concat([head, tail]).drop_duplicates().reset_index(drop=True)


def rotation_stats(rank: pd.DataFrame) -> pd.DataFrame:
    """动量排名统计：拿过几次第一、平均排名、最新排名。"""
    valid = rank.dropna(how="any")
    if valid.empty:
        return pd.DataFrame(columns=["第一名次数", "平均排名", "最新排名"])
    stats = pd.DataFrame(
        {
            "第一名次数": (valid == 1).sum(),
            "平均排名": valid.mean(),
            "最新排名": valid.iloc[-1],
        }
    )
    return stats.sort_values(["平均排名"]).astype({"第一名次数": int})


def industry_lead_changes(rank: pd.DataFrame, top: int = 3) -> pd.DataFrame:
    """每期前三名的变化：谁进榜、谁掉出榜。"""
    valid = rank.dropna(how="any")
    if valid.empty:
        return pd.DataFrame(columns=["日期", "前三名"])
    leaders = valid.apply(lambda row: "、".join(row.nsmallest(top).index), axis=1)
    return leaders.rename("前三名").to_frame()


def latest_snapshot(nav: pd.DataFrame, vol: pd.DataFrame, rank: pd.DataFrame) -> pd.DataFrame:
    """最新一个交易日的横截面：净值、波动率、动量排名。"""
    last_nav = nav.dropna(how="all").iloc[-1]
    last_vol = vol.dropna(how="all").iloc[-1]
    last_rank = rank.dropna(how="all").iloc[-1]
    table = pd.DataFrame({"最新净值": last_nav, "滚动波动": last_vol, "动量排名": last_rank})
    return table.sort_values("动量排名")
