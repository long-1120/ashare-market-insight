"""metrics 模块的单元测试：汇总表、相关矩阵、轮动统计。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ashare import features, metrics


def make_market(days: int = 300) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """构造三个走势不同的标的：A 稳步上涨、B 横盘、C 下跌。"""
    rng = np.random.default_rng(7)
    idx = pd.date_range("2023-01-02", periods=days, freq="B")
    shocks = rng.normal(0, 0.008, size=(days, 3))
    drift = np.array([0.0008, 0.0, -0.0005])
    returns = pd.DataFrame(shocks + drift, index=idx, columns=["A", "B", "C"])
    nav = features.cumulative_nav(returns)
    return nav, returns, returns.cumsum()


def test_summary_table_columns_and_order():
    nav, returns, _ = make_market()
    table = metrics.summary_table(nav, returns, bench="B")

    assert list(table.index) == list(table.sort_values("年化收益", ascending=False).index)
    assert table.loc["B", "Beta"] == 1.0
    assert table.loc["B", "与基准相关"] == 1.0
    assert table.loc["A", "年化收益"] > table.loc["C", "年化收益"]
    assert table.loc["A", "交易日数"] == len(nav)


def test_correlation_matrix_is_symmetric_with_unit_diagonal():
    _, returns, _ = make_market()
    matrix = metrics.correlation_matrix(returns, window=200)

    assert matrix.shape == (3, 3)
    assert np.allclose(np.diag(matrix), 1.0)
    assert np.allclose(matrix.values, matrix.values.T)


def test_correlation_pairs_drops_self_pairs():
    _, returns, _ = make_market()
    matrix = metrics.correlation_matrix(returns)
    pairs = metrics.correlation_pairs(matrix, top=1)
    assert len(pairs) == 2  # 最高一条 + 最低一条
    assert all(row["标的A"] != row["标的B"] for _, row in pairs.iterrows())


def test_correlation_pairs_does_not_overlap_on_small_universe():
    """3 个标的有 3 组配对，top=3 时首尾会重叠——应收紧成互不重复。"""
    _, returns, _ = make_market()
    matrix = metrics.correlation_matrix(returns)
    pairs = metrics.correlation_pairs(matrix, top=3)
    assert len(pairs) == len(pairs.drop_duplicates(subset=["标的A", "标的B"]))
    assert len(pairs) <= 3


def test_rotation_stats_counts_leaders():
    idx = pd.date_range("2024-01-01", periods=4, freq="B")
    rank = pd.DataFrame(
        {
            "A": [1, 2, 1, 1],
            "B": [2, 1, 2, 2],
            "C": [3, 3, 3, 3],
        },
        index=idx,
    )
    stats = metrics.rotation_stats(rank)
    assert stats.loc["A", "第一名次数"] == 3
    assert stats.loc["B", "第一名次数"] == 1
    assert stats.loc["C", "最新排名"] == 3


def test_latest_snapshot_has_one_row_per_name():
    nav, returns, _ = make_market()
    vol = features.rolling_vol(returns)
    rank = features.momentum_rank(features.momentum(nav))
    snapshot = metrics.latest_snapshot(nav, vol, rank)
    assert len(snapshot) == 3
    assert list(snapshot.columns) == ["最新净值", "滚动波动", "动量排名"]
