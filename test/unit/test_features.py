"""features 模块的单元测试：用人工构造的小样本，结果可以手算核对。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ashare import features


def make_close(values: list[float]) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=len(values), freq="D")
    return pd.DataFrame({"A": values, "B": [10.0] * len(values)}, index=idx)


def test_daily_returns_first_is_nan():
    close = make_close([100, 110, 121])
    ret = features.daily_returns(close)
    assert np.isnan(ret["A"].iloc[0])
    assert ret["A"].iloc[1] == pytest.approx(0.1)
    assert ret["A"].iloc[2] == pytest.approx(0.1)


def test_cumulative_nav_matches_product():
    close = make_close([100, 110, 121])
    nav = features.cumulative_nav(features.daily_returns(close))
    assert nav["A"].iloc[-1] == pytest.approx(1.21)
    assert nav["B"].iloc[-1] == pytest.approx(1.0)


def test_cumulative_nav_keeps_missing_before_start():
    """晚发布的指数在自身首日之前必须是缺失，而不是净值横盘。"""
    idx = pd.date_range("2024-01-01", periods=5, freq="B")
    returns = pd.DataFrame(
        {"early": [np.nan, 0.01, 0.01, 0.01, 0.01], "late": [np.nan, np.nan, np.nan, 0.1, 0.1]},
        index=idx,
    )
    nav = features.cumulative_nav(returns)

    # 首两个交易日还没有该标的的数据 → 缺失；第 3 天是它的首个交易日 → 净值起点 1.0
    assert nav["late"].iloc[:2].isna().all()
    assert nav["late"].iloc[2] == pytest.approx(1.0)
    assert nav["late"].iloc[3] == pytest.approx(1.1)
    # 起点必须是首个交易日，否则会丢掉上市首日的涨跌
    assert nav["early"].iloc[0] == pytest.approx(1.0)
    # 年化用各自的有效长度：late 只覆盖 3 个交易日，不该按 5 天摊
    ann_late = features.annualized_return(nav["late"], days=252)
    ann_early = features.annualized_return(nav["early"], days=252)
    assert not np.isnan(ann_late)
    assert ann_late != pytest.approx(ann_early)


def test_annual_returns_leaves_fully_missing_year_as_nan():
    """整年无数据的一年不能变成 0% 的柱子。"""
    idx = pd.date_range("2023-12-29", "2024-12-31", freq="B")
    returns = pd.DataFrame({"A": np.nan, "B": 0.001}, index=idx)
    annual = features.annual_returns(returns)

    assert annual.loc[2023, "A"] is np.nan or pd.isna(annual.loc[2023, "A"])
    assert pd.isna(annual.loc[2024, "A"])
    assert annual.loc[2024, "B"] > 0


def test_drawdown_series_and_table():
    close = make_close([100, 120, 60, 90])
    nav = features.cumulative_nav(features.daily_returns(close))
    dd = features.drawdown_series(nav["A"])
    assert dd.min() == pytest.approx(-0.5)  # 120 → 60

    table = features.drawdown_table(nav)
    assert table.loc["A", "最大回撤"] == pytest.approx(-0.5)
    assert pd.Timestamp(table.loc["A", "最大回撤峰日"]).day == 2
    assert pd.Timestamp(table.loc["A", "最大回撤谷日"]).day == 3


def test_annualized_return_flat():
    nav = pd.Series([1.0] * 253, index=pd.date_range("2024-01-01", periods=253, freq="B"))
    assert features.annualized_return(nav, days=252) == pytest.approx(0.0)


def test_beta_of_self_is_one():
    close = make_close([100, 105, 99, 108, 103])
    ret = features.daily_returns(close)["A"]
    assert features.beta(ret, ret) == pytest.approx(1.0)
    assert features.correlation(ret, ret) == pytest.approx(1.0)


def test_momentum_and_rank():
    close = make_close([100, 100, 100, 120, 110])
    mom = features.momentum(close, window=2)
    assert mom["A"].iloc[3] == pytest.approx(0.2)  # 120 / 100 - 1
    rank = features.momentum_rank(mom)
    assert rank["A"].iloc[-1] == 1  # A 涨 10%，B 不动
    assert rank["B"].iloc[-1] == 2


def test_vol_percentile_high_when_latest_is_largest():
    idx = pd.date_range("2024-01-01", periods=60, freq="B")
    values = np.full(60, 0.001)
    values[-1] = 0.05
    ret = pd.DataFrame({"A": values}, index=idx)
    vol = features.rolling_vol(ret, window=5)
    pct = features.vol_percentile(vol, window=30)
    assert pct["A"] == pytest.approx(1.0)
