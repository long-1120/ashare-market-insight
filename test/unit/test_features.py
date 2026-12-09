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
