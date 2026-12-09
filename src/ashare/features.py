"""从收盘价派生的指标：收益、净值、回撤、波动、Beta、动量。

约定：
- 收益率用前复权收盘价重算，不用接口给的涨跌幅（后者口径随除权变化）
- 年化统一按 trading days/年，默认 252，取 configs/settings.yaml
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def annual_days() -> int:
    return int(config.param("annual_days") or 252)


def daily_returns(close: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """日收益率（小数）。首行因为缺前值记为 NaN。"""
    return close.pct_change(fill_method=None)


def cumulative_nav(returns: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """累计净值：每个标的以自己首个交易日的 1.0 为起点连乘。

    两件事必须同时成立，否则数字会错：
    1. 不补 0——某标的还没有数据的区间保持缺失，不能画成"净值横盘"的假历史；
    2. 首个有效收益的前一格补 1.0——那一格是该标的的首个交易日，
       净值起点只能是它，否则会把上市首日的涨跌丢掉（累计收益会虚高）。
    """
    nav = (1.0 + returns).cumprod()

    if isinstance(nav, pd.Series):
        first = returns.first_valid_index()
        if first is not None:
            pos = nav.index.get_loc(first)
            if pos > 0:
                nav.iloc[pos - 1] = 1.0
        return nav

    for name in nav.columns:
        first = returns[name].first_valid_index()
        if first is None:
            continue
        pos = nav.index.get_loc(first)
        if pos > 0:
            nav.iloc[pos - 1, nav.columns.get_loc(name)] = 1.0
    return nav


def annual_returns(returns: pd.DataFrame) -> pd.DataFrame:
    """按自然年复利，得到每年的收益率（小数）。

    min_count=1 保证整年都没有数据的年份记为缺失，而不是 1.0 - 1 = 0%，
    否则会凭空造出一根"当年收益 0%"的柱子。
    """
    grouped = (1.0 + returns).groupby(returns.index.year).prod(min_count=1) - 1.0
    grouped.index.name = "year"
    return grouped


def drawdown_series(nav: pd.Series) -> pd.Series:
    """回撤序列（<=0 的小数）。"""
    peak = nav.cummax()
    return nav / peak - 1.0


def drawdown_table(nav: pd.DataFrame) -> pd.DataFrame:
    """每个标的当前回撤与历史最大回撤。"""
    out = {}
    for name in nav.columns:
        series = nav[name].dropna()
        dd = drawdown_series(series)
        trough = dd.idxmin()
        peak = series.loc[:trough].idxmax()
        out[name] = {
            "当前回撤": float(dd.iloc[-1]) if len(dd) else np.nan,
            "最大回撤": float(dd.min()) if len(dd) else np.nan,
            "最大回撤峰日": peak,
            "最大回撤谷日": trough,
        }
    return pd.DataFrame(out).T


def annualized_return(nav: pd.Series, days: int | None = None) -> float:
    """几何年化收益率。"""
    days = days or annual_days()
    series = nav.dropna()
    if len(series) < 2:
        return np.nan
    years = len(series) / days
    total = series.iloc[-1] / series.iloc[0]
    if total <= 0 or years <= 0:
        return np.nan
    return float(total ** (1.0 / years) - 1.0)


def rolling_vol(returns: pd.DataFrame, window: int | None = None, days: int | None = None) -> pd.DataFrame:
    """滚动年化波动率。"""
    window = window or int(config.param("rolling_vol_window") or 20)
    days = days or annual_days()
    return returns.rolling(window).std() * np.sqrt(days)


def beta(asset: pd.Series, bench: pd.Series) -> float:
    """相对基准的 Beta = cov / var。"""
    joined = pd.concat([asset, bench], axis=1).dropna()
    if len(joined) < 3:
        return np.nan
    a, b = joined.iloc[:, 0], joined.iloc[:, 1]
    var = b.var()
    if not var:
        return np.nan
    return float(a.cov(b) / var)


def correlation(asset: pd.Series, bench: pd.Series) -> float:
    """日收益相关系数。"""
    joined = pd.concat([asset, bench], axis=1).dropna()
    if len(joined) < 3:
        return np.nan
    return float(joined.iloc[:, 0].corr(joined.iloc[:, 1]))


def momentum(close: pd.DataFrame, window: int | None = None) -> pd.DataFrame:
    """区间动量：当前收盘 / window 个交易日前收盘 - 1。"""
    window = window or int(config.param("momentum_window") or 60)
    return close / close.shift(window) - 1.0


def momentum_rank(mom: pd.DataFrame) -> pd.DataFrame:
    """动量排名，1 = 最强。只在截面完整的日期上排名。"""
    return mom.rank(axis=1, ascending=False, method="min")


def vol_percentile(vol: pd.DataFrame, window: int | None = None) -> pd.Series:
    """最新波动率在过去 window 个交易日中的分位（0-1）。"""
    window = window or int(config.param("vol_percentile_window") or 250)
    out = {}
    for name in vol.columns:
        series = vol[name].dropna()
        if series.empty:
            out[name] = np.nan
            continue
        tail = series.tail(window)
        out[name] = float((tail <= series.iloc[-1]).mean())
    return pd.Series(out, name="波动率分位")


def sharpe(returns: pd.Series, risk_free: float | None = None, days: int | None = None) -> float:
    """年化夏普：无风险利率按年化小数传入。"""
    days = days or annual_days()
    rf = config.param("risk_free_rate") if risk_free is None else risk_free
    series = returns.dropna()
    if series.empty or series.std() == 0:
        return np.nan
    excess = series - float(rf) / days
    return float(excess.mean() / series.std() * np.sqrt(days))
