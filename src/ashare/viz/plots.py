"""常用图表：净值、回撤、年度收益、波动率、相关热力图、动量排名。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from .. import config, features
from . import theme

SOURCE = (
    "数据来源：腾讯财经 / 东方财富公开行情接口（前复权日线）"
    "｜仅供研究，不构成投资建议｜口径见 docs/分析口径.md"
)


def _fmt_pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def plot_nav(nav: pd.DataFrame, path: str | Path, benchmark: str | None = None) -> Path:
    """累计净值曲线，基准加粗。"""
    theme.apply_theme()
    fig, ax = theme.new_figure(height=5.0)
    bench = benchmark or config.benchmark()

    for i, name in enumerate(nav.columns):
        series = nav[name].dropna()
        if series.empty:
            continue
        is_bench = name == bench
        ax.plot(
            series.index,
            series.values,
            label=name,
            color=theme.INK if is_bench else theme.SERIES[i % len(theme.SERIES)],
            linewidth=2.2 if is_bench else 1.3,
            alpha=1.0 if is_bench else 0.85,
        )

    ax.axhline(1.0, color=theme.FAINT, linewidth=0.8, linestyle="--")
    ax.set_ylabel("净值（起点 = 1）")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    latest = nav.dropna(how="all").iloc[-1]
    lead = latest.sort_values(ascending=False)
    subtitle = "、".join(f"{k} {v:.2f}" for k, v in lead.items())
    title = f"区间累计净值：{lead.index[0]} 领先，{lead.index[-1]} 垫底" if len(lead) > 1 else "区间累计净值"
    return theme.finish(fig, title, f"最新净值 {subtitle}", SOURCE, path)


def plot_drawdown(nav: pd.DataFrame, path: str | Path) -> Path:
    """回撤曲线，按最大回撤排序。"""
    theme.apply_theme()
    fig, ax = theme.new_figure()
    table = features.drawdown_table(nav).sort_values("最大回撤")

    for i, name in enumerate(table.index):
        dd = features.drawdown_series(nav[name].dropna())
        ax.plot(dd.index, dd.values * 100, label=name,
                color=theme.SERIES[i % len(theme.SERIES)], linewidth=1.2)

    ax.set_ylabel("回撤（%）")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    worst = table.iloc[0]
    title = f"回撤：{table.index[0]} 最深 {_fmt_pct(worst['最大回撤'])}"
    subtitle = f"谷日 {worst['最大回撤谷日']:%Y-%m-%d}；当前回撤 {_fmt_pct(worst['当前回撤'])}"
    return theme.finish(fig, title, subtitle, SOURCE, path)


def plot_annual_returns(
    annual: pd.DataFrame,
    path: str | Path,
    partial_years: list[int] | None = None,
) -> Path:
    """分年度收益：每个指数一个小图，涨红跌绿。

    以前画成 8 个指数挤在一张图里、图例按指数着色，但柱子实际按涨跌上色，
    图例和柱子对不上。现在颜色只表达涨跌，谁是谁交给小标题，读起来不会错。
    当年还没走完的年份加斜纹，避免把"不完整的一年"读成"表现差"。
    """
    theme.apply_theme()
    names = list(annual.columns)
    years = [int(y) for y in annual.index]
    partial = {int(y) for y in (partial_years or [])}

    ncol = 4 if len(names) > 4 else max(2, len(names))
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(9.2, 0.45 + 1.95 * nrow), sharex=True, sharey=True, squeeze=False
    )
    x = np.arange(len(years))

    for i, name in enumerate(names):
        ax = axes[i // ncol][i % ncol]
        values = annual[name].to_numpy(dtype=float) * 100
        colors = [theme.color_for(0.0 if np.isnan(v) else v) for v in values]
        bars = ax.bar(x, np.nan_to_num(values, nan=0.0), color=colors, width=0.68,
                      edgecolor="white", linewidth=0.5)
        for j, bar in enumerate(bars):
            if years[j] in partial:
                bar.set_hatch("///")
                bar.set_edgecolor(theme.MUTED)
        ax.axhline(0, color=theme.MUTED, linewidth=0.7)
        ax.set_title(name, fontsize=9, color=theme.INK, loc="left", pad=4)
        ax.set_xticks(x)
        ax.set_xticklabels([str(y) for y in years], fontsize=6.5, rotation=45)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="x", visible=False)

    for ax in axes.flat[len(names):]:
        ax.axis("off")
    axes[0][0].set_ylabel("年度收益（%）", fontsize=8)

    handles = [
        Patch(facecolor=theme.UP, label="上涨"),
        Patch(facecolor=theme.DOWN, label="下跌"),
        Patch(facecolor="white", edgecolor=theme.MUTED, hatch="///", label="当年未走完"),
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.999, 0.9),
               ncol=3, frameon=False, fontsize=7.5, handlelength=1.6)

    best = annual.stack().idxmax()
    worst = annual.stack().idxmin()
    title = f"分年度收益：{best[1]} {best[0]} 年最强，{worst[1]} {worst[0]} 年最弱"
    subtitle = (
        f"{best[0]} 年最高 {_fmt_pct(annual.loc[best[0], best[1]])}；"
        f"{worst[0]} 年最低 {_fmt_pct(annual.loc[worst[0], worst[1]])}；"
        "斜纹 = 当年未走完，空白年份 = 该指数尚无数据"
    )
    return theme.finish(fig, title, subtitle, SOURCE, path)


def plot_rolling_vol(vol: pd.DataFrame, path: str | Path, benchmark: str | None = None) -> Path:
    """滚动年化波动率，基准加粗并标注当前分位。"""
    theme.apply_theme()
    fig, ax = theme.new_figure()
    bench = benchmark or config.benchmark()

    for i, name in enumerate(vol.columns):
        series = vol[name].dropna()
        if series.empty:
            continue
        is_bench = name == bench
        ax.plot(series.index, series.values * 100, label=name,
                color=theme.INK if is_bench else theme.SERIES[i % len(theme.SERIES)],
                linewidth=2.0 if is_bench else 1.2, alpha=1.0 if is_bench else 0.85)

    ax.set_ylabel("年化波动率（%）")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    percentiles = features.vol_percentile(vol)
    if bench in percentiles.index and not np.isnan(percentiles[bench]):
        pct = percentiles[bench]
        title = f"滚动波动率：{bench} 当前 {vol[bench].dropna().iloc[-1] * 100:.1f}%，处于近一年 {pct:.0%} 分位"
        subtitle = f"窗口 {config.param('rolling_vol_window')} 个交易日，年化系数 {features.annual_days()}"
    else:
        title = "滚动波动率"
        subtitle = f"窗口 {config.param('rolling_vol_window')} 个交易日"
    return theme.finish(fig, title, subtitle, SOURCE, path)


def plot_corr_heatmap(matrix: pd.DataFrame, path: str | Path) -> Path:
    """相关矩阵热力图。"""
    theme.apply_theme()
    size = max(5.0, 1.0 + 0.55 * len(matrix.columns))
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    data = matrix.values.astype(float)
    im = ax.imshow(data, cmap="RdBu_r", vmin=-1, vmax=1)

    ax.set_xticks(range(len(matrix.columns)))
    ax.set_yticks(range(len(matrix.index)))
    ax.set_xticklabels(matrix.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(matrix.index, fontsize=8)
    ax.grid(False)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = data[i, j]
            if np.isnan(value):
                continue
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(value) > 0.55 else theme.INK)

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.ax.tick_params(labelsize=7)

    off_diag = matrix.where(~np.eye(len(matrix), dtype=bool)).stack()
    high = off_diag.idxmax()
    low = off_diag.idxmin()
    title = f"日收益相关：{high[0]} 与 {high[1]} 最高 {off_diag.max():.2f}"
    subtitle = f"最低 {low[0]} 与 {low[1]} {off_diag.min():.2f}；窗口 {config.param('corr_window')} 个交易日"
    return theme.finish(fig, title, subtitle, SOURCE, path)


def plot_momentum_heatmap(rank: pd.DataFrame, path: str | Path) -> Path:
    """动量排名迁移热力图：颜色越深排名越靠前。"""
    theme.apply_theme()
    data = rank.dropna(how="any")
    if data.empty:
        raise ValueError("动量排名为空，无法出图")

    # 每 5 个交易日取一个截面，避免格子太密
    sampled = data.iloc[::5]
    fig, ax = plt.subplots(figsize=(9.5, 3.9 + 0.25 * len(data.columns)))
    im = ax.imshow(sampled.T.values, aspect="auto", cmap="YlGnBu_r",
                   vmin=1, vmax=len(data.columns))

    ax.set_yticks(range(len(data.columns)))
    ax.set_yticklabels(data.columns, fontsize=8)
    n_cols = len(sampled.index)
    tick_pos = list(range(0, n_cols, max(1, n_cols // 6)))
    ax.set_xticks(tick_pos)
    ax.set_xticklabels([sampled.index[i].strftime("%Y-%m") for i in tick_pos], fontsize=8)
    ax.grid(False)

    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("动量排名（1 = 最强）", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    latest = data.iloc[-1].sort_values()
    title = f"动量排名迁移：最新前三为 {'、'.join(latest.index[:3])}"
    subtitle = f"动量窗口 {config.param('momentum_window')} 个交易日；颜色越深表示排名越靠前"
    return theme.finish(fig, title, subtitle, SOURCE, path)


def plot_vol_return(returns: pd.DataFrame, vol: pd.DataFrame, path: str | Path) -> Path:
    """风险—收益散点：横轴年化波动，纵轴年化收益。"""
    theme.apply_theme()
    fig, ax = theme.new_figure(height=5.0)

    ann_ret = returns.apply(features.cumulative_nav).apply(lambda s: features.annualized_return(s))
    ann_vol = returns.std() * np.sqrt(features.annual_days())

    for i, name in enumerate(ann_ret.index):
        ax.scatter(ann_vol[name] * 100, ann_ret[name] * 100, s=60,
                   color=theme.SERIES[i % len(theme.SERIES)], alpha=0.9, edgecolor="white")
        ax.annotate(name, (ann_vol[name] * 100, ann_ret[name] * 100),
                    textcoords="offset points", xytext=(6, 4), fontsize=8, color=theme.MUTED)

    ax.axhline(0, color=theme.MUTED, linewidth=0.8)
    ax.set_xlabel("年化波动率（%）")
    ax.set_ylabel("年化收益（%）")
    title = "风险与收益：同一张图上看各指数的位置"
    best = ann_ret.idxmax()
    subtitle = f"年化收益最高为 {best} {ann_ret.max() * 100:.1f}%；年化波动最低为 {ann_vol.idxmin()} {ann_vol.min() * 100:.1f}%"
    return theme.finish(fig, title, subtitle, SOURCE, path)
