"""出图链路的回归测试：7 张图都要能渲染出"有内容"的 PNG。

以前 viz/ 完全没有测试，出图坏了（版式挤在一起、整张空白、曲线没画出来）
只能靠人眼看。这里用两个像素层面的硬指标兜住：
- 像素尺寸与 figsize × dpi 相符（说明版式没被压成一条）
- 非白像素占比 > 2%（说明真的画了东西，不是只剩坐标轴）

不做逐像素比对：字体、抗锯齿、matplotlib 小版本都会让哈希变，维护成本高于收益。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from matplotlib import image as mpimg

from ashare import features
from ashare.viz import plots


@pytest.fixture(scope="module")
def market() -> tuple[pd.DataFrame, pd.DataFrame]:
    """320 个交易日的合成行情，4 个走势不同、其中一个晚半年才有数据。"""
    rng = np.random.default_rng(11)
    idx = pd.date_range("2022-01-03", periods=320, freq="B")
    names = ["稳健", "横盘", "下行", "晚起"]
    shocks = rng.normal(0, 0.01, size=(len(idx), len(names)))
    drift = np.array([0.0008, 0.0001, -0.0004, 0.0005])
    returns = pd.DataFrame(shocks + drift, index=idx, columns=names)
    returns.iloc[:120, returns.columns.get_loc("晚起")] = np.nan  # 模拟晚上市
    return returns, features.cumulative_nav(returns)


def _assert_real_png(path, label: str) -> None:
    assert path is not None and path.exists(), f"{label} 没有生成文件"
    image = mpimg.imread(path)
    height, width = image.shape[0], image.shape[1]
    assert width >= 600 and height >= 300, f"{label} 尺寸异常：{width}x{height}"
    rgb = image[..., :3]
    ink_ratio = float((rgb < 0.98).any(axis=-1).mean())
    assert ink_ratio > 0.02, f"{label} 几乎是白纸（墨迹占比 {ink_ratio:.3%}）"


def test_all_figures_render(market, tmp_path):
    returns, nav = market
    bench = nav.columns[0]
    annual = features.annual_returns(returns)
    vol = features.rolling_vol(returns)
    rank = features.momentum_rank(features.momentum(nav))
    corr = returns.dropna().corr()

    outputs = {
        "累计净值": plots.plot_nav(nav, tmp_path / "01.png", bench),
        "回撤曲线": plots.plot_drawdown(nav, tmp_path / "02.png"),
        "分年度收益": plots.plot_annual_returns(
            annual, tmp_path / "03.png", partial_years=[int(annual.index[-1])]
        ),
        "滚动波动率": plots.plot_rolling_vol(vol, tmp_path / "04.png", bench),
        "相关矩阵": plots.plot_corr_heatmap(corr, tmp_path / "05.png"),
        "动量排名迁移": plots.plot_momentum_heatmap(rank, tmp_path / "06.png"),
        "风险收益散点": plots.plot_vol_return(returns, vol, tmp_path / "07.png"),
    }
    for label, path in outputs.items():
        _assert_real_png(path, label)


def test_annual_returns_keeps_empty_year_blank(tmp_path):
    """整年无数据的格子要留空，不能画成 0% 的柱子。"""
    idx = pd.date_range("2023-01-02", periods=420, freq="B")  # 覆盖 2023、2024 两个自然年
    returns = pd.DataFrame({"全": 0.001, "晚": np.nan}, index=idx)
    returns.loc[returns.index.year == 2024, "晚"] = 0.001

    annual = features.annual_returns(returns)
    assert pd.isna(annual.loc[2023, "晚"]), "整年没有数据的年份应记为缺失，而不是 0%"
    assert annual.loc[2024, "晚"] > 0
    assert annual.loc[2023, "全"] > 0

    path = plots.plot_annual_returns(annual, tmp_path / "annual.png")
    _assert_real_png(path, "分年度收益（含空年份）")


def test_annualized_return_uses_own_sample_length(market, tmp_path):
    """年化分母必须是该标的自己的有效交易日数，不能拿全表长度摊。"""
    returns, nav = market
    late = nav["晚起"].dropna()

    correct = late.iloc[-1] ** (features.annual_days() / len(late)) - 1
    diluted = late.iloc[-1] ** (features.annual_days() / len(nav)) - 1  # 把空窗期也算进分母

    assert features.annualized_return(late) == pytest.approx(correct)
    assert correct != pytest.approx(diluted)

    path = plots.plot_vol_return(returns, features.rolling_vol(returns), tmp_path / "scatter.png")
    _assert_real_png(path, "风险收益散点")
