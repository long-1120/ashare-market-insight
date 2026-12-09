"""配色、字体与统一出图入口。

A 股惯例：涨用红、跌用绿。所有图表里的涨跌色都从 UP / DOWN 取，不在业务代码里写死色值。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无界面环境也能出图

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from .. import config  # noqa: E402

# 语义色
UP = "#C0392B"       # 涨：红
DOWN = "#1E8449"     # 跌：绿
INK = "#1F2937"
MUTED = "#6B7280"
FAINT = "#9CA3AF"
GRID = "#E5E7EB"
BG = "#FFFFFF"
ACCENT = "#1D4ED8"

# 多序列配色（避开红绿，避免和涨跌语义冲突）
SERIES = ["#1D4ED8", "#9333EA", "#EA580C", "#0891B2", "#B45309", "#4B5563", "#DB2777", "#65A30D"]

TITLE_SIZE = 13.5
SUBTITLE_SIZE = 9.5
LABEL_SIZE = 9
SOURCE_SIZE = 7.5


def resolve_fonts() -> list[str]:
    """返回本机实际可用的中文字体（按配置优先级）。"""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    wanted = config.get("plot.fonts", []) or []
    available = [name for name in wanted if name in installed]
    return available or ["DejaVu Sans"]


def apply_theme() -> list[str]:
    """应用全局样式，返回生效的字体列表。"""
    fonts = resolve_fonts()
    plt.rcParams.update(
        {
            "font.sans-serif": fonts,
            "font.family": "sans-serif",
            "axes.unicode_minus": False,
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "savefig.facecolor": BG,
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": LABEL_SIZE,
            "ytick.labelsize": LABEL_SIZE,
            "figure.dpi": int(config.get("plot.dpi", 150)),
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    if not any("Han" in f or "YaHei" in f or "SimHei" in f for f in fonts):
        print("提示：本机没有中文字体，图上中文会显示为方框")
    return fonts


def new_figure(width: float | None = None, height: float | None = None):
    """按配置尺寸建图。"""
    w = width or float(config.get("plot.width", 9.0))
    h = height or float(config.get("plot.height", 4.8))
    fig, ax = plt.subplots(figsize=(w, h))
    return fig, ax


def finish(fig, title: str, subtitle: str, source: str, path: str | Path) -> Path:
    """统一加标题、副标题、来源行并保存。

    版式：顶部 12% 留给标题，底部 6% 留给来源行，中间是绘图区。
    """
    fig.tight_layout(rect=(0.004, 0.06, 0.996, 0.87))
    fig.text(0.008, 0.965, title, fontsize=TITLE_SIZE, color=INK, ha="left", va="top")
    fig.text(0.008, 0.905, subtitle, fontsize=SUBTITLE_SIZE, color=MUTED, ha="left", va="top")
    fig.text(0.008, 0.012, source, fontsize=SOURCE_SIZE, color=FAINT, ha="left", va="bottom")

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches=None)
    plt.close(fig)
    return out


def color_for(value: float) -> str:
    """按涨跌取色。"""
    if value > 0:
        return UP
    if value < 0:
        return DOWN
    return MUTED
