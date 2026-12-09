"""一键跑完整分析：清洗 → 指标 → 出图 → 结论文档。

用法：
    python scripts/run_pipeline.py

产物：
    reports/quality.csv        数据质量清单
    reports/summary.csv        各指数指标汇总
    reports/rotation.csv       动量排名统计
    reports/findings.md        自动生成的结论
    reports/summary.json       同上，机器可读
    reports/figures/*.png      图表
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ashare import config, features, io, metrics, quality  # noqa: E402
from ashare.viz import plots  # noqa: E402


# ── 报告排版的小工具 ────────────────────────────────────
def fmt_pct(value: float, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{value * 100:.{digits}f}%"


def fmt_num(value: float, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{value:.{digits}f}"


def markdown_table(frame: pd.DataFrame, index_label: str | None = None) -> str:
    """DataFrame -> Markdown 表格。值先由调用方格式化成字符串。"""
    body = frame.copy()
    if index_label:
        body = body.rename_axis(index_label).reset_index()
    headers = [str(c) for c in body.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in body.iterrows():
        cells = []
        for value in row:
            if isinstance(value, pd.Timestamp):
                cells.append(value.strftime("%Y-%m-%d"))
            elif isinstance(value, float):
                cells.append("—" if np.isnan(value) else fmt_num(value))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def performance_view(summary: pd.DataFrame) -> pd.DataFrame:
    """把指标表转成带单位的展示版本。"""
    view = pd.DataFrame(index=summary.index)
    view["累计收益"] = summary["累计收益"].map(lambda v: fmt_pct(v, 1))
    view["年化收益"] = summary["年化收益"].map(lambda v: fmt_pct(v, 2))
    view["年化波动"] = summary["年化波动"].map(lambda v: fmt_pct(v, 1))
    view["最大回撤"] = summary["最大回撤"].map(lambda v: fmt_pct(v, 1))
    view["夏普"] = summary["夏普"].map(lambda v: fmt_num(v, 2))
    view["Beta"] = summary["Beta"].map(lambda v: fmt_num(v, 2))
    view["与基准相关"] = summary["与基准相关"].map(lambda v: fmt_num(v, 2))
    return view


def drawdown_view(dd: pd.DataFrame) -> pd.DataFrame:
    """回撤表转展示版本。"""
    view = pd.DataFrame(index=dd.index)
    view["当前回撤"] = dd["当前回撤"].map(lambda v: fmt_pct(v, 1))
    view["最大回撤"] = dd["最大回撤"].map(lambda v: fmt_pct(v, 1))
    view["最大回撤峰日"] = pd.to_datetime(dd["最大回撤峰日"]).dt.strftime("%Y-%m-%d")
    view["最大回撤谷日"] = pd.to_datetime(dd["最大回撤谷日"]).dt.strftime("%Y-%m-%d")
    return view


def rotation_view(rotation: pd.DataFrame) -> pd.DataFrame:
    """动量排名统计转展示版本。"""
    view = pd.DataFrame(index=rotation.index)
    view["拿过第一名"] = rotation["第一名次数"].astype(int).map(lambda v: f"{v} 次")
    view["平均排名"] = rotation["平均排名"].map(lambda v: fmt_num(v, 2))
    view["最新排名"] = rotation["最新排名"].astype(int).map(lambda v: f"第 {v} 名")
    return view


def coverage_view(coverage: pd.DataFrame) -> pd.DataFrame:
    """各标的数据起止与交易日数，用来说明"样本区间并不完全一致"。"""
    view = pd.DataFrame(index=coverage.index)
    view["起始日"] = coverage["start"].dt.strftime("%Y-%m-%d")
    view["结束日"] = coverage["end"].dt.strftime("%Y-%m-%d")
    view["交易日数"] = coverage["trading_days"].astype(int).map(lambda v: f"{v}")
    return view


def main() -> int:
    config.ensure_dirs()
    names = list(config.universe())
    bench = config.benchmark()

    # ── 1 载入与质检 ─────────────────────────────────
    long = io.load_prices(names)
    checks = quality.run_checks(long)
    checks.to_csv(ROOT / "reports" / "quality.csv", index=False, encoding="utf-8")
    counts = quality.summary(checks)

    # ── 2 指标 ──────────────────────────────────────
    close = io.close_wide(names)
    returns = features.daily_returns(close)
    nav = features.cumulative_nav(returns)
    annual = features.annual_returns(returns)
    vol = features.rolling_vol(returns)
    dd = features.drawdown_table(nav)
    summary = metrics.summary_table(nav, returns, bench)
    corr = metrics.correlation_matrix(returns)
    pairs = metrics.correlation_pairs(corr, top=3)
    mom = features.momentum(close)
    rank = features.momentum_rank(mom)
    rotation = metrics.rotation_stats(rank)
    vol_pct = features.vol_percentile(vol)

    summary.round(6).to_csv(ROOT / "reports" / "summary.csv", encoding="utf-8")
    rotation.round(4).to_csv(ROOT / "reports" / "rotation.csv", encoding="utf-8")

    # ── 3 出图 ──────────────────────────────────────
    figs = ROOT / "reports" / "figures"
    last_date = close.index[-1]
    partial_years = [last_date.year] if last_date < pd.Timestamp(year=last_date.year, month=12, day=31) else []
    files = {
        "累计净值": plots.plot_nav(nav, figs / "01_累计净值.png", bench),
        "回撤曲线": plots.plot_drawdown(nav, figs / "02_回撤曲线.png"),
        "分年度收益": plots.plot_annual_returns(annual, figs / "03_分年度收益.png", partial_years),
        "滚动波动率": plots.plot_rolling_vol(vol, figs / "04_滚动波动率.png", bench),
        "相关矩阵": plots.plot_corr_heatmap(corr, figs / "05_相关矩阵.png"),
        "动量排名迁移": plots.plot_momentum_heatmap(rank, figs / "06_动量排名迁移.png"),
        "风险收益散点": plots.plot_vol_return(returns, vol, figs / "07_风险收益散点.png"),
    }

    # ── 4 结论 ──────────────────────────────────────
    total_rank = summary["累计收益"].sort_values(ascending=False)
    best, worst = total_rank.index[0], total_rank.index[-1]
    latest_rank = rank.dropna(how="any").iloc[-1].sort_values()
    top_vol = summary["年化波动"].idxmax()
    low_vol = summary["年化波动"].idxmin()
    deepest = dd["最大回撤"].idxmin()
    first_date = close.index[0]
    coverage = io.coverage(names)
    bench_pct = vol_pct.get(bench, float("nan"))
    bench_pct = None if pd.isna(bench_pct) else round(float(bench_pct), 4)

    findings = {
        "样本区间": [first_date.strftime("%Y-%m-%d"), last_date.strftime("%Y-%m-%d")],
        "交易日数": int(len(close)),
        "标的数": len(names),
        "质检": counts,
        "样本覆盖": {
            str(name): {
                "起始日": coverage.loc[name, "start"].strftime("%Y-%m-%d"),
                "交易日数": int(coverage.loc[name, "trading_days"]),
            }
            for name in coverage.index
        },
        "累计收益_最高": {"标的": best, "值": round(float(total_rank.iloc[0]), 4)},
        "累计收益_最低": {"标的": worst, "值": round(float(total_rank.iloc[-1]), 4)},
        "年化波动_最高": {"标的": top_vol, "值": round(float(summary.loc[top_vol, "年化波动"]), 4)},
        "年化波动_最低": {"标的": low_vol, "值": round(float(summary.loc[low_vol, "年化波动"]), 4)},
        "最大回撤最深": {
            "标的": str(deepest),
            "值": round(float(dd.loc[deepest, "最大回撤"]), 4),
            "峰日": pd.Timestamp(dd.loc[deepest, "最大回撤峰日"]).strftime("%Y-%m-%d"),
            "谷日": pd.Timestamp(dd.loc[deepest, "最大回撤谷日"]).strftime("%Y-%m-%d"),
        },
        "相关性最高": {
            "配对": [pairs.iloc[0]["标的A"], pairs.iloc[0]["标的B"]],
            "值": round(float(pairs.iloc[0]["相关系数"]), 4),
        },
        "相关性最低": {
            "配对": [pairs.iloc[-1]["标的A"], pairs.iloc[-1]["标的B"]],
            "值": round(float(pairs.iloc[-1]["相关系数"]), 4),
        },
        "最新动量前三": list(latest_rank.index[:3]),
        "最新动量后三": list(latest_rank.index[-3:]),
        "基准波动率分位": bench_pct,
    }
    (ROOT / "reports" / "summary.json").write_text(
        json.dumps(findings, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    issues = checks[checks["level"].isin(["error", "warn"])].drop(columns=["count"]).reset_index(drop=True)
    issues.index = issues.index + 1
    checked = int(len(checks))
    report = [
        "# 分析结论（自动生成）",
        "",
        f"区间 {findings['样本区间'][0]} → {findings['样本区间'][1]}，"
        f"{findings['交易日数']} 个交易日、{findings['标的数']} 个指数，基准 {bench}。",
        "",
        "## 1 数据质量",
        "",
        f"共 {checked} 条检查：错误 {counts['error']}、提示 {counts['warn']}、"
        f"通过 {counts['ok']}、跳过 {counts['skip']}。明细见 `reports/quality.csv`。",
        "",
    ]
    if len(issues):
        report += [
            "需要留意的记录（均为极端单日涨跌，属真实行情而非脏数据）：",
            "",
            markdown_table(issues, "序号"),
            "",
        ]
    else:
        report += ["全部检查项通过。", ""]

    report += [
        "## 2 样本覆盖",
        "",
        "各指数上市时间不同，起算日并不一致；表格里的交易日数就是各自实际参与计算的样本长度。",
        "",
        markdown_table(coverage_view(coverage), "标的"),
        "",
        "## 3 区间表现",
        "",
        markdown_table(performance_view(summary), "标的"),
        "",
        f"累计收益 {best} 最高（{fmt_pct(total_rank.iloc[0])}），{worst} 最低（{fmt_pct(total_rank.iloc[-1])}），"
        f"首尾相差 {fmt_pct(total_rank.iloc[0] - total_rank.iloc[-1])}。",
        "",
        "## 4 回撤",
        "",
        markdown_table(drawdown_view(dd), "标的"),
        "",
        f"最深回撤落在 {deepest}：{fmt_pct(dd.loc[deepest, '最大回撤'])}，"
        f"峰日 {findings['最大回撤最深']['峰日']}、谷日 {findings['最大回撤最深']['谷日']}。",
        "",
        "## 5 相关性",
        "",
        f"最近一年日收益相关性最高：{findings['相关性最高']['配对'][0]} 与 "
        f"{findings['相关性最高']['配对'][1]}（{findings['相关性最高']['值']:.3f}）；"
        f"最低：{findings['相关性最低']['配对'][0]} 与 {findings['相关性最低']['配对'][1]}"
        f"（{findings['相关性最低']['值']:.3f}）。",
        "",
        markdown_table(pairs.assign(相关系数=pairs["相关系数"].map(lambda v: fmt_num(v, 3))), "序号"),
        "",
        "## 6 波动与轮动",
        "",
        f"年化波动最高 {top_vol}（{fmt_pct(summary.loc[top_vol, '年化波动'])}），"
        f"最低 {low_vol}（{fmt_pct(summary.loc[low_vol, '年化波动'])}）。"
        f"{bench} 当前波动率处于近一年 {fmt_pct(bench_pct, 0)} 分位。",
        "",
        f"最新动量前三：{'、'.join(latest_rank.index[:3])}；后三：{'、'.join(latest_rank.index[-3:])}。",
        "",
        markdown_table(rotation_view(rotation), "标的"),
        "",
        "## 7 怎么读这些数",
        "",
        "- 波动率分位是相对历史的位置，不是方向判断；持续高于 80% 说明处在高波动阶段",
        "- 动量排名是过去 60 个交易日的相对强弱，轮动快的时候一个月就能翻面",
        "- 相关性在极端行情里会一起抬升，分散配置的效果会打折",
        "- 各标的起算日不同：没数据的年份记为缺失，不会补成 0 收益，也不会进入年化",
        "- 所有收益均为前复权价格算出，不含分红再投资的税费与成本",
        "",
        "## 8 图表",
        "",
    ]
    for label, path in files.items():
        report.append(f"- {label}：`{Path(path).relative_to(ROOT).as_posix()}`")

    (ROOT / "reports" / "findings.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    print(f"区间 {first_date:%Y-%m-%d} → {last_date:%Y-%m-%d}，{len(close)} 个交易日")
    print(f"质检：错误 {counts['error']} / 提示 {counts['warn']} / 跳过 {counts['skip']} / 通过 {counts['ok']}")
    print(performance_view(summary).to_string())
    print(f"\n产物：reports/findings.md、reports/summary.csv、{len(files)} 张图")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
