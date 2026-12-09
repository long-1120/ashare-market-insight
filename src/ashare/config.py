"""项目路径与配置读取。

所有业务口径都写在 configs/settings.yaml，代码里不出现魔法数字。
"""

from __future__ import annotations

import functools
import os
from datetime import date
from pathlib import Path
from typing import Any

import yaml

# 项目根目录：默认按源码位置推断；用 pip 安装后可设 ASHARE_ROOT 指向带 configs/ 与 data/ 的目录
ROOT = Path(os.environ.get("ASHARE_ROOT") or Path(__file__).resolve().parents[2])
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
# 清洗后行情快照：入库，保证无网络也能复现结论
DATA_SNAPSHOT = ROOT / "data" / "snapshot" / "prices.csv.gz"
CONFIG_FILE = ROOT / "configs" / "settings.yaml"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"


@functools.lru_cache(maxsize=1)
def settings() -> dict[str, Any]:
    """读入 settings.yaml（进程内只读一次）。"""
    with CONFIG_FILE.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def get(dotted: str, default: Any = None) -> Any:
    """按 a.b.c 取配置项，取不到返回默认值。"""
    node: Any = settings()
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def universe() -> dict[str, str]:
    """指数池：{名称: secid}。"""
    return dict(get("universe", {}))


def benchmark() -> str:
    """基准指数名称。"""
    return str(get("benchmark", "沪深300"))


def ensure_dirs() -> None:
    """建立运行期需要的目录。"""
    for path in (DATA_RAW, DATA_PROCESSED, REPORTS, FIGURES):
        path.mkdir(parents=True, exist_ok=True)


def param(name: str) -> Any:
    """取 analysis 段下的参数。"""
    return get(f"analysis.{name}")


def source_end() -> str:
    """抓取截止日（YYYY-MM-DD）。

    配置写 auto / 留空时取当天，避免写死一个日期后静默拿不到新数据。
    """
    value = get("source.end_hyphen")
    if value is None or str(value).strip().lower() in {"", "auto", "today"}:
        return date.today().isoformat()
    return str(value)
