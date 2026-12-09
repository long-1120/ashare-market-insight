"""配置读取的单元测试：口径只从 settings.yaml 来，路径可被环境变量覆盖。"""

from __future__ import annotations

import re
from datetime import date

from ashare import config


def test_source_end_defaults_to_today():
    """end_hyphen 写成 auto 时必须取当天，否则日期一过就静默抓不到新数据。"""
    assert config.get("source.end_hyphen") in {"auto", None, ""}
    assert config.source_end() == date.today().isoformat()
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", config.source_end())


def test_analysis_params_live_in_yaml():
    """质检阈值必须来自配置，不能在 quality.py 里写死。"""
    assert float(config.param("pct_tolerance")) > 0
    assert int(config.param("max_stale_days")) > 0


def test_universe_and_benchmark_are_consistent():
    universe = config.universe()
    assert len(universe) >= 2
    assert config.benchmark() in universe
    assert all("." in secid for secid in universe.values())
