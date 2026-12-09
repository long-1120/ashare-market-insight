"""ashare —— A 股指数行情分析工具包。

模块分工：
- config    路径与口径参数（唯一来源 configs/settings.yaml）
- fetch     行情抓取与本地缓存
- io        拼宽表 / 长表、覆盖度
- quality   数据质量检查
- features  收益、净值、回撤、波动、Beta、动量
- metrics   汇总表、相关矩阵、轮动统计
- viz       配色、字体、出图
"""

from __future__ import annotations

from . import config, features, io, metrics, quality

__all__ = ["config", "features", "io", "metrics", "quality"]
__version__ = "0.1.0"
