"""把 data/raw 的行情缓存汇总成入库快照 data/snapshot/prices.csv.gz。

用途：仓库带上这份清洗后的长表，别人 clone 后不联网也能跑通
`scripts/run_pipeline.py`，结论可复现。换数据后重跑本脚本即可更新快照。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ashare import fetch  # noqa: E402


def main() -> int:
    path = fetch.write_snapshot()
    frame = fetch.load_snapshot()
    rows = len(frame) if frame is not None else 0
    names = frame["name"].nunique() if frame is not None else 0
    size_mb = path.stat().st_size / 1024 / 1024
    print(f"快照已写入 {path}")
    print(f"  {names} 个标的 / {rows} 行 / {size_mb:.2f} MB")
    if frame is not None and not frame.empty:
        print(f"  区间 {frame['date'].min():%Y-%m-%d} → {frame['date'].max():%Y-%m-%d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
