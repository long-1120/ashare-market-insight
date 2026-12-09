"""抓取指数池行情到 data/raw/。

用法：
    python scripts/fetch_data.py            # 抓配置里的全部指数
    python scripts/fetch_data.py 沪深300    # 只抓指定指数
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ashare import config, fetch, io  # noqa: E402


def main(argv: list[str]) -> int:
    config.ensure_dirs()
    universe = config.universe()
    names = argv or list(universe)

    unknown = [n for n in names if n not in universe]
    if unknown:
        print(f"未知指数: {', '.join(unknown)}")
        print(f"可选: {', '.join(universe)}")
        return 1

    for name in names:
        try:
            frame = fetch.fetch_kline(universe[name])
        except Exception as exc:  # 单个失败不影响整体
            print(f"失败 {name}: {exc}")
            continue
        frame.to_csv(fetch.cache_path(name), index=False, encoding="utf-8")
        print(f"完成 {name}: {len(frame)} 行 {frame['date'].min():%Y-%m-%d} → {frame['date'].max():%Y-%m-%d}")

    print("\n覆盖度：")
    print(io.coverage(names).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
