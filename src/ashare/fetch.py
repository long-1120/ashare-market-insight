"""行情抓取：多数据源 + 本地 CSV 缓存。

同一份数据准备了两条路：
- tencent   腾讯财经 fqkline 接口，一次可取 2000 根前复权日线，稳定、不限流
- eastmoney 东方财富 kline 接口，字段更全（含成交额、换手率），但调用频繁会被限流

默认按 providers 顺序尝试，前一个不可用就自动换下一个。
"""

from __future__ import annotations

import json
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from . import config

EM_COLUMNS = [
    "date", "open", "close", "high", "low", "volume",
    "amount", "amplitude", "pct_chg", "change", "turnover",
]
# pct_chg 由收盘价重算；pct_chg_raw 保留接口原值，供质检比对
OUT_COLUMNS = ["date", "open", "close", "high", "low", "volume", "amount", "pct_chg", "pct_chg_raw"]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    ),
    "Referer": "https://gu.qq.com/",
}


_INSECURE_WARNED = False


def _ssl_contexts() -> list[ssl.SSLContext | None]:
    """默认只用系统证书校验。

    只有在配置里显式打开 source.allow_insecure_ssl（本机被 TLS 代理拦截时）才退到不校验，
    并且会打印一次警告——行情数据被中间人篡改的风险要让人看见，不能静默降级。
    """
    contexts: list[ssl.SSLContext | None] = [None]
    if config.get("source.allow_insecure_ssl", False):
        contexts.append(ssl._create_unverified_context())  # noqa: SLF001
    return contexts


def _warn_insecure_once() -> None:
    global _INSECURE_WARNED
    if not _INSECURE_WARNED:
        print("警告：TLS 证书校验已关闭（source.allow_insecure_ssl=true），仅建议本机代理环境临时开启")
        _INSECURE_WARNED = True


def _request_text(url: str, timeout: int, attempts: int = 3, headers: dict | None = None) -> str:
    """GET 文本；证书/网络抖动或限流时退避重试。"""
    last_error: Exception | None = None
    for attempt in range(attempts):
        for ctx in _ssl_contexts():
            try:
                req = urllib.request.Request(url, headers=headers or HEADERS)
                with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                    body = resp.read().decode("utf-8", "ignore")
                if ctx is not None:
                    _warn_insecure_once()
                return body
            except (ssl.SSLError, urllib.error.URLError, ConnectionError) as exc:
                last_error = exc
                continue
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"请求失败: {url}") from last_error


def symbol_of(secid: str, style: str = "tencent") -> str:
    """把 secid（1.000300）换成各数据源的写法。"""
    market, code = secid.split(".", 1)
    if style == "tencent":
        return ("sh" if market == "1" else "sz") + code
    return secid


def _normalize(frame: pd.DataFrame) -> pd.DataFrame:
    """统一列、保留接口原始涨跌幅、按收盘价重算、排序去重。"""
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    for column in ("open", "close", "high", "low", "volume"):
        frame[column] = frame[column].astype(float)
    if "amount" not in frame:
        frame["amount"] = float("nan")
    frame["amount"] = pd.to_numeric(frame["amount"], errors="coerce")

    # 接口给了原始涨跌幅就留着，只用于质检比对；分析一律用下面重算的 pct_chg
    if "pct_chg" in frame.columns:
        frame["pct_chg_raw"] = pd.to_numeric(frame["pct_chg"], errors="coerce")
    else:
        frame["pct_chg_raw"] = float("nan")

    frame = frame.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    frame["pct_chg"] = frame["close"].pct_change(fill_method=None) * 100
    frame.loc[frame.index[0], "pct_chg"] = 0.0
    return frame[OUT_COLUMNS]


def fetch_tencent(secid: str, timeout: int) -> pd.DataFrame:
    """腾讯前复权日线。返回字段顺序：日期, 开盘, 收盘, 最高, 最低, 成交量。"""
    symbol = symbol_of(secid, "tencent")
    bars = int(config.get("source.bars", 2000))
    params = f"{symbol},day,{config.get('source.begin_hyphen')},{config.source_end()},{bars},qfq"
    url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={params}"
    payload = json.loads(_request_text(url, timeout))
    node = (payload.get("data") or {}).get(symbol) or {}
    rows = node.get("qfqday") or node.get("day") or []
    if not rows:
        raise ValueError(f"腾讯接口未返回数据: {symbol}")

    # 字段数不足时直接报错：静默截断会让后面的列整体错位，比拿不到数据更糟
    short = next((row for row in rows if len(row) < 6), None)
    if short is not None:
        raise ValueError(f"腾讯接口字段数异常（预期 >= 6，实际 {len(short)}）: {symbol} {short}")

    frame = pd.DataFrame([row[:6] for row in rows], columns=["date", "open", "close", "high", "low", "volume"])
    frame["amount"] = float("nan")
    return _normalize(frame)


def fetch_eastmoney(secid: str, timeout: int) -> pd.DataFrame:
    """东方财富前复权日线，字段最全。"""
    query = urllib.parse.urlencode(
        {
            "secid": secid,
            "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
            "klt": config.get("source.klt", 101),
            "fqt": config.get("source.fqt", 1),
            "beg": config.get("source.begin", "20190101"),
            "end": config.source_end().replace("-", ""),
            "lmt": 1000000,
        }
    )
    url = f"{config.get('source.kline_url')}?{query}"
    payload = json.loads(_request_text(url, timeout, headers={**HEADERS, "Referer": "https://quote.eastmoney.com/"}))
    klines = ((payload.get("data") or {}).get("klines")) or []
    if not klines:
        raise ValueError(f"东方财富接口未返回数据: secid={secid}")
    frame = pd.DataFrame([line.split(",") for line in klines], columns=EM_COLUMNS)
    return _normalize(frame)


PROVIDERS = {"tencent": fetch_tencent, "eastmoney": fetch_eastmoney}


def fetch_kline(secid: str, timeout: int | None = None) -> pd.DataFrame:
    """按配置顺序尝试各数据源，返回标准化后的日线。"""
    timeout = timeout or int(config.get("source.timeout_sec", 30))
    providers = config.get("source.providers", ["tencent", "eastmoney"])
    errors = []
    for name in providers:
        func = PROVIDERS.get(name)
        if func is None:
            continue
        try:
            frame = func(secid, timeout)
            frame.attrs["provider"] = name
            return frame
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            continue
    raise RuntimeError("所有数据源均失败 → " + " | ".join(errors))


def cache_path(name: str) -> Path:
    """某标的的本地缓存文件。"""
    return config.DATA_RAW / f"{name}.csv"


def load_cached(name: str) -> pd.DataFrame:
    """读本地缓存。

    优先读 data/raw/ 下按标的拆分的缓存；没有缓存时退回仓库自带的
    data/snapshot/prices.csv.gz，这样别人 clone 之后不联网也能复现结论。
    """
    path = cache_path(name)
    if path.exists():
        frame = pd.read_csv(path, parse_dates=["date"])
        return frame.sort_values("date").reset_index(drop=True)

    snapshot = load_snapshot()
    if snapshot is not None:
        subset = snapshot[snapshot["name"] == name].drop(columns=["name"])
        if not subset.empty:
            return subset.sort_values("date").reset_index(drop=True)

    raise FileNotFoundError(
        f"缺少缓存 {path}，且快照中没有 {name}。"
        "先运行 python scripts/fetch_data.py，或用 scripts/build_snapshot.py 生成快照"
    )


def load_snapshot() -> pd.DataFrame | None:
    """读仓库自带的行情快照（长表：date, name, 各价格字段）。"""
    if not config.DATA_SNAPSHOT.exists():
        return None
    return pd.read_csv(config.DATA_SNAPSHOT, parse_dates=["date"])


def write_snapshot(names: list[str] | None = None) -> Path:
    """把当前缓存汇总成长表快照，写 data/snapshot/prices.csv.gz。"""
    from . import io  # 延迟导入，避免循环依赖

    long = io.load_prices(names)
    config.DATA_SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    long.to_csv(config.DATA_SNAPSHOT, index=False, encoding="utf-8", compression="gzip")
    return config.DATA_SNAPSHOT
