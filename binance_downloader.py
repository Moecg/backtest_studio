"""
Binance Full-History K-Line Downloader (Spot & USDT-M Futures)
Supports: 1m, 5m, 15m, 30m, 1h, 4h, 1d, 1w (full listing history + incremental updates).

Strategy:
  - Queries Binance REST API (`startTime=0&limit=1`) to discover exact listing timestamp.
  - Uses Binance Vision monthly ZIP archives (`data.binance.vision`) in parallel for
    high-frequency intervals (1m, 5m, 15m, 30m) to download millions of bars rapidly
    without hitting REST rate limits.
  - Uses Binance REST API (`fapi.binance.com` / `api.binance.com`) for 1h/4h/1d/1w,
    current incomplete month, and any Vision archive fallback.
  - Saves standard CSV (`timestamp_ms,datetime_utc,open,high,low,close,volume`) AND
    an aligned NumPy `.npz` binary cache so Backtest Studio loads even 3M+ bars in <100ms.

CLI usage:
  python backtest_studio/binance_downloader.py --symbol BTCUSDT --market um --intervals 1m,5m,15m,1h,4h,1d,1w
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

STUDIO_DIR = Path(__file__).resolve().parent
DATA_DIR = STUDIO_DIR / "data"
CACHE_DIR = STUDIO_DIR / ".cache"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) QuantLab/1.0",
    "Accept": "*/*",
}

INTERVAL_MS: Dict[str, int] = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
    "1w": 604_800_000,
}

DEFAULT_INTERVALS = ["1m", "5m", "15m", "1h", "4h", "1d", "1w"]

# Intervals where Binance Vision monthly ZIPs are dramatically faster than REST pagination
VISION_PREFERRED_INTERVALS = {"1m", "3m", "5m", "15m", "30m"}


def _normalize_ts_ms(raw_ts: int) -> int:
    """Handle ms (13 digits), us (16 digits - Spot Vision >= 2025), or s (10 digits)."""
    if raw_ts > 100_000_000_000_000:
        return raw_ts // 1000
    if raw_ts < 10_000_000_000:
        return raw_ts * 1000
    return raw_ts


def _http_get_bytes(url: str, timeout: int = 20, retries: int = 4) -> bytes:
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            # 404 on Vision means that month archive doesn't exist yet; fail fast
            if exc.code == 404:
                raise
            last_err = exc
            wait = min(8.0, 0.8 * (2 ** attempt))
            if exc.code in (418, 429):
                wait = max(wait, 2.5 * (attempt + 1))
            time.sleep(wait)
        except Exception as exc:
            last_err = exc
            time.sleep(min(6.0, 0.6 * (attempt + 1)))
    raise last_err or RuntimeError(f"Failed GET {url}")


def _rest_endpoint(market: str) -> Tuple[str, int]:
    """Return (klines_base_url, max_limit) for 'um' (USDT-M Futures) or 'spot'."""
    m = market.lower()
    if m in ("spot", "s"):
        return "https://api.binance.com/api/v3/klines", 1000
    return "https://fapi.binance.com/fapi/v1/klines", 1500


def _vision_prefix(market: str) -> str:
    m = market.lower()
    if m in ("spot", "s"):
        return "https://data.binance.vision/data/spot/monthly/klines"
    return "https://data.binance.vision/data/futures/um/monthly/klines"


def get_listing_and_latest_ts(symbol: str, market: str, interval: str) -> Tuple[int, int]:
    """Discover exact earliest listing bar timestamp and latest bar timestamp from Binance."""
    base_url, _ = _rest_endpoint(market)
    sym = symbol.upper()

    first_url = f"{base_url}?symbol={sym}&interval={interval}&startTime=0&limit=1"
    first_data = json.loads(_http_get_bytes(first_url, timeout=15).decode("utf-8"))
    if not first_data:
        raise ValueError(f"Symbol {sym} ({market}) returned no klines from Binance.")
    first_ts = _normalize_ts_ms(int(first_data[0][0]))

    latest_url = f"{base_url}?symbol={sym}&interval={interval}&limit=2"
    latest_data = json.loads(_http_get_bytes(latest_url, timeout=15).decode("utf-8"))
    # Prefer the second-to-last bar (last fully closed candle) if available
    latest_ts = _normalize_ts_ms(int(latest_data[-2][0] if len(latest_data) >= 2 else latest_data[-1][0]))
    return first_ts, latest_ts


def _fetch_vision_month(symbol: str, market: str, interval: str, year: int, month: int) -> Tuple[str, np.ndarray]:
    """Download and parse one Binance Vision monthly ZIP archive into structured float64 matrix (N, 6)."""
    sym = symbol.upper()
    ym = f"{year:04d}-{month:02d}"
    prefix = _vision_prefix(market)
    url = f"{prefix}/{sym}/{interval}/{sym}-{interval}-{ym}.zip"
    raw = _http_get_bytes(url, timeout=25, retries=3)

    ts_list: List[int] = []
    o_list: List[float] = []
    h_list: List[float] = []
    l_list: List[float] = []
    c_list: List[float] = []
    v_list: List[float] = []

    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        csv_name = zf.namelist()[0]
        with zf.open(csv_name) as f:
            text = io.TextIOWrapper(f, encoding="utf-8", errors="ignore")
            reader = csv.reader(text)
            for r in reader:
                if not r or not r[0] or not r[0][0].isdigit():
                    continue
                ts_list.append(_normalize_ts_ms(int(r[0])))
                o_list.append(float(r[1]))
                h_list.append(float(r[2]))
                l_list.append(float(r[3]))
                c_list.append(float(r[4]))
                v_list.append(float(r[5]))

    if not ts_list:
        return ym, np.empty((0, 6), dtype=np.float64)

    arr = np.column_stack(
        [
            np.array(ts_list, dtype=np.float64),
            np.array(o_list, dtype=np.float64),
            np.array(h_list, dtype=np.float64),
            np.array(l_list, dtype=np.float64),
            np.array(c_list, dtype=np.float64),
            np.array(v_list, dtype=np.float64),
        ]
    )
    return ym, arr


def _fetch_rest_range(
    symbol: str,
    market: str,
    interval: str,
    start_ms: int,
    end_ms: int,
    max_workers: int = 6,
    on_chunk: Optional[Callable[[int, int], None]] = None,
) -> np.ndarray:
    """Download [start_ms, end_ms] klines via parallel Binance REST API requests."""
    if start_ms > end_ms:
        return np.empty((0, 6), dtype=np.float64)

    sym = symbol.upper()
    base_url, limit = _rest_endpoint(market)
    step_ms = INTERVAL_MS[interval]
    chunk_ms = limit * step_ms

    chunks: List[Tuple[int, int]] = []
    cur = start_ms
    while cur <= end_ms:
        nxt = min(cur + chunk_ms - step_ms, end_ms)
        chunks.append((cur, nxt))
        cur += chunk_ms

    def worker(pair: Tuple[int, int]) -> np.ndarray:
        s_ts, e_ts = pair
        url = f"{base_url}?symbol={sym}&interval={interval}&startTime={s_ts}&endTime={e_ts}&limit={limit}"
        data = json.loads(_http_get_bytes(url, timeout=18, retries=4).decode("utf-8"))
        if not data:
            return np.empty((0, 6), dtype=np.float64)
        rows = [
            (
                float(_normalize_ts_ms(int(k[0]))),
                float(k[1]),
                float(k[2]),
                float(k[3]),
                float(k[4]),
                float(k[5]),
            )
            for k in data
        ]
        return np.array(rows, dtype=np.float64)

    parts: List[np.ndarray] = []
    total = len(chunks)
    done = 0
    if total == 1:
        parts.append(worker(chunks[0]))
        if on_chunk:
            on_chunk(1, 1)
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, total)) as ex:
            futs = [ex.submit(worker, ch) for ch in chunks]
            for fut in as_completed(futs):
                part = fut.result()
                if len(part) > 0:
                    parts.append(part)
                done += 1
                if on_chunk:
                    on_chunk(done, total)

    if not parts:
        return np.empty((0, 6), dtype=np.float64)
    return np.vstack(parts)


def _month_bounds_ms(year: int, month: int) -> Tuple[int, int]:
    s = int(datetime(year, month, 1, tzinfo=timezone.utc).timestamp() * 1000)
    ny, nm = (year + 1, 1) if month == 12 else (year, month + 1)
    e = int(datetime(ny, nm, 1, tzinfo=timezone.utc).timestamp() * 1000) - 1
    return s, e


def _output_csv_path(symbol: str, market: str, interval: str, data_dir: Path = DATA_DIR) -> Path:
    sym = symbol.lower()
    mkt = "spot" if market.lower() in ("spot", "s") else "um"
    return data_dir / f"{sym}_{mkt}_{interval}_full.csv"


def _cache_npz_path(csv_path: Path) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{csv_path.stem}.npz"


def _load_existing_arrays(csv_path: Path) -> Optional[np.ndarray]:
    """Load existing dataset quickly from .npz cache if valid, else from CSV."""
    if not csv_path.is_file():
        return None
    npz_path = _cache_npz_path(csv_path)
    stat = csv_path.stat()
    if npz_path.is_file():
        try:
            npz = np.load(npz_path)
            if int(npz["csv_size"]) == stat.st_size and abs(float(npz["csv_mtime"]) - stat.st_mtime) < 1.5:
                return np.column_stack(
                    [
                        npz["timestamps"].astype(np.float64),
                        npz["open"],
                        npz["high"],
                        npz["low"],
                        npz["close"],
                        npz["volume"],
                    ]
                )
        except Exception:
            pass

    # Fallback: read CSV
    ts_l, o_l, h_l, l_l, c_l, v_l = [], [], [], [], [], []
    with csv_path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) < 7:
                continue
            try:
                ts_l.append(float(row[0]))
                o_l.append(float(row[2]))
                h_l.append(float(row[3]))
                l_l.append(float(row[4]))
                c_l.append(float(row[5]))
                v_l.append(float(row[6]))
            except ValueError:
                continue
    if not ts_l:
        return None
    return np.column_stack(
        [
            np.array(ts_l, dtype=np.float64),
            np.array(o_l, dtype=np.float64),
            np.array(h_l, dtype=np.float64),
            np.array(l_l, dtype=np.float64),
            np.array(c_l, dtype=np.float64),
            np.array(v_l, dtype=np.float64),
        ]
    )


def _save_csv_and_cache(matrix: np.ndarray, csv_path: Path) -> Dict[str, object]:
    """Deduplicate, sort by timestamp, write CSV efficiently, and write companion .npz cache."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if len(matrix) == 0:
        raise ValueError("No kline rows to save.")

    ts_int = matrix[:, 0].astype(np.int64)
    # Sort and deduplicate (keep last occurrence if duplicates exist)
    order = np.argsort(ts_int, kind="mergesort")
    ts_sorted = ts_int[order]
    mat_sorted = matrix[order]
    # Keep last index of each unique timestamp
    keep = np.empty(len(ts_sorted), dtype=bool)
    keep[:-1] = ts_sorted[:-1] != ts_sorted[1:]
    keep[-1] = True

    ts_u = ts_sorted[keep]
    o_u = mat_sorted[keep, 1]
    h_u = mat_sorted[keep, 2]
    l_u = mat_sorted[keep, 3]
    c_u = mat_sorted[keep, 4]
    v_u = mat_sorted[keep, 5]

    # Write CSV in buffered chunks (fast even for 3.8M rows)
    tmp_path = csv_path.with_suffix(".csv.tmp")
    fromts = datetime.fromtimestamp
    utc = timezone.utc
    with tmp_path.open("w", encoding="utf-8", newline="", buffering=1024 * 1024) as f:
        f.write("timestamp_ms,datetime_utc,open,high,low,close,volume\n")
        chunk_sz = 50_000
        n = len(ts_u)
        for start in range(0, n, chunk_sz):
            end = min(n, start + chunk_sz)
            lines = [
                f"{ts_u[i]},{fromts(ts_u[i] / 1000.0, tz=utc).strftime('%Y-%m-%d %H:%M:%S')},"
                f"{o_u[i]:g},{h_u[i]:g},{l_u[i]:g},{c_u[i]:g},{v_u[i]:g}\n"
                for i in range(start, end)
            ]
            f.writelines(lines)
    tmp_path.replace(csv_path)

    # Save binary .npz cache for instant loading in Backtest Studio
    stat = csv_path.stat()
    npz_path = _cache_npz_path(csv_path)
    np.savez(
        npz_path,
        csv_size=np.int64(stat.st_size),
        csv_mtime=np.float64(stat.st_mtime),
        timestamps=ts_u,
        open=o_u,
        high=h_u,
        low=l_u,
        close=c_u,
        volume=v_u,
    )

    start_str = fromts(int(ts_u[0]) / 1000.0, tz=utc).strftime("%Y-%m-%d %H:%M")
    end_str = fromts(int(ts_u[-1]) / 1000.0, tz=utc).strftime("%Y-%m-%d %H:%M")
    return {
        "file": csv_path.name,
        "path": str(csv_path),
        "bars": int(len(ts_u)),
        "size_mb": round(stat.st_size / (1024 * 1024), 2),
        "start_utc": start_str,
        "end_utc": end_str,
    }


def download_interval(
    symbol: str,
    interval: str,
    market: str = "um",
    force_full: bool = False,
    data_dir: Path = DATA_DIR,
    progress_cb: Optional[Callable[[Dict[str, object]], None]] = None,
) -> Dict[str, object]:
    """
    Download full listing history (or incremental delta) for one symbol & interval.
    Calls `progress_cb(info_dict)` throughout execution.
    """
    if interval not in INTERVAL_MS:
        raise ValueError(f"Unsupported interval: {interval}. Supported: {list(INTERVAL_MS.keys())}")

    t0 = time.perf_counter()
    sym = symbol.upper()
    step_ms = INTERVAL_MS[interval]
    csv_path = _output_csv_path(sym, market, interval, data_dir=data_dir)

    def emit(pct: float, stage: str, detail: str = "") -> None:
        if progress_cb:
            progress_cb(
                {
                    "symbol": sym,
                    "market": market,
                    "interval": interval,
                    "percent": round(pct, 1),
                    "stage": stage,
                    "detail": detail,
                }
            )

    emit(2, "discover", f"正在查询币安 {sym} ({market.upper()}) {interval} 上线时间与最新K线...")
    first_ts, latest_ts = get_listing_and_latest_ts(sym, market, interval)
    first_dt = datetime.fromtimestamp(first_ts / 1000.0, tz=timezone.utc)
    latest_dt = datetime.fromtimestamp(latest_ts / 1000.0, tz=timezone.utc)

    parts: List[np.ndarray] = []
    existing = None if force_full else _load_existing_arrays(csv_path)

    # Incremental update fast path if existing file already covers from listing
    if existing is not None and len(existing) > 0:
        ex_first = int(existing[0, 0])
        ex_last = int(existing[-1, 0])
        if ex_first <= first_ts + step_ms * 5:
            parts.append(existing)
            if ex_last >= latest_ts:
                emit(100, "done", f"已是最新 ({len(existing):,} 根K线)")
                stat = csv_path.stat()
                return {
                    "file": csv_path.name,
                    "path": str(csv_path),
                    "interval": interval,
                    "bars": int(len(existing)),
                    "size_mb": round(stat.st_size / (1024 * 1024), 2),
                    "start_utc": datetime.fromtimestamp(ex_first / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
                    "end_utc": datetime.fromtimestamp(ex_last / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                    "mode": "up_to_date",
                }
            emit(25, "incremental", f"增量补齐 {datetime.fromtimestamp(ex_last/1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M')} -> 最新...")
            delta = _fetch_rest_range(
                sym, market, interval, ex_last + step_ms, latest_ts,
                on_chunk=lambda d, tot: emit(25 + 60 * d / max(1, tot), "incremental", f"REST 补齐 {d}/{tot} 块"),
            )
            if len(delta) > 0:
                parts.append(delta)
            emit(90, "saving", "正在合并写入 CSV 与快速缓存...")
            info = _save_csv_and_cache(np.vstack(parts), csv_path)
            info["interval"] = interval
            info["elapsed_s"] = round(time.perf_counter() - t0, 1)
            info["mode"] = "incremental"
            emit(100, "done", f"增量更新完成: {info['bars']:,} 根K线 ({info['size_mb']} MB)")
            return info

    # Full history download
    use_vision = interval in VISION_PREFERRED_INTERVALS
    if not use_vision:
        # REST API is super fast and clean for 1h, 4h, 1d, 1w
        emit(8, "rest", f"REST 并行拉取全量 {interval} ({first_dt.strftime('%Y-%m-%d')} -> {latest_dt.strftime('%Y-%m-%d')})...")
        mat = _fetch_rest_range(
            sym, market, interval, first_ts, latest_ts, max_workers=6,
            on_chunk=lambda d, tot: emit(8 + 80 * d / max(1, tot), "rest", f"REST 下载 {d}/{tot} 块"),
        )
        if len(mat) > 0:
            parts.append(mat)
    else:
        # Hybrid: Binance Vision monthly ZIPs for all completed months + REST for current month & any missing months
        months: List[Tuple[int, int]] = []
        y, m = first_dt.year, first_dt.month
        cur_ym = (latest_dt.year, latest_dt.month)
        while (y, m) < cur_ym:
            months.append((y, m))
            m += 1
            if m == 13:
                m = 1
                y += 1

        failed_months: List[Tuple[int, int]] = []
        total_m = len(months)
        emit(6, "vision", f"Binance Vision 并行下载 {total_m} 个月度归档 ({first_dt.strftime('%Y-%m')} -> {latest_dt.strftime('%Y-%m')})...")

        if total_m > 0:
            done_m = 0
            with ThreadPoolExecutor(max_workers=10) as ex:
                futs = {ex.submit(_fetch_vision_month, sym, market, interval, yr, mo): (yr, mo) for yr, mo in months}
                for fut in as_completed(futs):
                    ym_pair = futs[fut]
                    try:
                        _, arr = fut.result()
                        if len(arr) > 0:
                            parts.append(arr)
                    except Exception:
                        failed_months.append(ym_pair)
                    done_m += 1
                    pct = 6 + 70 * (done_m / total_m)
                    emit(pct, "vision", f"月度归档 {done_m}/{total_m} (待REST补齐: {len(failed_months) + 1} 月)")

        # Fill failed months + current month via REST
        rest_months = sorted(set(failed_months + [cur_ym]))
        for idx, (yr, mo) in enumerate(rest_months):
            ms_s, ms_e = _month_bounds_ms(yr, mo)
            ms_s = max(ms_s, first_ts)
            ms_e = min(ms_e, latest_ts)
            if ms_s <= ms_e:
                base_pct = 76 + 12 * (idx / max(1, len(rest_months)))
                emit(base_pct, "rest_fill", f"REST 补齐 {yr:04d}-{mo:02d} ...")
                arr = _fetch_rest_range(sym, market, interval, ms_s, ms_e, max_workers=6)
                if len(arr) > 0:
                    parts.append(arr)

    if not parts:
        raise RuntimeError(f"Failed to download any data for {sym} {interval}")

    emit(90, "saving", f"正在排序去重并写入 {csv_path.name} 与高速缓存...")
    combined = np.vstack(parts)
    info = _save_csv_and_cache(combined, csv_path)
    info["interval"] = interval
    info["elapsed_s"] = round(time.perf_counter() - t0, 1)
    info["mode"] = "full"
    emit(100, "done", f"完成: {info['bars']:,} 根K线 ({info['size_mb']} MB, {info['elapsed_s']}s)")
    return info


def download_all_intervals(
    symbol: str = "BTCUSDT",
    market: str = "um",
    intervals: Optional[List[str]] = None,
    force_full: bool = False,
    progress_cb: Optional[Callable[[Dict[str, object]], None]] = None,
) -> List[Dict[str, object]]:
    """Download multiple intervals sequentially (each interval uses internal parallelism)."""
    targets = intervals or list(DEFAULT_INTERVALS)
    results: List[Dict[str, object]] = []
    for iv in targets:
        res = download_interval(
            symbol=symbol,
            interval=iv,
            market=market,
            force_full=force_full,
            progress_cb=progress_cb,
        )
        results.append(res)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Download full-history K-lines from Binance")
    parser.add_argument("--symbol", default="BTCUSDT", help="Trading pair symbol, e.g. BTCUSDT, ETHUSDT")
    parser.add_argument("--market", default="um", choices=["um", "spot"], help="um=USDT-M Futures, spot=Spot")
    parser.add_argument(
        "--intervals",
        default=",".join(DEFAULT_INTERVALS),
        help="Comma-separated intervals, default: 1m,5m,15m,1h,4h,1d,1w",
    )
    parser.add_argument("--force", action="store_true", help="Force full re-download instead of incremental update")
    args = parser.parse_args()

    ivs = [x.strip() for x in args.intervals.split(",") if x.strip()]
    t_all = time.perf_counter()
    print(f"=== Binance Full K-Line Downloader | {args.symbol.upper()} ({args.market.upper()}) | {ivs} ===", flush=True)

    last_print = {}

    def on_prog(p: Dict[str, object]) -> None:
        iv = str(p["interval"])
        pct = float(p["percent"])
        prev = last_print.get(iv, -99.0)
        if pct >= 100.0 or pct - prev >= 12.0 or p["stage"] in ("discover", "saving", "done"):
            last_print[iv] = pct
            print(f"  [{iv:>3s}] {pct:5.1f}% | {p['detail']}", flush=True)

    results = download_all_intervals(
        symbol=args.symbol,
        market=args.market,
        intervals=ivs,
        force_full=args.force,
        progress_cb=on_prog,
    )

    print("\n=== 下载汇总 ===", flush=True)
    for r in results:
        print(
            f"  {r['interval']:>3s} | {r['file']:<28s} | {r['bars']:>9,d} bars | "
            f"{r['size_mb']:>6.2f} MB | {r['start_utc']} -> {r['end_utc']} | {r['elapsed_s']}s",
            flush=True,
        )
    print(f"总耗时: {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
