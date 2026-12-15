"""
Backtest Studio (AICoin Edition) - Data Loader, AIScript v2 Runner & Portfolio Analytics Engine
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from aiscript_compiler import (
    AIScriptError,
    BacktestCancelled,
    check_aiscript_and_params,
    extract_aiscript_meta,
    extract_aiscript_params,
    patch_aiscript_params,
    run_aiscript,
)
from pinescript_compiler import (
    PineScriptError,
    check_pinescript_and_params,
    detect_script_type,
    extract_pinescript_meta,
    extract_pinescript_params,
    patch_pinescript_params,
    run_pinescript,
)

# ---------------------------------------------------------------------------
# Paths (100% self-contained inside project directory)
# ---------------------------------------------------------------------------
STUDIO_DIR = Path(__file__).resolve().parent
DATA_DIR = STUDIO_DIR / "data"
DATA_DIRS = [DATA_DIR, STUDIO_DIR / "uploads"]
STRATEGIES_DIR = STUDIO_DIR / "strategies"
CACHE_DIR = STUDIO_DIR / ".cache"

_DATASET_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_SCRIPT_CACHE_LOCK = threading.Lock()
_SCRIPT_CACHE: Dict[str, Any] = {"key": None, "rt": None, "plots": None}


def _detect_timeframe_sec(ts_ms: np.ndarray) -> int:
    if len(ts_ms) < 2:
        return 3600
    diffs = np.diff(ts_ms[: min(500, len(ts_ms))])
    pos = diffs[diffs > 0]
    if len(pos) == 0:
        return 3600
    return max(1, int(np.median(pos) // 1000))


def _format_tf_label(sec: int) -> str:
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m"
    if sec < 86400:
        return f"{sec // 3600}h"
    if sec == 604800:
        return "1w"
    return f"{sec // 86400}d"


def _parse_dataset_filename(stem: str) -> Dict[str, Any]:
    parts = stem.lower().split("_")
    known_tfs = {"1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "12h", "1d", "1w"}
    symbol = parts[0].upper() if parts else stem.upper()
    market = "um" if "um" in parts else ("spot" if "spot" in parts else "")
    tf = next((p for p in parts if p in known_tfs), "")
    is_full = "full" in parts
    return {"symbol": symbol, "market": market, "timeframe": tf, "is_full": is_full}


def find_dataset_path(dataset_id: str) -> Optional[Path]:
    safe_name = os.path.basename(dataset_id)
    for d in DATA_DIRS:
        candidate = d / safe_name
        if candidate.is_file():
            return candidate
    return None


def list_datasets() -> List[Dict[str, Any]]:
    seen = set()
    items: List[Dict[str, Any]] = []
    for d in DATA_DIRS:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.csv")):
            if p.name in seen:
                continue
            seen.add(p.name)
            stat = p.stat()
            first_dt = ""
            last_dt = ""
            est_rows = 0
            try:
                with p.open("r", encoding="utf-8", errors="ignore") as f:
                    header = f.readline().strip().split(",")
                    first_line = f.readline().strip()
                    if first_line:
                        cols = first_line.split(",")
                        first_dt = cols[1] if len(cols) > 1 and "-" in cols[1] else cols[0]
                    f.seek(0, os.SEEK_END)
                    size = f.tell()
                    f.seek(max(0, size - 4096))
                    tail_lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
                    if tail_lines:
                        cols = tail_lines[-1].split(",")
                        last_dt = cols[1] if len(cols) > 1 and "-" in cols[1] else cols[0]
                    if first_line:
                        est_rows = max(1, int((size - len(",".join(header))) / max(20, len(first_line) + 1)))
            except Exception:
                pass
            meta = _parse_dataset_filename(p.stem)
            items.append(
                {
                    "id": p.name,
                    "name": p.stem,
                    "symbol": meta["symbol"],
                    "market": meta["market"],
                    "timeframe": meta["timeframe"],
                    "is_full": meta["is_full"],
                    "size_mb": round(stat.st_size / (1024 * 1024), 2),
                    "est_rows": est_rows,
                    "start_date": first_dt[:10] if first_dt else "",
                    "end_date": last_dt[:10] if last_dt else "",
                    "source": "upload" if d.name == "uploads" else "workspace",
                }
            )
    tf_order = {"1m": 1, "3m": 2, "5m": 3, "15m": 4, "30m": 5, "1h": 6, "2h": 7, "4h": 8, "6h": 9, "12h": 10, "1d": 11, "1w": 12}
    items.sort(key=lambda x: (0 if x["is_full"] else 1, x["symbol"], tf_order.get(x["timeframe"], 99), x["id"]))
    return items


def load_dataset(dataset_id: str) -> Dict[str, Any]:
    path = find_dataset_path(dataset_id)
    if path is None:
        raise FileNotFoundError(f"Dataset not found: {dataset_id}")
    stat = path.stat()
    mtime = stat.st_mtime
    cached = _DATASET_CACHE.get(path.name)
    if cached and cached[0] == mtime:
        return cached[1]

    npz_path = CACHE_DIR / f"{path.stem}.npz"
    if npz_path.is_file():
        try:
            with np.load(npz_path) as npz:
                if int(npz["csv_size"]) == stat.st_size and abs(float(npz["csv_mtime"]) - mtime) < 1.5:
                    ts_arr = np.array(npz["timestamps"], dtype=np.int64)
                    tf_sec = _detect_timeframe_sec(ts_arr)
                    data = {
                        "id": path.name,
                        "timestamps": ts_arr,
                        "open": np.array(npz["open"], dtype=np.float64),
                        "high": np.array(npz["high"], dtype=np.float64),
                        "low": np.array(npz["low"], dtype=np.float64),
                        "close": np.array(npz["close"], dtype=np.float64),
                        "volume": np.array(npz["volume"], dtype=np.float64),
                        "tf_sec": tf_sec,
                        "tf_label": _format_tf_label(tf_sec),
                    }
                    _DATASET_CACHE[path.name] = (mtime, data)
                    return data
        except Exception:
            pass

    ts_list: List[int] = []
    o_list: List[float] = []
    h_list: List[float] = []
    l_list: List[float] = []
    c_list: List[float] = []
    v_list: List[float] = []

    with path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        orig_map = {fn.strip().lower(): fn for fn in (reader.fieldnames or [])}
        ts_col = next((orig_map[k] for k in ("timestamp_ms", "timestamp", "time", "ts") if k in orig_map), None)
        dt_col = next((orig_map[k] for k in ("datetime_utc", "datetime", "date", "time_utc") if k in orig_map), None)
        o_col = next((orig_map[k] for k in ("open", "o") if k in orig_map), None)
        h_col = next((orig_map[k] for k in ("high", "h") if k in orig_map), None)
        l_col = next((orig_map[k] for k in ("low", "l") if k in orig_map), None)
        c_col = next((orig_map[k] for k in ("close", "c") if k in orig_map), None)
        v_col = next((orig_map[k] for k in ("volume", "vol", "v") if k in orig_map), None)

        if not (o_col and h_col and l_col and c_col):
            raise ValueError("CSV must contain open, high, low, close columns.")

        for row in reader:
            try:
                if ts_col and row[ts_col]:
                    ts_val = int(float(row[ts_col]))
                    if ts_val < 10_000_000_000:
                        ts_val *= 1000
                elif dt_col and row[dt_col]:
                    dt_str = row[dt_col].strip().replace("Z", "+00:00").replace("/", "-")
                    dt_obj = datetime.fromisoformat(dt_str)
                    if dt_obj.tzinfo is None:
                        dt_obj = dt_obj.replace(tzinfo=timezone.utc)
                    ts_val = int(dt_obj.timestamp() * 1000)
                else:
                    continue
                ts_list.append(ts_val)
                o_list.append(float(row[o_col]))
                h_list.append(float(row[h_col]))
                l_list.append(float(row[l_col]))
                c_list.append(float(row[c_col]))
                v_list.append(float(row[v_col]) if (v_col and row[v_col]) else 0.0)
            except (ValueError, TypeError):
                continue

    ts_arr = np.array(ts_list, dtype=np.int64)
    tf_sec = _detect_timeframe_sec(ts_arr)
    data = {
        "id": path.name,
        "timestamps": ts_arr,
        "open": np.array(o_list, dtype=np.float64),
        "high": np.array(h_list, dtype=np.float64),
        "low": np.array(l_list, dtype=np.float64),
        "close": np.array(c_list, dtype=np.float64),
        "volume": np.array(v_list, dtype=np.float64),
        "tf_sec": tf_sec,
        "tf_label": _format_tf_label(tf_sec),
    }
    _DATASET_CACHE[path.name] = (mtime, data)

    if stat.st_size > 2 * 1024 * 1024:
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.savez(
                npz_path,
                csv_size=np.int64(stat.st_size),
                csv_mtime=np.float64(mtime),
                timestamps=data["timestamps"],
                open=data["open"],
                high=data["high"],
                low=data["low"],
                close=data["close"],
                volume=data["volume"],
            )
        except Exception:
            pass
    return data


def slice_by_date(
    data: Dict[str, Any],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    max_bars: Optional[int] = None,
) -> Dict[str, Any]:
    ts = data["timestamps"]
    n = len(ts)
    if n == 0:
        return data

    start_idx = 0
    end_idx = n
    if start_date:
        try:
            dt = datetime.fromisoformat(start_date.strip()[:10]).replace(tzinfo=timezone.utc)
            start_idx = int(np.searchsorted(ts, int(dt.timestamp() * 1000), side="left"))
        except Exception:
            pass
    if end_date:
        try:
            dt = datetime.fromisoformat(end_date.strip()[:10]).replace(tzinfo=timezone.utc)
            end_idx = int(np.searchsorted(ts, int((dt.timestamp() + 86400) * 1000), side="left"))
        except Exception:
            pass

    if end_idx <= start_idx:
        start_idx = max(0, n - 500)
        end_idx = n
    if max_bars and (end_idx - start_idx) > max_bars:
        start_idx = end_idx - max_bars

    return {
        "id": data["id"],
        "timestamps": ts[start_idx:end_idx],
        "open": data["open"][start_idx:end_idx],
        "high": data["high"][start_idx:end_idx],
        "low": data["low"][start_idx:end_idx],
        "close": data["close"][start_idx:end_idx],
        "volume": data["volume"][start_idx:end_idx],
        "tf_sec": data["tf_sec"],
        "tf_label": data["tf_label"],
    }


def _round_list(arr: np.ndarray, decimals: int = 4) -> List[Optional[float]]:
    if arr.size == 0:
        return []
    finite = np.isfinite(arr)
    if bool(finite.all()):
        return np.round(arr, decimals).tolist()
    rounded = np.round(np.where(finite, arr, 0.0), decimals).tolist()
    mask = finite.tolist()
    return [v if ok else None for v, ok in zip(rounded, mask)]


def _simulate_portfolio(
    data: Dict[str, Any],
    target_weights: np.ndarray,
    reasons: Dict[int, str],
    config: Dict[str, Any],
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    ts = data["timestamps"]
    close = data["close"]
    tf_sec = data["tf_sec"]
    n = len(close)

    initial_capital = float(config.get("initial_capital", 10000.0))
    fee_rate = float(config.get("fee_rate_pct", 0.05)) / 100.0
    slippage_rate = float(config.get("slippage_pct", 0.01)) / 100.0
    leverage = float(config.get("leverage", 1.0))
    funding_8h = float(config.get("funding_rate_8h_pct", 0.005)) / 100.0
    cost_side = fee_rate + slippage_rate
    funding_per_bar = (tf_sec / (8.0 * 3600.0)) * funding_8h

    equity = np.empty(n, dtype=np.float64)
    benchmark = np.empty(n, dtype=np.float64)
    drawdown = np.empty(n, dtype=np.float64)

    eq = initial_capital
    peak_eq = initial_capital
    cur_w = 0.0
    total_fees = 0.0
    total_funding = 0.0
    total_turnover = 0.0

    trades: List[Dict[str, Any]] = []
    markers: List[Dict[str, Any]] = []
    open_trade: Optional[Dict[str, Any]] = None
    first_close = float(close[0]) if n > 0 and close[0] > 0 else 1.0

    for i in range(n):
        if cancel_check is not None and (i & 4095) == 0 and cancel_check():
            raise BacktestCancelled()
        if progress_cb is not None and (i & 8191) == 0 and n > 0:
            progress_cb(72.0 + (i / n) * 18.0, "撮合模拟")
        c = float(close[i])
        if i > 0 and cur_w != 0.0:
            prev_c = float(close[i - 1])
            if prev_c > 0:
                ret = (c - prev_c) / prev_c
                bar_pnl = eq * (cur_w * leverage * ret)
                fund_cost = eq * abs(cur_w) * leverage * funding_per_bar
                eq = max(0.0, eq + bar_pnl - fund_cost)
                total_funding += fund_cost

        new_w = float(target_weights[i])
        dw = abs(new_w - cur_w)
        if dw > 1e-6 and eq > 0:
            trade_cost = eq * (dw * leverage * cost_side)
            eq = max(0.0, eq - trade_cost)
            total_fees += trade_cost
            total_turnover += dw * leverage

            reason = reasons.get(i, "")
            old_sign = 1 if cur_w > 1e-6 else (-1 if cur_w < -1e-6 else 0)
            new_sign = 1 if new_w > 1e-6 else (-1 if new_w < -1e-6 else 0)

            if open_trade is not None and (new_sign == 0 or new_sign != old_sign):
                entry_p = open_trade["entry_price"]
                side = open_trade["side"]
                raw_ret = (c - entry_p) / entry_p if side == "LONG" else (entry_p - c) / entry_p
                eff_w = abs(open_trade["weight"]) * leverage
                gross_pnl = open_trade["entry_equity"] * eff_w * raw_ret
                est_fee = open_trade["entry_cost"] + trade_cost * (abs(cur_w) / dw if dw > 0 else 1.0)
                net_pnl = eq - open_trade["entry_equity"]
                net_pnl_pct = (net_pnl / open_trade["entry_equity"] * 100.0) if open_trade["entry_equity"] > 0 else 0.0
                trades.append(
                    {
                        "id": len(trades) + 1,
                        "side": side,
                        "entry_idx": open_trade["entry_idx"],
                        "exit_idx": i,
                        "entry_ts": int(ts[open_trade["entry_idx"]]),
                        "exit_ts": int(ts[i]),
                        "entry_price": round(entry_p, 4),
                        "exit_price": round(c, 4),
                        "weight": round(abs(open_trade["weight"]), 3),
                        "bars": i - open_trade["entry_idx"],
                        "gross_pnl": round(gross_pnl, 2),
                        "fee": round(est_fee, 2),
                        "net_pnl": round(net_pnl, 2),
                        "pnl_pct": round(net_pnl_pct, 2),
                        "entry_reason": open_trade["entry_reason"],
                        "exit_reason": reason or ("反手平仓" if new_sign != 0 else "平仓"),
                    }
                )
                markers.append(
                    {
                        "idx": i,
                        "ts": int(ts[i]),
                        "price": round(c, 4),
                        "type": "EXIT_LONG" if side == "LONG" else "EXIT_SHORT",
                        "label": reason or ("平多" if side == "LONG" else "平空"),
                        "pnl_pct": round(net_pnl_pct, 2),
                    }
                )
                open_trade = None

            if new_sign != 0 and open_trade is None:
                side = "LONG" if new_sign > 0 else "SHORT"
                open_trade = {
                    "side": side,
                    "entry_idx": i,
                    "entry_price": c,
                    "weight": new_w,
                    "entry_equity": eq,
                    "entry_cost": trade_cost * (abs(new_w) / dw if dw > 0 else 1.0),
                    "entry_reason": reason or ("开多" if side == "LONG" else "开空"),
                }
                markers.append(
                    {
                        "idx": i,
                        "ts": int(ts[i]),
                        "price": round(c, 4),
                        "type": "LONG" if side == "LONG" else "SHORT",
                        "label": reason or (f"多 {int(abs(new_w)*100)}%" if side == "LONG" else f"空 {int(abs(new_w)*100)}%"),
                        "weight": round(abs(new_w), 2),
                    }
                )
            elif open_trade is not None and new_sign == old_sign:
                open_trade["weight"] = new_w

            cur_w = new_w

        equity[i] = eq
        benchmark[i] = initial_capital * (c / first_close)
        if eq > peak_eq:
            peak_eq = eq
        drawdown[i] = ((eq - peak_eq) / peak_eq * 100.0) if peak_eq > 0 else 0.0

    final_eq = float(equity[-1]) if n > 0 else initial_capital
    total_return_pct = (final_eq / initial_capital - 1.0) * 100.0
    bench_return_pct = (float(benchmark[-1]) / initial_capital - 1.0) * 100.0 if n > 0 else 0.0
    max_dd_pct = abs(float(np.min(drawdown))) if n > 0 else 0.0

    span_sec = max(tf_sec, int((ts[-1] - ts[0]) // 1000)) if n > 1 else tf_sec
    years = max(span_sec / (365.25 * 86400.0), 1.0 / 365.25)
    cagr_pct = ((max(final_eq, 1e-9) / initial_capital) ** (1.0 / years) - 1.0) * 100.0 if years > 0 else 0.0

    day_buckets = ts // 86_400_000
    day_changes = np.flatnonzero(np.diff(day_buckets) != 0)
    day_end_idx = np.append(day_changes, n - 1) if n > 0 else np.array([], dtype=np.int64)
    daily_eq = equity[day_end_idx] if len(day_end_idx) > 0 else np.array([initial_capital])
    daily_ts = ts[day_end_idx] if len(day_end_idx) > 0 else np.array([])

    if len(daily_eq) > 2:
        daily_rets = np.diff(daily_eq) / np.maximum(daily_eq[:-1], 1e-9)
        mean_r = float(np.mean(daily_rets))
        std_r = float(np.std(daily_rets, ddof=1))
        sharpe = (mean_r / std_r * math.sqrt(365.0)) if std_r > 1e-12 else 0.0
        downside = daily_rets[daily_rets < 0]
        down_std = float(np.std(downside, ddof=1)) if len(downside) > 1 else 0.0
        sortino = (mean_r / down_std * math.sqrt(365.0)) if down_std > 1e-12 else 0.0
    else:
        sharpe = 0.0
        sortino = 0.0

    calmar = (cagr_pct / max_dd_pct) if max_dd_pct > 1e-6 else 0.0
    n_trades = len(trades)
    wins = [t for t in trades if t["net_pnl"] > 0]
    losses = [t for t in trades if t["net_pnl"] <= 0]
    win_rate = (len(wins) / n_trades * 100.0) if n_trades > 0 else 0.0
    gross_profit = sum(t["net_pnl"] for t in wins)
    gross_loss = abs(sum(t["net_pnl"] for t in losses))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 1e-9 else (99.9 if gross_profit > 0 else 0.0)
    avg_win = (gross_profit / len(wins)) if wins else 0.0
    avg_loss = (gross_loss / len(losses)) if losses else 0.0
    payoff_ratio = (avg_win / avg_loss) if avg_loss > 1e-9 else 0.0
    avg_trade_pct = (sum(t["pnl_pct"] for t in trades) / n_trades) if n_trades > 0 else 0.0
    avg_bars = (sum(t["bars"] for t in trades) / n_trades) if n_trades > 0 else 0.0

    yearly_stats: List[Dict[str, Any]] = []
    monthly_matrix: Dict[str, Dict[int, float]] = {}
    if len(daily_eq) > 1:
        year_first: Dict[int, float] = {}
        year_last: Dict[int, float] = {}
        year_peak: Dict[int, float] = {}
        year_mdd: Dict[int, float] = {}
        month_first: Dict[Tuple[int, int], float] = {}
        month_last: Dict[Tuple[int, int], float] = {}

        prev_eq_val = initial_capital
        for d_ts, d_eq in zip(daily_ts, daily_eq):
            dt = datetime.fromtimestamp(int(d_ts) / 1000.0, tz=timezone.utc)
            yr, mo = dt.year, dt.month
            if yr not in year_first:
                year_first[yr] = prev_eq_val
                year_peak[yr] = prev_eq_val
                year_mdd[yr] = 0.0
            year_last[yr] = float(d_eq)
            if d_eq > year_peak[yr]:
                year_peak[yr] = float(d_eq)
            dd_y = (year_peak[yr] - float(d_eq)) / year_peak[yr] * 100.0 if year_peak[yr] > 0 else 0.0
            if dd_y > year_mdd[yr]:
                year_mdd[yr] = dd_y
            ym = (yr, mo)
            if ym not in month_first:
                month_first[ym] = prev_eq_val
            month_last[ym] = float(d_eq)
            prev_eq_val = float(d_eq)

        for yr in sorted(year_first.keys()):
            ret_y = (year_last[yr] / year_first[yr] - 1.0) * 100.0 if year_first[yr] > 0 else 0.0
            yr_trades = [
                t for t in trades
                if datetime.fromtimestamp(t["exit_ts"] / 1000.0, tz=timezone.utc).year == yr
            ]
            yr_wins = sum(1 for t in yr_trades if t["net_pnl"] > 0)
            yearly_stats.append(
                {
                    "year": yr,
                    "return_pct": round(ret_y, 2),
                    "max_dd_pct": round(year_mdd[yr], 2),
                    "trades": len(yr_trades),
                    "win_rate": round(yr_wins / len(yr_trades) * 100.0, 1) if yr_trades else 0.0,
                }
            )
            monthly_matrix[str(yr)] = {}
            for mo in range(1, 13):
                if (yr, mo) in month_first and month_first[(yr, mo)] > 0:
                    monthly_matrix[str(yr)][mo] = round(
                        (month_last[(yr, mo)] / month_first[(yr, mo)] - 1.0) * 100.0, 2
                    )

    metrics = {
        "initial_capital": round(initial_capital, 2),
        "final_equity": round(final_eq, 2),
        "net_profit": round(final_eq - initial_capital, 2),
        "total_return_pct": round(total_return_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "benchmark_return_pct": round(bench_return_pct, 2),
        "excess_return_pct": round(total_return_pct - bench_return_pct, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "calmar": round(calmar, 2),
        "total_trades": n_trades,
        "long_trades": sum(1 for t in trades if t["side"] == "LONG"),
        "short_trades": sum(1 for t in trades if t["side"] == "SHORT"),
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(min(profit_factor, 999.99), 2),
        "payoff_ratio": round(payoff_ratio, 2),
        "avg_trade_pct": round(avg_trade_pct, 2),
        "avg_bars": round(avg_bars, 1),
        "total_fees": round(total_fees, 2),
        "total_funding": round(total_funding, 2),
        "total_turnover": round(total_turnover, 2),
        "open_position": round(cur_w, 3),
        "bars": n,
        "timeframe": data["tf_label"],
    }

    return {
        "metrics": metrics,
        "equity": equity,
        "benchmark": benchmark,
        "drawdown": drawdown,
        "trades": trades,
        "markers": markers,
        "yearly": yearly_stats,
        "monthly": monthly_matrix,
    }


def resolve_script_type(code: str, script_type: Optional[str] = None, filename: Optional[str] = None) -> str:
    if script_type in ("aiscript", "pinescript"):
        return script_type
    return detect_script_type(code, filename=filename)


def check_script_and_params(
    code: str,
    script_type: Optional[str] = None,
) -> Tuple[bool, List[Dict[str, Any]], str, str]:
    stype = resolve_script_type(code, script_type=script_type)
    if stype == "pinescript":
        valid, schema, code_hash = check_pinescript_and_params(code)
    else:
        valid, schema, code_hash = check_aiscript_and_params(code)
    return valid, schema, code_hash, stype


def patch_script_params(
    code: str,
    overrides: Dict[str, Any],
    script_type: Optional[str] = None,
) -> str:
    stype = resolve_script_type(code, script_type=script_type)
    if stype == "pinescript":
        return patch_pinescript_params(code, overrides)
    return patch_aiscript_params(code, overrides)


def run_strategy_script(
    code: str,
    data: Dict[str, Any],
    param_overrides: Optional[Dict[str, Any]] = None,
    script_type: Optional[str] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Any:
    stype = resolve_script_type(code, script_type=script_type)
    if stype == "pinescript":
        return run_pinescript(
            code,
            data,
            param_overrides=param_overrides,
            cancel_check=cancel_check,
            progress_cb=progress_cb,
        )
    return run_aiscript(
        code,
        data,
        param_overrides=param_overrides,
        cancel_check=cancel_check,
        progress_cb=progress_cb,
    )


def parse_strategy_params(code: str, script_type: Optional[str] = None) -> List[Dict[str, Any]]:
    stype = resolve_script_type(code, script_type=script_type)
    return extract_pinescript_params(code) if stype == "pinescript" else extract_aiscript_params(code)


def execute_backtest(
    dataset_id: str,
    code: str,
    user_params: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    script_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute an AICoin AIScript v2 or TradingView Pine Script v5 strategy and return full payload."""
    t0 = time.perf_counter()
    cfg = config or {}
    if cancel_check is not None and cancel_check():
        raise BacktestCancelled()

    if progress_cb:
        progress_cb(2.0, "加载数据")
    raw_data = load_dataset(dataset_id)
    max_bars = int(cfg.get("max_bars", 0) or 0)
    data = slice_by_date(
        raw_data,
        start_date=cfg.get("start_date"),
        end_date=cfg.get("end_date"),
        max_bars=max_bars if max_bars > 0 else None,
    )
    if len(data["close"]) < 5:
        raise ValueError("所选时间区间内的 K 线数量少于 5 根。")

    stype = resolve_script_type(code, script_type=script_type)
    schema = parse_strategy_params(code, script_type=stype)

    # Reuse compiled+executed runtime when only portfolio/cost/leverage/chart-limit settings change
    cache_key = (
        stype,
        dataset_id,
        int(data["close"].shape[0]),
        int(data["timestamps"][-1]),
        cfg.get("start_date") or "",
        cfg.get("end_date") or "",
        max_bars,
        hashlib.md5(code.encode("utf-8")).hexdigest(),
        json.dumps(user_params or {}, sort_keys=True, ensure_ascii=False),
    )
    rt = None
    plots_tuple = None
    with _SCRIPT_CACHE_LOCK:
        if _SCRIPT_CACHE["key"] == cache_key:
            rt = _SCRIPT_CACHE["rt"]
            plots_tuple = _SCRIPT_CACHE["plots"]

    if rt is None:
        if progress_cb:
            progress_cb(5.0, "计算指标")

        def _script_prog(idx: int, total: int) -> None:
            if progress_cb and total > 0:
                progress_cb(5.0 + (idx / total) * 67.0, "计算指标")

        rt = run_strategy_script(
            code,
            data,
            param_overrides=user_params,
            script_type=stype,
            cancel_check=cancel_check,
            progress_cb=_script_prog if progress_cb else None,
        )
        plots_tuple = rt.finalize_plots()
        with _SCRIPT_CACHE_LOCK:
            _SCRIPT_CACHE["key"] = cache_key
            _SCRIPT_CACHE["rt"] = rt
            _SCRIPT_CACHE["plots"] = plots_tuple

    if cancel_check is not None and cancel_check():
        raise BacktestCancelled()

    if progress_cb:
        progress_cb(72.0, "撮合模拟")
    sim = _simulate_portfolio(
        data,
        rt.weights,
        rt.reasons,
        cfg,
        cancel_check=cancel_check,
        progress_cb=progress_cb,
    )
    if cancel_check is not None and cancel_check():
        raise BacktestCancelled()

    if progress_cb:
        progress_cb(91.0, "打包图表")
    series_raw, bands_raw, hlines_raw = plots_tuple
    panes_order: List[str] = []
    for s in series_raw:
        if s["pane"] != "main" and s["pane"] not in panes_order:
            panes_order.append(s["pane"])
    for b in bands_raw:
        if b["pane"] != "main" and b["pane"] not in panes_order:
            panes_order.append(b["pane"])

    med_price = float(np.median(data["close"]))
    price_dec = rt.precision if rt.precision is not None else (2 if med_price >= 100 else (4 if med_price >= 1 else 6))

    n_bars = data["close"].shape[0]
    chart_offset = 0
    raw_max_chart = cfg.get("max_chart_bars", 60000)
    max_chart_bars = 60000 if raw_max_chart is None else int(raw_max_chart)
    if max_chart_bars > 0 and n_bars > max_chart_bars:
        chart_offset = n_bars - max_chart_bars
    sl = slice(chart_offset, n_bars)

    serialized_series = []
    n_ser = max(1, len(series_raw))
    for s_idx, s in enumerate(series_raw):
        if cancel_check is not None and cancel_check():
            raise BacktestCancelled()
        if progress_cb:
            progress_cb(91.0 + (s_idx / n_ser) * 6.0, "打包图表")
        dec = price_dec if s["pane"] == "main" else 4
        s_dict = {
            "kind": s["kind"],
            "name": s["name"],
            "pane": s["pane"],
            "color": s["color"],
            "neg_color": s.get("neg_color"),
            "width": s.get("width", 1.5),
            "style": s.get("style", "solid"),
            "visible": s["visible"],
            "exclude_range": s.get("exclude_range", False),
            "values": _round_list(s["values"][sl], dec),
        }
        if s.get("bar_colors") is not None:
            s_dict["bar_colors"] = s["bar_colors"][sl]
        serialized_series.append(s_dict)

    serialized_bands = []
    for b in bands_raw:
        dec = price_dec if b["pane"] == "main" else 4
        serialized_bands.append(
            {
                "name": b["name"],
                "pane": b["pane"],
                "fill_color": b["fill_color"],
                "visible": b["visible"],
                "upper": _round_list(b["upper"][sl], dec),
                "lower": _round_list(b["lower"][sl], dec),
            }
        )

    adj_markers = [
        dict(m, idx=m["idx"] - chart_offset)
        for m in sim["markers"]
        if m["idx"] >= chart_offset
    ]
    adj_shapes = [
        dict(sh, idx=sh["idx"] - chart_offset)
        for sh in rt.shapes
        if sh["idx"] >= chart_offset
    ]
    adj_texts = [
        dict(tx, idx=tx["idx"] - chart_offset)
        for tx in rt.texts
        if tx["idx"] >= chart_offset
    ]
    adj_lines = []
    adj_boxes = []
    if hasattr(rt, "finalize_drawings"):
        raw_draw = rt.finalize_drawings()
        for ln in raw_draw.get("lines", []):
            x1, x2 = ln["x1"] - chart_offset, ln["x2"] - chart_offset
            if x2 < 0 and x1 < 0 and ln.get("extend") not in ("right", "both"):
                continue
            adj_lines.append(
                {
                    **ln,
                    "x1": max(0, x1),
                    "x2": max(0, x2),
                    "y1": round(ln["y1"], price_dec),
                    "y2": round(ln["y2"], price_dec),
                }
            )
        for bx in raw_draw.get("boxes", []):
            x1, x2 = bx["x1"] - chart_offset, bx["x2"] - chart_offset
            if x2 < 0 and bx.get("extend") not in ("right", "both"):
                continue
            adj_boxes.append(
                {
                    **bx,
                    "x1": max(0, x1),
                    "x2": max(0, x2),
                    "top": round(bx["top"], price_dec),
                    "bottom": round(bx["bottom"], price_dec),
                }
            )
    adj_trades = []
    for t in sim["trades"]:
        tc = dict(t)
        tc["chart_entry_idx"] = t["entry_idx"] - chart_offset if t["entry_idx"] >= chart_offset else -1
        tc["chart_exit_idx"] = t["exit_idx"] - chart_offset if t["exit_idx"] >= chart_offset else -1
        adj_trades.append(tc)

    # Cap alerts list to most recent 2,000 for payload hygiene while reporting exact total
    total_alerts = len(rt.alerts)
    adj_alerts = [
        dict(al, chart_idx=(al["idx"] - chart_offset if al["idx"] >= chart_offset else -1))
        for al in rt.alerts[-2000:]
    ]

    if progress_cb:
        progress_cb(99.0, "传输数据")
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    engine_tag = "Pine Script v5" if stype == "pinescript" else "AIScript v2"
    summary_log = (
        f"[{engine_tag} 编译执行成功] 共 {n_bars:,} 根 {data['tf_label']} K线 | "
        f"指标线: {len(serialized_series)} | 通道填充: {len(serialized_bands)} | "
        f"plotShape: {len(rt.shapes)} | plotText: {len(rt.texts)} | "
        f"预警触发: {total_alerts} 次 | 成交笔数: {sim['metrics']['total_trades']} 笔"
    )

    return {
        "ok": True,
        "script_type": stype,
        "elapsed_ms": elapsed_ms,
        "price_decimals": price_dec,
        "chart_truncated": chart_offset > 0,
        "total_bars": n_bars,
        "chart_bars": n_bars - chart_offset,
        "tf_sec": data["tf_sec"],
        "tf_label": data["tf_label"],
        "ohlcv": {
            "t": data["timestamps"][sl].tolist(),
            "o": np.round(data["open"][sl], price_dec).tolist(),
            "h": np.round(data["high"][sl], price_dec).tolist(),
            "l": np.round(data["low"][sl], price_dec).tolist(),
            "c": np.round(data["close"][sl], price_dec).tolist(),
            "v": np.round(data["volume"][sl], 2).tolist(),
        },
        "indicators": {
            "panes": panes_order,
            "series": serialized_series,
            "bands": serialized_bands,
            "hlines": hlines_raw,
        },
        "shapes": adj_shapes,
        "texts": adj_texts,
        "drawings": {"lines": adj_lines, "boxes": adj_boxes},
        "alerts": adj_alerts,
        "total_alerts": total_alerts,
        "equity_curve": {
            "equity": np.round(sim["equity"][sl], 2).tolist(),
            "benchmark": np.round(sim["benchmark"][sl], 2).tolist(),
            "drawdown": np.round(sim["drawdown"][sl], 2).tolist(),
        },
        "markers": adj_markers,
        "trades": adj_trades,
        "metrics": sim["metrics"],
        "yearly": sim["yearly"],
        "monthly": sim["monthly"],
        "params_schema": schema,
        "stdout": summary_log,
    }


# ---------------------------------------------------------------------------
# Strategy File Storage (.aiscript / .pinescript, plus legacy .txt/.aicoin/.pine)
# ---------------------------------------------------------------------------
STRATEGY_EXTS = (".aiscript", ".pinescript", ".txt", ".aicoin", ".pine")


def _strip_strategy_ext(name: str) -> str:
    base = os.path.basename(name.strip())
    low = base.lower()
    for ext in STRATEGY_EXTS:
        if low.endswith(ext):
            return base[: -len(ext)]
    return base


def _find_strategy_file(strategy_id: str) -> Optional[Path]:
    safe_id = _strip_strategy_ext(strategy_id)
    for ext in STRATEGY_EXTS:
        p = STRATEGIES_DIR / f"{safe_id}{ext}"
        if p.is_file():
            return p
    return None


def list_strategies() -> List[Dict[str, Any]]:
    STRATEGIES_DIR.mkdir(parents=True, exist_ok=True)
    items = []
    files: List[Path] = []
    for ext in STRATEGY_EXTS:
        files.extend(STRATEGIES_DIR.glob(f"*{ext}"))
    files.sort(key=lambda p: p.name.lower())
    seen_stems = set()
    for p in files:
        if p.stem in seen_stems:
            continue
        seen_stems.add(p.stem)
        code = p.read_text(encoding="utf-8", errors="ignore")
        stype = detect_script_type(code, filename=p.name)
        meta = extract_pinescript_meta(code, p.stem) if stype == "pinescript" else extract_aiscript_meta(code, p.stem)
        items.append(
            {
                "id": p.stem,
                "filename": p.name,
                "script_type": stype,
                "ext": p.suffix.lower(),
                "name": meta["name"],
                "desc": meta["desc"],
                "default_dataset": meta["default_dataset"],
            }
        )
    return items


def read_strategy(strategy_id: str) -> Dict[str, Any]:
    path = _find_strategy_file(strategy_id)
    if path is None:
        raise FileNotFoundError(f"Strategy not found: {strategy_id}")
    code = path.read_text(encoding="utf-8", errors="ignore")
    stype = detect_script_type(code, filename=path.name)
    meta = extract_pinescript_meta(code, path.stem) if stype == "pinescript" else extract_aiscript_meta(code, path.stem)
    params_schema = extract_pinescript_params(code) if stype == "pinescript" else extract_aiscript_params(code)
    return {
        "id": path.stem,
        "filename": path.name,
        "script_type": stype,
        "ext": path.suffix.lower(),
        "name": meta["name"],
        "desc": meta["desc"],
        "default_dataset": meta["default_dataset"],
        "code": code,
        "params_schema": params_schema,
    }


def save_strategy(strategy_id: str, code: str, script_type: Optional[str] = None) -> Dict[str, Any]:
    STRATEGIES_DIR.mkdir(parents=True, exist_ok=True)
    raw_stem = _strip_strategy_ext(strategy_id)
    clean_id = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in raw_stem)
    if not clean_id:
        raise ValueError("Invalid strategy ID")
    existing = _find_strategy_file(clean_id)
    # Honor explicit script_type if supplied; otherwise detect from code content (or existing ext)
    stype = resolve_script_type(code, script_type=script_type, filename=(existing.name if existing and not code.strip() else None))
    target_ext = ".pinescript" if stype == "pinescript" else ".aiscript"
    target_path = STRATEGIES_DIR / f"{clean_id}{target_ext}"
    target_path.write_text(code, encoding="utf-8")
    # Clean up old file if extension changed (e.g. legacy .txt -> .aiscript or switched script type)
    if existing is not None and existing.resolve() != target_path.resolve() and existing.is_file():
        try:
            existing.unlink()
        except OSError:
            pass
    return read_strategy(clean_id)


def delete_strategy(strategy_id: str) -> None:
    path = _find_strategy_file(strategy_id)
    if path and path.is_file():
        path.unlink()
