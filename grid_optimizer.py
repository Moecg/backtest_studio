"""
AICoin AIScript v2 Multi-Core Parameter Grid Search Optimizer
Supports parallel evaluation across CPU cores, IS/OOS validation split,
filtering constraints, cancellation, and fast metrics-only simulation.
"""

from __future__ import annotations

import itertools
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

STUDIO_DIR = Path(__file__).resolve().parent
if str(STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(STUDIO_DIR))

import engine  # noqa: E402

# Worker-local shared context (initialized once per worker process -> near-zero IPC overhead!)
_WORKER_CTX: Dict[str, Any] = {}


def _init_worker(
    data: Dict[str, Any],
    code: str,
    base_params: Dict[str, Any],
    config: Dict[str, Any],
    split_idx: int,
    script_type: Optional[str] = None,
) -> None:
    _WORKER_CTX["data"] = data
    _WORKER_CTX["code"] = code
    _WORKER_CTX["base_params"] = base_params
    _WORKER_CTX["config"] = config
    _WORKER_CTX["split_idx"] = split_idx
    _WORKER_CTX["script_type"] = script_type


def _fast_sim_metrics(
    ts: np.ndarray,
    close: np.ndarray,
    weights: np.ndarray,
    tf_sec: int,
    config: Dict[str, Any],
    start_i: int = 0,
    end_i: Optional[int] = None,
) -> Dict[str, float]:
    """Ultra-fast mark-to-market metrics evaluator matching engine._simulate_portfolio()."""
    n_total = len(close)
    if end_i is None or end_i > n_total:
        end_i = n_total
    n = end_i - start_i
    if n < 2:
        return {
            "total_return_pct": 0.0,
            "cagr_pct": 0.0,
            "max_dd_pct": 0.0,
            "sharpe": 0.0,
            "calmar": 0.0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "total_trades": 0,
            "net_profit": 0.0,
        }

    initial_capital = float(config.get("initial_capital", 10000.0))
    fee_rate = float(config.get("fee_rate_pct", 0.05)) / 100.0
    slippage_rate = float(config.get("slippage_pct", 0.01)) / 100.0
    leverage = float(config.get("leverage", 1.0))
    funding_8h = float(config.get("funding_rate_8h_pct", 0.005)) / 100.0
    cost_side = fee_rate + slippage_rate
    funding_per_bar = (tf_sec / (8.0 * 3600.0)) * funding_8h

    c_sl = close[start_i:end_i]
    w_sl = weights[start_i:end_i]
    t_sl = ts[start_i:end_i]

    eq_arr = np.empty(n, dtype=np.float64)
    eq = initial_capital
    peak_eq = initial_capital
    max_dd = 0.0
    cur_w = 0.0

    # Trade stats
    n_trades = 0
    wins = 0
    gross_profit = 0.0
    gross_loss = 0.0
    open_entry_eq = 0.0
    open_sign = 0

    for i in range(n):
        c = float(c_sl[i])
        if i > 0 and cur_w != 0.0:
            prev_c = float(c_sl[i - 1])
            if prev_c > 0.0:
                ret = (c - prev_c) / prev_c
                eq = max(0.0, eq + eq * (cur_w * leverage * ret) - eq * abs(cur_w) * leverage * funding_per_bar)

        new_w = float(w_sl[i])
        dw = abs(new_w - cur_w)
        if dw > 1e-6 and eq > 0.0:
            eq = max(0.0, eq - eq * (dw * leverage * cost_side))
            new_sign = 1 if new_w > 1e-6 else (-1 if new_w < -1e-6 else 0)
            if open_sign != 0 and (new_sign == 0 or new_sign != open_sign):
                net_pnl = eq - open_entry_eq
                n_trades += 1
                if net_pnl > 0.0:
                    wins += 1
                    gross_profit += net_pnl
                else:
                    gross_loss += abs(net_pnl)
                open_sign = 0
            if new_sign != 0 and open_sign == 0:
                open_sign = new_sign
                open_entry_eq = eq
            cur_w = new_w

        eq_arr[i] = eq
        if eq > peak_eq:
            peak_eq = eq
        elif peak_eq > 0.0:
            dd = (peak_eq - eq) / peak_eq
            if dd > max_dd:
                max_dd = dd

    final_eq = float(eq_arr[-1])
    total_ret = (final_eq / initial_capital - 1.0) * 100.0
    max_dd_pct = max_dd * 100.0
    span_sec = max(tf_sec, int((t_sl[-1] - t_sl[0]) // 1000))
    years = max(span_sec / (365.25 * 86400.0), 1.0 / 365.25)
    cagr = ((max(final_eq, 1e-9) / initial_capital) ** (1.0 / years) - 1.0) * 100.0

    # Daily equity Sharpe
    day_buckets = t_sl // 86_400_000
    day_changes = np.flatnonzero(np.diff(day_buckets) != 0)
    day_end = np.append(day_changes, n - 1)
    daily_eq = eq_arr[day_end]
    if len(daily_eq) > 2:
        daily_rets = np.diff(daily_eq) / np.maximum(daily_eq[:-1], 1e-9)
        std_r = float(np.std(daily_rets, ddof=1))
        sharpe = (float(np.mean(daily_rets)) / std_r * math.sqrt(365.0)) if std_r > 1e-12 else 0.0
    else:
        sharpe = 0.0

    calmar = (cagr / max_dd_pct) if max_dd_pct > 1e-6 else 0.0
    win_rate = (wins / n_trades * 100.0) if n_trades > 0 else 0.0
    pf = (gross_profit / gross_loss) if gross_loss > 1e-9 else (99.9 if gross_profit > 0 else 0.0)

    return {
        "total_return_pct": round(total_ret, 2),
        "cagr_pct": round(cagr, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(min(pf, 99.99), 2),
        "total_trades": int(n_trades),
        "net_profit": round(final_eq - initial_capital, 2),
    }


def _eval_one_combo(combo_params: Dict[str, Any]) -> Dict[str, Any]:
    data = _WORKER_CTX["data"]
    code = _WORKER_CTX["code"]
    merged = dict(_WORKER_CTX["base_params"])
    merged.update(combo_params)
    cfg = _WORKER_CTX["config"]
    split_idx = _WORKER_CTX["split_idx"]

    rt = engine.run_strategy_script(code, data, param_overrides=merged, script_type=_WORKER_CTX.get("script_type"))
    ts = data["timestamps"]
    close = data["close"]
    tf_sec = data["tf_sec"]

    full_m = _fast_sim_metrics(ts, close, rt.weights, tf_sec, cfg, 0, len(close))
    res: Dict[str, Any] = {
        "params": combo_params,
        **full_m,
    }

    if split_idx > 10 and split_idx < len(close) - 10:
        is_m = _fast_sim_metrics(ts, close, rt.weights, tf_sec, cfg, 0, split_idx)
        oos_m = _fast_sim_metrics(ts, close, rt.weights, tf_sec, cfg, split_idx, len(close))
        res["is_return_pct"] = is_m["total_return_pct"]
        res["is_max_dd_pct"] = is_m["max_dd_pct"]
        res["is_sharpe"] = is_m["sharpe"]
        res["oos_return_pct"] = oos_m["total_return_pct"]
        res["oos_max_dd_pct"] = oos_m["max_dd_pct"]
        res["oos_sharpe"] = oos_m["sharpe"]
        res["oos_trades"] = oos_m["total_trades"]
    else:
        res["is_return_pct"] = None
        res["oos_return_pct"] = None

    # Composite robustness score: balances Sharpe, Calmar, and OOS consistency
    base_score = full_m["sharpe"] * 0.5 + min(full_m["calmar"], 5.0) * 0.5
    if res["oos_return_pct"] is not None:
        oos_bonus = max(-1.0, min(2.0, res["oos_sharpe"] * 0.4 + (0.3 if res["oos_return_pct"] > 0 and res["is_return_pct"] > 0 else -0.5)))
        score = base_score + oos_bonus
    else:
        score = base_score
    res["score"] = round(score, 3)
    return res


def expand_param_grid(param_specs: List[Dict[str, Any]], max_combos: int = 1000) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Expand parameter range specs into a list of parameter combination dicts."""
    keys: List[str] = []
    value_lists: List[List[Any]] = []

    for spec in param_specs:
        key = str(spec["key"])
        ptype = spec.get("type", "float")
        if ptype == "bool":
            vals = [False, True]
        elif spec.get("values"):
            vals = list(spec["values"])
        else:
            mn = float(spec["min"])
            mx = float(spec["max"])
            st = float(spec["step"])
            if st <= 0:
                st = 1.0
            if mx < mn:
                mn, mx = mx, mn
            vals = []
            cur = mn
            guard = 0
            while cur <= mx + st * 1e-6 and guard < 200:
                v = int(round(cur)) if ptype == "int" else round(cur, 6)
                if not vals or vals[-1] != v:
                    vals.append(v)
                cur += st
                guard += 1
        if vals:
            keys.append(key)
            value_lists.append(vals)

    if not keys:
        raise ValueError("请至少勾选 1 个参数进行网格搜索")

    total = 1
    for vl in value_lists:
        total *= len(vl)
    if total > max_combos:
        raise ValueError(f"当前参数组合总数为 {total:,} 组，超过上限 {max_combos:,} 组。请增大步长或缩小范围。")

    combos: List[Dict[str, Any]] = []
    for prod in itertools.product(*value_lists):
        combos.append(dict(zip(keys, prod)))
    return keys, combos


def score_key_for_objective(row: Dict[str, Any], objective: str) -> float:
    if objective == "total_return_pct":
        return float(row.get("total_return_pct", -1e9))
    if objective == "sharpe":
        return float(row.get("sharpe", -1e9))
    if objective == "calmar":
        return float(row.get("calmar", -1e9))
    if objective == "profit_factor":
        return float(row.get("profit_factor", -1e9))
    if objective == "oos_return_pct":
        val = row.get("oos_return_pct")
        return float(val) if val is not None else float(row.get("total_return_pct", -1e9))
    return float(row.get("score", -1e9))


def run_grid_search(
    dataset_id: str,
    code: str,
    base_params: Dict[str, Any],
    param_specs: List[Dict[str, Any]],
    config: Dict[str, Any],
    objective: str = "score",
    min_trades: int = 5,
    max_dd_limit: float = 0.0,
    oos_ratio: float = 0.30,
    workers: int = 0,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, int, Optional[Dict[str, Any]]], None]] = None,
    script_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute parameter grid search with optional multi-process parallelism and IS/OOS split."""
    t0 = time.perf_counter()
    resolved_stype = engine.resolve_script_type(code, script_type=script_type)
    keys, combos = expand_param_grid(param_specs, max_combos=1000)

    # Load and slice dataset ONCE
    raw_data = engine.load_dataset(dataset_id)
    max_bars = int(config.get("max_bars", 0) or 0)
    data = engine.slice_by_date(
        raw_data,
        start_date=config.get("start_date"),
        end_date=config.get("end_date"),
        max_bars=max_bars if max_bars > 0 else None,
    )
    if len(data["close"]) < 10:
        raise ValueError("所选回测时间区间 K 线过少（< 10 根）")

    split_idx = 0
    if 0.05 <= oos_ratio <= 0.60 and len(data["close"]) >= 60:
        split_idx = int(len(data["close"]) * (1.0 - oos_ratio))

    # Determine worker count
    cpu_cnt = os.cpu_count() or 2
    if workers <= 0:
        # Use single-process for tiny grids (<6) to avoid spawn overhead; multi-process for larger grids!
        n_workers = 1 if len(combos) < 6 else min(max(2, cpu_cnt - 1), 8, len(combos))
    else:
        n_workers = max(1, min(workers, 12, len(combos)))

    all_rows: List[Dict[str, Any]] = []
    best_row: Optional[Dict[str, Any]] = None
    best_val = -1e18
    total = len(combos)
    done = 0
    cancelled = False

    def ingest(row: Dict[str, Any]) -> None:
        nonlocal best_row, best_val, done
        done += 1
        all_rows.append(row)
        passes = row["total_trades"] >= min_trades and (max_dd_limit <= 0 or row["max_dd_pct"] <= max_dd_limit)
        if passes:
            sv = score_key_for_objective(row, objective)
            if sv > best_val:
                best_val = sv
                best_row = row
        if progress_cb:
            progress_cb(done, total, best_row)

    def run_sequential() -> None:
        nonlocal cancelled
        _init_worker(data, code, base_params, config, split_idx, resolved_stype)
        for combo in combos:
            if cancel_check and cancel_check():
                cancelled = True
                break
            ingest(_eval_one_combo(combo))

    if n_workers == 1:
        run_sequential()
    else:
        try:
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_init_worker,
                initargs=(data, code, base_params, config, split_idx, resolved_stype),
            ) as ex:
                futs = [ex.submit(_eval_one_combo, combo) for combo in combos]
                for fut in as_completed(futs):
                    if cancel_check and cancel_check():
                        cancelled = True
                        for f in futs:
                            f.cancel()
                        break
                    ingest(fut.result())
        except (PermissionError, OSError):
            # Fallback to single-process execution in restricted sandbox environments
            n_workers = 1
            all_rows.clear()
            best_row = None
            best_val = -1e18
            done = 0
            cancelled = False
            run_sequential()

    # Filter & rank results
    filtered = [
        r for r in all_rows
        if r["total_trades"] >= min_trades and (max_dd_limit <= 0 or r["max_dd_pct"] <= max_dd_limit)
    ]
    # If strict filter removed everything, show all rows with a notice
    used_fallback = False
    ranked = filtered
    if not ranked and all_rows:
        ranked = all_rows
        used_fallback = True

    ranked.sort(key=lambda r: score_key_for_objective(r, objective), reverse=True)

    return {
        "keys": keys,
        "total_combos": total,
        "completed_combos": done,
        "passed_combos": len(filtered),
        "used_fallback": used_fallback,
        "cancelled": cancelled,
        "workers": n_workers,
        "has_oos": split_idx > 0,
        "oos_ratio": oos_ratio if split_idx > 0 else 0.0,
        "objective": objective,
        "bars": len(data["close"]),
        "tf_label": data["tf_label"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "results": ranked,
    }
