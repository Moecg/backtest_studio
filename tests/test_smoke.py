"""
Self-contained smoke test suite for QuantLab v2 (AIScript v2 + TradingView Pine Script v5).
Generates synthetic OHLCV data in memory so it runs cleanly on a fresh clone without downloading CSVs.
Run: python tests/test_smoke.py
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import aiscript_compiler as ac
import engine
import pinescript_compiler as pc


def make_synthetic_ohlcv(n: int = 400, tf_sec: int = 3600) -> dict:
    base_ts = 1_700_000_000_000
    ts = np.arange(n, dtype=np.int64) * (tf_sec * 1000) + base_ts
    x = np.linspace(0.0, 6.0 * math.pi, n)
    close = 40000.0 + 4000.0 * np.sin(x) + 1200.0 * np.cos(2.7 * x) + np.linspace(0, 5000, n)
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) + 220.0
    low = np.minimum(open_, close) - 220.0
    vol = np.full(n, 500.0, dtype=np.float64)
    return {
        "timestamps": ts,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": vol,
        "tf_sec": tf_sec,
        "tf_label": "1h",
    }


def test_frontend_id_bindings() -> None:
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    html_ids = set(re.findall(r'id="([^"]+)"', html))
    js_ids = set(re.findall(r'\$\("([^"]+)"\)', js))
    missing = sorted(js_ids - html_ids)
    assert not missing, f"Missing HTML element IDs referenced in app.js: {missing}"
    print(f"[PASS] Frontend HTML/JS ID bindings ({len(js_ids)} IDs)")


def test_aiscript_v2_engine() -> None:
    code = """// @version=2
fastLen = 10; // 快线
slowLen = 30; // 慢线
emaFast = ema(close, fastLen);
emaSlow = ema(close, slowLen);
longOpen  = crossup(emaFast, emaSlow);
shortOpen = crossdown(emaFast, emaSlow);
plot(emaFast, title='快线(EMA10)', color='#26A69A');
plot(emaSlow, title='慢线(EMA30)', color='#FF9800');
enterLongPercent(longOpen,   id='开多', price='market', percent=100);
enterShortPercent(shortOpen, id='开空', price='market', percent=100);
"""
    valid, schema, _, stype = engine.check_script_and_params(code)
    assert valid and stype == "aiscript" and len(schema) == 2

    data = make_synthetic_ohlcv()
    rt = ac.run_aiscript(code, data, param_overrides={"fastLen": 15, "slowLen": 40})
    series, _, _ = rt.finalize_plots()
    assert [s["name"] for s in series] == ["快线(EMA15)", "慢线(EMA40)"]
    sim = engine._simulate_portfolio(data, rt.weights, rt.reasons, {"initial_capital": 10000.0})
    assert sim["metrics"]["total_trades"] >= 2

    patched = ac.patch_aiscript_params(code, {"fastLen": 15})
    assert "fastLen = 15;" in patched and "title='快线(EMA15)'" in patched
    print(f"[PASS] AIScript v2 engine ({sim['metrics']['total_trades']} trades, dynamic labels & patching)")


def test_pinescript_v5_engine() -> None:
    code = """//@version=5
strategy("Smoke Test Pine v5", overlay=true, default_qty_type=strategy.percent_of_equity, default_qty_value=100)

fastLen = input.int(10, "Fast EMA", minval=3, maxval=100)
slowLen = input.int(30, "Slow EMA", minval=10, maxval=200)
stMult  = input.float(2.5, "ST Factor", minval=1.0, maxval=6.0)

type level
    float px
    int ts

var lvls = array.new<level>(0)
[st, dir] = ta.supertrend(stMult, 10)
emaF = ta.ema(close, fastLen)
emaS = ta.ema(close, slowLen)
htfEma = request.security(syminfo.tickerid, "240", ta.ema(close, 12))

longSig  = ta.crossover(emaF, emaS) and close > htfEma * 0.5
shortSig = ta.crossunder(emaF, emaS)

if longSig
    lvls.unshift(level.new(low, time))
    strategy.entry("Long", strategy.long, comment="Pine做多")
if shortSig
    strategy.entry("Short", strategy.short, comment="Pine做空")

var line ln = line.new(na, na, na, na, xloc.bar_time, style=line.style_dashed)
var box bx  = box.new(na, na, na, na, na, xloc=xloc.bar_time)
if barstate.islast and lvls.size() > 0
    rec = lvls.get(0)
    ln.set_xy1(rec.ts, rec.px)
    ln.set_xy2(time, rec.px)
    ln.set_color(color.teal)
    bx.set_lefttop(rec.ts, rec.px * 1.01)
    bx.set_rightbottom(time, rec.px)
    bx.set_bgcolor(color.new(color.teal, 80))

p1 = plot(emaF, "Fast EMA10", color=color.teal)
p2 = plot(emaS, "Slow EMA30", color=na)
fill(p1, p2, color.new(color.teal, 85), "Ribbon")
"""
    valid, schema, _, stype = engine.check_script_and_params(code)
    assert valid and stype == "pinescript" and len(schema) == 3

    data = make_synthetic_ohlcv()
    rt = pc.run_pinescript(code, data, param_overrides={"fastLen": 14, "slowLen": 35})
    series, bands, _ = rt.finalize_plots()
    drawings = rt.finalize_drawings()
    assert series[0]["name"] == "Fast EMA14"
    assert series[1]["visible"] is False  # color=na helper plot hidden
    assert len(bands) == 1 and np.isfinite(bands[0]["lower"]).sum() > 300
    assert len(drawings["lines"]) == 1 and len(drawings["boxes"]) == 1

    sim = engine._simulate_portfolio(data, rt.weights, rt.reasons, {"initial_capital": 10000.0})
    assert sim["metrics"]["total_trades"] >= 2

    patched = pc.patch_pinescript_params(code, {"fastLen": 14, "stMult": 3.0})
    assert "input.int(14," in patched and "input.float(3.0," in patched
    print(f"[PASS] Pine Script v5 engine ({sim['metrics']['total_trades']} trades, UDT/HTF/fill/line/box)")


def main() -> None:
    test_frontend_id_bindings()
    test_aiscript_v2_engine()
    test_pinescript_v5_engine()
    print("ALL SMOKE TESTS PASSED!")


if __name__ == "__main__":
    main()
