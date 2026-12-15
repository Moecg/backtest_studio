"""
Backtest Studio (AICoin AIScript v2 Edition) - Local Web Server & REST API
Run: python server.py [--port 8766] [--host 127.0.0.1]
"""

from __future__ import annotations

import argparse
import gzip
import json
import mimetypes
import os
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

STUDIO_DIR = Path(__file__).resolve().parent
if str(STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(STUDIO_DIR))

from aiscript_compiler import (
    AIScriptError,
    BacktestCancelled,
)  # noqa: E402
from pinescript_compiler import PineScriptError  # noqa: E402
import binance_downloader  # noqa: E402
import engine  # noqa: E402
import grid_optimizer  # noqa: E402

WEB_DIR = STUDIO_DIR / "web"
UPLOADS_DIR = STUDIO_DIR / "uploads"

_BT_LOCK = threading.Lock()
_BT_SEQ = 0
_BT_PROGRESS: dict = {
    "seq": 0,
    "active": False,
    "percent": 0.0,
    "stage": "",
}

_OPT_LOCK = threading.Lock()
_OPT_STATE: dict = {
    "active": False,
    "cancel_requested": False,
    "job_id": None,
    "done": 0,
    "total": 0,
    "percent": 0.0,
    "best": None,
    "result": None,
    "error": None,
    "started_at": None,
    "finished_at": None,
}


def _run_grid_optimize_job(job_id: str, payload: dict) -> None:
    def is_cancelled() -> bool:
        with _OPT_LOCK:
            return _OPT_STATE["job_id"] != job_id or bool(_OPT_STATE["cancel_requested"])

    def on_progress(done: int, total: int, best: dict | None) -> None:
        with _OPT_LOCK:
            if _OPT_STATE["job_id"] != job_id:
                return
            _OPT_STATE["done"] = done
            _OPT_STATE["total"] = total
            _OPT_STATE["percent"] = round((done / max(1, total)) * 100.0, 1)
            _OPT_STATE["best"] = best

    try:
        res = grid_optimizer.run_grid_search(
            dataset_id=payload["dataset"],
            code=payload["code"],
            base_params=payload.get("base_params") or {},
            param_specs=payload.get("param_specs") or [],
            config=payload.get("config") or {},
            objective=str(payload.get("objective") or "score"),
            min_trades=int(payload.get("min_trades", 5) or 0),
            max_dd_limit=float(payload.get("max_dd_limit", 0) or 0),
            oos_ratio=float(payload.get("oos_ratio", 0.30) or 0.0),
            workers=int(payload.get("workers", 0) or 0),
            cancel_check=is_cancelled,
            progress_cb=on_progress,
            script_type=payload.get("script_type"),
        )
        with _OPT_LOCK:
            if _OPT_STATE["job_id"] == job_id:
                _OPT_STATE["result"] = res
                _OPT_STATE["active"] = False
                _OPT_STATE["finished_at"] = time.time()
    except Exception as exc:
        with _OPT_LOCK:
            if _OPT_STATE["job_id"] == job_id:
                _OPT_STATE["active"] = False
                _OPT_STATE["error"] = f"{type(exc).__name__}: {exc}"
                _OPT_STATE["finished_at"] = time.time()

_DL_LOCK = threading.Lock()
_DL_STATE: dict = {
    "active": False,
    "job_id": None,
    "symbol": "BTCUSDT",
    "market": "um",
    "intervals": [],
    "per_interval": {},
    "completed": [],
    "error": None,
    "started_at": None,
    "finished_at": None,
}


def _run_binance_download_job(job_id: str, symbol: str, market: str, intervals: list, force_full: bool) -> None:
    def on_progress(info: dict) -> None:
        iv = info["interval"]
        with _DL_LOCK:
            if _DL_STATE["job_id"] != job_id:
                return
            _DL_STATE["per_interval"][iv] = {
                "percent": info["percent"],
                "stage": info["stage"],
                "detail": info["detail"],
            }

    try:
        for iv in intervals:
            res = binance_downloader.download_interval(
                symbol=symbol,
                interval=iv,
                market=market,
                force_full=force_full,
                progress_cb=on_progress,
            )
            with _DL_LOCK:
                if _DL_STATE["job_id"] != job_id:
                    return
                _DL_STATE["completed"].append(res)
                _DL_STATE["per_interval"][iv] = {
                    "percent": 100.0,
                    "stage": "done",
                    "detail": f"完成: {res['bars']:,} 根 ({res['start_utc']} ~ {res['end_utc']})",
                    "result": res,
                }
        with _DL_LOCK:
            if _DL_STATE["job_id"] == job_id:
                _DL_STATE["active"] = False
                _DL_STATE["finished_at"] = time.time()
    except Exception as exc:
        with _DL_LOCK:
            if _DL_STATE["job_id"] == job_id:
                _DL_STATE["active"] = False
                _DL_STATE["error"] = f"{type(exc).__name__}: {exc}"
                _DL_STATE["finished_at"] = time.time()


class AICoinBacktestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def handle(self) -> None:
        try:
            super().handle()
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            # Normal when browser closes idle HTTP/1.1 keep-alive sockets or aborts superseded requests
            pass

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        msg = format % args
        if "/api/backtest/progress" in msg:
            return
        sys.stdout.write(f"[QuantLab API] {self.address_string()} - {msg}\n")
        sys.stdout.flush()

    def _send_json(self, payload: dict, status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        accept_enc = self.headers.get("Accept-Encoding", "")
        use_gzip = "gzip" in accept_enc and len(raw) > 2048
        # Use fast gzip level 1 for very large unlimited payloads to minimize serialization latency on localhost
        gz_level = 1 if len(raw) > 8_000_000 else 5
        body = gzip.compress(raw, compresslevel=gz_level) if use_gzip else raw

        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            if use_gzip:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _serve_static(self, rel_path: str) -> None:
        if rel_path in ("", "/"):
            rel_path = "index.html"
        rel_path = rel_path.lstrip("/")
        target = (WEB_DIR / rel_path).resolve()
        if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return
        mime, _ = mimetypes.guess_type(str(target))
        if not mime:
            mime = "application/octet-stream"
        if mime.startswith("text/") or mime in ("application/javascript", "application/json"):
            mime += "; charset=utf-8"
        data = target.read_bytes()
        try:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            if path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if path == "/api/health":
                self._send_json({"ok": True, "engine": "AIScript v2", "version": "2.0.0"})
                return
            if path == "/api/backtest/progress":
                with _BT_LOCK:
                    prog = dict(_BT_PROGRESS)
                self._send_json({"ok": True, "progress": prog})
                return
            if path == "/api/datasets":
                self._send_json({"ok": True, "datasets": engine.list_datasets()})
                return
            if path == "/api/binance/status":
                with _DL_LOCK:
                    snapshot = json.loads(json.dumps(_DL_STATE))
                self._send_json({"ok": True, "status": snapshot})
                return
            if path == "/api/optimize/status":
                with _OPT_LOCK:
                    st = {
                        "active": _OPT_STATE["active"],
                        "cancel_requested": _OPT_STATE["cancel_requested"],
                        "job_id": _OPT_STATE["job_id"],
                        "done": _OPT_STATE["done"],
                        "total": _OPT_STATE["total"],
                        "percent": _OPT_STATE["percent"],
                        "best": _OPT_STATE["best"],
                        "result": _OPT_STATE["result"],
                        "error": _OPT_STATE["error"],
                        "elapsed_s": round(
                            ((_OPT_STATE["finished_at"] or time.time()) - _OPT_STATE["started_at"]), 1
                        )
                        if _OPT_STATE["started_at"]
                        else 0.0,
                    }
                self._send_json({"ok": True, "status": st})
                return
            if path == "/api/strategies":
                self._send_json({"ok": True, "strategies": engine.list_strategies()})
                return
            if path.startswith("/api/strategies/"):
                strat_id = path[len("/api/strategies/") :].strip("/")
                self._send_json({"ok": True, "strategy": engine.read_strategy(strat_id)})
                return
            self._serve_static(path)
        except FileNotFoundError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=404)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc), "traceback": traceback.format_exc()}, status=500)

    def do_POST(self) -> None:
        global _BT_SEQ
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            if path == "/api/backtest/cancel":
                with _BT_LOCK:
                    _BT_SEQ += 1
                    cur_seq = _BT_SEQ
                    _BT_PROGRESS.update({"seq": cur_seq, "active": False, "percent": 0.0, "stage": "已取消"})
                self._send_json({"ok": True, "seq": cur_seq})
                return

            if path == "/api/backtest":
                body = self._read_json_body()
                dataset_id = body.get("dataset")
                code = body.get("code", "")
                params = body.get("params") or {}
                config = body.get("config") or {}
                if not dataset_id:
                    self._send_json({"ok": False, "error": "请选择回测数据集"}, status=400)
                    return
                if not code.strip():
                    self._send_json({"ok": False, "error": "AIScript v2 脚本不能为空"}, status=400)
                    return
                with _BT_LOCK:
                    _BT_SEQ += 1
                    my_seq = _BT_SEQ
                    _BT_PROGRESS.update({"seq": my_seq, "active": True, "percent": 1.0, "stage": "准备回测"})

                def _on_bt_progress(pct: float, stage: str) -> None:
                    if _BT_SEQ != my_seq:
                        return
                    _BT_PROGRESS["seq"] = my_seq
                    _BT_PROGRESS["active"] = True
                    _BT_PROGRESS["percent"] = round(min(99.0, max(0.0, pct)), 1)
                    _BT_PROGRESS["stage"] = stage

                try:
                    result = engine.execute_backtest(
                        dataset_id,
                        code,
                        params,
                        config,
                        cancel_check=lambda: _BT_SEQ != my_seq,
                        progress_cb=_on_bt_progress,
                        script_type=body.get("script_type"),
                    )
                    if _BT_SEQ != my_seq:
                        raise BacktestCancelled()
                finally:
                    with _BT_LOCK:
                        if _BT_SEQ == my_seq:
                            _BT_PROGRESS["active"] = False
                            _BT_PROGRESS["percent"] = 100.0
                            _BT_PROGRESS["stage"] = "完成"
                self._send_json(result)
                return

            if path == "/api/parse_params":
                body = self._read_json_body()
                valid, schema, code_hash, stype = engine.check_script_and_params(
                    body.get("code", ""),
                    script_type=body.get("script_type"),
                )
                self._send_json(
                    {
                        "ok": True,
                        "valid": valid,
                        "params_schema": schema,
                        "code_hash": code_hash,
                        "script_type": stype,
                    }
                )
                return

            if path == "/api/strategies/save_params":
                body = self._read_json_body()
                strat_id = str(body.get("id", "")).strip()
                code = body.get("code", "")
                params = body.get("params") or {}
                if not strat_id:
                    self._send_json({"ok": False, "error": "当前未选中策略文件"}, status=400)
                    return
                stype = engine.resolve_script_type(code, script_type=body.get("script_type"))
                patched_code = engine.patch_script_params(code, params, script_type=stype)
                saved = engine.save_strategy(strat_id, patched_code, script_type=stype)
                self._send_json({"ok": True, "strategy": saved})
                return

            if path == "/api/strategies":
                body = self._read_json_body()
                strat_id = body.get("id", "").strip()
                code = body.get("code", "")
                if not strat_id:
                    self._send_json({"ok": False, "error": "策略文件名不能为空"}, status=400)
                    return
                saved = engine.save_strategy(strat_id, code, script_type=body.get("script_type"))
                self._send_json({"ok": True, "strategy": saved})
                return

            if path == "/api/datasets/upload":
                body = self._read_json_body()
                filename = os.path.basename(body.get("filename", "custom.csv"))
                content = body.get("content", "")
                if not filename.lower().endswith(".csv"):
                    filename += ".csv"
                if not content.strip():
                    self._send_json({"ok": False, "error": "CSV 文件内容为空"}, status=400)
                    return
                UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
                (UPLOADS_DIR / filename).write_text(content, encoding="utf-8")
                loaded = engine.load_dataset(filename)
                self._send_json({"ok": True, "dataset": filename, "bars": len(loaded["close"]), "tf_label": loaded["tf_label"]})
                return

            if path == "/api/optimize/start":
                body = self._read_json_body()
                if not body.get("dataset") or not str(body.get("code", "")).strip():
                    self._send_json({"ok": False, "error": "请先选择数据集与策略脚本"}, status=400)
                    return
                # Validate grid upfront so errors return immediately
                keys, combos = grid_optimizer.expand_param_grid(body.get("param_specs") or [], max_combos=1000)
                with _OPT_LOCK:
                    if _OPT_STATE["active"]:
                        self._send_json({"ok": False, "error": "已有网格优化任务正在运行，请先等待或停止"}, status=409)
                        return
                    job_id = uuid.uuid4().hex[:10]
                    _OPT_STATE.update(
                        {
                            "active": True,
                            "cancel_requested": False,
                            "job_id": job_id,
                            "done": 0,
                            "total": len(combos),
                            "percent": 0.0,
                            "best": None,
                            "result": None,
                            "error": None,
                            "started_at": time.time(),
                            "finished_at": None,
                        }
                    )
                threading.Thread(target=_run_grid_optimize_job, args=(job_id, body), daemon=True).start()
                self._send_json({"ok": True, "job_id": job_id, "total_combos": len(combos), "keys": keys})
                return

            if path == "/api/optimize/cancel":
                with _OPT_LOCK:
                    if _OPT_STATE["active"]:
                        _OPT_STATE["cancel_requested"] = True
                self._send_json({"ok": True})
                return

            if path == "/api/binance/download":
                body = self._read_json_body()
                symbol = str(body.get("symbol", "BTCUSDT")).strip().upper()
                market = str(body.get("market", "um")).strip().lower()
                if market not in ("um", "spot"):
                    market = "um"
                intervals = body.get("intervals") or list(binance_downloader.DEFAULT_INTERVALS)
                intervals = [iv for iv in intervals if iv in binance_downloader.INTERVAL_MS]
                force_full = bool(body.get("force_full", False))
                if not symbol or not intervals:
                    self._send_json({"ok": False, "error": "请指定有效的交易对与K线周期"}, status=400)
                    return

                with _DL_LOCK:
                    if _DL_STATE["active"]:
                        self._send_json({"ok": False, "error": "已有币安下载任务正在进行，请等待完成"}, status=409)
                        return
                    job_id = uuid.uuid4().hex[:10]
                    _DL_STATE.update(
                        {
                            "active": True,
                            "job_id": job_id,
                            "symbol": symbol,
                            "market": market,
                            "intervals": intervals,
                            "per_interval": {iv: {"percent": 0.0, "stage": "queued", "detail": "排队等待中..."} for iv in intervals},
                            "completed": [],
                            "error": None,
                            "started_at": time.time(),
                            "finished_at": None,
                        }
                    )

                threading.Thread(
                    target=_run_binance_download_job,
                    args=(job_id, symbol, market, intervals, force_full),
                    daemon=True,
                ).start()
                self._send_json({"ok": True, "job_id": job_id})
                return

            self._send_json({"ok": False, "error": f"Unknown endpoint: {path}"}, status=404)

        except BacktestCancelled:
            self._send_json({"ok": False, "cancelled": True, "error": "回测已被新参数打断"}, status=200)
        except PineScriptError as exc:
            self._send_json(
                {
                    "ok": False,
                    "error": f"Pine Script v5 语法/函数错误: {exc}",
                    "lineno": exc.lineno,
                    "traceback": str(exc),
                },
                status=400,
            )
        except AIScriptError as exc:
            self._send_json(
                {
                    "ok": False,
                    "error": f"AIScript v2 语法/函数错误: {exc}",
                    "lineno": exc.lineno,
                    "traceback": str(exc),
                },
                status=400,
            )
        except Exception as exc:
            self._send_json(
                {
                    "ok": False,
                    "error": f"运行错误 ({type(exc).__name__}): {exc}",
                    "traceback": traceback.format_exc(),
                },
                status=400,
            )

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            if path.startswith("/api/strategies/"):
                strat_id = path[len("/api/strategies/") :].strip("/")
                engine.delete_strategy(strat_id)
                self._send_json({"ok": True})
                return
            self._send_json({"ok": False, "error": "Unknown endpoint"}, status=404)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=500)


def run_server(host: str = "127.0.0.1", port: int = 8766, open_browser: bool = False) -> None:
    server = ThreadingHTTPServer((host, port), AICoinBacktestHandler)
    url = f"http://{host}:{port}"
    print("============================================================")
    print("  QuantLab v2 量化回测系统已启动")
    print(f"  访问地址: {url}")
    print(f"  数据目录: {engine.DATA_DIR}")
    print(f"  策略目录: {engine.STRATEGIES_DIR}")
    print("============================================================")
    sys.stdout.flush()
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭 QuantLab 回测服务器...")
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QuantLab v2 Backtest Studio Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8766, help="Bind port")
    parser.add_argument("--open", action="store_true", help="Open web UI in default browser after startup")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port, open_browser=args.open)
