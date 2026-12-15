"""
AICoin AIScript v2 Compiler, Indicator Function Library & Fast Execution Runtime
Compatible with AICoin PC Custom Indicators & Automated Trading Scripts (// @version=2).
Reference:
  - https://www.aicoin.com/article/355796.html
  - https://www.aicoin.com/article/355031.html

Supports:
  - Syntax: // @version=2, // and /* */ comments, var, =, :=, [a, b, c] = func(...),
    if / else if / else { ... }, ternary (cond ? a : b), &&, ||, !, %, close[1] history indexing,
    named keyword arguments, list literals ([3, 3]), optional semicolons.
  - Built-in series: open, high, low, close, volume, time, bar_index, hl2, hlc3, ohlc4, nan, true, false.
  - Indicators: ma/sma, ema, wma, rma/smma, atr, tr, rsi, macd, boll, kdj, highest/hhv, lowest/llv,
    std/stdev, sum, ref, change, roc, vwap, sar, crossup/crossover, crossdown/crossunder, cross,
    barssince, valuewhen, nz, na/isnan, iff, abs, max, min, sqrt, pow, log, log10, exp, round, floor, ceil, sign.
  - Plotting: indicator, plot, plotColumn, plotShape, plotText, hline, fill.
  - Alerts: alertcondition.
  - Orders: enterLong, exitLong, enterShort, exitShort,
    enterLongPercent, exitLongPercent, enterShortPercent, exitShortPercent.
"""

from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np


# ===========================================================================
# 1. Lexer (Tokenizer)
# ===========================================================================
@dataclass
class Token:
    kind: str
    value: Any
    line: int
    col: int


class AIScriptError(Exception):
    def __init__(self, message: str, lineno: Optional[int] = None):
        super().__init__(message)
        self.lineno = lineno


class BacktestCancelled(Exception):
    """Raised when an in-flight backtest is superseded or cancelled by a newer request."""
    pass


KEYWORDS = {
    "var": "VAR",
    "if": "IF",
    "else": "ELSE",
    "true": "TRUE",
    "false": "FALSE",
    "nan": "NAN",
    "na": "NAN",
    "null": "NAN",
    "and": "AND",
    "or": "OR",
    "not": "NOT",
}

MULTI_OPS = {
    ":=": "REASSIGN",
    "==": "EQ",
    "!=": "NEQ",
    "<=": "LE",
    ">=": "GE",
    "&&": "AND",
    "||": "OR",
}

SINGLE_TOKENS = {
    "+": "PLUS",
    "-": "MINUS",
    "*": "STAR",
    "/": "SLASH",
    "%": "MOD",
    "=": "ASSIGN",
    "<": "LT",
    ">": "GT",
    "!": "NOT",
    "?": "QUESTION",
    ":": "COLON",
    "(": "LPAREN",
    ")": "RPAREN",
    "[": "LBRACKET",
    "]": "RBRACKET",
    "{": "LBRACE",
    "}": "RBRACE",
    ",": "COMMA",
    ";": "SEMI",
}


def tokenize(code: str) -> List[Token]:
    tokens: List[Token] = []
    i = 0
    n = len(code)
    line = 1
    line_start = 0

    while i < n:
        ch = code[i]

        # Whitespace
        if ch in (" ", "\t", "\r"):
            i += 1
            continue

        if ch == "\n":
            tokens.append(Token("NEWLINE", "\n", line, i - line_start + 1))
            i += 1
            line += 1
            line_start = i
            continue

        # Single-line comment // ...
        if ch == "/" and i + 1 < n and code[i + 1] == "/":
            while i < n and code[i] != "\n":
                i += 1
            continue

        # Multi-line comment /* ... */
        if ch == "/" and i + 1 < n and code[i + 1] == "*":
            i += 2
            while i + 1 < n and not (code[i] == "*" and code[i + 1] == "/"):
                if code[i] == "\n":
                    line += 1
                    line_start = i + 1
                i += 1
            i += 2
            continue

        col = i - line_start + 1

        # String literal '...' or "..."
        if ch in ("'", '"'):
            quote = ch
            i += 1
            buf = []
            while i < n and code[i] != quote:
                if code[i] == "\\" and i + 1 < n:
                    nxt = code[i + 1]
                    if nxt == "n":
                        buf.append("\n")
                    elif nxt == "t":
                        buf.append("\t")
                    else:
                        buf.append(nxt)
                    i += 2
                else:
                    if code[i] == "\n":
                        line += 1
                        line_start = i + 1
                    buf.append(code[i])
                    i += 1
            if i >= n:
                raise AIScriptError(f"第 {line} 行字符串未闭合", lineno=line)
            i += 1
            tokens.append(Token("STRING", "".join(buf), line, col))
            continue

        # Number literal (int / float / scientific)
        if ch.isdigit() or (ch == "." and i + 1 < n and code[i + 1].isdigit()):
            j = i
            has_dot = False
            while j < n and (code[j].isdigit() or (code[j] == "." and not has_dot)):
                if code[j] == ".":
                    has_dot = True
                j += 1
            if j < n and code[j] in ("e", "E"):
                k = j + 1
                if k < n and code[k] in ("+", "-"):
                    k += 1
                if k < n and code[k].isdigit():
                    while k < n and code[k].isdigit():
                        k += 1
                    j = k
                    has_dot = True
            raw = code[i:j]
            val = float(raw) if has_dot else int(raw)
            tokens.append(Token("NUMBER", val, line, col))
            i = j
            continue

        # Identifier or keyword
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (code[j].isalnum() or code[j] == "_"):
                j += 1
            word = code[i:j]
            # Support `na` as function call `na(x)` when followed by '('
            if word == "na" and j < n and code[j] == "(":
                tokens.append(Token("IDENT", "na", line, col))
            else:
                kind = KEYWORDS.get(word, "IDENT")
                tokens.append(Token(kind, word, line, col))
            i = j
            continue

        # Two-character operators
        two = code[i : i + 2]
        if two in MULTI_OPS:
            tokens.append(Token(MULTI_OPS[two], two, line, col))
            i += 2
            continue

        # Single-character tokens
        if ch in SINGLE_TOKENS:
            tokens.append(Token(SINGLE_TOKENS[ch], ch, line, col))
            i += 1
            continue

        raise AIScriptError(f"第 {line} 行第 {col} 列发现无法识别的字符: {ch!r}", lineno=line)

    tokens.append(Token("EOF", None, line, 1))
    return tokens


# ===========================================================================
# 2. AST Nodes & Recursive-Descent Parser
# ===========================================================================
@dataclass
class Program:
    body: List[Any]


@dataclass
class VarDecl:
    name: str
    expr: Any
    line: int


@dataclass
class Assign:
    name: str
    expr: Any
    line: int


@dataclass
class Reassign:
    name: str
    expr: Any
    line: int


@dataclass
class DestructAssign:
    names: List[str]
    expr: Any
    line: int


@dataclass
class IfStmt:
    branches: List[Tuple[Any, List[Any]]]  # [(cond, stmts), ...]
    else_body: List[Any]
    line: int


@dataclass
class ExprStmt:
    expr: Any
    line: int


@dataclass
class Literal:
    value: Any
    line: int


@dataclass
class Ident:
    name: str
    line: int


@dataclass
class UnaryOp:
    op: str
    operand: Any
    line: int


@dataclass
class BinaryOp:
    op: str
    left: Any
    right: Any
    line: int


@dataclass
class TernaryOp:
    cond: Any
    if_true: Any
    if_false: Any
    line: int


@dataclass
class CallExpr:
    func: str
    args: List[Any]
    kwargs: List[Tuple[str, Any]]
    line: int


@dataclass
class IndexExpr:
    target: Any
    offset: Any
    line: int


@dataclass
class ListExpr:
    items: List[Any]
    line: int


class Parser:
    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        self.pos = 0

    def cur(self) -> Token:
        return self.tokens[self.pos]

    def peek(self, k: int = 1) -> Token:
        idx = min(len(self.tokens) - 1, self.pos + k)
        return self.tokens[idx]

    def advance(self) -> Token:
        tok = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def skip_seps(self) -> None:
        while self.cur().kind in ("NEWLINE", "SEMI"):
            self.advance()

    def expect(self, kind: str, msg: str = "") -> Token:
        tok = self.cur()
        if tok.kind != kind:
            raise AIScriptError(
                f"第 {tok.line} 行语法错误: 期望 {msg or kind}，实际得到 {tok.value!r}",
                lineno=tok.line,
            )
        return self.advance()

    def parse(self) -> Program:
        body: List[Any] = []
        self.skip_seps()
        while self.cur().kind != "EOF":
            body.append(self.parse_stmt())
            self.skip_seps()
        return Program(body)

    def parse_block(self) -> List[Any]:
        self.skip_seps()
        if self.cur().kind == "LBRACE":
            self.advance()
            stmts: List[Any] = []
            self.skip_seps()
            while self.cur().kind not in ("RBRACE", "EOF"):
                stmts.append(self.parse_stmt())
                self.skip_seps()
            self.expect("RBRACE", "'}'")
            return stmts
        # Single-statement body without braces
        return [self.parse_stmt()]

    def parse_stmt(self) -> Any:
        tok = self.cur()

        # var x = expr
        if tok.kind == "VAR":
            self.advance()
            name_tok = self.expect("IDENT", "变量名")
            self.expect("ASSIGN", "'='")
            expr = self.parse_expr()
            return VarDecl(name_tok.value, expr, tok.line)

        # if (cond) { ... } else if (cond2) { ... } else { ... }
        if tok.kind == "IF":
            return self.parse_if()

        # Destructuring: [dif, dea, macd] = macd(...)
        if tok.kind == "LBRACKET":
            save = self.pos
            try:
                self.advance()
                names: List[str] = []
                while self.cur().kind != "RBRACKET":
                    nt = self.expect("IDENT", "解构变量名")
                    names.append(nt.value)
                    if self.cur().kind == "COMMA":
                        self.advance()
                    else:
                        break
                self.expect("RBRACKET", "']'")
                if self.cur().kind == "ASSIGN":
                    self.advance()
                    expr = self.parse_expr()
                    return DestructAssign(names, expr, tok.line)
            except AIScriptError:
                pass
            self.pos = save

        # Assignment / Reassignment: ident = expr  OR  ident := expr
        if tok.kind == "IDENT":
            nxt = self.peek(1)
            if nxt.kind == "ASSIGN":
                self.advance()
                self.advance()
                expr = self.parse_expr()
                return Assign(tok.value, expr, tok.line)
            if nxt.kind == "REASSIGN":
                self.advance()
                self.advance()
                expr = self.parse_expr()
                return Reassign(tok.value, expr, tok.line)

        expr = self.parse_expr()
        return ExprStmt(expr, tok.line)

    def parse_if(self) -> IfStmt:
        tok = self.expect("IF")
        branches: List[Tuple[Any, List[Any]]] = []
        else_body: List[Any] = []

        cond = self._parse_if_cond()
        body = self.parse_block()
        branches.append((cond, body))

        while True:
            save = self.pos
            self.skip_seps()
            if self.cur().kind == "ELSE":
                self.advance()
                if self.cur().kind == "IF":
                    self.advance()
                    c2 = self._parse_if_cond()
                    b2 = self.parse_block()
                    branches.append((c2, b2))
                    continue
                else_body = self.parse_block()
                break
            self.pos = save
            break

        return IfStmt(branches, else_body, tok.line)

    def _parse_if_cond(self) -> Any:
        if self.cur().kind == "LPAREN":
            self.advance()
            cond = self.parse_expr()
            self.expect("RPAREN", "')'")
            return cond
        return self.parse_expr()

    def parse_expr(self) -> Any:
        return self.parse_ternary()

    def parse_ternary(self) -> Any:
        expr = self.parse_or()
        if self.cur().kind == "QUESTION":
            qtok = self.advance()
            t_expr = self.parse_expr()
            self.expect("COLON", "':'")
            f_expr = self.parse_expr()
            return TernaryOp(expr, t_expr, f_expr, qtok.line)
        return expr

    def parse_or(self) -> Any:
        left = self.parse_and()
        while self.cur().kind == "OR":
            tok = self.advance()
            right = self.parse_and()
            left = BinaryOp("||", left, right, tok.line)
        return left

    def parse_and(self) -> Any:
        left = self.parse_equality()
        while self.cur().kind == "AND":
            tok = self.advance()
            right = self.parse_equality()
            left = BinaryOp("&&", left, right, tok.line)
        return left

    def parse_equality(self) -> Any:
        left = self.parse_compare()
        while self.cur().kind in ("EQ", "NEQ"):
            tok = self.advance()
            right = self.parse_compare()
            left = BinaryOp(tok.value, left, right, tok.line)
        return left

    def parse_compare(self) -> Any:
        left = self.parse_add()
        while self.cur().kind in ("LT", "LE", "GT", "GE"):
            tok = self.advance()
            right = self.parse_add()
            left = BinaryOp(tok.value, left, right, tok.line)
        return left

    def parse_add(self) -> Any:
        left = self.parse_mul()
        while self.cur().kind in ("PLUS", "MINUS"):
            tok = self.advance()
            right = self.parse_mul()
            left = BinaryOp(tok.value, left, right, tok.line)
        return left

    def parse_mul(self) -> Any:
        left = self.parse_unary()
        while self.cur().kind in ("STAR", "SLASH", "MOD"):
            tok = self.advance()
            right = self.parse_unary()
            left = BinaryOp(tok.value, left, right, tok.line)
        return left

    def parse_unary(self) -> Any:
        tok = self.cur()
        if tok.kind in ("MINUS", "PLUS", "NOT"):
            self.advance()
            operand = self.parse_unary()
            return UnaryOp("!" if tok.kind == "NOT" else tok.value, operand, tok.line)
        return self.parse_postfix()

    def parse_postfix(self) -> Any:
        expr = self.parse_primary()
        while self.cur().kind == "LBRACKET":
            btok = self.advance()
            offset = self.parse_expr()
            self.expect("RBRACKET", "']'")
            expr = IndexExpr(expr, offset, btok.line)
        return expr

    def parse_primary(self) -> Any:
        tok = self.cur()

        if tok.kind == "NUMBER":
            self.advance()
            return Literal(tok.value, tok.line)
        if tok.kind == "STRING":
            self.advance()
            return Literal(tok.value, tok.line)
        if tok.kind == "TRUE":
            self.advance()
            return Literal(True, tok.line)
        if tok.kind == "FALSE":
            self.advance()
            return Literal(False, tok.line)
        if tok.kind == "NAN":
            self.advance()
            return Literal(float("nan"), tok.line)

        if tok.kind == "LPAREN":
            self.advance()
            inner = self.parse_expr()
            self.expect("RPAREN", "')'")
            return inner

        if tok.kind == "LBRACKET":
            self.advance()
            items: List[Any] = []
            while self.cur().kind not in ("RBRACKET", "EOF"):
                items.append(self.parse_expr())
                if self.cur().kind == "COMMA":
                    self.advance()
                else:
                    break
            self.expect("RBRACKET", "']'")
            return ListExpr(items, tok.line)

        if tok.kind == "IDENT":
            self.advance()
            if self.cur().kind == "LPAREN":
                return self.parse_call(tok.value, tok.line)
            return Ident(tok.value, tok.line)

        raise AIScriptError(f"第 {tok.line} 行语法错误: 意外的符号 {tok.value!r}", lineno=tok.line)

    def parse_call(self, func_name: str, line: int) -> CallExpr:
        self.expect("LPAREN")
        args: List[Any] = []
        kwargs: List[Tuple[str, Any]] = []

        while True:
            while self.cur().kind == "NEWLINE":
                self.advance()
            if self.cur().kind in ("RPAREN", "EOF"):
                break
            # Named argument: key = expr
            if self.cur().kind == "IDENT" and self.peek(1).kind == "ASSIGN":
                k_tok = self.advance()
                self.advance()
                v_expr = self.parse_expr()
                kwargs.append((k_tok.value, v_expr))
            else:
                args.append(self.parse_expr())
            while self.cur().kind == "NEWLINE":
                self.advance()
            if self.cur().kind == "COMMA":
                self.advance()
            else:
                break

        self.expect("RPAREN", "')'")
        return CallExpr(func_name, args, kwargs, line)


# ===========================================================================
# 3. Auto-Extract Configurable Top-Level Parameters from AIScript v2 Source
# ===========================================================================
def _eval_const_expr(expr: Any) -> Optional[Any]:
    """Evaluate a pure constant expression (literals + basic arithmetic) without side effects."""
    if isinstance(expr, Literal):
        val = expr.value
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            if isinstance(val, float) and math.isnan(val):
                return None
            return val
        return None
    if isinstance(expr, UnaryOp):
        v = _eval_const_expr(expr.operand)
        if v is None or isinstance(v, bool):
            return None
        if expr.op == "-":
            return -v
        if expr.op == "+":
            return +v
        return None
    if isinstance(expr, BinaryOp):
        lv = _eval_const_expr(expr.left)
        rv = _eval_const_expr(expr.right)
        if lv is None or rv is None or isinstance(lv, bool) or isinstance(rv, bool):
            return None
        try:
            if expr.op == "+":
                return lv + rv
            if expr.op == "-":
                return lv - rv
            if expr.op == "*":
                return lv * rv
            if expr.op == "/":
                return lv / rv if rv != 0 else None
            if expr.op == "%":
                return lv % rv if rv != 0 else None
        except Exception:
            return None
    return None


def check_aiscript_and_params(code: str) -> Tuple[bool, List[Dict[str, Any]], str]:
    """Validate syntax, extract top-level configurable parameters, and compute comment-free token fingerprint."""
    try:
        tokens = tokenize(code)
        prog = Parser(tokens).parse()
    except AIScriptError:
        return False, [], ""
    # Fingerprint ignores comments and blank lines/whitespace so editing comments never changes hash
    sig_parts = [f"{t.kind}:{t.value}" for t in tokens if t.kind not in ("NEWLINE", "EOF")]
    import hashlib
    code_hash = hashlib.md5("|".join(sig_parts).encode("utf-8")).hexdigest()
    return True, _extract_params_from_program(code, prog), code_hash


def extract_aiscript_params(code: str) -> List[Dict[str, Any]]:
    """
    Automatically extracts top-level numeric/boolean parameter assignments such as:
      midLen = 20;  // 中轨 EMA 周期
      kcLong = 0.5;
      a60_5  = 2.0 / 61.0;
    (Excludes `var` state variables and runtime-dependent expressions.)
    """
    try:
        prog = Parser(tokenize(code)).parse()
    except AIScriptError:
        return []
    return _extract_params_from_program(code, prog)


def _extract_params_from_program(code: str, prog: Program) -> List[Dict[str, Any]]:
    params: List[Dict[str, Any]] = []
    lines = code.splitlines()

    seen = set()
    for stmt in prog.body:
        if not isinstance(stmt, Assign):
            continue
        if stmt.name in seen:
            continue

        val = _eval_const_expr(stmt.expr)
        if val is None:
            continue

        # Round high-precision constant ratios like 2.0/61.0 cleanly for UI display
        if isinstance(val, float) and not isinstance(stmt.expr, Literal):
            val = round(val, 6)

        # Skip pure internal boolean signal flags initialized to false before if-blocks
        if isinstance(val, bool) and any(
            k in stmt.name.lower() for k in ("open", "close", "sig", "flag", "cond")
        ):
            continue

        seen.add(stmt.name)

        # Pull inline comment on the same line as user-friendly label!
        label = stmt.name
        if 1 <= stmt.line <= len(lines):
            raw_line = lines[stmt.line - 1]
            if "//" in raw_line:
                cmt = raw_line.split("//", 1)[1].strip()
                if cmt:
                    label = cmt[:28]

        if isinstance(val, bool):
            ptype = "bool"
            pmin = pmax = step = None
        elif isinstance(val, int):
            ptype = "int"
            pmin = 0 if val >= 0 else int(val * 3)
            pmax = max(20, int(val * 4)) if val > 0 else 100
            step = 1 if val <= 50 else (5 if val <= 300 else 10)
        else:
            ptype = "float"
            abs_v = abs(val)
            pmin = 0.0 if val >= 0 else round(val * 3, 6)
            pmax = round(max(0.5 if abs_v < 0.2 else 5.0, abs_v * 4.0), 6)
            step = (
                0.0005 if abs_v < 0.01
                else (0.002 if abs_v < 0.05
                else (0.01 if abs_v < 0.5
                else (0.05 if abs_v < 2.0
                else (0.1 if abs_v < 10 else 0.5))))
            )

        params.append(
            {
                "key": stmt.name,
                "label": label,
                "type": ptype,
                "default": val,
                "min": pmin,
                "max": pmax,
                "step": step,
            }
        )
    return params


def _collect_expr_idents(expr: Any, out: Optional[Set[str]] = None) -> Set[str]:
    """Collect all identifier names referenced inside an AST expression."""
    if out is None:
        out = set()
    if isinstance(expr, Ident):
        out.add(expr.name)
    elif isinstance(expr, UnaryOp):
        _collect_expr_idents(expr.operand, out)
    elif isinstance(expr, BinaryOp):
        _collect_expr_idents(expr.left, out)
        _collect_expr_idents(expr.right, out)
    elif isinstance(expr, TernaryOp):
        _collect_expr_idents(expr.cond, out)
        _collect_expr_idents(expr.if_true, out)
        _collect_expr_idents(expr.if_false, out)
    elif isinstance(expr, IndexExpr):
        _collect_expr_idents(expr.target, out)
        _collect_expr_idents(expr.offset, out)
    elif isinstance(expr, ListExpr):
        for it in expr.items:
            _collect_expr_idents(it, out)
    elif isinstance(expr, CallExpr):
        for a in expr.args:
            _collect_expr_idents(a, out)
        for _, v in expr.kwargs:
            _collect_expr_idents(v, out)
    return out


def _detect_alpha_period(expr: Any) -> Optional[int]:
    """Detect EMA alpha constant expression like `2.0 / 145.0` -> period 144."""
    if isinstance(expr, BinaryOp) and expr.op == "/":
        lv = _eval_const_expr(expr.left)
        rv = _eval_const_expr(expr.right)
        if lv is not None and rv is not None and not isinstance(lv, bool) and not isinstance(rv, bool):
            if abs(float(lv) - 2.0) < 1e-9 and float(rv) > 2.0:
                n = round(float(rv) - 1.0)
                if n >= 2 and abs((float(rv) - 1.0) - n) < 1e-6:
                    return int(n)
    return None


def _build_param_dep_context(
    program: Program,
    schema: List[Dict[str, Any]],
    overrides: Dict[str, Any],
) -> Dict[str, Any]:
    """Build transitive variable->parameter dependency map for dynamic plot/hline title updates."""
    param_defaults: Dict[str, Any] = {p["key"]: p["default"] for p in schema}
    param_effective: Dict[str, Any] = {
        p["key"]: overrides.get(p["key"], p["default"]) for p in schema
    }
    param_names: Set[str] = set(param_defaults.keys())

    # Detect alpha-style EMA constants (e.g., a144_5 = 2.0 / 145.0)
    alpha_periods: Dict[str, Tuple[int, int]] = {}
    for stmt in program.body:
        if isinstance(stmt, Assign) and stmt.name in param_names:
            old_n = _detect_alpha_period(stmt.expr)
            if old_n is not None:
                eff_alpha = param_effective.get(stmt.name)
                if isinstance(eff_alpha, (int, float)) and eff_alpha > 0:
                    new_n = max(1, int(round(2.0 / float(eff_alpha) - 1.0)))
                else:
                    new_n = old_n
                alpha_periods[stmt.name] = (old_n, new_n)

    # Walk all statements (including inside if/else branches) to capture variable dependencies
    direct_deps: Dict[str, Set[str]] = {}

    def walk(stmts: List[Any]) -> None:
        for st in stmts:
            if isinstance(st, (Assign, VarDecl, Reassign)):
                refs = _collect_expr_idents(st.expr)
                refs.discard(st.name)
                direct_deps.setdefault(st.name, set()).update(refs)
            elif isinstance(st, DestructAssign):
                refs = _collect_expr_idents(st.expr)
                for nm in st.names:
                    sub = set(refs)
                    sub.discard(nm)
                    direct_deps.setdefault(nm, set()).update(sub)
            elif isinstance(st, IfStmt):
                for _, body in st.branches:
                    walk(body)
                walk(st.else_body)

    walk(program.body)

    # Resolve transitive closure to top-level parameter names
    memo: Dict[str, Set[str]] = {}

    def resolve_var(vname: str, visiting: Set[str]) -> Set[str]:
        if vname in memo:
            return memo[vname]
        if vname in visiting:
            return set()
        visiting.add(vname)
        res: Set[str] = set()
        if vname in param_names:
            res.add(vname)
        for dep in direct_deps.get(vname, ()):
            if dep in param_names:
                res.add(dep)
            elif dep in direct_deps:
                res.update(resolve_var(dep, visiting))
        visiting.discard(vname)
        memo[vname] = res
        return res

    var_deps: Dict[str, Set[str]] = {}
    for vname in list(direct_deps.keys()) + list(param_names):
        var_deps[vname] = resolve_var(vname, set())

    return {
        "var_deps": var_deps,
        "param_defaults": param_defaults,
        "param_effective": param_effective,
        "alpha_periods": alpha_periods,
    }


def _fmt_num_variants(val: Any) -> List[str]:
    """Return canonical numeric string representations of a parameter value for matching."""
    if isinstance(val, bool):
        return []
    if isinstance(val, int):
        return [str(val)]
    if isinstance(val, float):
        out = [f"{val:g}"]
        if val.is_integer():
            iv = str(int(val))
            if iv not in out:
                out.append(iv)
            fv = f"{int(val)}.0"
            if fv not in out:
                out.append(fv)
        else:
            for dec in (2, 3, 4):
                s = f"{val:.{dec}f}".rstrip("0").rstrip(".")
                if s and s not in out:
                    out.append(s)
        return out
    return []


def _fmt_num_clean(val: Any) -> str:
    if isinstance(val, int) and not isinstance(val, bool):
        return str(val)
    if isinstance(val, float):
        return str(int(val)) if val.is_integer() else f"{val:g}"
    return str(val)


def _replace_standalone_num(title: str, old_s: str, new_s: str, allow_pct: bool = False) -> Tuple[str, bool]:
    """Replace standalone numeric token `old_s` with `new_s` without touching timeframe suffixes like 5m/30m/1H."""
    if not old_s or old_s == new_s:
        return title, False
    # Never touch timeframe suffixes (5m, 15m, 30m, 1H, 4h, 1d, 1w)
    tf_guard = r"(?![mMhHdDwW](?![a-zA-Z]))"
    pct_guard = "" if allow_pct else r"(?!%)"
    pat = re.compile(rf"(?<![\d.]){re.escape(old_s)}(?![\d.]){tf_guard}{pct_guard}")
    new_title, count = pat.subn(new_s, title, count=1)
    return new_title, count > 0


def _resolve_dynamic_title(raw_title: str, target_expr: Any, ctx: Dict[str, Any]) -> str:
    """
    Dynamically synchronize parameter numbers embedded inside plot()/hline() titles
    (e.g. '短期中轨(EMA40)' -> '短期中轨(EMA60)' when midLen changes from 40 to 60,
    or '止损价(4 ATR)' -> '止损价(5.5 ATR)' when slMult changes from 4 to 5.5).
    """
    if not raw_title or target_expr is None:
        return raw_title

    var_deps = ctx["var_deps"]
    param_defaults = ctx["param_defaults"]
    param_effective = ctx["param_effective"]
    alpha_periods = ctx["alpha_periods"]

    # Collect all top-level parameter keys that flow into target_expr
    dep_keys: Set[str] = set()
    for ident in _collect_expr_idents(target_expr):
        if ident in var_deps:
            dep_keys.update(var_deps[ident])
        elif ident in param_effective:
            dep_keys.add(ident)
    if not dep_keys:
        return raw_title

    title = raw_title
    replaced_keys: Set[str] = set()

    # Pass 1: Parameters whose overridden value differs from the script's literal default
    changed_keys = [
        k for k in dep_keys
        if k in param_defaults and k in param_effective and param_effective[k] != param_defaults[k]
    ]
    # Sort longer numeric strings first so e.g. 144 is checked before 14
    def _sort_len(k: str) -> int:
        if k in alpha_periods:
            return len(str(alpha_periods[k][0]))
        return len(_fmt_num_clean(param_defaults[k]))

    for k in sorted(changed_keys, key=_sort_len, reverse=True):
        old_v = param_defaults[k]
        new_v = param_effective[k]
        allow_pct = any(t in k.lower() for t in ("vol", "pct", "ratio", "buf", "rate"))
        candidates: List[Tuple[str, str]] = []
        if k in alpha_periods:
            old_n, new_n = alpha_periods[k]
            if old_n != new_n:
                candidates.append((str(old_n), str(new_n)))
        new_s = _fmt_num_clean(new_v)
        for old_s in _fmt_num_variants(old_v):
            candidates.append((old_s, new_s))
        for old_s, rep_s in candidates:
            updated, hit = _replace_standalone_num(title, old_s, rep_s, allow_pct=allow_pct)
            if hit:
                title = updated
                replaced_keys.add(k)
                break

    # Pass 2: Handle direct script edits (where default already equals effective value,
    # e.g. user edited `midLen = 60;` in code while plot title still says `EMA40`)
    period_params: List[Tuple[str, int]] = []
    atr_period_params: List[Tuple[str, int]] = []
    mult_params: List[Tuple[str, Any]] = []
    for k in dep_keys:
        if k in replaced_keys:
            continue
        eff = param_effective.get(k)
        k_low = k.lower()
        if k in alpha_periods:
            _, eff_n = alpha_periods[k]
            if "atr" in k_low:
                atr_period_params.append((k, eff_n))
            else:
                period_params.append((k, eff_n))
        elif isinstance(eff, int) and not isinstance(eff, bool) and eff > 1:
            if "atr" in k_low:
                atr_period_params.append((k, eff))
            else:
                period_params.append((k, eff))
        elif isinstance(eff, (int, float)) and not isinstance(eff, bool) and eff > 0:
            if any(t in k_low for t in ("mult", "sl", "tp", "trail", "kc")):
                mult_params.append((k, eff))

    # Match explicit indicator-period patterns like EMA40, EMA(40), Vegas144, ATR(144), RSI14
    ind_pat = re.compile(
        r"((?:EMA|SMA|MA|WMA|RMA|DEMA|TEMA|Vegas|VEGAS|ATR|RSI|CCI|KDJ|BOLL)\s*\(?\s*)(\d+)(\s*\)?)"
    )

    def _ind_repl(m: re.Match) -> str:
        prefix, num_s, suffix = m.group(1), m.group(2), m.group(3)
        is_atr = prefix.strip().upper().startswith("ATR")
        pool = atr_period_params if (is_atr and atr_period_params) else (
            period_params if not is_atr else (atr_period_params or period_params)
        )
        if len(pool) == 1:
            eff_n = pool[0][1]
            if int(num_s) != eff_n:
                return f"{prefix}{eff_n}{suffix}"
        return m.group(0)

    title = ind_pat.sub(_ind_repl, title)

    # Match multiplier-before-ATR patterns like `止损价(4 ATR)` / `止盈价(8 ATR)`
    if len(mult_params) == 1:
        eff_m = _fmt_num_clean(mult_params[0][1])
        title = re.sub(
            r"(?<![\d.])(\d+(?:\.\d+)?)(\s*ATR\b)",
            lambda m: f"{eff_m}{m.group(2)}" if m.group(1) != eff_m else m.group(0),
            title,
            flags=re.IGNORECASE,
        )

    return title


def patch_aiscript_params(code: str, overrides: Dict[str, Any]) -> str:
    """
    Safely rewrite top-level constant parameter assignments in AIScript v2 source
    while preserving exact indentation, alignment, semicolons, and inline comments.
    Also synchronizes embedded parameter numbers inside plot()/hline() literal titles.
    """
    if not overrides:
        return code
    try:
        prog = Parser(tokenize(code)).parse()
    except AIScriptError:
        return code

    schema = _extract_params_from_program(code, prog)
    dep_ctx = _build_param_dep_context(prog, schema, overrides)

    lines = code.splitlines(keepends=True)
    for stmt in prog.body:
        if not isinstance(stmt, Assign) or stmt.name not in overrides:
            continue
        if not (1 <= stmt.line <= len(lines)):
            continue
        if _eval_const_expr(stmt.expr) is None:
            continue
        new_val = overrides[stmt.name]
        if isinstance(new_val, bool):
            val_str = "true" if new_val else "false"
        elif isinstance(new_val, int):
            val_str = str(new_val)
        elif isinstance(new_val, float):
            val_str = f"{new_val:g}"
            if "." not in val_str and isinstance(stmt.expr, Literal) and isinstance(stmt.expr.value, float):
                val_str += ".0"
        else:
            continue

        raw_line = lines[stmt.line - 1]
        # Replace anything between `name = ` and `;` or `//` or EOL
        pattern = re.compile(rf"^(\s*{re.escape(stmt.name)}\s*=\s*)([^;/\r\n]+?)(\s*(?:;|//|\r?\n|$).*)$", re.DOTALL)
        m = pattern.match(raw_line)
        if m:
            lines[stmt.line - 1] = f"{m.group(1)}{val_str}{m.group(3)}"

    # Synchronize literal titles in plot()/plotColumn()/hline() calls when saved back to file
    def _patch_plot_calls(stmts: List[Any]) -> None:
        for st in stmts:
            call_node = None
            if isinstance(st, ExprStmt) and isinstance(st.expr, CallExpr):
                call_node = st.expr
            elif isinstance(st, Assign) and isinstance(st.expr, CallExpr):
                call_node = st.expr
            elif isinstance(st, IfStmt):
                for _, b in st.branches:
                    _patch_plot_calls(b)
                _patch_plot_calls(st.else_body)
            if call_node is None:
                continue
            fn_low = call_node.func.lower()
            if fn_low not in ("plot", "plotcolumn", "hline"):
                continue
            if not (1 <= call_node.line <= len(lines)):
                continue
            target_expr = call_node.args[0] if call_node.args else None
            if target_expr is None:
                for k, v in call_node.kwargs:
                    if k in ("series", "price"):
                        target_expr = v
                        break
            for k, v in call_node.kwargs:
                if k in ("title", "name", "label") and isinstance(v, Literal) and isinstance(v.value, str):
                    old_t = v.value
                    new_t = _resolve_dynamic_title(old_t, target_expr, dep_ctx)
                    if new_t != old_t:
                        raw_line = lines[call_node.line - 1]
                        if f"'{old_t}'" in raw_line:
                            lines[call_node.line - 1] = raw_line.replace(f"'{old_t}'", f"'{new_t}'", 1)
                        elif f'"{old_t}"' in raw_line:
                            lines[call_node.line - 1] = raw_line.replace(f'"{old_t}"', f'"{new_t}"', 1)

    _patch_plot_calls(prog.body)
    return "".join(lines)


def extract_aiscript_meta(code: str, fallback_name: str) -> Dict[str, str]:
    name = fallback_name
    desc = ""
    default_dataset = ""
    for raw in code.splitlines()[:30]:
        line = raw.strip().lstrip("/").strip()
        if line.startswith("策略名称：") or line.startswith("策略名称:"):
            name = line.split("：", 1)[-1].split(":", 1)[-1].strip()
        elif line.startswith("运行周期：") or line.startswith("推荐周期：") or line.startswith("运行周期:"):
            low = line.lower()
            if "1h" in low and "5m" not in low:
                default_dataset = "btcusdt_um_1h_full.csv"
            elif "4h" in low:
                default_dataset = "btcusdt_um_4h_full.csv"
            elif "15m" in low:
                default_dataset = "btcusdt_um_15m_full.csv"
            elif "5m" in low:
                default_dataset = "btcusdt_um_5m_full.csv"
            elif "1m" in low:
                default_dataset = "btcusdt_um_1m_full.csv"
            elif "1d" in low:
                default_dataset = "btcusdt_um_1d_full.csv"
        elif line.startswith("适用平台：") or line.startswith("交易标的："):
            if not desc:
                desc = line
    if not desc:
        desc = f"AICoin AIScript v2 自定义策略 ({fallback_name})"
    return {"name": name, "desc": desc, "default_dataset": default_dataset}


# ===========================================================================
# 4. Stateful O(1) Incremental Indicator Library (AICoin Official Function Lib)
# ===========================================================================
class _EMAState:
    __slots__ = ("val",)
    def __init__(self):
        self.val = float("nan")

    def step(self, x: float, length: int) -> float:
        if math.isnan(x):
            return self.val
        p = max(1, int(length))
        alpha = 2.0 / (p + 1.0)
        if math.isnan(self.val):
            self.val = x
        else:
            self.val = alpha * x + (1.0 - alpha) * self.val
        return self.val


class _RMAState:
    __slots__ = ("val",)
    def __init__(self):
        self.val = float("nan")

    def step(self, x: float, length: int) -> float:
        if math.isnan(x):
            return self.val
        p = max(1, int(length))
        alpha = 1.0 / p
        if math.isnan(self.val):
            self.val = x
        else:
            self.val = alpha * x + (1.0 - alpha) * self.val
        return self.val


class _WindowState:
    __slots__ = ("buf", "s", "s2")
    def __init__(self):
        self.buf: deque = deque()
        self.s = 0.0
        self.s2 = 0.0

    def push(self, x: float, length: int) -> None:
        p = max(1, int(length))
        if not math.isnan(x):
            self.buf.append(x)
            self.s += x
            self.s2 += x * x
        while len(self.buf) > p:
            old = self.buf.popleft()
            self.s -= old
            self.s2 -= old * old

    def sma(self, x: float, length: int) -> float:
        p = max(1, int(length))
        self.push(x, p)
        if len(self.buf) < p:
            return float("nan")
        return self.s / p

    def sum(self, x: float, length: int) -> float:
        p = max(1, int(length))
        self.push(x, p)
        if not self.buf:
            return float("nan")
        return self.s

    def std(self, x: float, length: int) -> float:
        p = max(1, int(length))
        self.push(x, p)
        if len(self.buf) < p:
            return float("nan")
        mean = self.s / p
        var = max(0.0, self.s2 / p - mean * mean)
        return math.sqrt(var)

    def wma(self, x: float, length: int) -> float:
        p = max(1, int(length))
        self.push(x, p)
        if len(self.buf) < p:
            return float("nan")
        num = 0.0
        for idx, v in enumerate(self.buf, 1):
            num += v * idx
        return num / (p * (p + 1) * 0.5)

    def highest(self, x: float, length: int) -> float:
        p = max(1, int(length))
        self.push(x, p)
        if not self.buf:
            return float("nan")
        return max(self.buf)

    def lowest(self, x: float, length: int) -> float:
        p = max(1, int(length))
        self.push(x, p)
        if not self.buf:
            return float("nan")
        return min(self.buf)


class _RSIState:
    __slots__ = ("prev", "avg_g", "avg_l", "count", "sum_g", "sum_l")
    def __init__(self):
        self.prev = float("nan")
        self.avg_g = float("nan")
        self.avg_l = float("nan")
        self.count = 0
        self.sum_g = 0.0
        self.sum_l = 0.0

    def step(self, x: float, length: int) -> float:
        p = max(1, int(length))
        if math.isnan(x):
            return float("nan")
        if math.isnan(self.prev):
            self.prev = x
            return float("nan")
        d = x - self.prev
        self.prev = x
        g = d if d > 0.0 else 0.0
        lo = -d if d < 0.0 else 0.0
        self.count += 1
        if self.count < p:
            self.sum_g += g
            self.sum_l += lo
            return float("nan")
        if self.count == p:
            self.avg_g = (self.sum_g + g) / p
            self.avg_l = (self.sum_l + lo) / p
        else:
            self.avg_g = (self.avg_g * (p - 1) + g) / p
            self.avg_l = (self.avg_l * (p - 1) + lo) / p
        if self.avg_l == 0.0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + self.avg_g / self.avg_l)


class _MACDState:
    __slots__ = ("fast_e", "slow_e", "sig_e", "fast_w", "slow_w", "sig_w")
    def __init__(self):
        self.fast_e = _EMAState()
        self.slow_e = _EMAState()
        self.sig_e = _EMAState()
        self.fast_w = _WindowState()
        self.slow_w = _WindowState()
        self.sig_w = _WindowState()

    def step(self, x: float, n1: int = 12, n2: int = 26, m: int = 9, ma1: str = "EMA", ma2: str = "EMA"):
        m1 = str(ma1).upper()
        m2 = str(ma2).upper()
        f = self.fast_w.sma(x, n1) if m1 in ("MA", "SMA") else self.fast_e.step(x, n1)
        s = self.slow_w.sma(x, n2) if m1 in ("MA", "SMA") else self.slow_e.step(x, n2)
        dif = f - s
        dea = self.sig_w.sma(dif, m) if m2 in ("MA", "SMA") else self.sig_e.step(dif, m)
        hist = (dif - dea) * 2.0
        return [dif, dea, hist]


class _BOLLState:
    __slots__ = ("win",)
    def __init__(self):
        self.win = _WindowState()

    def step(self, x: float, n: int = 20, mult: float = 2.0):
        p = max(1, int(n))
        self.win.push(x, p)
        if len(self.win.buf) < p:
            nan = float("nan")
            return [nan, nan, nan]
        mid = self.win.s / p
        var = max(0.0, self.win.s2 / p - mid * mid)
        sd = math.sqrt(var)
        return [mid, mid + mult * sd, mid - mult * sd]


class _KDJState:
    __slots__ = ("h_win", "l_win", "k", "d")
    def __init__(self):
        self.h_win = _WindowState()
        self.l_win = _WindowState()
        self.k = 50.0
        self.d = 50.0

    def step(self, h: float, l: float, c: float, n: int = 9, m1: int = 3, m2: int = 3):
        hh = self.h_win.highest(h, n)
        ll = self.l_win.lowest(l, n)
        rsv = 50.0 if (math.isnan(hh) or hh == ll) else (c - ll) / (hh - ll) * 100.0
        a1 = 1.0 / max(1, int(m1))
        a2 = 1.0 / max(1, int(m2))
        self.k = (1.0 - a1) * self.k + a1 * rsv
        self.d = (1.0 - a2) * self.d + a2 * self.k
        j = 3.0 * self.k - 2.0 * self.d
        return [self.k, self.d, j]


class _CrossState:
    __slots__ = ("prev_a", "prev_b")
    def __init__(self):
        self.prev_a = float("nan")
        self.prev_b = float("nan")

    def up(self, a: float, b: float) -> bool:
        res = (not math.isnan(self.prev_a)) and (not math.isnan(self.prev_b)) and (self.prev_a <= self.prev_b) and (a > b)
        self.prev_a = a
        self.prev_b = b
        return res

    def down(self, a: float, b: float) -> bool:
        res = (not math.isnan(self.prev_a)) and (not math.isnan(self.prev_b)) and (self.prev_a >= self.prev_b) and (a < b)
        self.prev_a = a
        self.prev_b = b
        return res

    def either(self, a: float, b: float) -> bool:
        res = (
            (not math.isnan(self.prev_a))
            and (not math.isnan(self.prev_b))
            and (((self.prev_a <= self.prev_b) and (a > b)) or ((self.prev_a >= self.prev_b) and (a < b)))
        )
        self.prev_a = a
        self.prev_b = b
        return res


class _BarsSinceState:
    __slots__ = ("count", "seen")
    def __init__(self):
        self.count = 0
        self.seen = False

    def step(self, cond: Any) -> float:
        if cond:
            self.count = 0
            self.seen = True
            return 0.0
        if not self.seen:
            return float("nan")
        self.count += 1
        return float(self.count)


class _ValueWhenState:
    __slots__ = ("vals",)
    def __init__(self):
        self.vals: List[float] = []

    def step(self, cond: Any, src: float, occ: int = 0) -> float:
        if cond:
            self.vals.append(src)
            if len(self.vals) > 32:
                self.vals.pop(0)
        idx = len(self.vals) - 1 - max(0, int(occ))
        if idx < 0:
            return float("nan")
        return self.vals[idx]


class _RefState:
    __slots__ = ("buf",)
    def __init__(self):
        self.buf: deque = deque()

    def step(self, x: float, offset: int) -> float:
        k = max(0, int(offset))
        self.buf.append(x)
        if len(self.buf) > k + 1:
            self.buf.popleft()
        if len(self.buf) <= k:
            return float("nan")
        return self.buf[0]


class _VWAPState:
    __slots__ = ("cum_v", "cum_tpv")
    def __init__(self):
        self.cum_v = 0.0
        self.cum_tpv = 0.0

    def step(self, h: float, l: float, c: float, v: float) -> float:
        tp = (h + l + c) / 3.0
        self.cum_v += v
        self.cum_tpv += tp * v
        return self.cum_tpv / self.cum_v if self.cum_v > 0 else tp


class _SARState:
    __slots__ = ("bull", "af", "ep", "sar", "inited", "prev_h", "prev_l")
    def __init__(self):
        self.inited = False
        self.bull = True
        self.af = 0.02
        self.ep = 0.0
        self.sar = 0.0
        self.prev_h = 0.0
        self.prev_l = 0.0

    def step(self, h: float, l: float, start: float = 0.02, inc: float = 0.02, maxv: float = 0.2) -> float:
        if not self.inited:
            self.inited = True
            self.bull = True
            self.af = start
            self.ep = h
            self.sar = l
            self.prev_h = h
            self.prev_l = l
            return self.sar
        next_sar = self.sar + self.af * (self.ep - self.sar)
        if self.bull:
            next_sar = min(next_sar, self.prev_l, l)
            if l < next_sar:
                self.bull = False
                self.sar = self.ep
                self.ep = l
                self.af = start
            else:
                self.sar = next_sar
                if h > self.ep:
                    self.ep = h
                    self.af = min(maxv, self.af + inc)
        else:
            next_sar = max(next_sar, self.prev_h, h)
            if h > next_sar:
                self.bull = True
                self.sar = self.ep
                self.ep = h
                self.af = start
            else:
                self.sar = next_sar
                if l < self.ep:
                    self.ep = l
                    self.af = min(maxv, self.af + inc)
        self.prev_h = h
        self.prev_l = l
        return self.sar


# ===========================================================================
# 5. Runtime Container for AIScript Execution (Plots, Shapes, Texts, Orders)
# ===========================================================================
class AIScriptRuntime:
    """Holds market arrays, plot collectors, alert log, and AICoin order state."""

    def __init__(
        self,
        data: Dict[str, Any],
        param_overrides: Optional[Dict[str, Any]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ):
        self.t: np.ndarray = data["timestamps"]
        self.o: np.ndarray = data["open"]
        self.h: np.ndarray = data["high"]
        self.l: np.ndarray = data["low"]
        self.c: np.ndarray = data["close"]
        self.v: np.ndarray = data["volume"]
        self.n: int = len(self.c)
        self.param_overrides: Dict[str, Any] = param_overrides or {}
        self.cancel_check: Optional[Callable[[], bool]] = cancel_check
        self.progress_cb: Optional[Callable[[int, int], None]] = progress_cb

        # Script-level indicator() settings
        self.default_overlay: bool = True
        self.precision: Optional[int] = None

        # Current bar pointer (updated by compiled loop)
        self.i: int = 0

        # Plots & shapes & texts & hlines & fills (indexed by callsite ID)
        self.plot_defs: Dict[int, Dict[str, Any]] = {}
        self.fill_defs: Dict[int, Dict[str, Any]] = {}
        self.hline_defs: Dict[int, Dict[str, Any]] = {}
        self.shapes: List[Dict[str, Any]] = []
        self.texts: List[Dict[str, Any]] = []
        self.alerts: List[Dict[str, Any]] = []

        # AICoin position state machine (net weight in [-1.0, 1.0])
        self.cur_long: float = 0.0
        self.cur_short: float = 0.0
        self.weights: np.ndarray = np.zeros(self.n, dtype=np.float64)
        self.reasons: Dict[int, str] = {}
        self.logs: List[str] = []

    def indicator(self, *args, **kwargs) -> None:
        if self.i == 0:
            if "overlay" in kwargs:
                self.default_overlay = bool(kwargs["overlay"])
            if "precision" in kwargs:
                try:
                    self.precision = int(kwargs["precision"])
                except Exception:
                    pass

    def record_plot(self, cid: int, val: Any, kwargs: Dict[str, Any], kind: str = "line") -> int:
        if cid not in self.plot_defs:
            title = str(kwargs.get("title") or kwargs.get("name") or f"Plot {len(self.plot_defs) + 1}")
            display = kwargs.get("display", True)
            if isinstance(display, str):
                display = display.lower() != "false"
            color = str(kwargs.get("color") or ("#26a69a" if kind == "histogram" else "#2962ff"))
            neg_color = kwargs.get("negColor") or kwargs.get("neg_color") or "rgba(239, 83, 80, 0.78)"
            lw = float(kwargs.get("lineWidth") or kwargs.get("linewidth") or kwargs.get("width") or 1.5)
            dash = kwargs.get("lineDash") or kwargs.get("linedash")
            style = "dashed" if dash else str(kwargs.get("style", "solid"))
            exclude_range = bool(kwargs.get("excludeRange") or kwargs.get("exclude_range") or False)
            explicit_pane = kwargs.get("pane")
            overlay = kwargs.get("overlay")
            if explicit_pane:
                pane = str(explicit_pane)
            elif kind == "histogram":
                pane = str(kwargs.get("paneName") or "副图")
            elif overlay is not None:
                pane = "main" if overlay else "副图"
            else:
                pane = "main" if self.default_overlay else "副图"

            self.plot_defs[cid] = {
                "cid": cid,
                "kind": kind,
                "name": title,
                "pane": pane,
                "color": color,
                "neg_color": neg_color,
                "width": lw,
                "style": style,
                "visible": bool(display),
                "exclude_range": exclude_range,
                "explicit_pane": bool(explicit_pane) or (overlay is not None),
                "values": np.full(self.n, np.nan, dtype=np.float64),
            }
        try:
            fv = float(val)
        except (TypeError, ValueError):
            fv = float("nan")
        self.plot_defs[cid]["values"][self.i] = fv
        return cid

    def record_fill(self, cid: int, p1: Any, p2: Any, kwargs: Dict[str, Any]) -> None:
        if cid not in self.fill_defs and isinstance(p1, int) and isinstance(p2, int):
            self.fill_defs[cid] = {
                "p1": p1,
                "p2": p2,
                "color": str(kwargs.get("color") or "rgba(41, 98, 255, 0.12)"),
                "title": str(kwargs.get("title") or f"Fill {len(self.fill_defs) + 1}"),
            }

    def record_hline(self, cid: int, price: Any, kwargs: Dict[str, Any]) -> None:
        if cid not in self.hline_defs:
            try:
                val = float(price)
            except (TypeError, ValueError):
                return
            pane = str(kwargs.get("pane") or ("main" if self.default_overlay else "副图"))
            self.hline_defs[cid] = {
                "value": val,
                "color": str(kwargs.get("color") or "rgba(148, 163, 184, 0.55)"),
                "style": str(kwargs.get("linestyle") or kwargs.get("style") or "dashed"),
                "label": str(kwargs.get("title") or kwargs.get("label") or f"{val:g}"),
                "pane": pane,
            }

    def record_shape(self, cond: Any, kwargs: Dict[str, Any]) -> None:
        if not cond or kwargs.get("display") is False:
            return
        ref_val = kwargs.get("refSeries")
        if ref_val is None or (isinstance(ref_val, float) and math.isnan(ref_val)):
            placement = str(kwargs.get("placement") or "bottom")
            ref_val = float(self.l[self.i] if placement == "bottom" else self.h[self.i])
        self.shapes.append(
            {
                "idx": self.i,
                "ts": int(self.t[self.i]),
                "price": float(ref_val),
                "shape": str(kwargs.get("shape") or "arrowUp"),
                "color": str(kwargs.get("color") or "#00E676"),
                "placement": str(kwargs.get("placement") or "bottom"),
                "fill": bool(kwargs.get("fill", True)),
                "title": str(kwargs.get("title") or ""),
            }
        )

    def record_text(self, cond: Any, kwargs: Dict[str, Any]) -> None:
        if not cond or kwargs.get("display") is False:
            return
        ref_val = kwargs.get("refSeries")
        placement = str(kwargs.get("placement") or "bottom")
        if ref_val is None or (isinstance(ref_val, float) and math.isnan(ref_val)):
            ref_val = float(self.l[self.i] if placement == "bottom" else self.h[self.i])
        self.texts.append(
            {
                "idx": self.i,
                "ts": int(self.t[self.i]),
                "price": float(ref_val),
                "text": str(kwargs.get("text") or kwargs.get("title") or ""),
                "bgColor": str(kwargs.get("bgColor") or "#2563eb"),
                "color": str(kwargs.get("color") or "#ffffff"),
                "fontSize": int(kwargs.get("fontSize") or 11),
                "placement": placement,
                "title": str(kwargs.get("title") or ""),
            }
        )

    def record_alert(self, cond: Any, kwargs: Dict[str, Any]) -> None:
        if not cond:
            return
        self.alerts.append(
            {
                "idx": self.i,
                "ts": int(self.t[self.i]),
                "price": round(float(self.c[self.i]), 4),
                "title": str(kwargs.get("title") or "自定义预警"),
                "direction": str(kwargs.get("direction") or "alert"),
            }
        )

    # --- AICoin Trading / Order Execution Semantics ---
    def _record_reason(self, label: str) -> None:
        if label:
            prev = self.reasons.get(self.i)
            self.reasons[self.i] = f"{prev} + {label}" if prev else label

    def order_exit_long_percent(self, cond: Any, percent: float = 100.0, oid: str = "") -> None:
        if not cond or self.cur_long <= 1e-6:
            return
        pct = max(0.0, min(100.0, float(percent)))
        if pct >= 99.5:
            self.cur_long = 0.0
        else:
            self.cur_long = max(0.0, self.cur_long * (1.0 - pct / 100.0))
        self._record_reason(oid or f"平多{pct:g}%")

    def order_exit_short_percent(self, cond: Any, percent: float = 100.0, oid: str = "") -> None:
        if not cond or self.cur_short <= 1e-6:
            return
        pct = max(0.0, min(100.0, float(percent)))
        if pct >= 99.5:
            self.cur_short = 0.0
        else:
            self.cur_short = max(0.0, self.cur_short * (1.0 - pct / 100.0))
        self._record_reason(oid or f"平空{pct:g}%")

    def order_enter_long_percent(self, cond: Any, percent: float = 100.0, oid: str = "") -> None:
        if not cond:
            return
        pct = max(0.0, min(100.0, float(percent)))
        # If short is still open without explicit exit, auto-flatten short first (single net position mode)
        if self.cur_short > 1e-6:
            self.cur_short = 0.0
        avail = max(0.0, 1.0 - self.cur_long)
        if avail > 1e-6:
            self.cur_long = min(1.0, self.cur_long + avail * (pct / 100.0))
            if self.cur_long > 0.985:
                self.cur_long = 1.0
            self._record_reason(oid or f"开多{pct:g}%")

    def order_enter_short_percent(self, cond: Any, percent: float = 100.0, oid: str = "") -> None:
        if not cond:
            return
        pct = max(0.0, min(100.0, float(percent)))
        if self.cur_long > 1e-6:
            self.cur_long = 0.0
        avail = max(0.0, 1.0 - self.cur_short)
        if avail > 1e-6:
            self.cur_short = min(1.0, self.cur_short + avail * (pct / 100.0))
            if self.cur_short > 0.985:
                self.cur_short = 1.0
            self._record_reason(oid or f"开空{pct:g}%")

    def order_enter_long(self, cond: Any, amount: float = 1.0, oid: str = "") -> None:
        if not cond:
            return
        self.cur_short = 0.0
        self.cur_long = min(1.0, max(0.0, float(amount) if float(amount) <= 1.0 else 1.0))
        self._record_reason(oid or "开多")

    def order_exit_long(self, cond: Any, amount: float = 1.0, oid: str = "") -> None:
        if not cond or self.cur_long <= 1e-6:
            return
        a = float(amount)
        self.cur_long = 0.0 if a >= self.cur_long or a >= 1.0 else max(0.0, self.cur_long - a)
        self._record_reason(oid or "平多")

    def order_enter_short(self, cond: Any, amount: float = 1.0, oid: str = "") -> None:
        if not cond:
            return
        self.cur_long = 0.0
        self.cur_short = min(1.0, max(0.0, float(amount) if float(amount) <= 1.0 else 1.0))
        self._record_reason(oid or "开空")

    def order_exit_short(self, cond: Any, amount: float = 1.0, oid: str = "") -> None:
        if not cond or self.cur_short <= 1e-6:
            return
        a = float(amount)
        self.cur_short = 0.0 if a >= self.cur_short or a >= 1.0 else max(0.0, self.cur_short - a)
        self._record_reason(oid or "平空")

    def finalize_plots(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Auto-route oscillator plots (like MACD/RSI/KDJ) to sub-panes if scale diverges wildly from price."""
        med_price = float(np.median(self.c)) if self.n > 0 else 1.0
        series_list: List[Dict[str, Any]] = []

        for cid in sorted(self.plot_defs.keys()):
            pd = self.plot_defs[cid]
            vals = pd["values"]
            # Auto-detect sub-pane oscillators (e.g., MACD, RSI, KDJ, ATR%) when pane wasn't explicitly locked
            if pd["pane"] == "main" and not pd["explicit_pane"]:
                finite = vals[np.isfinite(vals)]
                if len(finite) > 0 and med_price > 50:
                    max_abs = float(np.max(np.abs(finite)))
                    if max_abs < med_price * 0.15:
                        title_u = pd["name"].upper()
                        if any(k in title_u for k in ("DIF", "DEA", "MACD")):
                            pd["pane"] = "MACD"
                        elif "RSI" in title_u:
                            pd["pane"] = "RSI"
                        elif any(k in title_u for k in ("KDJ", "K线", "J线")) or title_u in ("K", "D", "J"):
                            pd["pane"] = "KDJ"
                        elif "ATR" in title_u:
                            pd["pane"] = "ATR"
                        else:
                            pd["pane"] = "副图"
            series_list.append(pd)

        # Resolve fill(p1, p2) bands
        bands_list: List[Dict[str, Any]] = []
        for cid in sorted(self.fill_defs.keys()):
            fd = self.fill_defs[cid]
            p1 = self.plot_defs.get(fd["p1"])
            p2 = self.plot_defs.get(fd["p2"])
            if p1 and p2:
                bands_list.append(
                    {
                        "name": fd["title"],
                        "pane": p1["pane"],
                        "fill_color": fd["color"],
                        "visible": True,
                        "upper": p1["values"],
                        "lower": p2["values"],
                    }
                )

        # Auto-align hlines with oscillator pane if there is a single sub-pane and hline value looks like oscillator
        sub_panes = []
        for s in series_list:
            if s["pane"] != "main" and s["pane"] not in sub_panes:
                sub_panes.append(s["pane"])
        hlines_list: List[Dict[str, Any]] = []
        for cid in sorted(self.hline_defs.keys()):
            hl = dict(self.hline_defs[cid])
            if hl["pane"] == "main" and sub_panes and med_price > 50 and abs(hl["value"]) < med_price * 0.15:
                hl["pane"] = sub_panes[-1]
            hlines_list.append(hl)

        return series_list, bands_list, hlines_list


# ===========================================================================
# 6. AST -> Fast Python Bytecode Transpiler
# ===========================================================================
BUILTIN_SERIES = {"open", "high", "low", "close", "volume", "time", "bar_index", "hl2", "hlc3", "ohlc4"}

STATEFUL_FUNCS = {
    "ema", "ma", "sma", "wma", "rma", "smma", "atr", "rsi", "macd", "boll", "kdj",
    "highest", "hhv", "lowest", "llv", "std", "stdev", "sum", "ref",
    "crossup", "crossover", "crossdown", "crossunder", "cross",
    "barssince", "valuewhen", "change", "roc", "vwap", "sar",
}


class _Transpiler:
    """Compiles AIScript v2 AST into a tight Python function operating on local arrays."""

    def __init__(
        self,
        program: Program,
        param_overrides: Dict[str, Any],
        dep_ctx: Optional[Dict[str, Any]] = None,
    ):
        self.program = program
        self.param_overrides = param_overrides
        self.dep_ctx = dep_ctx
        self.var_decls: Set[str] = set()
        self.indexed_vars: Set[str] = set()
        self.all_assigned: Set[str] = set()
        self.state_inits: List[str] = []
        self.next_cid = 0
        self.lines: List[str] = []

    def _new_cid(self) -> int:
        c = self.next_cid
        self.next_cid += 1
        return c

    def _scan(self, stmts: List[Any]) -> None:
        for st in stmts:
            if isinstance(st, VarDecl):
                self.var_decls.add(st.name)
                self.all_assigned.add(st.name)
                self._scan_expr(st.expr)
            elif isinstance(st, Assign):
                self.all_assigned.add(st.name)
                self._scan_expr(st.expr)
            elif isinstance(st, Reassign):
                self.all_assigned.add(st.name)
                self._scan_expr(st.expr)
            elif isinstance(st, DestructAssign):
                for nm in st.names:
                    self.all_assigned.add(nm)
                self._scan_expr(st.expr)
            elif isinstance(st, IfStmt):
                for cond, body in st.branches:
                    self._scan_expr(cond)
                    self._scan(body)
                self._scan(st.else_body)
            elif isinstance(st, ExprStmt):
                self._scan_expr(st.expr)

    def _scan_expr(self, expr: Any) -> None:
        if isinstance(expr, IndexExpr):
            if isinstance(expr.target, Ident) and expr.target.name not in BUILTIN_SERIES:
                self.indexed_vars.add(expr.target.name)
            self._scan_expr(expr.target)
            self._scan_expr(expr.offset)
        elif isinstance(expr, BinaryOp):
            self._scan_expr(expr.left)
            self._scan_expr(expr.right)
        elif isinstance(expr, UnaryOp):
            self._scan_expr(expr.operand)
        elif isinstance(expr, TernaryOp):
            self._scan_expr(expr.cond)
            self._scan_expr(expr.if_true)
            self._scan_expr(expr.if_false)
        elif isinstance(expr, CallExpr):
            for a in expr.args:
                self._scan_expr(a)
            for _, v in expr.kwargs:
                self._scan_expr(v)
        elif isinstance(expr, ListExpr):
            for it in expr.items:
                self._scan_expr(it)

    def _safe_name(self, name: str) -> str:
        # Prefix user identifiers so they never clash with Python keywords or runtime helpers
        return f"u_{name}"

    def compile_to_python(self) -> str:
        self._scan(self.program.body)

        body_lines: List[str] = []
        init_var_lines: List[str] = []

        # Emit top-level statements; VarDecl initializes ONCE before the loop!
        for st in self.program.body:
            if isinstance(st, VarDecl):
                # Evaluate initial expression on bar 0 context or static default
                init_var_lines.append(f"    {self._safe_name(st.name)} = {self._emit_expr(st.expr, in_init=True)}")
                if st.name in self.indexed_vars:
                    init_var_lines.append(f"    _hist_{st.name} = _np.full(_n, _nan, dtype=_np.float64)")
            else:
                self._emit_stmt(st, body_lines, indent="        ", top_level=True)

        # Allocate history buffers for any non-var indexed variables
        for vname in sorted(self.indexed_vars - self.var_decls):
            init_var_lines.append(f"    _hist_{vname} = _np.full(_n, _nan, dtype=_np.float64)")

        # Initialize all non-var assigned variables to nan so forward-branch refs never raise UnboundLocalError
        for vname in sorted(self.all_assigned - self.var_decls):
            init_var_lines.append(f"    {self._safe_name(vname)} = _nan")

        # Record history buffers at end of each bar for indexed variables
        hist_save_lines = [
            f"        _hist_{vname}[_i] = {self._safe_name(vname)}"
            for vname in sorted(self.indexed_vars)
        ]

        code_parts = [
            "def _aiscript_exec(_rt, _np, _math, _S):",
            "    _o, _h, _l, _c, _v, _t = _rt.o, _rt.h, _rt.l, _rt.c, _rt.v, _rt.t",
            "    _n = _rt.n",
            "    _nan = float('nan')",
            "    _isnan = _math.isnan",
            "    _abs = abs",
            "    _max = max",
            "    _min = min",
            "    _sqrt = _math.sqrt",
            "    _pow = pow",
            "    _log = _math.log",
            "    _log10 = _math.log10",
            "    _exp = _math.exp",
            "    _round = round",
            "    _floor = _math.floor",
            "    _ceil = _math.ceil",
            "    _weights = _rt.weights",
            "    _cc = _rt.cancel_check",
            "    _pc = _rt.progress_cb",
            "    _Cancelled = _S['Cancelled']",
            "    if _n == 0: return",
            "    _i = 0",
            "    _b_open = float(_o[0]); _b_high = float(_h[0]); _b_low = float(_l[0]); _b_close = float(_c[0]); _b_volume = float(_v[0]); _b_time = float(_t[0])",
        ]
        code_parts.extend(self.state_inits)
        code_parts.extend(init_var_lines)
        code_parts.extend(
            [
                "    for _i in range(_n):",
                "        if _cc is not None and (_i & 2047) == 0 and _cc(): raise _Cancelled()",
                "        if _pc is not None and (_i & 4095) == 0: _pc(_i, _n)",
                "        _rt.i = _i",
                "        _b_open = float(_o[_i])",
                "        _b_high = float(_h[_i])",
                "        _b_low = float(_l[_i])",
                "        _b_close = float(_c[_i])",
                "        _b_volume = float(_v[_i])",
                "        _b_time = float(_t[_i])",
            ]
        )
        code_parts.extend(body_lines)
        code_parts.extend(hist_save_lines)
        code_parts.append("        _weights[_i] = _rt.cur_long - _rt.cur_short")

        return "\n".join(code_parts)

    def _emit_stmt(self, st: Any, out: List[str], indent: str, top_level: bool = False) -> None:
        if isinstance(st, VarDecl):
            # Inside an if-block: treat as assignment
            out.append(f"{indent}{self._safe_name(st.name)} = {self._emit_expr(st.expr)}")
        elif isinstance(st, Assign):
            if top_level and st.name in self.param_overrides:
                ov = self.param_overrides[st.name]
                out.append(f"{indent}{self._safe_name(st.name)} = {repr(ov)}")
            else:
                out.append(f"{indent}{self._safe_name(st.name)} = {self._emit_expr(st.expr)}")
        elif isinstance(st, Reassign):
            out.append(f"{indent}{self._safe_name(st.name)} = {self._emit_expr(st.expr)}")
        elif isinstance(st, DestructAssign):
            targets = ", ".join(self._safe_name(nm) for nm in st.names)
            out.append(f"{indent}{targets} = {self._emit_expr(st.expr)}")
        elif isinstance(st, IfStmt):
            for idx, (cond, body) in enumerate(st.branches):
                kw = "if" if idx == 0 else "elif"
                out.append(f"{indent}{kw} ({self._emit_expr(cond)}):")
                if not body:
                    out.append(f"{indent}    pass")
                else:
                    for sub in body:
                        self._emit_stmt(sub, out, indent + "    ")
            if st.else_body:
                out.append(f"{indent}else:")
                for sub in st.else_body:
                    self._emit_stmt(sub, out, indent + "    ")
        elif isinstance(st, ExprStmt):
            out.append(f"{indent}{self._emit_expr(st.expr)}")

    def _emit_expr(self, expr: Any, in_init: bool = False) -> str:
        if isinstance(expr, Literal):
            if isinstance(expr.value, float) and math.isnan(expr.value):
                return "_nan"
            return repr(expr.value)

        if isinstance(expr, Ident):
            nm = expr.name
            if nm == "open":
                return "_b_open"
            if nm == "high":
                return "_b_high"
            if nm == "low":
                return "_b_low"
            if nm == "close":
                return "_b_close"
            if nm == "volume":
                return "_b_volume"
            if nm == "time":
                return "_b_time"
            if nm == "bar_index":
                return "_i"
            if nm == "hl2":
                return "((_b_high + _b_low) * 0.5)"
            if nm == "hlc3":
                return "((_b_high + _b_low + _b_close) / 3.0)"
            if nm == "ohlc4":
                return "((_b_open + _b_high + _b_low + _b_close) * 0.25)"
            return self._safe_name(nm)

        if isinstance(expr, ListExpr):
            return "[" + ", ".join(self._emit_expr(it, in_init) for it in expr.items) + "]"

        if isinstance(expr, UnaryOp):
            inner = self._emit_expr(expr.operand, in_init)
            if expr.op == "!":
                return f"(not ({inner}))"
            return f"({expr.op}({inner}))"

        if isinstance(expr, BinaryOp):
            l = self._emit_expr(expr.left, in_init)
            r = self._emit_expr(expr.right, in_init)
            if expr.op == "&&":
                return f"(({l}) and ({r}))"
            if expr.op == "||":
                return f"(({l}) or ({r}))"
            if expr.op == "/":
                return f"(_S['div'](({l}), ({r})))"
            return f"(({l}) {expr.op} ({r}))"

        if isinstance(expr, TernaryOp):
            c = self._emit_expr(expr.cond, in_init)
            t = self._emit_expr(expr.if_true, in_init)
            f = self._emit_expr(expr.if_false, in_init)
            return f"(({t}) if ({c}) else ({f}))"

        if isinstance(expr, IndexExpr):
            off = self._emit_expr(expr.offset, in_init)
            if isinstance(expr.target, Ident):
                nm = expr.target.name
                arr_map = {"open": "_o", "high": "_h", "low": "_l", "close": "_c", "volume": "_v", "time": "_t"}
                if nm in arr_map:
                    arr = arr_map[nm]
                    return f"(float({arr}[_i - int({off})]) if _i >= int({off}) else _nan)"
                if nm in self.indexed_vars:
                    return f"(float(_hist_{nm}[_i - int({off})]) if (_i >= int({off}) and int({off}) > 0) else ({self._safe_name(nm)} if int({off}) == 0 else _nan))"
            # Fallback generic ref
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['Ref']()")
            return f"_st_{cid}.step({self._emit_expr(expr.target, in_init)}, int({off}))"

        if isinstance(expr, CallExpr):
            return self._emit_call(expr, in_init)

        raise AIScriptError(f"不支持的表达式节点: {type(expr).__name__}")

    def _emit_kwargs_dict(self, kwargs: List[Tuple[str, Any]], in_init: bool = False) -> str:
        if not kwargs:
            return "{}"
        pairs = [f"{repr(k)}: {self._emit_expr(v, in_init)}" for k, v in kwargs]
        return "{" + ", ".join(pairs) + "}"

    def _emit_plot_kwargs_dict(
        self,
        kwargs: List[Tuple[str, Any]],
        target_expr: Any,
        in_init: bool = False,
    ) -> str:
        if not kwargs:
            return "{}"
        pairs = []
        for k, v in kwargs:
            if (
                self.dep_ctx is not None
                and k in ("title", "name", "label")
                and isinstance(v, Literal)
                and isinstance(v.value, str)
            ):
                resolved = _resolve_dynamic_title(v.value, target_expr, self.dep_ctx)
                pairs.append(f"{repr(k)}: {repr(resolved)}")
            else:
                pairs.append(f"{repr(k)}: {self._emit_expr(v, in_init)}")
        return "{" + ", ".join(pairs) + "}"

    def _emit_call(self, call: CallExpr, in_init: bool = False) -> str:
        fn = call.func
        fn_low = fn.lower()
        args = [self._emit_expr(a, in_init) for a in call.args]
        kw_map = {k: self._emit_expr(v, in_init) for k, v in call.kwargs}

        # --- Math & Utility Functions ---
        if fn_low == "abs":
            return f"_abs({args[0]})"
        if fn_low == "max":
            return f"_max({', '.join(args)})"
        if fn_low == "min":
            return f"_min({', '.join(args)})"
        if fn_low == "sqrt":
            return f"_sqrt(max(0.0, {args[0]}))"
        if fn_low == "pow":
            return f"_pow({args[0]}, {args[1]})"
        if fn_low == "log":
            return f"_log({args[0]})"
        if fn_low == "log10":
            return f"_log10({args[0]})"
        if fn_low == "exp":
            return f"_exp({args[0]})"
        if fn_low == "round":
            return f"_round({', '.join(args)})"
        if fn_low == "floor":
            return f"_floor({args[0]})"
        if fn_low == "ceil":
            return f"_ceil({args[0]})"
        if fn_low == "sign":
            return f"(1.0 if ({args[0]}) > 0 else (-1.0 if ({args[0]}) < 0 else 0.0))"
        if fn_low == "nz":
            repl = args[1] if len(args) > 1 else "0.0"
            return f"({repl} if _isnan(float({args[0]})) else {args[0]})"
        if fn_low in ("na", "isnan"):
            return f"_isnan(float({args[0]}))"
        if fn_low == "iff":
            return f"(({args[1]}) if ({args[0]}) else ({args[2]}))"
        if fn_low in ("tr", "truerange"):
            return "(_max(_b_high - _b_low, _abs(_b_high - float(_c[_i - 1])), _abs(float(_c[_i - 1]) - _b_low)) if _i > 0 else (_b_high - _b_low))"

        # --- Stateful Technical Indicator Functions (per-callsite O(1) state) ---
        if fn_low == "ema":
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['EMA']()")
            return f"_st_{cid}.step(float({args[0]}), int({args[1]}))"

        if fn_low in ("ma", "sma"):
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['Win']()")
            return f"_st_{cid}.sma(float({args[0]}), int({args[1]}))"

        if fn_low == "wma":
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['Win']()")
            return f"_st_{cid}.wma(float({args[0]}), int({args[1]}))"

        if fn_low in ("rma", "smma"):
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['RMA']()")
            return f"_st_{cid}.step(float({args[0]}), int({args[1]}))"

        if fn_low == "atr":
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['RMA']()")
            length_expr = args[0] if args else kw_map.get("length", "14")
            tr_expr = "(_max(_b_high - _b_low, _abs(_b_high - float(_c[_i - 1])), _abs(float(_c[_i - 1]) - _b_low)) if _i > 0 else (_b_high - _b_low))"
            return f"_st_{cid}.step({tr_expr}, int({length_expr}))"

        if fn_low == "rsi":
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['RSI']()")
            src = args[0] if len(args) >= 2 else "_b_close"
            ln = args[1] if len(args) >= 2 else (args[0] if args else "14")
            return f"_st_{cid}.step(float({src}), int({ln}))"

        if fn_low == "macd":
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['MACD']()")
            src = args[0] if len(args) >= 1 else "_b_close"
            n1 = args[1] if len(args) >= 2 else "12"
            n2 = args[2] if len(args) >= 3 else "26"
            m = args[3] if len(args) >= 4 else "9"
            ma1 = args[4] if len(args) >= 5 else "'EMA'"
            ma2 = args[5] if len(args) >= 6 else "'EMA'"
            return f"_st_{cid}.step(float({src}), int({n1}), int({n2}), int({m}), {ma1}, {ma2})"

        if fn_low == "boll":
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['BOLL']()")
            src = args[0] if len(args) >= 1 else "_b_close"
            ln = args[1] if len(args) >= 2 else "20"
            mult = args[2] if len(args) >= 3 else "2.0"
            return f"_st_{cid}.step(float({src}), int({ln}), float({mult}))"

        if fn_low == "kdj":
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['KDJ']()")
            n_e = args[0] if len(args) >= 1 else "9"
            m1_e = args[1] if len(args) >= 2 else "3"
            m2_e = args[2] if len(args) >= 3 else "3"
            return f"_st_{cid}.step(_b_high, _b_low, _b_close, int({n_e}), int({m1_e}), int({m2_e}))"

        if fn_low in ("highest", "hhv"):
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['Win']()")
            src = args[0] if len(args) >= 2 else "_b_high"
            ln = args[1] if len(args) >= 2 else args[0]
            return f"_st_{cid}.highest(float({src}), int({ln}))"

        if fn_low in ("lowest", "llv"):
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['Win']()")
            src = args[0] if len(args) >= 2 else "_b_low"
            ln = args[1] if len(args) >= 2 else args[0]
            return f"_st_{cid}.lowest(float({src}), int({ln}))"

        if fn_low in ("std", "stdev"):
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['Win']()")
            return f"_st_{cid}.std(float({args[0]}), int({args[1]}))"

        if fn_low == "sum":
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['Win']()")
            return f"_st_{cid}.sum(float({args[0]}), int({args[1]}))"

        if fn_low == "ref":
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['Ref']()")
            return f"_st_{cid}.step(float({args[0]}), int({args[1]}))"

        if fn_low == "change":
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['Ref']()")
            ln = args[1] if len(args) >= 2 else "1"
            return f"(float({args[0]}) - _st_{cid}.step(float({args[0]}), int({ln})))"

        if fn_low == "roc":
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['Ref']()")
            ln = args[1] if len(args) >= 2 else "1"
            return f"_S['roc'](float({args[0]}), _st_{cid}.step(float({args[0]}), int({ln})))"

        if fn_low == "vwap":
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['VWAP']()")
            return f"_st_{cid}.step(_b_high, _b_low, _b_close, _b_volume)"

        if fn_low == "sar":
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['SAR']()")
            s0 = args[0] if len(args) >= 1 else "0.02"
            inc = args[1] if len(args) >= 2 else "0.02"
            mv = args[2] if len(args) >= 3 else "0.2"
            return f"_st_{cid}.step(_b_high, _b_low, float({s0}), float({inc}), float({mv}))"

        if fn_low in ("crossup", "crossover"):
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['Cross']()")
            return f"_st_{cid}.up(float({args[0]}), float({args[1]}))"

        if fn_low in ("crossdown", "crossunder"):
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['Cross']()")
            return f"_st_{cid}.down(float({args[0]}), float({args[1]}))"

        if fn_low == "cross":
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['Cross']()")
            return f"_st_{cid}.either(float({args[0]}), float({args[1]}))"

        if fn_low == "barssince":
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['BarsSince']()")
            return f"_st_{cid}.step({args[0]})"

        if fn_low == "valuewhen":
            cid = self._new_cid()
            self.state_inits.append(f"    _st_{cid} = _S['ValueWhen']()")
            occ = args[2] if len(args) >= 3 else "0"
            return f"_st_{cid}.step({args[0]}, float({args[1]}), int({occ}))"

        # --- Plotting & Alert Functions (AICoin Official API) ---
        if fn_low == "indicator":
            kw = self._emit_kwargs_dict(call.kwargs, in_init)
            return f"_rt.indicator(**{kw})"

        if fn_low == "plot":
            cid = self._new_cid()
            val = args[0] if args else kw_map.get("series", "_nan")
            target_expr = call.args[0] if call.args else next((v for k, v in call.kwargs if k == "series"), None)
            kw = self._emit_plot_kwargs_dict(call.kwargs, target_expr, in_init)
            return f"_rt.record_plot({cid}, {val}, {kw}, 'line')"

        if fn_low == "plotcolumn":
            cid = self._new_cid()
            val = args[0] if args else kw_map.get("series", "_nan")
            target_expr = call.args[0] if call.args else next((v for k, v in call.kwargs if k == "series"), None)
            kw = self._emit_plot_kwargs_dict(call.kwargs, target_expr, in_init)
            return f"_rt.record_plot({cid}, {val}, {kw}, 'histogram')"

        if fn_low == "fill":
            cid = self._new_cid()
            p1 = args[0] if len(args) >= 1 else kw_map.get("plot1", "None")
            p2 = args[1] if len(args) >= 2 else kw_map.get("plot2", "None")
            kw = self._emit_kwargs_dict(call.kwargs, in_init)
            return f"_rt.record_fill({cid}, {p1}, {p2}, {kw})"

        if fn_low == "hline":
            cid = self._new_cid()
            px = args[0] if args else kw_map.get("price", "0.0")
            target_expr = call.args[0] if call.args else next((v for k, v in call.kwargs if k == "price"), None)
            kw = self._emit_plot_kwargs_dict(call.kwargs, target_expr, in_init)
            return f"_rt.record_hline({cid}, {px}, {kw})"

        if fn_low == "plotshape":
            cond = args[0] if args else kw_map.get("cond", "False")
            kw = self._emit_kwargs_dict(call.kwargs, in_init)
            return f"_rt.record_shape({cond}, {kw})"

        if fn_low == "plottext":
            cond = args[0] if args else kw_map.get("cond", "False")
            kw = self._emit_kwargs_dict(call.kwargs, in_init)
            return f"_rt.record_text({cond}, {kw})"

        if fn_low == "alertcondition":
            cond = args[0] if args else kw_map.get("condition", "False")
            kw = self._emit_kwargs_dict(call.kwargs, in_init)
            return f"_rt.record_alert({cond}, {kw})"

        # --- AICoin Trading / Automated Order Functions ---
        if fn_low == "enterlongpercent":
            cond = args[0] if args else kw_map.get("cond", "False")
            pct = kw_map.get("percent", args[3] if len(args) >= 4 else "100")
            oid = kw_map.get("id", args[1] if len(args) >= 2 else "''")
            return f"_rt.order_enter_long_percent({cond}, {pct}, {oid})"

        if fn_low == "exitlongpercent":
            cond = args[0] if args else kw_map.get("cond", "False")
            pct = kw_map.get("percent", args[3] if len(args) >= 4 else "100")
            oid = kw_map.get("id", args[1] if len(args) >= 2 else "''")
            return f"_rt.order_exit_long_percent({cond}, {pct}, {oid})"

        if fn_low == "entershortpercent":
            cond = args[0] if args else kw_map.get("cond", "False")
            pct = kw_map.get("percent", args[3] if len(args) >= 4 else "100")
            oid = kw_map.get("id", args[1] if len(args) >= 2 else "''")
            return f"_rt.order_enter_short_percent({cond}, {pct}, {oid})"

        if fn_low == "exitshortpercent":
            cond = args[0] if args else kw_map.get("cond", "False")
            pct = kw_map.get("percent", args[3] if len(args) >= 4 else "100")
            oid = kw_map.get("id", args[1] if len(args) >= 2 else "''")
            return f"_rt.order_exit_short_percent({cond}, {pct}, {oid})"

        if fn_low == "enterlong":
            cond = args[0] if args else kw_map.get("cond", "False")
            amt = kw_map.get("amount", args[2] if len(args) >= 3 else "1.0")
            oid = kw_map.get("id", "''")
            return f"_rt.order_enter_long({cond}, {amt}, {oid})"

        if fn_low == "exitlong":
            cond = args[0] if args else kw_map.get("cond", "False")
            amt = kw_map.get("amount", args[2] if len(args) >= 3 else "1.0")
            oid = kw_map.get("id", "''")
            return f"_rt.order_exit_long({cond}, {amt}, {oid})"

        if fn_low == "entershort":
            cond = args[0] if args else kw_map.get("cond", "False")
            amt = kw_map.get("amount", args[2] if len(args) >= 3 else "1.0")
            oid = kw_map.get("id", "''")
            return f"_rt.order_enter_short({cond}, {amt}, {oid})"

        if fn_low == "exitshort":
            cond = args[0] if args else kw_map.get("cond", "False")
            amt = kw_map.get("amount", args[2] if len(args) >= 3 else "1.0")
            oid = kw_map.get("id", "''")
            return f"_rt.order_exit_short({cond}, {amt}, {oid})"

        raise AIScriptError(f"第 {call.line} 行未知的 AICoin 内置函数: {fn}()", lineno=call.line)


def _safe_div(a: float, b: float) -> float:
    return a / b if b != 0.0 else float("nan")


def _safe_roc(cur: float, prev: float) -> float:
    if math.isnan(prev) or prev == 0.0:
        return float("nan")
    return (cur - prev) / prev * 100.0


_RUNTIME_FACTORIES = {
    "EMA": _EMAState,
    "RMA": _RMAState,
    "Win": _WindowState,
    "RSI": _RSIState,
    "MACD": _MACDState,
    "BOLL": _BOLLState,
    "KDJ": _KDJState,
    "Cross": _CrossState,
    "BarsSince": _BarsSinceState,
    "ValueWhen": _ValueWhenState,
    "Ref": _RefState,
    "VWAP": _VWAPState,
    "SAR": _SARState,
    "div": _safe_div,
    "roc": _safe_roc,
    "Cancelled": BacktestCancelled,
}


def run_aiscript(
    code: str,
    data: Dict[str, Any],
    param_overrides: Optional[Dict[str, Any]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> AIScriptRuntime:
    """Lex, parse, transpile to Python bytecode, and execute an AICoin AIScript v2 script."""
    if cancel_check is not None and cancel_check():
        raise BacktestCancelled()
    tokens = tokenize(code)
    program = Parser(tokens).parse()

    # Coerce parameter overrides to match declared parameter types
    schema = _extract_params_from_program(code, program)
    coerced: Dict[str, Any] = {}
    if param_overrides:
        schema_map = {p["key"]: p for p in schema}
        for k, v in param_overrides.items():
            meta = schema_map.get(k)
            if not meta:
                continue
            try:
                if meta["type"] == "int":
                    coerced[k] = int(float(v))
                elif meta["type"] == "float":
                    coerced[k] = float(v)
                elif meta["type"] == "bool":
                    coerced[k] = bool(v) if isinstance(v, bool) else str(v).lower() in ("true", "1", "yes")
            except Exception:
                pass

    dep_ctx = _build_param_dep_context(program, schema, coerced)
    transpiler = _Transpiler(program, coerced, dep_ctx=dep_ctx)
    py_src = transpiler.compile_to_python()

    ns: Dict[str, Any] = {}
    exec(compile(py_src, "<aiscript_v2>", "exec"), ns)
    rt = AIScriptRuntime(data, coerced, cancel_check=cancel_check, progress_cb=progress_cb)
    ns["_aiscript_exec"](rt, np, math, _RUNTIME_FACTORIES)
    return rt
