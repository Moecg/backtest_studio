"""
TradingView Pine Script v5/v6 Compiler, Standard Library & Fast Execution Runtime
Reference: https://cn.tradingview.com/pine-script-reference/v5/

Supports:
  - Syntax: //@version=5 (and v4/v6 compatible), indentation blocks, line continuations,
    // and /* */ comments, var / varip, optional type annotations (int/float/bool/string/color),
    =, :=, +=, -=, *=, /=, %=, [a, b, c] = func(...), if / else if / else (statements & expressions),
    switch, for ... to ... [by ...], while, ternary (cond ? a : b), and / or / not,
    close[1] history indexing, named arguments, user-defined functions (f(x) => ...).
  - Built-ins: open, high, low, close, volume, time, bar_index, hl2, hlc3, ohlc4, hlcc4, na,
    nz, fixnan, barstate.*, syminfo.*, timeframe.*, year/month/dayofmonth/dayofweek/hour/minute/timestamp.
  - Namespaces: input.*, ta.*, math.*, color.*, strategy.*, request.security (same-symbol HTF),
    str.*, array.*, plot.*, hline.*, shape.*, location.*, size.*, display.*, format.*, xloc.*, yloc.*.
  - Plotting & Alerts: indicator, strategy, plot, hline, fill, plotshape, plotchar, bgcolor,
    barcolor, alertcondition, alert.
  - Strategy Orders: strategy.entry, strategy.order, strategy.close, strategy.close_all,
    strategy.exit (stop/limit/profit/loss/trail_price/trail_points/trail_offset),
    strategy.cancel / strategy.cancel_all, plus live strategy.position_size & strategy.position_avg_price.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from aiscript_compiler import (
    AIScriptError,
    BacktestCancelled,
    _BarsSinceState,
    _BOLLState,
    _CrossState,
    _EMAState,
    _KDJState,
    _MACDState,
    _RefState,
    _RMAState,
    _RSIState,
    _SARState,
    _ValueWhenState,
    _VWAPState,
    _WindowState,
)


class PineScriptError(AIScriptError):
    """Raised on Pine Script v5 lexing, parsing, compilation, or runtime errors."""
    pass


# ===========================================================================
# 0. Script Language Detection
# ===========================================================================
def detect_script_type(code: str, filename: Optional[str] = None) -> str:
    """Detect whether a script is 'pinescript' or 'aiscript' from filename or source content."""
    if filename:
        low = filename.lower()
        if low.endswith(".pinescript") or low.endswith(".pine"):
            return "pinescript"
        if low.endswith(".aiscript") or low.endswith(".aicoin"):
            return "aiscript"

    head = "\n".join(code.splitlines()[:60])
    # Explicit version pragma
    m_ver = re.search(r"//\s*@version\s*=\s*(\d+)", head)
    if m_ver:
        ver = int(m_ver.group(1))
        if ver >= 4:
            return "pinescript"
        if ver == 2:
            # Verify it isn't Pine v2 vs AICoin v2
            if re.search(r"\b(ta\.|strategy\.entry|input\.(int|float|bool)|strategy\s*\()", code):
                return "pinescript"
            return "aiscript"

    # Strong Pine Script v5 signatures
    pine_hits = 0
    for pat in (
        r"\bstrategy\s*\(",
        r"\bstrategy\.(entry|exit|close|close_all|order|position_size|long|short)\b",
        r"\bta\.(ema|sma|rma|atr|rsi|macd|bb|kc|supertrend|crossover|crossunder|highest|lowest|dmi)\b",
        r"\binput\.(int|float|bool|string|source)\s*\(",
        r"\bcolor\.(new|rgb|green|red|blue|orange|yellow|purple|aqua|teal|gray|white|black)\b",
        r"\brequest\.security\s*\(",
        r"\bplotshape\s*\(",
    ):
        if re.search(pat, code):
            pine_hits += 1

    # Strong AICoin AIScript v2 signatures
    ai_hits = 0
    for pat in (
        r"\b(enterLongPercent|exitLongPercent|enterShortPercent|exitShortPercent)\s*\(",
        r"\b(enterLong|exitLong|enterShort|exitShort)\s*\(",
        r"\b(plotShape|plotText|plotColumn)\s*\(",
    ):
        if re.search(pat, code):
            ai_hits += 1

    if pine_hits > ai_hits:
        return "pinescript"
    return "aiscript"


# ===========================================================================
# 1. Color & Constant Helpers (TradingView Pine v5 Palette)
# ===========================================================================
PINE_COLORS: Dict[str, str] = {
    "aqua": "#00BCD4",
    "black": "#363A45",
    "blue": "#2962FF",
    "fuchsia": "#E040FB",
    "gray": "#787B86",
    "grey": "#787B86",
    "green": "#4CAF50",
    "lime": "#00E676",
    "maroon": "#880E4F",
    "navy": "#311B92",
    "olive": "#808000",
    "orange": "#FF9800",
    "purple": "#9C27B0",
    "red": "#FF5252",
    "silver": "#B2B5BE",
    "teal": "#00897B",
    "white": "#FFFFFF",
    "yellow": "#FFEB3B",
}


def _hex_to_rgba(color_str: Any, transp: Optional[float] = None) -> str:
    """Convert hex color (#RRGGBB or #RRGGBBAA) or named color + Pine transp (0..100) to CSS color."""
    if color_str is None or (isinstance(color_str, float) and math.isnan(color_str)):
        return "rgba(41, 98, 255, 0.0)"
    s = str(color_str).strip()
    if s.lower() in PINE_COLORS:
        s = PINE_COLORS[s.lower()]
    if s.startswith("#"):
        hx = s[1:]
        if len(hx) == 6:
            r, g, b = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
            a = 1.0 if transp is None else max(0.0, min(1.0, (100.0 - float(transp)) / 100.0))
            return f"rgba({r}, {g}, {b}, {a:.3f})" if a < 0.999 else f"#{hx}"
        if len(hx) == 8:
            r, g, b, aa = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16), int(hx[6:8], 16) / 255.0
            a = aa if transp is None else max(0.0, min(1.0, (100.0 - float(transp)) / 100.0))
            return f"rgba({r}, {g}, {b}, {a:.3f})"
    if transp is not None and s.startswith("rgba("):
        parts = s[5:-1].split(",")
        if len(parts) >= 3:
            a = max(0.0, min(1.0, (100.0 - float(transp)) / 100.0))
            return f"rgba({parts[0].strip()}, {parts[1].strip()}, {parts[2].strip()}, {a:.3f})"
    return s


def _pine_color_new(base: Any, transp: Any = 0) -> str:
    try:
        t = float(transp) if transp is not None and not (isinstance(transp, float) and math.isnan(transp)) else 0.0
    except Exception:
        t = 0.0
    return _hex_to_rgba(base, t)


def _pine_color_rgb(r: Any, g: Any, b: Any, transp: Any = 0) -> str:
    ri = max(0, min(255, int(float(r))))
    gi = max(0, min(255, int(float(g))))
    bi = max(0, min(255, int(float(b))))
    a = max(0.0, min(1.0, (100.0 - float(transp)) / 100.0))
    return f"rgba({ri}, {gi}, {bi}, {a:.3f})"


def _parse_rgba_tuple(c: Any) -> Tuple[int, int, int, float]:
    s = _hex_to_rgba(c)
    if s.startswith("#") and len(s) == 7:
        return int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16), 1.0
    if s.startswith("rgba(") and s.endswith(")"):
        parts = [p.strip() for p in s[5:-1].split(",")]
        if len(parts) >= 4:
            return int(float(parts[0])), int(float(parts[1])), int(float(parts[2])), float(parts[3])
    return 41, 98, 255, 1.0


def _pine_color_from_gradient(val: Any, b_val: Any, t_val: Any, b_col: Any, t_col: Any) -> str:
    if _pine_is_na(val) or _pine_is_na(b_val) or _pine_is_na(t_val):
        return _hex_to_rgba(b_col)
    bv, tv = float(b_val), float(t_val)
    ratio = 0.5 if tv == bv else max(0.0, min(1.0, (float(val) - bv) / (tv - bv)))
    r1, g1, b1, a1 = _parse_rgba_tuple(b_col)
    r2, g2, b2, a2 = _parse_rgba_tuple(t_col)
    r = int(round(r1 + (r2 - r1) * ratio))
    g = int(round(g1 + (g2 - g1) * ratio))
    b = int(round(b1 + (b2 - b1) * ratio))
    a = a1 + (a2 - a1) * ratio
    return f"rgba({r}, {g}, {b}, {a:.3f})"


# ===========================================================================
# 2. Indentation-Aware Lexer (Pine Script v5)
# ===========================================================================
@dataclass
class PToken:
    kind: str
    value: Any
    line: int
    col: int


PINE_KEYWORDS = {
    "var", "varip", "if", "else", "for", "to", "by", "while", "switch",
    "and", "or", "not", "true", "false", "na", "in", "break", "continue",
    "const", "simple", "series", "export", "import", "method", "type",
}

PINE_TYPE_KEYWORDS = {"int", "float", "bool", "string", "color"}

_TWO_CHAR_OPS = {
    ":=": "REASSIGN",
    "+=": "PLUSEQ",
    "-=": "MINUSEQ",
    "*=": "STAREQ",
    "/=": "SLASHEQ",
    "%=": "MODEQ",
    "=>": "ARROW",
    "==": "EQ",
    "!=": "NEQ",
    "<=": "LE",
    ">=": "GE",
}

_ONE_CHAR_OPS = {
    "+": "PLUS",
    "-": "MINUS",
    "*": "STAR",
    "/": "SLASH",
    "%": "MOD",
    "<": "LT",
    ">": "GT",
    "=": "ASSIGN",
    "?": "QMARK",
    ":": "COLON",
    ",": "COMMA",
    ";": "SEMI",
    ".": "DOT",
    "(": "LPAREN",
    ")": "RPAREN",
    "[": "LBRACKET",
    "]": "RBRACKET",
}

_CONT_END_KINDS = {
    "PLUS", "MINUS", "STAR", "SLASH", "MOD", "AND", "OR", "QMARK", "COLON",
    "COMMA", "ASSIGN", "REASSIGN", "PLUSEQ", "MINUSEQ", "STAREQ", "SLASHEQ",
    "MODEQ", "EQ", "NEQ", "LT", "LE", "GT", "GE", "DOT",
}

_CONT_START_KINDS = {
    "AND", "OR", "QMARK", "COLON", "PLUS", "MINUS", "STAR", "SLASH", "MOD",
    "EQ", "NEQ", "LT", "LE", "GT", "GE", "DOT",
}


def _strip_block_comments(code: str) -> str:
    """Replace /* ... */ comments with equivalent newlines so line numbers remain exact."""
    def _repl(m: re.Match) -> str:
        return "\n" * m.group(0).count("\n")
    return re.sub(r"/\*[\s\S]*?\*/", _repl, code)


def tokenize_pine(code: str) -> List[PToken]:
    """Tokenize Pine Script v5 with Python-like INDENT/DEDENT and smart line continuations."""
    code = _strip_block_comments(code.replace("\r\n", "\n").replace("\r", "\n"))
    lines = code.split("\n")

    # First pass: lex tokens per physical line (ignoring pure comment/blank lines)
    line_records: List[Tuple[int, int, List[PToken]]] = []
    bracket_depth = 0

    for lineno, raw_line in enumerate(lines, start=1):
        # Compute leading indentation (tab = 4 spaces per Pine Script v5 spec)
        col_indent = 0
        pos = 0
        n = len(raw_line)
        while pos < n and raw_line[pos] in (" ", "\t"):
            col_indent += 4 if raw_line[pos] == "\t" else 1
            pos += 1

        if pos >= n or (pos + 1 < n and raw_line[pos : pos + 2] == "//"):
            continue

        ltoks: List[PToken] = []
        while pos < n:
            ch = raw_line[pos]
            if ch in (" ", "\t"):
                pos += 1
                continue
            if ch == "/" and pos + 1 < n and raw_line[pos + 1] == "/":
                break

            start_col = pos + 1
            # Hex color literal: #RRGGBB or #RRGGBBAA
            if ch == "#":
                j = pos + 1
                while j < n and raw_line[j] in "0123456789abcdefABCDEF":
                    j += 1
                hx = raw_line[pos:j]
                if len(hx) in (7, 9):
                    ltoks.append(PToken("COLOR", _hex_to_rgba(hx), lineno, start_col))
                    pos = j
                    continue
                raise PineScriptError(f"第 {lineno} 行无效的颜色字面量: {hx}", lineno=lineno)

            # String literal
            if ch in ("'", '"'):
                quote = ch
                j = pos + 1
                buf = []
                while j < n and raw_line[j] != quote:
                    if raw_line[j] == "\\" and j + 1 < n:
                        nxt = raw_line[j + 1]
                        esc_map = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", "'": "'", '"': '"'}
                        buf.append(esc_map.get(nxt, nxt))
                        j += 2
                    else:
                        buf.append(raw_line[j])
                        j += 1
                if j >= n:
                    raise PineScriptError(f"第 {lineno} 行字符串未闭合", lineno=lineno)
                ltoks.append(PToken("STRING", "".join(buf), lineno, start_col))
                pos = j + 1
                continue

            # Number literal (including .5 and 1e-4)
            if ch.isdigit() or (ch == "." and pos + 1 < n and raw_line[pos + 1].isdigit()):
                j = pos
                is_float = False
                while j < n and raw_line[j].isdigit():
                    j += 1
                if j < n and raw_line[j] == "." and (j + 1 < n and raw_line[j + 1].isdigit() or j > pos):
                    # Avoid eating `.` before identifier like `1.method` (though rare)
                    if j + 1 >= n or not raw_line[j + 1].isalpha():
                        is_float = True
                        j += 1
                        while j < n and raw_line[j].isdigit():
                            j += 1
                if j < n and raw_line[j] in ("e", "E"):
                    is_float = True
                    j += 1
                    if j < n and raw_line[j] in ("+", "-"):
                        j += 1
                    while j < n and raw_line[j].isdigit():
                        j += 1
                num_s = raw_line[pos:j]
                val: Any = float(num_s) if is_float else int(num_s)
                ltoks.append(PToken("NUMBER", val, lineno, start_col))
                pos = j
                continue

            # Identifier or keyword
            if ch.isalpha() or ch == "_":
                j = pos + 1
                while j < n and (raw_line[j].isalnum() or raw_line[j] == "_"):
                    j += 1
                ident = raw_line[pos:j]
                if ident in PINE_KEYWORDS:
                    ltoks.append(PToken(ident.upper(), ident, lineno, start_col))
                else:
                    ltoks.append(PToken("IDENT", ident, lineno, start_col))
                pos = j
                continue

            # Two-char operators
            two = raw_line[pos : pos + 2]
            if two in _TWO_CHAR_OPS:
                ltoks.append(PToken(_TWO_CHAR_OPS[two], two, lineno, start_col))
                pos += 2
                continue

            # One-char operators
            if ch in _ONE_CHAR_OPS:
                kind = _ONE_CHAR_OPS[ch]
                ltoks.append(PToken(kind, ch, lineno, start_col))
                if kind in ("LPAREN", "LBRACKET"):
                    bracket_depth += 1
                elif kind in ("RPAREN", "RBRACKET"):
                    bracket_depth = max(0, bracket_depth - 1)
                pos += 1
                continue

            raise PineScriptError(f"第 {lineno} 行无法识别的字符: {ch!r}", lineno=lineno)

        if ltoks:
            line_records.append((lineno, col_indent, ltoks))

    # Second pass: join physical lines that are bracket-open or expression continuations,
    # then emit INDENT / DEDENT / NEWLINE
    logical_lines: List[Tuple[int, int, List[PToken]]] = []
    cur_depth = 0
    for lineno, indent, ltoks in line_records:
        if logical_lines:
            prev_ln, prev_ind, prev_toks = logical_lines[-1]
            prev_last = prev_toks[-1]
            cur_first = ltoks[0]
            # Continuation if:
            #  1) previous line has unclosed parens/brackets
            #  2) previous line ends with a continuation operator (not `:`, unless ternary `?` exists on prev line)
            #  3) current line starts with a binary/ternary continuation operator (`and`, `or`, `?`, `:`, `+`, etc.)
            #  4) Pine Script v5 line-wrap rule: indented by non-multiple-of-4 relative to prev_ind
            #     and previous line does NOT start a block (`if`/`else`/`for`/`while`/`switch`/`=>`)
            is_block_opener = (
                prev_toks[0].kind in ("IF", "ELSE", "FOR", "WHILE", "SWITCH", "TYPE")
                or any(t.kind == "ARROW" for t in prev_toks)
                or any(t.kind in ("IF", "SWITCH") for t in prev_toks)
            )
            non_mult4_wrap = (
                not is_block_opener
                and indent > prev_ind
                and ((indent - prev_ind) % 4 != 0)
            )
            prev_ends_cont = prev_last.kind in _CONT_END_KINDS and (
                prev_last.kind != "COLON" or any(t.kind == "QMARK" for t in prev_toks)
            )
            starts_cont = cur_first.kind in _CONT_START_KINDS and cur_first.kind != "MINUS"
            # Special case: `?:` ternary continuation starting with `?` or `:`
            if cur_depth > 0 or prev_ends_cont or starts_cont or non_mult4_wrap:
                prev_toks.extend(ltoks)
                for t in ltoks:
                    if t.kind in ("LPAREN", "LBRACKET"):
                        cur_depth += 1
                    elif t.kind in ("RPAREN", "RBRACKET"):
                        cur_depth = max(0, cur_depth - 1)
                continue

        logical_lines.append((lineno, indent, list(ltoks)))
        for t in ltoks:
            if t.kind in ("LPAREN", "LBRACKET"):
                cur_depth += 1
            elif t.kind in ("RPAREN", "RBRACKET"):
                cur_depth = max(0, cur_depth - 1)

    tokens: List[PToken] = []
    indent_stack = [0]

    for lineno, indent, ltoks in logical_lines:
        if indent > indent_stack[-1]:
            indent_stack.append(indent)
            tokens.append(PToken("INDENT", indent, lineno, 1))
        else:
            while indent < indent_stack[-1]:
                indent_stack.pop()
                tokens.append(PToken("DEDENT", indent, lineno, 1))
        tokens.extend(ltoks)
        tokens.append(PToken("NEWLINE", "\n", lineno, ltoks[-1].col + 1))

    while len(indent_stack) > 1:
        indent_stack.pop()
        tokens.append(PToken("DEDENT", 0, len(lines), 1))

    tokens.append(PToken("EOF", None, len(lines), 1))
    return tokens


# ===========================================================================
# 3. Pine Script v5 AST Nodes & Recursive-Descent Parser
# ===========================================================================
@dataclass
class PProgram:
    body: List[Any]


@dataclass
class PVarDecl:
    name: str
    expr: Any
    line: int
    is_varip: bool = False
    type_ann: Optional[str] = None


@dataclass
class PAssign:
    name: str
    expr: Any
    line: int
    type_ann: Optional[str] = None


@dataclass
class PReassign:
    name: str
    expr: Any
    line: int
    op: str = ":="


@dataclass
class PAttrAssign:
    target: Any  # PMember
    expr: Any
    line: int
    op: str = ":="


@dataclass
class PTypeDef:
    name: str
    fields: List[Tuple[str, Optional[Any]]]
    line: int


@dataclass
class PDestructAssign:
    names: List[str]
    expr: Any
    line: int


@dataclass
class PFuncDef:
    name: str
    params: List[Tuple[str, Optional[Any]]]
    body: List[Any]
    line: int


@dataclass
class PIfExpr:
    branches: List[Tuple[Any, List[Any]]]
    else_body: List[Any]
    line: int


@dataclass
class PSwitchExpr:
    discriminant: Optional[Any]
    cases: List[Tuple[Optional[Any], List[Any]]]
    line: int


@dataclass
class PForStmt:
    var_name: str
    start_expr: Any
    end_expr: Any
    step_expr: Optional[Any]
    body: List[Any]
    line: int


@dataclass
class PForInStmt:
    var_names: List[str]
    iter_expr: Any
    body: List[Any]
    line: int


@dataclass
class PWhileStmt:
    cond: Any
    body: List[Any]
    line: int


@dataclass
class PBreakStmt:
    line: int


@dataclass
class PContinueStmt:
    line: int


@dataclass
class PExprStmt:
    expr: Any
    line: int


@dataclass
class PLiteral:
    value: Any
    line: int
    is_color: bool = False


@dataclass
class PIdent:
    name: str
    line: int


@dataclass
class PMember:
    obj: Any
    attr: str
    line: int


@dataclass
class PUnary:
    op: str
    operand: Any
    line: int


@dataclass
class PBinary:
    op: str
    left: Any
    right: Any
    line: int


@dataclass
class PTernary:
    cond: Any
    if_true: Any
    if_false: Any
    line: int


@dataclass
class PIndex:
    target: Any
    offset: Any
    line: int


@dataclass
class PCall:
    callee: Any
    args: List[Any]
    kwargs: List[Tuple[str, Any]]
    line: int
    type_arg: Optional[str] = None


@dataclass
class PList:
    items: List[Any]
    line: int


class PineParser:
    def __init__(self, tokens: List[PToken]):
        self.tokens = tokens
        self.pos = 0

    def cur(self) -> PToken:
        return self.tokens[self.pos]

    def peek(self, off: int = 1) -> PToken:
        idx = self.pos + off
        return self.tokens[idx] if idx < len(self.tokens) else self.tokens[-1]

    def advance(self) -> PToken:
        t = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return t

    def skip_seps(self) -> None:
        while self.cur().kind in ("NEWLINE", "SEMI"):
            self.advance()

    def expect(self, kind: str, desc: str = "") -> PToken:
        t = self.cur()
        if t.kind != kind:
            raise PineScriptError(
                f"第 {t.line} 行语法错误: 期望 {desc or kind}，实际得到 {t.value!r} ({t.kind})",
                lineno=t.line,
            )
        return self.advance()

    def parse(self) -> PProgram:
        stmts: List[Any] = []
        self.skip_seps()
        while self.cur().kind != "EOF":
            stmts.append(self.parse_stmt())
            self.skip_seps()
        return PProgram(stmts)

    def _parse_block(self) -> List[Any]:
        """Parse either an indented block or a single same-line statement."""
        if self.cur().kind == "NEWLINE":
            self.advance()
            if self.cur().kind != "INDENT":
                return []
            self.advance()
            stmts: List[Any] = []
            self.skip_seps()
            while self.cur().kind not in ("DEDENT", "EOF"):
                stmts.append(self.parse_stmt())
                self.skip_seps()
            if self.cur().kind == "DEDENT":
                self.advance()
            return stmts
        # Inline single statement
        stmt = self.parse_stmt()
        return [stmt]

    def _is_func_def_start(self) -> bool:
        """Check if current position begins `name(params) => ...`."""
        if self.cur().kind != "IDENT" or self.peek(1).kind != "LPAREN":
            return False
        depth = 0
        i = self.pos + 1
        while i < len(self.tokens):
            k = self.tokens[i].kind
            if k == "LPAREN":
                depth += 1
            elif k == "RPAREN":
                depth -= 1
                if depth == 0:
                    return i + 1 < len(self.tokens) and self.tokens[i + 1].kind == "ARROW"
            elif k in ("NEWLINE", "EOF"):
                return False
            i += 1
        return False

    def _parse_optional_type_prefix(self) -> Optional[str]:
        """Consume optional Pine Script type annotations: `float`, `array<float>`, `supertrend`, `series float`, etc."""
        save = self.pos
        while self.cur().kind in ("SERIES", "SIMPLE", "CONST"):
            if self.peek(1).kind == "IDENT":
                self.advance()
            else:
                break
        if self.cur().kind != "IDENT":
            self.pos = save
            return None

        tname = self.cur().value
        # Generic type annotation: array<T> varName (= / := / newline)
        if tname in ("array", "matrix", "map") and self.peek(1).kind == "LT":
            self.advance()  # array
            self.advance()  # <
            depth = 1
            inner_parts = []
            while self.cur().kind not in ("EOF", "NEWLINE") and depth > 0:
                if self.cur().kind == "LT":
                    depth += 1
                elif self.cur().kind == "GT":
                    depth -= 1
                    if depth == 0:
                        self.advance()
                        break
                inner_parts.append(str(self.advance().value))
            if self.cur().kind == "IDENT" and self.peek(1).kind in ("ASSIGN", "REASSIGN", "NEWLINE", "DEDENT", "EOF"):
                return f"{tname}<{''.join(inner_parts)}>"
            self.pos = save
            return None

        # Simple built-in or UDT type annotation followed by IDENT and `=` / `:=`
        if self.peek(1).kind == "IDENT" and self.peek(2).kind in ("ASSIGN", "REASSIGN"):
            if tname in PINE_TYPE_KEYWORDS or tname in ("table", "label", "line", "box", "polyline"):
                return self.advance().value
            # Also allow user-defined type annotations before `varName =` (not keywords!)
            if self.cur().kind == "IDENT":
                return self.advance().value

        self.pos = save
        return None

    def parse_type_def(self) -> PTypeDef:
        t = self.expect("TYPE", "'type'")
        nm = self.expect("IDENT", "类型名")
        self.expect("NEWLINE", "换行")
        fields: List[Tuple[str, Optional[Any]]] = []
        if self.cur().kind == "INDENT":
            self.advance()
            self.skip_seps()
            while self.cur().kind not in ("DEDENT", "EOF"):
                # Each field: `<type> fieldName [= defaultExpr]`
                # Consume type (e.g. float, int, array<float>, UDT)
                if self.cur().kind in ("SERIES", "SIMPLE", "CONST"):
                    self.advance()
                if self.cur().kind == "IDENT":
                    self.advance()
                    if self.cur().kind == "LT":
                        self.advance()
                        depth = 1
                        while self.cur().kind not in ("EOF", "NEWLINE") and depth > 0:
                            if self.cur().kind == "LT":
                                depth += 1
                            elif self.cur().kind == "GT":
                                depth -= 1
                            self.advance()
                f_tok = self.expect("IDENT", "字段名")
                def_expr = None
                if self.cur().kind == "ASSIGN":
                    self.advance()
                    def_expr = self.parse_expr()
                fields.append((f_tok.value, def_expr))
                self.skip_seps()
            if self.cur().kind == "DEDENT":
                self.advance()
        return PTypeDef(nm.value, fields, t.line)

    def parse_stmt(self) -> Any:
        self.skip_seps()
        t = self.cur()

        # Skip export/method/import declarations gracefully
        if t.kind == "EXPORT":
            self.advance()
            return self.parse_stmt()
        if t.kind == "TYPE":
            return self.parse_type_def()

        if t.kind == "BREAK":
            self.advance()
            return PBreakStmt(t.line)
        if t.kind == "CONTINUE":
            self.advance()
            return PContinueStmt(t.line)

        # User-defined function: name(a, b = 1) => body
        if self._is_func_def_start():
            return self.parse_func_def()

        # var / varip declaration
        if t.kind in ("VAR", "VARIP"):
            is_varip = t.kind == "VARIP"
            self.advance()
            type_ann = self._parse_optional_type_prefix()
            nm = self.expect("IDENT", "变量名")
            self.expect("ASSIGN", "'='")
            expr = self.parse_expr()
            return PVarDecl(nm.value, expr, t.line, is_varip=is_varip, type_ann=type_ann)

        # Control flow statements
        if t.kind == "IF":
            return self.parse_if()
        if t.kind == "SWITCH":
            return self.parse_switch()
        if t.kind == "FOR":
            return self.parse_for()
        if t.kind == "WHILE":
            return self.parse_while()

        # Tuple destructuring: [a, b, c] = expr  or  [a, b] := expr
        if t.kind == "LBRACKET":
            save = self.pos
            try:
                self.advance()
                names: List[str] = []
                while self.cur().kind == "IDENT":
                    names.append(self.advance().value)
                    if self.cur().kind == "COMMA":
                        self.advance()
                    else:
                        break
                if names and self.cur().kind == "RBRACKET":
                    self.advance()
                    if self.cur().kind in ("ASSIGN", "REASSIGN"):
                        self.advance()
                        expr = self.parse_expr()
                        return PDestructAssign(names, expr, t.line)
            except PineScriptError:
                pass
            self.pos = save

        # Typed assignment: `float x = ...` or `int y = ...`
        save = self.pos
        type_ann = self._parse_optional_type_prefix()
        if type_ann is not None:
            nm = self.expect("IDENT", "变量名")
            op_tok = self.advance()
            expr = self.parse_expr()
            if op_tok.kind == "ASSIGN":
                return PAssign(nm.value, expr, t.line, type_ann=type_ann)
            return PReassign(nm.value, expr, t.line, op=":=")
        self.pos = save

        # Standard assignment / reassignment / compound assignment
        if t.kind == "IDENT" and self.peek(1).kind in (
            "ASSIGN", "REASSIGN", "PLUSEQ", "MINUSEQ", "STAREQ", "SLASHEQ", "MODEQ"
        ):
            nm = self.advance()
            op_tok = self.advance()
            expr = self.parse_expr()
            if op_tok.kind == "ASSIGN":
                return PAssign(nm.value, expr, nm.line)
            return PReassign(nm.value, expr, nm.line, op=op_tok.value)

        expr = self.parse_expr()
        # Member field reassignment / compound assignment: `obj.field := expr` or `obj.field += expr`
        if isinstance(expr, PMember) and self.cur().kind in (
            "REASSIGN", "PLUSEQ", "MINUSEQ", "STAREQ", "SLASHEQ", "MODEQ"
        ):
            op_tok = self.advance()
            rhs = self.parse_expr()
            return PAttrAssign(expr, rhs, expr.line, op=op_tok.value)
        return PExprStmt(expr, t.line)

    def parse_func_def(self) -> PFuncDef:
        nm = self.expect("IDENT", "函数名")
        self.expect("LPAREN", "'('")
        params: List[Tuple[str, Optional[Any]]] = []
        while self.cur().kind not in ("RPAREN", "EOF"):
            # Optional type annotation inside param list: `series float src`
            while self.cur().kind in ("SERIES", "SIMPLE", "CONST"):
                self.advance()
            if (
                self.cur().kind == "IDENT"
                and self.cur().value in PINE_TYPE_KEYWORDS
                and self.peek(1).kind == "IDENT"
            ):
                self.advance()
            p_tok = self.expect("IDENT", "参数名")
            def_expr = None
            if self.cur().kind == "ASSIGN":
                self.advance()
                def_expr = self.parse_expr()
            params.append((p_tok.value, def_expr))
            if self.cur().kind == "COMMA":
                self.advance()
            else:
                break
        self.expect("RPAREN", "')'")
        self.expect("ARROW", "'=>'")
        body = self._parse_block()
        return PFuncDef(nm.value, params, body, nm.line)

    def parse_if(self) -> PIfExpr:
        t = self.expect("IF", "'if'")
        branches: List[Tuple[Any, List[Any]]] = []
        cond = self.parse_expr()
        body = self._parse_block()
        branches.append((cond, body))
        else_body: List[Any] = []

        while True:
            save = self.pos
            while self.cur().kind == "NEWLINE":
                self.advance()
            if self.cur().kind == "ELSE":
                self.advance()
                if self.cur().kind == "IF":
                    self.advance()
                    c2 = self.parse_expr()
                    b2 = self._parse_block()
                    branches.append((c2, b2))
                else:
                    else_body = self._parse_block()
                    break
            else:
                self.pos = save
                break
        return PIfExpr(branches, else_body, t.line)

    def parse_switch(self) -> PSwitchExpr:
        t = self.expect("SWITCH", "'switch'")
        disc = None
        if self.cur().kind != "NEWLINE":
            disc = self.parse_expr()
        self.expect("NEWLINE", "换行")
        cases: List[Tuple[Optional[Any], List[Any]]] = []
        if self.cur().kind == "INDENT":
            self.advance()
            self.skip_seps()
            while self.cur().kind not in ("DEDENT", "EOF"):
                if self.cur().kind == "ARROW":
                    self.advance()
                    body = self._parse_block()
                    cases.append((None, body))
                else:
                    case_expr = self.parse_expr()
                    self.expect("ARROW", "'=>'")
                    body = self._parse_block()
                    cases.append((case_expr, body))
                self.skip_seps()
            if self.cur().kind == "DEDENT":
                self.advance()
        return PSwitchExpr(disc, cases, t.line)

    def parse_for(self) -> Any:
        t = self.expect("FOR", "'for'")
        # Tuple for-in loop: `for [idx, val] in arr`
        if self.cur().kind == "LBRACKET":
            self.advance()
            vnames: List[str] = []
            while self.cur().kind == "IDENT":
                vnames.append(self.advance().value)
                if self.cur().kind == "COMMA":
                    self.advance()
                else:
                    break
            self.expect("RBRACKET", "']'")
            self.expect("IN", "'in'")
            iter_expr = self.parse_expr()
            body = self._parse_block()
            return PForInStmt(vnames, iter_expr, body, t.line)

        if self.cur().kind == "IDENT" and self.cur().value in PINE_TYPE_KEYWORDS and self.peek(1).kind == "IDENT":
            self.advance()
        var_tok = self.expect("IDENT", "循环变量")
        if self.cur().kind == "IN":
            self.advance()
            iter_expr = self.parse_expr()
            body = self._parse_block()
            return PForInStmt([var_tok.value], iter_expr, body, t.line)
        self.expect("ASSIGN", "'='")
        start_expr = self.parse_expr()
        self.expect("TO", "'to'")
        end_expr = self.parse_expr()
        step_expr = None
        if self.cur().kind == "BY":
            self.advance()
            step_expr = self.parse_expr()
        body = self._parse_block()
        return PForStmt(var_tok.value, start_expr, end_expr, step_expr, body, t.line)

    def parse_while(self) -> PWhileStmt:
        t = self.expect("WHILE", "'while'")
        cond = self.parse_expr()
        body = self._parse_block()
        return PWhileStmt(cond, body, t.line)

    # --- Expressions ---
    def parse_expr(self) -> Any:
        if self.cur().kind == "IF":
            return self.parse_if()
        if self.cur().kind == "SWITCH":
            return self.parse_switch()
        return self.parse_ternary()

    def parse_ternary(self) -> Any:
        cond = self.parse_or()
        if self.cur().kind == "QMARK":
            q = self.advance()
            if_true = self.parse_expr()
            self.expect("COLON", "':'")
            if_false = self.parse_expr()
            return PTernary(cond, if_true, if_false, q.line)
        return cond

    def parse_or(self) -> Any:
        node = self.parse_and()
        while self.cur().kind == "OR":
            op = self.advance()
            node = PBinary("or", node, self.parse_and(), op.line)
        return node

    def parse_and(self) -> Any:
        node = self.parse_not()
        while self.cur().kind == "AND":
            op = self.advance()
            node = PBinary("and", node, self.parse_not(), op.line)
        return node

    def parse_not(self) -> Any:
        if self.cur().kind == "NOT":
            op = self.advance()
            return PUnary("not", self.parse_not(), op.line)
        return self.parse_cmp()

    def parse_cmp(self) -> Any:
        node = self.parse_add()
        while self.cur().kind in ("EQ", "NEQ", "LT", "LE", "GT", "GE"):
            op = self.advance()
            node = PBinary(op.value, node, self.parse_add(), op.line)
        return node

    def parse_add(self) -> Any:
        node = self.parse_mul()
        while self.cur().kind in ("PLUS", "MINUS"):
            op = self.advance()
            node = PBinary(op.value, node, self.parse_mul(), op.line)
        return node

    def parse_mul(self) -> Any:
        node = self.parse_unary()
        while self.cur().kind in ("STAR", "SLASH", "MOD"):
            op = self.advance()
            node = PBinary(op.value, node, self.parse_unary(), op.line)
        return node

    def parse_unary(self) -> Any:
        if self.cur().kind in ("PLUS", "MINUS"):
            op = self.advance()
            return PUnary(op.value, self.parse_unary(), op.line)
        return self.parse_postfix()

    def parse_postfix(self) -> Any:
        node = self.parse_primary()
        while True:
            if self.cur().kind == "DOT":
                dot = self.advance()
                attr_tok = self.cur()
                # Allow keywords as attribute names (e.g., `ta.true`, `strategy.in`, `color.new`)
                if attr_tok.kind == "IDENT" or attr_tok.kind in (
                    "TRUE", "FALSE", "NA", "IN", "TO", "BY", "VAR", "AND", "OR", "NOT", "TYPE"
                ):
                    self.advance()
                    node = PMember(node, str(attr_tok.value), dot.line)
                else:
                    raise PineScriptError(
                        f"第 {attr_tok.line} 行语法错误: '.' 后期望属性名，得到 {attr_tok.value!r}",
                        lineno=attr_tok.line,
                    )
            elif self.cur().kind == "LT" and self.peek(1).kind == "IDENT" and self.peek(2).kind == "GT" and self.peek(3).kind == "LPAREN":
                # Generic constructor call: `array.new<float>(0)` / `array.new<supertrend>(0)`
                self.advance()  # <
                targ = self.advance().value
                self.advance()  # >
                call_node = self._parse_call(node)
                call_node.type_arg = targ
                node = call_node
            elif self.cur().kind == "LPAREN":
                node = self._parse_call(node)
            elif self.cur().kind == "LBRACKET":
                lb = self.advance()
                off = self.parse_expr()
                self.expect("RBRACKET", "']'")
                node = PIndex(node, off, lb.line)
            else:
                break
        return node

    def _parse_call(self, callee: Any) -> PCall:
        lp = self.expect("LPAREN", "'('")
        args: List[Any] = []
        kwargs: List[Tuple[str, Any]] = []
        while self.cur().kind not in ("RPAREN", "EOF"):
            if self.cur().kind == "IDENT" and self.peek(1).kind == "ASSIGN":
                k_tok = self.advance()
                self.advance()
                v_expr = self.parse_expr()
                kwargs.append((k_tok.value, v_expr))
            else:
                args.append(self.parse_expr())
            if self.cur().kind == "COMMA":
                self.advance()
            else:
                break
        self.expect("RPAREN", "')'")
        return PCall(callee, args, kwargs, lp.line)

    def parse_primary(self) -> Any:
        t = self.cur()
        if t.kind == "NUMBER":
            self.advance()
            return PLiteral(t.value, t.line)
        if t.kind == "STRING":
            self.advance()
            return PLiteral(t.value, t.line)
        if t.kind == "COLOR":
            self.advance()
            return PLiteral(t.value, t.line, is_color=True)
        if t.kind == "TRUE":
            self.advance()
            return PLiteral(True, t.line)
        if t.kind == "FALSE":
            self.advance()
            return PLiteral(False, t.line)
        if t.kind == "NA":
            self.advance()
            if self.cur().kind == "LPAREN":
                return PIdent("na", t.line)
            return PLiteral(float("nan"), t.line)
        if t.kind == "IDENT":
            self.advance()
            return PIdent(t.value, t.line)
        if t.kind == "LPAREN":
            self.advance()
            expr = self.parse_expr()
            self.expect("RPAREN", "')'")
            return expr
        if t.kind == "LBRACKET":
            self.advance()
            items: List[Any] = []
            while self.cur().kind not in ("RBRACKET", "EOF"):
                items.append(self.parse_expr())
                if self.cur().kind == "COMMA":
                    self.advance()
                else:
                    break
            self.expect("RBRACKET", "']'")
            return PList(items, t.line)

        raise PineScriptError(
            f"第 {t.line} 行意外的语法记号: {t.value!r} ({t.kind})",
            lineno=t.line,
        )


# ===========================================================================
# 4. Pine Script v5 Parameter Extraction, Patching, Metadata & Dynamic Titles
# ===========================================================================
def _callee_dotted_name(node: Any) -> str:
    if isinstance(node, PIdent):
        return node.name
    if isinstance(node, PMember):
        base = _callee_dotted_name(node.obj)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def _eval_pine_const(expr: Any) -> Optional[Any]:
    if isinstance(expr, PLiteral):
        if expr.is_color:
            return None
        v = expr.value
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            if isinstance(v, float) and math.isnan(v):
                return None
            return v
        return None
    if isinstance(expr, PUnary):
        v = _eval_pine_const(expr.operand)
        if v is None or isinstance(v, bool):
            return None
        if expr.op == "-":
            return -v
        if expr.op == "+":
            return +v
        return None
    if isinstance(expr, PBinary):
        lv = _eval_pine_const(expr.left)
        rv = _eval_pine_const(expr.right)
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


def _extract_input_call_meta(call: PCall) -> Optional[Dict[str, Any]]:
    """Extract parameter schema from input.int / input.float / input.bool / input(...)."""
    fname = _callee_dotted_name(call.callee)
    if fname not in ("input", "input.int", "input.float", "input.bool"):
        return None

    kw = dict(call.kwargs)
    def_expr = kw.get("defval", call.args[0] if len(call.args) >= 1 else None)
    val = _eval_pine_const(def_expr)
    if val is None:
        return None

    title_expr = kw.get("title", call.args[1] if len(call.args) >= 2 else None)
    title = title_expr.value if isinstance(title_expr, PLiteral) and isinstance(title_expr.value, str) else None

    min_v = _eval_pine_const(kw.get("minval"))
    max_v = _eval_pine_const(kw.get("maxval"))
    step_v = _eval_pine_const(kw.get("step"))

    if fname == "input.bool" or isinstance(val, bool):
        return {"type": "bool", "default": bool(val), "label": title, "min": None, "max": None, "step": None}

    if fname == "input.int" or (fname == "input" and isinstance(val, int)):
        iv = int(round(float(val)))
        pmin = int(min_v) if min_v is not None else (0 if iv >= 0 else int(iv * 3))
        pmax = int(max_v) if max_v is not None else (max(20, int(iv * 4)) if iv > 0 else 100)
        pstep = int(step_v) if step_v is not None and step_v > 0 else (1 if iv <= 50 else (5 if iv <= 300 else 10))
        return {"type": "int", "default": iv, "label": title, "min": pmin, "max": pmax, "step": pstep}

    fv = float(val)
    abs_v = abs(fv)
    pmin = float(min_v) if min_v is not None else (0.0 if fv >= 0 else round(fv * 3, 6))
    pmax = float(max_v) if max_v is not None else round(max(0.5 if abs_v < 0.2 else 5.0, abs_v * 4.0), 6)
    pstep = (
        float(step_v)
        if step_v is not None and step_v > 0
        else (0.01 if abs_v < 0.5 else (0.1 if abs_v < 10 else 0.5))
    )
    return {"type": "float", "default": fv, "label": title, "min": pmin, "max": pmax, "step": pstep}


def _extract_pine_params_from_program(code: str, prog: PProgram) -> List[Dict[str, Any]]:
    params: List[Dict[str, Any]] = []
    lines = code.splitlines()
    seen: Set[str] = set()

    # Pass 1: Explicit input.int / input.float / input.bool / input() declarations
    has_explicit_inputs = False
    for stmt in prog.body:
        if isinstance(stmt, PAssign) and isinstance(stmt.expr, PCall):
            meta = _extract_input_call_meta(stmt.expr)
            if meta is not None and stmt.name not in seen:
                has_explicit_inputs = True
                seen.add(stmt.name)
                label = meta["label"] or stmt.name
                if label == stmt.name and 1 <= stmt.line <= len(lines):
                    raw = lines[stmt.line - 1]
                    if "//" in raw:
                        cmt = raw.split("//", 1)[1].strip()
                        if cmt:
                            label = cmt[:28]
                params.append(
                    {
                        "key": stmt.name,
                        "label": str(label)[:32],
                        "type": meta["type"],
                        "default": meta["default"],
                        "min": meta["min"],
                        "max": meta["max"],
                        "step": meta["step"],
                        "is_input": True,
                    }
                )

    # Pass 2: If no input.* calls exist, fall back to top-level constant assignments
    if not has_explicit_inputs:
        for stmt in prog.body:
            if not isinstance(stmt, PAssign) or stmt.name in seen:
                continue
            val = _eval_pine_const(stmt.expr)
            if val is None:
                continue
            if isinstance(val, bool) and any(
                k in stmt.name.lower() for k in ("open", "close", "sig", "flag", "cond")
            ):
                continue
            seen.add(stmt.name)
            label = stmt.name
            if 1 <= stmt.line <= len(lines):
                raw = lines[stmt.line - 1]
                if "//" in raw:
                    cmt = raw.split("//", 1)[1].strip()
                    if cmt:
                        label = cmt[:28]
            if isinstance(val, bool):
                ptype, pmin, pmax, step = "bool", None, None, None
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
                step = 0.01 if abs_v < 0.5 else (0.1 if abs_v < 10 else 0.5)
            params.append(
                {
                    "key": stmt.name,
                    "label": label,
                    "type": ptype,
                    "default": val,
                    "min": pmin,
                    "max": pmax,
                    "step": step,
                    "is_input": False,
                }
            )
    return params


def check_pinescript_and_params(code: str) -> Tuple[bool, List[Dict[str, Any]], str]:
    """Validate Pine Script v5 syntax, extract parameters, and compute comment-free token hash."""
    try:
        tokens = tokenize_pine(code)
        prog = PineParser(tokens).parse()
    except PineScriptError:
        return False, [], ""
    sig_parts = [f"{t.kind}:{t.value}" for t in tokens if t.kind not in ("NEWLINE", "EOF")]
    code_hash = hashlib.md5("|".join(sig_parts).encode("utf-8")).hexdigest()
    return True, _extract_pine_params_from_program(code, prog), code_hash


def extract_pinescript_params(code: str) -> List[Dict[str, Any]]:
    try:
        prog = PineParser(tokenize_pine(code)).parse()
    except PineScriptError:
        return []
    return _extract_pine_params_from_program(code, prog)


def _collect_pine_idents(expr: Any, out: Optional[Set[str]] = None) -> Set[str]:
    if out is None:
        out = set()
    if isinstance(expr, PIdent):
        out.add(expr.name)
    elif isinstance(expr, PMember):
        _collect_pine_idents(expr.obj, out)
    elif isinstance(expr, PUnary):
        _collect_pine_idents(expr.operand, out)
    elif isinstance(expr, PBinary):
        _collect_pine_idents(expr.left, out)
        _collect_pine_idents(expr.right, out)
    elif isinstance(expr, PTernary):
        _collect_pine_idents(expr.cond, out)
        _collect_pine_idents(expr.if_true, out)
        _collect_pine_idents(expr.if_false, out)
    elif isinstance(expr, PIndex):
        _collect_pine_idents(expr.target, out)
        _collect_pine_idents(expr.offset, out)
    elif isinstance(expr, PList):
        for it in expr.items:
            _collect_pine_idents(it, out)
    elif isinstance(expr, PCall):
        for a in expr.args:
            _collect_pine_idents(a, out)
        for _, v in expr.kwargs:
            _collect_pine_idents(v, out)
    elif isinstance(expr, PIfExpr):
        for c, b in expr.branches:
            _collect_pine_idents(c, out)
            for st in b:
                if isinstance(st, PExprStmt):
                    _collect_pine_idents(st.expr, out)
        for st in expr.else_body:
            if isinstance(st, PExprStmt):
                _collect_pine_idents(st.expr, out)
    return out


def _build_pine_dep_ctx(
    prog: PProgram,
    schema: List[Dict[str, Any]],
    overrides: Dict[str, Any],
) -> Dict[str, Any]:
    param_defaults = {p["key"]: p["default"] for p in schema}
    param_effective = {p["key"]: overrides.get(p["key"], p["default"]) for p in schema}
    param_names = set(param_defaults.keys())
    direct: Dict[str, Set[str]] = {}

    def walk(stmts: List[Any]) -> None:
        for st in stmts:
            if isinstance(st, (PAssign, PVarDecl, PReassign)):
                refs = _collect_pine_idents(st.expr)
                refs.discard(st.name)
                direct.setdefault(st.name, set()).update(refs)
            elif isinstance(st, PDestructAssign):
                refs = _collect_pine_idents(st.expr)
                for nm in st.names:
                    sub = set(refs)
                    sub.discard(nm)
                    direct.setdefault(nm, set()).update(sub)
            elif isinstance(st, PIfExpr):
                for _, b in st.branches:
                    walk(b)
                walk(st.else_body)

    walk(prog.body)

    memo: Dict[str, Set[str]] = {}

    def resolve(v: str, visiting: Set[str]) -> Set[str]:
        if v in memo:
            return memo[v]
        if v in visiting:
            return set()
        visiting.add(v)
        res: Set[str] = set()
        if v in param_names:
            res.add(v)
        for d in direct.get(v, ()):
            if d in param_names:
                res.add(d)
            elif d in direct:
                res.update(resolve(d, visiting))
        visiting.discard(v)
        memo[v] = res
        return res

    var_deps = {v: resolve(v, set()) for v in list(direct.keys()) + list(param_names)}
    return {
        "var_deps": var_deps,
        "param_defaults": param_defaults,
        "param_effective": param_effective,
    }


def _resolve_pine_title(raw_title: str, target_expr: Any, ctx: Dict[str, Any]) -> str:
    if not raw_title or target_expr is None:
        return raw_title
    dep_keys: Set[str] = set()
    for ident in _collect_pine_idents(target_expr):
        if ident in ctx["var_deps"]:
            dep_keys.update(ctx["var_deps"][ident])
        elif ident in ctx["param_effective"]:
            dep_keys.add(ident)
    if not dep_keys:
        return raw_title

    title = raw_title
    defaults = ctx["param_defaults"]
    effs = ctx["param_effective"]

    for k in dep_keys:
        if k in defaults and k in effs and defaults[k] != effs[k] and not isinstance(effs[k], bool):
            old_v, new_v = defaults[k], effs[k]
            old_s = str(int(old_v)) if isinstance(old_v, (int, float)) and float(old_v).is_integer() else f"{old_v:g}"
            new_s = str(int(new_v)) if isinstance(new_v, (int, float)) and float(new_v).is_integer() else f"{new_v:g}"
            pat = re.compile(rf"(?<![\d.]){re.escape(old_s)}(?![\d.])(?![mMhHdDwW](?![a-zA-Z]))")
            title, _ = pat.subn(new_s, title, count=1)

    # Also handle single integer period param mismatch in explicit indicator names like EMA20 / SMA50 / RSI14
    int_periods = [
        effs[k] for k in dep_keys
        if isinstance(effs.get(k), int) and not isinstance(effs.get(k), bool) and effs[k] > 1
    ]
    if len(int_periods) == 1:
        eff_n = int_periods[0]
        title = re.sub(
            r"((?:EMA|SMA|MA|WMA|RMA|HMA|Vegas|ATR|RSI|CCI|KDJ|BOLL|ST)\s*\(?\s*)(\d+)(\s*\)?)",
            lambda m: f"{m.group(1)}{eff_n}{m.group(3)}" if int(m.group(2)) != eff_n else m.group(0),
            title,
        )
    return title


def patch_pinescript_params(code: str, overrides: Dict[str, Any]) -> str:
    """Safely rewrite Pine Script v5 input.* defval or constant assignments in source."""
    if not overrides:
        return code
    try:
        prog = PineParser(tokenize_pine(code)).parse()
    except PineScriptError:
        return code

    lines = code.splitlines(keepends=True)
    for stmt in prog.body:
        if not isinstance(stmt, PAssign) or stmt.name not in overrides:
            continue
        if not (1 <= stmt.line <= len(lines)):
            continue
        new_val = overrides[stmt.name]
        if isinstance(new_val, bool):
            val_str = "true" if new_val else "false"
        elif isinstance(new_val, int):
            val_str = str(new_val)
        elif isinstance(new_val, float):
            val_str = f"{new_val:g}"
            if "." not in val_str:
                val_str += ".0"
        else:
            continue

        raw = lines[stmt.line - 1]
        if isinstance(stmt.expr, PCall) and _callee_dotted_name(stmt.expr.callee) in (
            "input", "input.int", "input.float", "input.bool"
        ):
            # Rewrite defval=... or first positional arg inside input.*(...)
            m_kw = re.search(r"(\bdefval\s*=\s*)([^,\)\r\n]+)", raw)
            if m_kw:
                lines[stmt.line - 1] = raw[: m_kw.start(2)] + val_str + raw[m_kw.end(2) :]
            else:
                m_pos = re.search(r"(\binput(?:\.(?:int|float|bool))?\s*\(\s*)([^,\)\r\n]+)", raw)
                if m_pos:
                    lines[stmt.line - 1] = raw[: m_pos.start(2)] + val_str + raw[m_pos.end(2) :]
        elif _eval_pine_const(stmt.expr) is not None:
            pat = re.compile(rf"^(\s*(?:(?:int|float|bool)\s+)?{re.escape(stmt.name)}\s*=\s*)([^/\r\n]+?)(\s*(?://|\r?\n|$).*)$", re.DOTALL)
            m = pat.match(raw)
            if m:
                lines[stmt.line - 1] = f"{m.group(1)}{val_str}{m.group(3)}"

    return "".join(lines)


def extract_pinescript_meta(code: str, fallback_name: str) -> Dict[str, str]:
    name = fallback_name
    desc = ""
    default_dataset = ""

    # Pull title from strategy("...") or indicator("...")
    m_decl = re.search(r'\b(?:strategy|indicator)\s*\(\s*(?:title\s*=\s*)?["\']([^"\']+)["\']', code)
    if m_decl:
        name = m_decl.group(1).strip()

    for raw in code.splitlines()[:35]:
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
        elif line.startswith("说明：") or line.startswith("适用平台：") or line.startswith("交易标的："):
            if not desc:
                desc = line

    if not desc:
        desc = f"TradingView Pine Script v5 策略 ({fallback_name})"
    return {"name": name, "desc": desc, "default_dataset": default_dataset}


# ===========================================================================
# 5. Additional Pine Script v5 Stateful Indicators
# ===========================================================================
class _SuperTrendState:
    __slots__ = ("atr", "prev_ub", "prev_lb", "prev_st", "prev_dir", "prev_c", "inited")

    def __init__(self):
        self.atr = _RMAState()
        self.prev_ub = float("nan")
        self.prev_lb = float("nan")
        self.prev_st = float("nan")
        self.prev_dir = 1
        self.prev_c = float("nan")
        self.inited = False

    def step(self, h: float, l: float, c: float, factor: float, period: int) -> Tuple[float, float]:
        tr = (h - l) if math.isnan(self.prev_c) else max(h - l, abs(h - self.prev_c), abs(l - self.prev_c))
        atr_v = self.atr.step(tr, max(1, int(period)))
        hl2 = (h + l) * 0.5
        basic_ub = hl2 + factor * atr_v
        basic_lb = hl2 - factor * atr_v

        if not self.inited or math.isnan(self.prev_ub):
            ub = basic_ub
            lb = basic_lb
            direction = 1
            st = ub
            self.inited = True
        else:
            ub = basic_ub if (basic_ub < self.prev_ub or self.prev_c > self.prev_ub) else self.prev_ub
            lb = basic_lb if (basic_lb > self.prev_lb or self.prev_c < self.prev_lb) else self.prev_lb
            if self.prev_st == self.prev_ub:
                direction = -1 if c > ub else 1
            else:
                direction = 1 if c < lb else -1
            st = lb if direction == -1 else ub

        self.prev_ub = ub
        self.prev_lb = lb
        self.prev_st = st
        self.prev_dir = direction
        self.prev_c = c
        return st, float(direction)


class _DMIState:
    __slots__ = ("prev_h", "prev_l", "prev_c", "tr_rma", "p_rma", "m_rma", "adx_rma")

    def __init__(self):
        self.prev_h = float("nan")
        self.prev_l = float("nan")
        self.prev_c = float("nan")
        self.tr_rma = _RMAState()
        self.p_rma = _RMAState()
        self.m_rma = _RMAState()
        self.adx_rma = _RMAState()

    def step(self, h: float, l: float, c: float, di_len: int, adx_len: int) -> Tuple[float, float, float]:
        if math.isnan(self.prev_h):
            self.prev_h, self.prev_l, self.prev_c = h, l, c
            self.tr_rma.step(h - l, di_len)
            self.p_rma.step(0.0, di_len)
            self.m_rma.step(0.0, di_len)
            return float("nan"), float("nan"), float("nan")
        up = h - self.prev_h
        dn = self.prev_l - l
        plus_dm = up if (up > dn and up > 0.0) else 0.0
        minus_dm = dn if (dn > up and dn > 0.0) else 0.0
        tr = max(h - l, abs(h - self.prev_c), abs(l - self.prev_c))
        self.prev_h, self.prev_l, self.prev_c = h, l, c

        tr_s = self.tr_rma.step(tr, di_len)
        p_s = self.p_rma.step(plus_dm, di_len)
        m_s = self.m_rma.step(minus_dm, di_len)
        if tr_s == 0.0 or math.isnan(tr_s):
            return 0.0, 0.0, 0.0
        dip = 100.0 * p_s / tr_s
        dim = 100.0 * m_s / tr_s
        s = dip + dim
        dx = 100.0 * abs(dip - dim) / s if s > 0 else 0.0
        adx = self.adx_rma.step(dx, adx_len)
        return dip, dim, adx


class _KCState:
    __slots__ = ("ma", "ema", "rng_ema", "rng_sma", "prev_c")

    def __init__(self):
        self.ma = _WindowState()
        self.ema = _EMAState()
        self.rng_ema = _EMAState()
        self.rng_sma = _WindowState()
        self.prev_c = float("nan")

    def step(
        self, src: float, h: float, l: float, c: float, length: int, mult: float, use_tr: bool = True
    ) -> Tuple[float, float, float]:
        mid = self.ema.step(src, length)
        if use_tr:
            tr = (h - l) if math.isnan(self.prev_c) else max(h - l, abs(h - self.prev_c), abs(l - self.prev_c))
        else:
            tr = h - l
        self.prev_c = c
        r = self.rng_ema.step(tr, length)
        return mid, mid + mult * r, mid - mult * r


class _HMAState:
    __slots__ = ("w1", "w2", "w3")

    def __init__(self):
        self.w1 = _WindowState()
        self.w2 = _WindowState()
        self.w3 = _WindowState()

    def step(self, x: float, length: int) -> float:
        p = max(1, int(length))
        half = max(1, p // 2)
        sq = max(1, int(round(math.sqrt(p))))
        v1 = self.w1.wma(x, half)
        v2 = self.w2.wma(x, p)
        if math.isnan(v1) or math.isnan(v2):
            return float("nan")
        return self.w3.wma(2.0 * v1 - v2, sq)


class _VWMAState:
    __slots__ = ("pv", "vv")

    def __init__(self):
        self.pv = _WindowState()
        self.vv = _WindowState()

    def step(self, x: float, v: float, length: int) -> float:
        p = max(1, int(length))
        s_pv = self.pv.sum(x * v, p)
        s_v = self.vv.sum(v, p)
        if math.isnan(s_pv) or math.isnan(s_v) or s_v == 0.0:
            return float("nan")
        return s_pv / s_v


class _StochState:
    __slots__ = ("hw", "lw")

    def __init__(self):
        self.hw = _WindowState()
        self.lw = _WindowState()

    def step(self, src: float, h: float, l: float, length: int) -> float:
        p = max(1, int(length))
        hh = self.hw.highest(h, p)
        ll = self.lw.lowest(l, p)
        if math.isnan(hh) or math.isnan(ll) or hh == ll:
            return 50.0
        return 100.0 * (src - ll) / (hh - ll)


class _CCIState:
    __slots__ = ("buf",)

    def __init__(self):
        self.buf: deque = deque()

    def step(self, x: float, length: int) -> float:
        p = max(1, int(length))
        if not math.isnan(x):
            self.buf.append(x)
        while len(self.buf) > p:
            self.buf.popleft()
        if len(self.buf) < p:
            return float("nan")
        mean = sum(self.buf) / p
        md = sum(abs(v - mean) for v in self.buf) / p
        if md == 0.0:
            return 0.0
        return (x - mean) / (0.015 * md)


class _CumState:
    __slots__ = ("total",)

    def __init__(self):
        self.total = 0.0

    def step(self, x: float) -> float:
        if not math.isnan(x):
            self.total += x
        return self.total


class _FixNanState:
    __slots__ = ("last",)

    def __init__(self):
        self.last = float("nan")

    def step(self, x: float) -> float:
        if x is not None and not (isinstance(x, float) and math.isnan(x)):
            self.last = x
        return self.last


class _MFIState:
    __slots__ = ("prev_tp", "pos_w", "neg_w")

    def __init__(self):
        self.prev_tp = float("nan")
        self.pos_w = _WindowState()
        self.neg_w = _WindowState()

    def step(self, tp: float, vol: float, length: int) -> float:
        if math.isnan(self.prev_tp):
            self.prev_tp = tp
            return float("nan")
        mf = tp * vol
        pos = mf if tp > self.prev_tp else 0.0
        neg = mf if tp < self.prev_tp else 0.0
        self.prev_tp = tp
        ps = self.pos_w.sum(pos, length)
        ns = self.neg_w.sum(neg, length)
        if math.isnan(ps) or math.isnan(ns):
            return float("nan")
        if ns == 0.0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + ps / ns)


class _OBVState:
    __slots__ = ("prev_c", "val")

    def __init__(self):
        self.prev_c = float("nan")
        self.val = 0.0

    def step(self, c: float, v: float) -> float:
        if not math.isnan(self.prev_c):
            if c > self.prev_c:
                self.val += v
            elif c < self.prev_c:
                self.val -= v
        self.prev_c = c
        return self.val


class _PivotState:
    __slots__ = ("buf",)

    def __init__(self):
        self.buf: deque = deque()

    def high(self, x: float, left: int, right: int) -> float:
        l = max(1, int(left))
        r = max(1, int(right))
        need = l + r + 1
        self.buf.append(x)
        while len(self.buf) > need:
            self.buf.popleft()
        if len(self.buf) < need:
            return float("nan")
        arr = list(self.buf)
        cand = arr[l]
        if math.isnan(cand):
            return float("nan")
        for idx, v in enumerate(arr):
            if idx != l and v >= cand:
                return float("nan")
        return cand

    def low(self, x: float, left: int, right: int) -> float:
        l = max(1, int(left))
        r = max(1, int(right))
        need = l + r + 1
        self.buf.append(x)
        while len(self.buf) > need:
            self.buf.popleft()
        if len(self.buf) < need:
            return float("nan")
        arr = list(self.buf)
        cand = arr[l]
        if math.isnan(cand):
            return float("nan")
        for idx, v in enumerate(arr):
            if idx != l and v <= cand:
                return float("nan")
        return cand


def _parse_pine_tf_sec(tf_str: str) -> int:
    s = str(tf_str or "").strip().upper()
    if not s:
        return 3600
    if s.isdigit():
        return int(s) * 60
    m = re.match(r"^(\d+)([SMHDW])$", s)
    if m:
        v, u = int(m.group(1)), m.group(2)
        return v * {"S": 1, "M": 60, "H": 3600, "D": 86400, "W": 604800}[u]
    if s == "D":
        return 86400
    if s == "W":
        return 604800
    return 3600


# ===========================================================================
# 6. Pine Script v5 Runtime Container (Strategy Broker, Plots, Shapes, Alerts)
# ===========================================================================
class PineScriptRuntime:
    """Compatible with engine.py (same attributes & finalize_plots() contract as AIScriptRuntime)."""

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
        self.tf_sec: int = int(data.get("tf_sec", 3600) or 3600)
        self.tf_label: str = str(data.get("tf_label", "1h"))
        self.n: int = len(self.c)
        self.param_overrides: Dict[str, Any] = param_overrides or {}
        self.cancel_check = cancel_check
        self.progress_cb = progress_cb

        self.default_overlay: bool = True
        self.precision: Optional[int] = None
        self.i: int = 0

        # Strategy broker configuration & live state
        self.initial_capital: float = 10000.0
        self.default_qty_type: str = "percent_of_equity"
        self.default_qty_value: float = 100.0
        self.pyramiding: int = 0
        self.pos_weight: float = 0.0  # signed [-1.0, 1.0]
        self.pos_avg_price: float = float("nan")
        self.pos_entry_bar: int = -1
        self.pos_entry_id: str = ""
        self.open_entries: int = 0
        self.closed_trades: int = 0
        self.est_equity: float = 10000.0

        # Active strategy.exit brackets: keyed by exit_id
        self.exit_orders: Dict[str, Dict[str, Any]] = {}

        # Dynamic state map for user-defined functions & HTF security
        self._dyn_states: Dict[Any, Any] = {}
        self._htf_cache: Dict[int, Dict[str, Any]] = {}

        # Collectors matching AIScriptRuntime contract + Pine drawing objects
        self.plot_defs: Dict[int, Dict[str, Any]] = {}
        self.fill_defs: Dict[int, Dict[str, Any]] = {}
        self.hline_defs: Dict[int, Dict[str, Any]] = {}
        self.shapes: List[Dict[str, Any]] = []
        self.texts: List[Dict[str, Any]] = []
        self.alerts: List[Dict[str, Any]] = []
        self.pine_lines: List[Any] = []
        self.pine_boxes: List[Any] = []
        self.weights: np.ndarray = np.zeros(self.n, dtype=np.float64)
        self.reasons: Dict[int, str] = {}
        self.logs: List[str] = []

    def get_state(self, key: Any, factory: Callable[[], Any]) -> Any:
        st = self._dyn_states.get(key)
        if st is None:
            st = factory()
            self._dyn_states[key] = st
        return st

    # --- Header declarations ---
    def decl_indicator(self, *args, **kwargs) -> None:
        if self.i == 0:
            if "overlay" in kwargs:
                self.default_overlay = bool(kwargs["overlay"])
            if "precision" in kwargs and kwargs["precision"] is not None:
                try:
                    self.precision = int(kwargs["precision"])
                except Exception:
                    pass

    def decl_strategy(self, *args, **kwargs) -> None:
        if self.i == 0:
            if "overlay" in kwargs:
                self.default_overlay = bool(kwargs["overlay"])
            if "precision" in kwargs and kwargs["precision"] is not None:
                try:
                    self.precision = int(kwargs["precision"])
                except Exception:
                    pass
            if "initial_capital" in kwargs:
                try:
                    self.initial_capital = float(kwargs["initial_capital"])
                    self.est_equity = self.initial_capital
                except Exception:
                    pass
            if "default_qty_type" in kwargs:
                self.default_qty_type = str(kwargs["default_qty_type"])
            if "default_qty_value" in kwargs:
                try:
                    self.default_qty_value = float(kwargs["default_qty_value"])
                except Exception:
                    pass
            if "pyramiding" in kwargs:
                try:
                    self.pyramiding = max(0, int(kwargs["pyramiding"]))
                except Exception:
                    pass

    # --- Per-bar bracket exit evaluation (runs at start of each bar after bar 0) ---
    def step_bar_exits(self) -> None:
        if self.i == 0 or abs(self.pos_weight) < 1e-6 or not self.exit_orders:
            return
        h = float(self.h[self.i])
        l = float(self.l[self.i])
        c = float(self.c[self.i])
        is_long = self.pos_weight > 0

        triggered_id: Optional[str] = None
        triggered_reason = ""
        triggered_pct = 100.0

        for eid, ex in list(self.exit_orders.items()):
            from_e = ex.get("from_entry", "")
            if from_e and self.pos_entry_id and from_e != self.pos_entry_id:
                continue

            stop_px = ex.get("stop")
            limit_px = ex.get("limit")
            trail_act = ex.get("trail_price")
            trail_off = ex.get("trail_offset")

            # Update trailing stop if configured
            if trail_off is not None and trail_off > 0:
                if is_long:
                    if not ex.get("trail_armed"):
                        if trail_act is None or h >= trail_act:
                            ex["trail_armed"] = True
                            ex["trail_peak"] = h
                    if ex.get("trail_armed"):
                        ex["trail_peak"] = max(ex.get("trail_peak", h), h)
                        t_stop = ex["trail_peak"] - trail_off
                        stop_px = max(stop_px, t_stop) if stop_px is not None else t_stop
                else:
                    if not ex.get("trail_armed"):
                        if trail_act is None or l <= trail_act:
                            ex["trail_armed"] = True
                            ex["trail_trough"] = l
                    if ex.get("trail_armed"):
                        ex["trail_trough"] = min(ex.get("trail_trough", l), l)
                        t_stop = ex["trail_trough"] + trail_off
                        stop_px = min(stop_px, t_stop) if stop_px is not None else t_stop

            # Check Stop first (conservative), then Limit
            if is_long:
                if stop_px is not None and l <= stop_px:
                    triggered_id = eid
                    triggered_reason = ex.get("comment") or f"{eid}(止损)"
                    triggered_pct = float(ex.get("qty_percent", 100.0))
                    break
                if limit_px is not None and h >= limit_px:
                    triggered_id = eid
                    triggered_reason = ex.get("comment") or f"{eid}(止盈)"
                    triggered_pct = float(ex.get("qty_percent", 100.0))
                    break
            else:
                if stop_px is not None and h >= stop_px:
                    triggered_id = eid
                    triggered_reason = ex.get("comment") or f"{eid}(止损)"
                    triggered_pct = float(ex.get("qty_percent", 100.0))
                    break
                if limit_px is not None and l <= limit_px:
                    triggered_id = eid
                    triggered_reason = ex.get("comment") or f"{eid}(止盈)"
                    triggered_pct = float(ex.get("qty_percent", 100.0))
                    break

        if triggered_id is not None:
            pct = max(0.0, min(100.0, triggered_pct))
            if pct >= 99.5:
                self._close_position(triggered_reason, c)
            else:
                self.pos_weight *= (1.0 - pct / 100.0)
                self._record_reason(triggered_reason)
                self.exit_orders.pop(triggered_id, None)

    def _record_reason(self, label: str) -> None:
        if label:
            prev = self.reasons.get(self.i)
            self.reasons[self.i] = f"{prev} + {label}" if prev else label

    def _close_position(self, reason: str, close_px: float) -> None:
        if abs(self.pos_weight) > 1e-6 and not math.isnan(self.pos_avg_price) and self.pos_avg_price > 0:
            raw_ret = (close_px - self.pos_avg_price) / self.pos_avg_price
            if self.pos_weight < 0:
                raw_ret = -raw_ret
            self.est_equity = max(0.0, self.est_equity * (1.0 + abs(self.pos_weight) * raw_ret))
            self.closed_trades += 1
        self.pos_weight = 0.0
        self.pos_avg_price = float("nan")
        self.pos_entry_bar = -1
        self.pos_entry_id = ""
        self.open_entries = 0
        self.exit_orders.clear()
        self._record_reason(reason)

    def _resolve_weight(self, qty: Any) -> float:
        if qty is not None and not (isinstance(qty, float) and math.isnan(qty)):
            qv = float(qty)
            if self.default_qty_type == "percent_of_equity":
                return max(0.05, min(1.0, qv / 100.0))
            if qv <= 1.0:
                return max(0.05, qv)
            if qv <= 100.0:
                return max(0.05, min(1.0, qv / 100.0))
            return 1.0
        if self.default_qty_type == "percent_of_equity":
            return max(0.05, min(1.0, self.default_qty_value / 100.0))
        return 1.0

    # --- TradingView strategy.* order API ---
    def strategy_entry(
        self,
        oid: str,
        direction: str,
        qty: Any = None,
        comment: str = "",
        when: Any = True,
        **kwargs,
    ) -> None:
        if not _pine_bool(when):
            return
        d = str(direction).lower()
        sign = 1.0 if d in ("long", "strategy.long", "1") else -1.0
        w = self._resolve_weight(qty)
        px = float(self.c[self.i])
        label = str(comment or oid or ("开多" if sign > 0 else "开空"))

        if abs(self.pos_weight) < 1e-6:
            self.pos_weight = sign * w
            self.pos_avg_price = px
            self.pos_entry_bar = self.i
            self.pos_entry_id = str(oid)
            self.open_entries = 1
            self.exit_orders.clear()
            self._record_reason(label)
        elif (self.pos_weight > 0 and sign < 0) or (self.pos_weight < 0 and sign > 0):
            # Reversal
            self._close_position(f"反手({label})", px)
            self.pos_weight = sign * w
            self.pos_avg_price = px
            self.pos_entry_bar = self.i
            self.pos_entry_id = str(oid)
            self.open_entries = 1
        elif self.pyramiding > 0 and self.open_entries <= self.pyramiding:
            old_abs = abs(self.pos_weight)
            new_abs = min(1.0, old_abs + w)
            if new_abs > old_abs + 1e-6:
                add_w = new_abs - old_abs
                self.pos_avg_price = (self.pos_avg_price * old_abs + px * add_w) / new_abs
                self.pos_weight = sign * new_abs
                self.open_entries += 1
                self._record_reason(label)

    def strategy_order(self, oid: str, direction: str, qty: Any = None, comment: str = "", when: Any = True, **kwargs) -> None:
        self.strategy_entry(oid, direction, qty=qty, comment=comment, when=when, **kwargs)

    def strategy_close(
        self,
        oid: str = "",
        comment: str = "",
        qty_percent: Any = 100.0,
        when: Any = True,
        **kwargs,
    ) -> None:
        if not _pine_bool(when) or abs(self.pos_weight) < 1e-6:
            return
        if oid and self.pos_entry_id and str(oid) != self.pos_entry_id:
            return
        pct = float(qty_percent) if qty_percent is not None else 100.0
        px = float(self.c[self.i])
        lbl = str(comment or (f"平仓({oid})" if oid else "平仓"))
        if pct >= 99.5:
            self._close_position(lbl, px)
        else:
            self.pos_weight *= max(0.0, 1.0 - pct / 100.0)
            self._record_reason(lbl)

    def strategy_close_all(self, comment: str = "", when: Any = True, **kwargs) -> None:
        if not _pine_bool(when) or abs(self.pos_weight) < 1e-6:
            return
        self._close_position(str(comment or "全部平仓"), float(self.c[self.i]))

    def strategy_exit(
        self,
        oid: str,
        from_entry: str = "",
        qty_percent: Any = 100.0,
        profit: Any = None,
        loss: Any = None,
        limit: Any = None,
        stop: Any = None,
        trail_price: Any = None,
        trail_points: Any = None,
        trail_offset: Any = None,
        comment: str = "",
        when: Any = True,
        **kwargs,
    ) -> None:
        if not _pine_bool(when) or abs(self.pos_weight) < 1e-6:
            return
        if from_entry and self.pos_entry_id and str(from_entry) != self.pos_entry_id:
            return

        def _f(v: Any) -> Optional[float]:
            if v is None:
                return None
            try:
                fv = float(v)
                return None if math.isnan(fv) else fv
            except Exception:
                return None

        is_long = self.pos_weight > 0
        avg = self.pos_avg_price
        stop_px = _f(stop)
        limit_px = _f(limit)
        loss_pts = _f(loss)
        prof_pts = _f(profit)
        t_price = _f(trail_price)
        t_pts = _f(trail_points)
        t_off = _f(trail_offset)

        if stop_px is None and loss_pts is not None and not math.isnan(avg):
            stop_px = avg - loss_pts if is_long else avg + loss_pts
        if limit_px is None and prof_pts is not None and not math.isnan(avg):
            limit_px = avg + prof_pts if is_long else avg - prof_pts
        if t_price is None and t_pts is not None and not math.isnan(avg):
            t_price = avg + t_pts if is_long else avg - t_pts

        prev = self.exit_orders.get(str(oid), {})
        self.exit_orders[str(oid)] = {
            "from_entry": str(from_entry or ""),
            "qty_percent": float(qty_percent) if _f(qty_percent) is not None else 100.0,
            "stop": stop_px,
            "limit": limit_px,
            "trail_price": t_price,
            "trail_offset": t_off,
            "trail_armed": prev.get("trail_armed", False),
            "trail_peak": prev.get("trail_peak", float(self.h[self.i])),
            "trail_trough": prev.get("trail_trough", float(self.l[self.i])),
            "comment": str(comment or oid),
        }

    def strategy_cancel(self, oid: str = "") -> None:
        if oid:
            self.exit_orders.pop(str(oid), None)

    def strategy_cancel_all(self) -> None:
        self.exit_orders.clear()

    # --- Higher-Timeframe OHLCV helper for request.security() ---
    def get_htf_data(self, tf_str: str) -> Dict[str, Any]:
        htf_sec = _parse_pine_tf_sec(tf_str)
        if htf_sec <= self.tf_sec:
            return {
                "timestamps": self.t,
                "open": self.o,
                "high": self.h,
                "low": self.l,
                "close": self.c,
                "volume": self.v,
                "map_idx": np.arange(self.n, dtype=np.int64),
            }
        cached = self._htf_cache.get(htf_sec)
        if cached is not None:
            return cached
        bucket_ms = htf_sec * 1000
        buckets = (self.t // bucket_ms).astype(np.int64)
        # Group contiguous buckets cleanly
        change_idx = np.nonzero(np.diff(buckets) != 0)[0] + 1
        starts = np.concatenate(([0], change_idx))
        ends = np.concatenate((change_idx, [self.n]))
        m = len(starts)
        ht = np.empty(m, dtype=np.int64)
        ho = np.empty(m, dtype=np.float64)
        hh = np.empty(m, dtype=np.float64)
        hl = np.empty(m, dtype=np.float64)
        hc = np.empty(m, dtype=np.float64)
        hv = np.empty(m, dtype=np.float64)
        # Non-repainting mapping: while inside HTF bar k, reference completed HTF bar k-1 (or 0 on bar 0)
        map_idx = np.empty(self.n, dtype=np.int64)
        for k in range(m):
            s0, e0 = int(starts[k]), int(ends[k])
            ht[k] = self.t[s0]
            ho[k] = self.o[s0]
            hh[k] = float(np.max(self.h[s0:e0]))
            hl[k] = float(np.min(self.l[s0:e0]))
            hc[k] = self.c[e0 - 1]
            hv[k] = float(np.sum(self.v[s0:e0]))
            # All bars inside bucket k except the final closing bar see k-1 (no lookahead!)
            prev_k = max(0, k - 1)
            map_idx[s0:e0] = prev_k
            map_idx[e0 - 1] = k

        res = {
            "timestamps": ht,
            "open": ho,
            "high": hh,
            "low": hl,
            "close": hc,
            "volume": hv,
            "map_idx": map_idx,
            "tf_sec": htf_sec,
            "tf_label": tf_str,
        }
        self._htf_cache[htf_sec] = res
        return res

    # --- Plot / HLine / Fill / Shape / Line / Box / Alert collectors ---
    def record_plot(self, cid: int, val: Any, kwargs: Dict[str, Any]) -> int:
        has_color_kw = "color" in kwargs
        c_kw = kwargs.get("color")
        is_c_na = has_color_kw and _pine_is_na(c_kw)

        if cid not in self.plot_defs:
            title = str(kwargs.get("title") or kwargs.get("name") or f"Plot {len(self.plot_defs) + 1}")
            display = kwargs.get("display", True)
            if isinstance(display, str):
                display = display.lower() not in ("false", "none", "display.none")
            style_raw = str(kwargs.get("style", "line")).lower()
            kind = "histogram" if any(k in style_raw for k in ("hist", "col")) else "line"
            default_col = "#26a69a" if kind == "histogram" else "#2962ff"
            init_col = _hex_to_rgba(c_kw) if (has_color_kw and not is_c_na) else default_col
            lw = float(kwargs.get("linewidth") or kwargs.get("lineWidth") or 1.5)
            line_style = "dashed" if "dash" in style_raw else ("dotted" if "dot" in style_raw or "circle" in style_raw else "solid")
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
                "color": init_col,
                "neg_color": "rgba(239, 83, 80, 0.78)",
                "width": lw,
                "style": line_style,
                "visible": bool(display),
                "exclude_range": False,
                "explicit_pane": bool(explicit_pane) or (overlay is not None),
                "color_kw_used": has_color_kw,
                "seen_colors": set(),
                "bar_colors": ([None] * self.n) if has_color_kw else None,
                "raw_values": np.full(self.n, np.nan, dtype=np.float64),
                "values": np.full(self.n, np.nan, dtype=np.float64),
            }

        pdef = self.plot_defs[cid]
        try:
            fv = float(val)
        except (TypeError, ValueError):
            fv = float("nan")
        pdef["raw_values"][self.i] = fv

        if has_color_kw:
            if is_c_na:
                pdef["values"][self.i] = float("nan")
            else:
                col_s = _hex_to_rgba(c_kw)
                if not pdef["seen_colors"]:
                    pdef["color"] = col_s
                pdef["seen_colors"].add(col_s)
                if pdef["bar_colors"] is not None:
                    pdef["bar_colors"][self.i] = col_s
                pdef["values"][self.i] = fv
        else:
            pdef["values"][self.i] = fv
        return cid

    def create_line(self, args: list, kwargs: Dict[str, Any]) -> Any:
        pos_names = ["x1", "y1", "x2", "y2", "xloc", "extend", "color", "style", "width"]
        merged = dict(kwargs)
        for idx, v in enumerate(args):
            if idx < len(pos_names) and pos_names[idx] not in merged:
                merged[pos_names[idx]] = v
        ln = _PineLine(
            x1=merged.get("x1", float("nan")),
            y1=merged.get("y1", float("nan")),
            x2=merged.get("x2", float("nan")),
            y2=merged.get("y2", float("nan")),
            xloc=str(merged.get("xloc") or "bar_index"),
            extend=str(merged.get("extend") or "none"),
            color=merged.get("color", "#2962ff"),
            style=str(merged.get("style") or "solid"),
            width=merged.get("width", 1.5),
        )
        self.pine_lines.append(ln)
        if len(self.pine_lines) > 500:
            self.pine_lines.pop(0)
        return ln

    def create_box(self, args: list, kwargs: Dict[str, Any]) -> Any:
        pos_names = ["left", "top", "right", "bottom", "border_color", "border_width", "border_style", "extend", "xloc", "bgcolor"]
        merged = dict(kwargs)
        for idx, v in enumerate(args):
            if idx < len(pos_names) and pos_names[idx] not in merged:
                merged[pos_names[idx]] = v
        bx = _PineBox(
            left=merged.get("left", float("nan")),
            top=merged.get("top", float("nan")),
            right=merged.get("right", float("nan")),
            bottom=merged.get("bottom", float("nan")),
            border_color=merged.get("border_color", float("nan")),
            border_width=merged.get("border_width", 1.0),
            border_style=str(merged.get("border_style") or "solid"),
            extend=str(merged.get("extend") or "none"),
            xloc=str(merged.get("xloc") or "bar_index"),
            bgcolor=merged.get("bgcolor", "rgba(41, 98, 255, 0.15)"),
        )
        self.pine_boxes.append(bx)
        if len(self.pine_boxes) > 500:
            self.pine_boxes.pop(0)
        return bx

    def _resolve_x_idx(self, x_val: Any, xloc: str) -> Optional[int]:
        if _pine_is_na(x_val) or self.n == 0:
            return None
        try:
            xv = float(x_val)
        except Exception:
            return None
        if "time" in str(xloc).lower() or xv > 1e11:
            idx = int(np.searchsorted(self.t, int(xv), side="left"))
            return max(0, min(self.n - 1, idx))
        return max(0, min(self.n - 1, int(round(xv))))

    def finalize_drawings(self) -> Dict[str, List[Dict[str, Any]]]:
        lines_out: List[Dict[str, Any]] = []
        for ln in self.pine_lines:
            if ln.deleted:
                continue
            if _pine_is_na(ln.y1) or _pine_is_na(ln.y2):
                continue
            x1 = self._resolve_x_idx(ln.x1, ln.xloc)
            x2 = self._resolve_x_idx(ln.x2, ln.xloc)
            if x1 is None or x2 is None:
                continue
            st_low = str(ln.style).lower()
            style = "dashed" if "dash" in st_low else ("dotted" if "dot" in st_low else "solid")
            lines_out.append(
                {
                    "x1": x1,
                    "y1": float(ln.y1),
                    "x2": x2,
                    "y2": float(ln.y2),
                    "color": _hex_to_rgba(ln.color) if not _pine_is_na(ln.color) else "#2962ff",
                    "style": style,
                    "width": float(ln.width) if not _pine_is_na(ln.width) else 1.5,
                    "extend": str(ln.extend).lower(),
                }
            )

        boxes_out: List[Dict[str, Any]] = []
        for bx in self.pine_boxes:
            if bx.deleted:
                continue
            if _pine_is_na(bx.top) or _pine_is_na(bx.bottom):
                continue
            x1 = self._resolve_x_idx(bx.left, bx.xloc)
            x2 = self._resolve_x_idx(bx.right, bx.xloc)
            if x1 is None or x2 is None:
                continue
            boxes_out.append(
                {
                    "x1": min(x1, x2),
                    "x2": max(x1, x2),
                    "top": float(max(bx.top, bx.bottom)),
                    "bottom": float(min(bx.top, bx.bottom)),
                    "bgcolor": _hex_to_rgba(bx.bgcolor) if not _pine_is_na(bx.bgcolor) else None,
                    "border_color": _hex_to_rgba(bx.border_color) if not _pine_is_na(bx.border_color) else None,
                    "border_width": float(bx.border_width) if not _pine_is_na(bx.border_width) else 1.0,
                    "extend": str(bx.extend).lower(),
                }
            )
        return {"lines": lines_out, "boxes": boxes_out}

    def record_hline(self, cid: int, price: Any, kwargs: Dict[str, Any]) -> int:
        if cid not in self.hline_defs:
            try:
                val = float(price)
            except (TypeError, ValueError):
                return cid
            if math.isnan(val):
                return cid
            st_raw = str(kwargs.get("linestyle") or kwargs.get("style") or "dashed").lower()
            style = "dotted" if "dot" in st_raw else ("solid" if "solid" in st_raw else "dashed")
            pane = str(kwargs.get("pane") or ("main" if self.default_overlay else "副图"))
            self.hline_defs[cid] = {
                "value": val,
                "color": _hex_to_rgba(kwargs.get("color") or "rgba(148, 163, 184, 0.55)"),
                "style": style,
                "label": str(kwargs.get("title") or kwargs.get("label") or f"{val:g}"),
                "pane": pane,
            }
        return cid

    def record_fill(self, cid: int, p1: Any, p2: Any, kwargs: Dict[str, Any]) -> None:
        if cid not in self.fill_defs and isinstance(p1, int) and isinstance(p2, int):
            self.fill_defs[cid] = {
                "p1": p1,
                "p2": p2,
                "color": _hex_to_rgba(kwargs.get("color") or "rgba(41, 98, 255, 0.14)"),
                "title": str(kwargs.get("title") or f"Fill {len(self.fill_defs) + 1}"),
            }

    def record_plotshape(self, cond: Any, kwargs: Dict[str, Any]) -> None:
        if not _pine_bool(cond):
            return
        loc = str(kwargs.get("location") or "abovebar").lower()
        placement = "bottom" if any(k in loc for k in ("below", "bottom")) else "top"
        st = str(kwargs.get("style") or "triangleup").lower()
        if "down" in st:
            shape = "arrowDown"
        elif "up" in st:
            shape = "arrowUp"
        elif "circle" in st:
            shape = "circle"
        elif "diamond" in st:
            shape = "diamond"
        else:
            shape = "arrowUp" if placement == "bottom" else "arrowDown"
        col = _hex_to_rgba(kwargs.get("color") or ("#00E676" if placement == "bottom" else "#FF5252"))
        ref_val = float(self.l[self.i] if placement == "bottom" else self.h[self.i])
        self.shapes.append(
            {
                "idx": self.i,
                "ts": int(self.t[self.i]),
                "price": ref_val,
                "shape": shape,
                "color": col,
                "placement": placement,
                "fill": True,
                "title": str(kwargs.get("title") or ""),
            }
        )
        txt = kwargs.get("text")
        if txt is not None and str(txt).strip():
            self.texts.append(
                {
                    "idx": self.i,
                    "ts": int(self.t[self.i]),
                    "price": ref_val,
                    "text": str(txt),
                    "bgColor": col,
                    "color": _hex_to_rgba(kwargs.get("textcolor") or "#FFFFFF"),
                    "fontSize": 10,
                    "placement": placement,
                    "title": str(kwargs.get("title") or ""),
                }
            )

    def record_alert(self, cond: Any, kwargs: Dict[str, Any]) -> None:
        if not _pine_bool(cond):
            return
        self.alerts.append(
            {
                "idx": self.i,
                "ts": int(self.t[self.i]),
                "price": round(float(self.c[self.i]), 4),
                "title": str(kwargs.get("title") or kwargs.get("message") or "Pine 预警"),
                "direction": "alert",
            }
        )

    def record_label(self, x: Any, y: Any, text: Any = "", kwargs: Optional[Dict[str, Any]] = None) -> Any:
        kw = kwargs or {}
        try:
            idx = int(float(x)) if not _pine_is_na(x) else self.i
        except Exception:
            idx = self.i
        if idx < 0 or idx >= self.n:
            idx = self.i
        st = str(kw.get("style") or "label_down").lower()
        is_up = "up" in st
        placement = "bottom" if is_up else "top"
        try:
            py = float(y)
            if math.isnan(py):
                py = float(self.l[idx] if is_up else self.h[idx])
        except Exception:
            py = float(self.l[idx] if is_up else self.h[idx])
        col = _hex_to_rgba(kw.get("color") or ("#26a69a" if is_up else "#ef5350"))
        tcol = _hex_to_rgba(kw.get("textcolor") or "#ffffff")
        self.shapes.append(
            {
                "idx": idx,
                "ts": int(self.t[idx]),
                "price": py,
                "shape": "arrowUp" if is_up else "arrowDown",
                "color": col,
                "placement": placement,
                "fill": True,
                "title": str(text or ""),
            }
        )
        txt = "" if _pine_is_na(text) else str(text)
        if txt.strip():
            self.texts.append(
                {
                    "idx": idx,
                    "ts": int(self.t[idx]),
                    "price": py,
                    "text": txt,
                    "bgColor": col,
                    "color": tcol,
                    "fontSize": 10,
                    "placement": placement,
                    "title": txt,
                }
            )
        return _DummyUIObject()

    def finalize_plots(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Auto-route price-scale vs oscillator plots, identical contract to AIScriptRuntime."""
        med_price = float(np.median(self.c)) if self.n > 0 else 1.0
        series_list: List[Dict[str, Any]] = []
        cid_to_pane: Dict[int, str] = {}

        for cid, p in self.plot_defs.items():
            # Plots passed `color = na` on EVERY bar (e.g. fill-boundary helper plots) should not draw a visible stroke
            always_transparent = bool(p.get("color_kw_used")) and len(p.get("seen_colors", ())) == 0
            vals = p["raw_values"] if always_transparent else p["values"]
            pane = p["pane"]
            if pane == "main" and not p["explicit_pane"] and med_price > 50:
                finite = vals[np.isfinite(vals)]
                if len(finite) > 0:
                    med_v = float(np.median(finite))
                    if med_v < med_price * 0.15 or med_v > med_price * 6.0:
                        pane = p["name"] if len(p["name"]) <= 12 else "指标副图"
            cid_to_pane[cid] = pane
            has_multi_colors = len(p.get("seen_colors", ())) > 1
            series_list.append(
                {
                    "kind": p["kind"],
                    "name": p["name"],
                    "pane": pane,
                    "color": p["color"],
                    "neg_color": p["neg_color"],
                    "width": p["width"],
                    "style": p["style"],
                    "visible": False if always_transparent else p["visible"],
                    "exclude_range": p["exclude_range"],
                    "values": p["values"],
                    "bar_colors": p["bar_colors"] if has_multi_colors else None,
                }
            )

        bands_list: List[Dict[str, Any]] = []
        for f in self.fill_defs.values():
            p1 = self.plot_defs.get(f["p1"])
            p2 = self.plot_defs.get(f["p2"])
            if p1 is not None and p2 is not None:
                # For always-transparent helper plots (`color=na`), use raw_values so fill() shades the zone;
                # for colored plots with break bars (`close == avg ? na : css`), use values so fill() breaks cleanly!
                p1_trans = bool(p1.get("color_kw_used")) and len(p1.get("seen_colors", ())) == 0
                p2_trans = bool(p2.get("color_kw_used")) and len(p2.get("seen_colors", ())) == 0
                bands_list.append(
                    {
                        "name": f["title"],
                        "pane": cid_to_pane.get(f["p1"], "main"),
                        "fill_color": f["color"],
                        "visible": True,
                        "upper": p1["raw_values"] if p1_trans else p1["values"],
                        "lower": p2["raw_values"] if p2_trans else p2["values"],
                    }
                )

        sub_panes = [s["pane"] for s in series_list if s["pane"] != "main"]
        hlines_list: List[Dict[str, Any]] = []
        for hl in self.hline_defs.values():
            if hl["pane"] == "main" and sub_panes and med_price > 50 and abs(hl["value"]) < med_price * 0.15:
                hl["pane"] = sub_panes[-1]
            hlines_list.append(hl)

        return series_list, bands_list, hlines_list


# ===========================================================================
# 7. Pine Script v5 Safe Runtime Operators & Helpers
# ===========================================================================
def _pine_is_na(x: Any) -> bool:
    return x is None or x != x


def _pine_bool(x: Any) -> bool:
    if not x:
        return False
    return x == x


def _pine_nz(x: Any, rep: Any = 0.0) -> Any:
    return rep if (x is None or x != x) else x


def _pine_div(a: Any, b: Any) -> float:
    if _pine_is_na(a) or _pine_is_na(b):
        return float("nan")
    fb = float(b)
    return float(a) / fb if fb != 0.0 else float("nan")


def _pine_max(*args) -> float:
    if any(_pine_is_na(a) for a in args):
        return float("nan")
    return max(args)


def _pine_min(*args) -> float:
    if any(_pine_is_na(a) for a in args):
        return float("nan")
    return min(args)


def _pine_avg(*args) -> float:
    if not args or any(_pine_is_na(a) for a in args):
        return float("nan")
    return sum(float(a) for a in args) / len(args)


def _pine_sign(x: Any) -> float:
    if _pine_is_na(x):
        return float("nan")
    return 1.0 if x > 0 else (-1.0 if x < 0 else 0.0)


def _pine_roc(cur: float, prev: float) -> float:
    if _pine_is_na(cur) or _pine_is_na(prev) or prev == 0.0:
        return float("nan")
    return (cur - prev) / prev * 100.0


def _pine_time_part(ts_ms: float, part: str) -> int:
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    if part == "year":
        return dt.year
    if part == "month":
        return dt.month
    if part == "dayofmonth":
        return dt.day
    if part == "dayofweek":
        # TradingView: Sunday=1, Monday=2, ..., Saturday=7
        return ((dt.weekday() + 1) % 7) + 1
    if part == "hour":
        return dt.hour
    if part == "minute":
        return dt.minute
    if part == "second":
        return dt.second
    return 0


def _pine_timestamp(*args) -> int:
    # timestamp(year, month, day, hour=0, minute=0, second=0) or timestamp("2024-01-01...")
    if len(args) == 1 and isinstance(args[0], str):
        s = args[0].strip().replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1000)
        except Exception:
            return 0
    nums = [int(a) for a in args if not isinstance(a, str)]
    if len(nums) >= 3:
        y, mo, d = nums[0], nums[1], nums[2]
        hh = nums[3] if len(nums) >= 4 else 0
        mi = nums[4] if len(nums) >= 5 else 0
        ss = nums[5] if len(nums) >= 6 else 0
        return int(datetime(y, mo, d, hh, mi, ss, tzinfo=timezone.utc).timestamp() * 1000)
    return 0


def _pine_tostring(val: Any, fmt: Any = None) -> str:
    if _pine_is_na(val):
        return "NaN"
    if isinstance(val, list):
        return "[" + ", ".join(_pine_tostring(v, fmt) for v in val) + "]"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)) and isinstance(fmt, str) and "." in fmt:
        dec = len(fmt.split(".", 1)[1])
        return f"{float(val):.{dec}f}"
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return str(val)


def _pine_runtime_error(msg: Any = "Runtime error") -> None:
    raise PineScriptError(f"runtime.error: {msg}")


class _DummyUIObject:
    """Accepts any TradingView table/label/polyline method call cleanly as a no-op."""

    def __getattr__(self, name: str):
        def _noop(*args, **kwargs):
            return self
        return _noop


class _PineLine:
    """Real TradingView Pine Script v5 line drawing object."""

    __slots__ = ("x1", "y1", "x2", "y2", "xloc", "extend", "color", "style", "width", "deleted")

    def __init__(self, x1=float("nan"), y1=float("nan"), x2=float("nan"), y2=float("nan"),
                 xloc="bar_index", extend="none", color="#2962ff", style="solid", width=1.5):
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.xloc = xloc
        self.extend = extend
        self.color = color
        self.style = style
        self.width = width
        self.deleted = False

    def set_xy1(self, x, y):
        self.x1, self.y1 = x, y
        return self

    def set_xy2(self, x, y):
        self.x2, self.y2 = x, y
        return self

    def set_x1(self, x): self.x1 = x; return self
    def set_y1(self, y): self.y1 = y; return self
    def set_x2(self, x): self.x2 = x; return self
    def set_y2(self, y): self.y2 = y; return self
    def set_color(self, c): self.color = c; return self
    def set_style(self, s): self.style = s; return self
    def set_width(self, w): self.width = w; return self
    def set_extend(self, e): self.extend = e; return self
    def set_xloc(self, x1, x2, xl): self.x1, self.x2, self.xloc = x1, x2, xl; return self
    def get_x1(self): return self.x1
    def get_y1(self): return self.y1
    def get_x2(self): return self.x2
    def get_y2(self): return self.y2
    def delete(self): self.deleted = True


class _PineBox:
    """Real TradingView Pine Script v5 box drawing object."""

    __slots__ = ("left", "top", "right", "bottom", "border_color", "border_width", "border_style", "extend", "xloc", "bgcolor", "deleted")

    def __init__(self, left=float("nan"), top=float("nan"), right=float("nan"), bottom=float("nan"),
                 border_color=float("nan"), border_width=1.0, border_style="solid",
                 extend="none", xloc="bar_index", bgcolor="rgba(41, 98, 255, 0.15)"):
        self.left = left
        self.top = top
        self.right = right
        self.bottom = bottom
        self.border_color = border_color
        self.border_width = border_width
        self.border_style = border_style
        self.extend = extend
        self.xloc = xloc
        self.bgcolor = bgcolor
        self.deleted = False

    def set_lefttop(self, l, t):
        self.left, self.top = l, t
        return self

    def set_rightbottom(self, r, b):
        self.right, self.bottom = r, b
        return self

    def set_left(self, l): self.left = l; return self
    def set_top(self, t): self.top = t; return self
    def set_right(self, r): self.right = r; return self
    def set_bottom(self, b): self.bottom = b; return self
    def set_bgcolor(self, c): self.bgcolor = c; return self
    def set_border_color(self, c): self.border_color = c; return self
    def set_border_width(self, w): self.border_width = w; return self
    def set_border_style(self, s): self.border_style = s; return self
    def set_extend(self, e): self.extend = e; return self
    def set_text(self, *args, **kwargs): return self
    def set_text_color(self, *args, **kwargs): return self
    def set_text_size(self, *args, **kwargs): return self
    def get_left(self): return self.left
    def get_top(self): return self.top
    def get_right(self): return self.right
    def get_bottom(self): return self.bottom
    def delete(self): self.deleted = True


class _PineArray(list):
    """TradingView Pine Script v5 array<T> with full method-call & percentile support."""

    push = list.append

    def unshift(self, val: Any) -> None:
        self.insert(0, val)

    def shift(self) -> Any:
        return super().pop(0) if self else float("nan")

    def pop(self, index: int = -1) -> Any:
        return super().pop(index) if self else float("nan")

    def get(self, idx: Any) -> Any:
        try:
            return self[idx]
        except TypeError:
            if idx is None or idx != idx:
                return float("nan")
            i = int(idx)
            return self[i] if -len(self) <= i < len(self) else float("nan")
        except IndexError:
            return float("nan")

    def set(self, idx: Any, val: Any) -> None:
        try:
            self[idx] = val
        except (TypeError, IndexError):
            if idx is not None and idx == idx:
                i = int(idx)
                if 0 <= i < len(self):
                    self[i] = val

    def size(self) -> int:
        return len(self)

    def first(self) -> Any:
        return self[0] if self else float("nan")

    def last(self) -> Any:
        return self[-1] if self else float("nan")

    def _finite(self) -> List[float]:
        return [float(x) for x in self if x is not None and x == x]

    def avg(self) -> float:
        s = 0.0
        cnt = 0
        for x in self:
            if x == x:
                s += x
                cnt += 1
        return s / cnt if cnt else float("nan")

    def sum(self) -> float:
        s = 0.0
        for x in self:
            if x == x:
                s += x
        return s

    def max(self) -> float:
        best = None
        for x in self:
            if x == x:
                if best is None or x > best:
                    best = x
        return float(best) if best is not None else float("nan")

    def min(self) -> float:
        best = None
        for x in self:
            if x == x:
                if best is None or x < best:
                    best = x
        return float(best) if best is not None else float("nan")

    def median(self) -> float:
        vals = sorted(self._finite())
        n = len(vals)
        if n == 0:
            return float("nan")
        mid = n // 2
        return vals[mid] if n % 2 == 1 else (vals[mid - 1] + vals[mid]) * 0.5

    def stdev(self) -> float:
        vals = self._finite()
        if not vals:
            return float("nan")
        m = sum(vals) / len(vals)
        return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))

    def indexof(self, val: Any) -> int:
        if val is None or val != val:
            for idx, item in enumerate(self):
                if item is None or item != item:
                    return idx
            return -1
        for idx, item in enumerate(self):
            if item == val:
                return idx
        return -1

    def lastindexof(self, val: Any) -> int:
        is_val_na = val is None or val != val
        for idx in range(len(self) - 1, -1, -1):
            item = self[idx]
            if is_val_na:
                if item is None or item != item:
                    return idx
            elif item == val:
                return idx
        return -1

    def includes(self, val: Any) -> bool:
        return self.indexof(val) >= 0

    def copy(self) -> "_PineArray":
        return _PineArray(self)

    def slice(self, start: int, end: int) -> "_PineArray":
        return _PineArray(self[int(start) : int(end)])

    def join(self, sep: str = ",") -> str:
        return str(sep).join(_pine_tostring(x) for x in self)

    def percentile_linear_interpolation(self, pct: Any) -> float:
        vals = sorted(self._finite())
        n = len(vals)
        if n == 0 or pct is None or pct != pct:
            return float("nan")
        p = max(0.0, min(100.0, float(pct))) / 100.0
        pos = p * (n - 1)
        lo = int(math.floor(pos))
        hi = min(n - 1, lo + 1)
        frac = pos - lo
        return vals[lo] + (vals[hi] - vals[lo]) * frac

    def percentile_nearest_rank(self, pct: Any) -> float:
        vals = sorted(self._finite())
        n = len(vals)
        if n == 0 or pct is None or pct != pct:
            return float("nan")
        p = max(0.0, min(100.0, float(pct))) / 100.0
        idx = max(0, min(n - 1, int(math.ceil(p * n)) - 1))
        return vals[idx]


class _PineArrayNS:
    @staticmethod
    def new(size: int = 0, init: Any = float("nan")) -> _PineArray:
        if not size:
            return _PineArray()
        return _PineArray([init] * max(0, int(size)))

    @staticmethod
    def new_float(size: int = 0, init: float = float("nan")) -> _PineArray:
        return _PineArray([float(init)] * max(0, int(size)))

    @staticmethod
    def new_int(size: int = 0, init: int = 0) -> _PineArray:
        return _PineArray([int(init)] * max(0, int(size)))

    @staticmethod
    def new_bool(size: int = 0, init: bool = False) -> _PineArray:
        return _PineArray([bool(init)] * max(0, int(size)))

    @staticmethod
    def new_string(size: int = 0, init: str = "") -> _PineArray:
        return _PineArray([str(init)] * max(0, int(size)))

    @staticmethod
    def new_color(size: int = 0, init: Any = float("nan")) -> _PineArray:
        return _PineArray([init] * max(0, int(size)))

    @staticmethod
    def from_(*args) -> _PineArray:
        return _PineArray(args)

    @staticmethod
    def push(arr: _PineArray, val: Any) -> None:
        arr.push(val)

    @staticmethod
    def pop(arr: _PineArray) -> Any:
        return arr.pop()

    @staticmethod
    def shift(arr: _PineArray) -> Any:
        return arr.shift()

    @staticmethod
    def unshift(arr: _PineArray, val: Any) -> None:
        arr.unshift(val)

    @staticmethod
    def get(arr: _PineArray, idx: Any) -> Any:
        return arr.get(idx)

    @staticmethod
    def set(arr: _PineArray, idx: Any, val: Any) -> None:
        arr.set(idx, val)

    @staticmethod
    def size(arr: _PineArray) -> int:
        return arr.size()

    @staticmethod
    def clear(arr: _PineArray) -> None:
        arr.clear()

    @staticmethod
    def avg(arr: _PineArray) -> float:
        return arr.avg()

    @staticmethod
    def sum(arr: _PineArray) -> float:
        return arr.sum()

    @staticmethod
    def max(arr: _PineArray) -> float:
        return arr.max()

    @staticmethod
    def min(arr: _PineArray) -> float:
        return arr.min()

    @staticmethod
    def median(arr: _PineArray) -> float:
        return arr.median()

    @staticmethod
    def stdev(arr: _PineArray) -> float:
        return arr.stdev()

    @staticmethod
    def indexof(arr: _PineArray, val: Any) -> int:
        return arr.indexof(val)

    @staticmethod
    def includes(arr: _PineArray, val: Any) -> bool:
        return arr.includes(val)

    @staticmethod
    def copy(arr: _PineArray) -> _PineArray:
        return arr.copy()

    @staticmethod
    def slice(arr: _PineArray, s: int, e: int) -> _PineArray:
        return arr.slice(s, e)

    @staticmethod
    def percentile_linear_interpolation(arr: _PineArray, pct: Any) -> float:
        return arr.percentile_linear_interpolation(pct)

    @staticmethod
    def percentile_nearest_rank(arr: _PineArray, pct: Any) -> float:
        return arr.percentile_nearest_rank(pct)


# ===========================================================================
# 8. Pine Script v5 AST -> Fast Python Bytecode Transpiler
# ===========================================================================
PINE_BUILTIN_SERIES = {"open", "high", "low", "close", "volume", "time", "bar_index", "hl2", "hlc3", "ohlc4", "hlcc4"}

_PINE_CONST_MEMBERS: Dict[str, Any] = {
    "strategy.long": "long",
    "strategy.short": "short",
    "strategy.percent_of_equity": "percent_of_equity",
    "strategy.fixed": "fixed",
    "strategy.cash": "cash",
    "strategy.commission.percent": "percent",
    "strategy.commission.cash_per_order": "cash_per_order",
    "strategy.direction.all": "all",
    "strategy.direction.long": "long",
    "strategy.direction.short": "short",
    "plot.style_line": "line",
    "plot.style_linebr": "linebr",
    "plot.style_stepline": "stepline",
    "plot.style_histogram": "histogram",
    "plot.style_columns": "columns",
    "plot.style_circles": "circles",
    "plot.style_cross": "cross",
    "plot.style_area": "area",
    "hline.style_solid": "solid",
    "hline.style_dashed": "dashed",
    "hline.style_dotted": "dotted",
    "shape.triangleup": "triangleup",
    "shape.triangledown": "triangledown",
    "shape.arrowup": "arrowup",
    "shape.arrowdown": "arrowdown",
    "shape.labelup": "labelup",
    "shape.labeldown": "labeldown",
    "shape.circle": "circle",
    "shape.diamond": "diamond",
    "shape.xcross": "xcross",
    "shape.cross": "cross",
    "shape.flag": "flag",
    "shape.square": "square",
    "location.abovebar": "abovebar",
    "location.belowbar": "belowbar",
    "location.top": "top",
    "location.bottom": "bottom",
    "location.absolute": "absolute",
    "size.auto": "auto",
    "size.tiny": "tiny",
    "size.small": "small",
    "size.normal": "normal",
    "size.large": "large",
    "size.huge": "huge",
    "display.all": True,
    "display.none": False,
    "display.pane": True,
    "format.price": "price",
    "format.volume": "volume",
    "format.percent": "percent",
    "format.mintick": "mintick",
    "math.pi": math.pi,
    "math.e": math.e,
    "math.phi": (1.0 + math.sqrt(5.0)) / 2.0,
    "dayofweek.sunday": 1,
    "dayofweek.monday": 2,
    "dayofweek.tuesday": 3,
    "dayofweek.wednesday": 4,
    "dayofweek.thursday": 5,
    "dayofweek.friday": 6,
    "dayofweek.saturday": 7,
    "barmerge.gaps_off": False,
    "barmerge.gaps_on": True,
    "barmerge.lookahead_off": False,
    "barmerge.lookahead_on": True,
    "alert.freq_once_per_bar": "once_per_bar",
    "alert.freq_once_per_bar_close": "once_per_bar_close",
    "alert.freq_all": "all",
    "xloc.bar_index": "bar_index",
    "xloc.bar_time": "bar_time",
    "yloc.price": "price",
    "yloc.abovebar": "abovebar",
    "yloc.belowbar": "belowbar",
    "position.top_right": "top_right",
    "position.top_left": "top_left",
    "position.top_center": "top_center",
    "position.bottom_right": "bottom_right",
    "position.bottom_left": "bottom_left",
    "position.bottom_center": "bottom_center",
    "position.middle_right": "middle_right",
    "position.middle_left": "middle_left",
    "position.middle_center": "middle_center",
    "text.align_left": "left",
    "text.align_right": "right",
    "text.align_center": "center",
    "label.style_label_up": "label_up",
    "label.style_label_down": "label_down",
    "label.style_none": "none",
    "line.style_solid": "solid",
    "line.style_dashed": "dashed",
    "line.style_dotted": "dotted",
    "extend.none": "none",
    "extend.right": "right",
    "extend.left": "left",
    "extend.both": "both",
    "order.ascending": "asc",
    "order.descending": "desc",
    "currency.USD": "USD",
    "currency.USDT": "USDT",
    "currency.NONE": "NONE",
}
for _cn, _chx in PINE_COLORS.items():
    _PINE_CONST_MEMBERS[f"color.{_cn}"] = _chx


class _PineTranspiler:
    def __init__(
        self,
        program: PProgram,
        param_overrides: Dict[str, Any],
        dep_ctx: Optional[Dict[str, Any]] = None,
    ):
        self.program = program
        self.param_overrides = param_overrides
        self.dep_ctx = dep_ctx
        self.var_decls: Set[str] = set()
        self.indexed_vars: Set[str] = set()
        self.all_assigned: Set[str] = set()
        self.user_funcs: Dict[str, PFuncDef] = {}
        self.udt_defs: Dict[str, PTypeDef] = {}
        self.state_inits: List[str] = []
        self.htf_precomps: List[str] = []
        self.next_cid = 0
        self.next_tmp = 0
        self.in_func_scope: Optional[Set[str]] = None

    def _new_cid(self) -> int:
        c = self.next_cid
        self.next_cid += 1
        return c

    def _new_tmp(self) -> str:
        t = f"_tmp_{self.next_tmp}"
        self.next_tmp += 1
        return t

    def _safe(self, nm: str) -> str:
        return "_" if nm == "_" else f"u_{nm}"

    def _scan(self, stmts: List[Any]) -> None:
        for st in stmts:
            if isinstance(st, PVarDecl):
                self.var_decls.add(st.name)
                self.all_assigned.add(st.name)
                self._scan_expr(st.expr)
            elif isinstance(st, PAssign):
                self.all_assigned.add(st.name)
                self._scan_expr(st.expr)
            elif isinstance(st, PReassign):
                self.all_assigned.add(st.name)
                self._scan_expr(st.expr)
            elif isinstance(st, PAttrAssign):
                self._scan_expr(st.target)
                self._scan_expr(st.expr)
            elif isinstance(st, PTypeDef):
                self.udt_defs[st.name] = st
                for _, fdef in st.fields:
                    if fdef is not None:
                        self._scan_expr(fdef)
            elif isinstance(st, PDestructAssign):
                for nm in st.names:
                    if nm != "_":
                        self.all_assigned.add(nm)
                self._scan_expr(st.expr)
            elif isinstance(st, PFuncDef):
                self.user_funcs[st.name] = st
            elif isinstance(st, PIfExpr):
                for c, b in st.branches:
                    self._scan_expr(c)
                    self._scan(b)
                self._scan(st.else_body)
            elif isinstance(st, PSwitchExpr):
                if st.discriminant is not None:
                    self._scan_expr(st.discriminant)
                for c, b in st.cases:
                    if c is not None:
                        self._scan_expr(c)
                    self._scan(b)
            elif isinstance(st, PForStmt):
                if st.var_name != "_":
                    self.all_assigned.add(st.var_name)
                self._scan_expr(st.start_expr)
                self._scan_expr(st.end_expr)
                if st.step_expr is not None:
                    self._scan_expr(st.step_expr)
                self._scan(st.body)
            elif isinstance(st, PForInStmt):
                for vn in st.var_names:
                    if vn != "_":
                        self.all_assigned.add(vn)
                self._scan_expr(st.iter_expr)
                self._scan(st.body)
            elif isinstance(st, PWhileStmt):
                self._scan_expr(st.cond)
                self._scan(st.body)
            elif isinstance(st, PExprStmt):
                self._scan_expr(st.expr)

    def _scan_expr(self, expr: Any) -> None:
        if isinstance(expr, PIndex):
            if isinstance(expr.target, PIdent) and expr.target.name not in PINE_BUILTIN_SERIES:
                self.indexed_vars.add(expr.target.name)
            self._scan_expr(expr.target)
            self._scan_expr(expr.offset)
        elif isinstance(expr, PBinary):
            self._scan_expr(expr.left)
            self._scan_expr(expr.right)
        elif isinstance(expr, PUnary):
            self._scan_expr(expr.operand)
        elif isinstance(expr, PTernary):
            self._scan_expr(expr.cond)
            self._scan_expr(expr.if_true)
            self._scan_expr(expr.if_false)
        elif isinstance(expr, PMember):
            self._scan_expr(expr.obj)
        elif isinstance(expr, PCall):
            self._scan_expr(expr.callee)
            for a in expr.args:
                self._scan_expr(a)
            for _, v in expr.kwargs:
                self._scan_expr(v)
        elif isinstance(expr, PList):
            for it in expr.items:
                self._scan_expr(it)
        elif isinstance(expr, PIfExpr):
            for c, b in expr.branches:
                self._scan_expr(c)
                self._scan(b)
            self._scan(expr.else_body)
        elif isinstance(expr, PSwitchExpr):
            if expr.discriminant is not None:
                self._scan_expr(expr.discriminant)
            for c, b in expr.cases:
                if c is not None:
                    self._scan_expr(c)
                self._scan(b)

    def _emit_udt_def(self, tdef: PTypeDef, out: List[str]) -> None:
        fnames = [fn for fn, _ in tdef.fields]
        slots = ", ".join(repr(fn) for fn in fnames) + ("," if len(fnames) == 1 else "")
        sig = ", ".join(f"{fn}=_UNSET" for fn in fnames)
        out.append(f"    class _UDT_{tdef.name}:")
        out.append(f"        __slots__ = ({slots})")
        out.append(f"        def __init__(self{', ' + sig if sig else ''}):")
        if not tdef.fields:
            out.append("            pass")
        else:
            for fn, fdef in tdef.fields:
                def_code = self._emit_expr(fdef) if fdef is not None else "_nan"
                out.append(f"            self.{fn} = ({def_code}) if {fn} is _UNSET else {fn}")
        copy_args = ", ".join(f"self.{fn}" for fn in fnames)
        out.append(f"        def copy(self): return _UDT_{tdef.name}({copy_args})")

    def compile_to_python(self) -> str:
        self._scan(self.program.body)

        udt_lines: List[str] = []
        func_lines: List[str] = []
        init_var_lines: List[str] = []
        body_lines: List[str] = []

        # Emit User-Defined Types (UDTs)
        for tdef in self.udt_defs.values():
            self._emit_udt_def(tdef, udt_lines)

        # Emit user-defined functions
        for fdef in self.user_funcs.values():
            self._emit_func_def(fdef, func_lines)

        # Emit top-level statements:
        # `var x = expr` executes IN PLACE on bar 0 (`if _i == 0:`), matching exact Pine Script v5 semantics!
        for st in self.program.body:
            if isinstance(st, (PFuncDef, PTypeDef)):
                continue
            if isinstance(st, PVarDecl):
                body_lines.append("        if _i == 0:")
                if isinstance(st.expr, PIfExpr):
                    self._emit_val_if(st.expr, self._safe(st.name), body_lines, indent="            ")
                elif isinstance(st.expr, PSwitchExpr):
                    self._emit_val_switch(st.expr, self._safe(st.name), body_lines, indent="            ")
                else:
                    body_lines.append(f"            {self._safe(st.name)} = {self._emit_expr(st.expr)}")
            else:
                self._emit_stmt(st, body_lines, indent="        ", top_level=True)

        for vname in sorted(self.indexed_vars):
            init_var_lines.append(f"    _hist_{vname} = _np.full(_n, _nan, dtype=_np.float64)")

        for vname in sorted(self.all_assigned):
            init_var_lines.append(f"    {self._safe(vname)} = _nan")

        hist_save_lines = [
            f"        _hist_{vname}[_i] = float({self._safe(vname)}) if isinstance({self._safe(vname)}, (int, float, bool)) else _nan"
            for vname in sorted(self.indexed_vars)
        ]

        code_parts = [
            "def _pinescript_exec(_rt, _np, _math, _S):",
            "    _o, _h, _l, _c, _v, _t = _rt.o, _rt.h, _rt.l, _rt.c, _rt.v, _rt.t",
            "    _n = _rt.n",
            "    _nan = float('nan')",
            "    _UNSET = object()",
            "    _isna = _S['isna']",
            "    _pbool = _S['pbool']",
            "    _nz = _S['nz']",
            "    _div = _S['div']",
            "    _pmax = _S['pmax']",
            "    _pmin = _S['pmin']",
            "    _pavg = _S['pavg']",
            "    _psign = _S['psign']",
            "    _weights = _rt.weights",
            "    _cc = _rt.cancel_check",
            "    _pc = _rt.progress_cb",
            "    _Cancelled = _S['Cancelled']",
            "    if _n == 0: return",
            "    _i = 0",
            "    _b_open = float(_o[0]); _b_high = float(_h[0]); _b_low = float(_l[0]); _b_close = float(_c[0]); _b_volume = float(_v[0]); _b_time = float(_t[0])",
        ]
        code_parts.extend(udt_lines)
        code_parts.extend(func_lines)
        code_parts.extend(self.state_inits)
        code_parts.extend(self.htf_precomps)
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
                "        _rt.step_bar_exits()",
            ]
        )
        code_parts.extend(body_lines)
        code_parts.extend(hist_save_lines)
        code_parts.append("        _weights[_i] = _rt.pos_weight")
        return "\n".join(code_parts)

    def _emit_func_def(self, fdef: PFuncDef, out: List[str]) -> None:
        sig_parts = ["_call_cid"]
        pnames: Set[str] = set()
        for pname, def_expr in fdef.params:
            pnames.add(pname)
            if def_expr is not None:
                sig_parts.append(f"{self._safe(pname)}={self._emit_expr(def_expr, in_init=True)}")
            else:
                sig_parts.append(self._safe(pname))
        out.append(f"    def _uf_{fdef.name}({', '.join(sig_parts)}):")
        prev_scope = self.in_func_scope
        self.in_func_scope = pnames
        if not fdef.body:
            out.append("        return _nan")
        else:
            for idx, st in enumerate(fdef.body):
                is_last = idx == len(fdef.body) - 1
                if is_last and isinstance(st, PExprStmt):
                    out.append(f"        return {self._emit_expr(st.expr)}")
                elif is_last and isinstance(st, (PAssign, PReassign)):
                    self._emit_stmt(st, out, "        ")
                    out.append(f"        return {self._safe(st.name)}")
                elif is_last and isinstance(st, PIfExpr):
                    tmp = self._new_tmp()
                    self._emit_val_if(st, tmp, out, "        ")
                    out.append(f"        return {tmp}")
                else:
                    self._emit_stmt(st, out, "        ")
        self.in_func_scope = prev_scope

    def _emit_val_block(self, stmts: List[Any], target_var: str, out: List[str], indent: str) -> None:
        if not stmts:
            out.append(f"{indent}{target_var} = _nan")
            return
        for idx, st in enumerate(stmts):
            is_last = idx == len(stmts) - 1
            if is_last and isinstance(st, PExprStmt):
                out.append(f"{indent}{target_var} = {self._emit_expr(st.expr)}")
            elif is_last and isinstance(st, (PAssign, PReassign)):
                self._emit_stmt(st, out, indent)
                out.append(f"{indent}{target_var} = {self._safe(st.name)}")
            elif is_last and isinstance(st, PIfExpr):
                self._emit_val_if(st, target_var, out, indent)
            elif is_last and isinstance(st, PSwitchExpr):
                self._emit_val_switch(st, target_var, out, indent)
            else:
                self._emit_stmt(st, out, indent)

    def _emit_val_if(self, node: PIfExpr, target_var: str, out: List[str], indent: str) -> None:
        for idx, (cond, body) in enumerate(node.branches):
            kw = "if" if idx == 0 else "elif"
            out.append(f"{indent}{kw} _pbool({self._emit_expr(cond)}):")
            self._emit_val_block(body, target_var, out, indent + "    ")
        out.append(f"{indent}else:")
        if node.else_body:
            self._emit_val_block(node.else_body, target_var, out, indent + "    ")
        else:
            out.append(f"{indent}    {target_var} = _nan")

    def _emit_val_switch(self, node: PSwitchExpr, target_var: str, out: List[str], indent: str) -> None:
        disc_var = None
        if node.discriminant is not None:
            disc_var = self._new_tmp()
            out.append(f"{indent}{disc_var} = {self._emit_expr(node.discriminant)}")
        first = True
        has_default = False
        for case_expr, body in node.cases:
            if case_expr is None:
                has_default = True
                out.append(f"{indent}else:")
                self._emit_val_block(body, target_var, out, indent + "    ")
                break
            kw = "if" if first else "elif"
            first = False
            if disc_var is not None:
                out.append(f"{indent}{kw} ({disc_var} == ({self._emit_expr(case_expr)})):")
            else:
                out.append(f"{indent}{kw} _pbool({self._emit_expr(case_expr)}):")
            self._emit_val_block(body, target_var, out, indent + "    ")
        if not has_default and not first:
            out.append(f"{indent}else:")
            out.append(f"{indent}    {target_var} = _nan")

    def _emit_stmt(self, st: Any, out: List[str], indent: str, top_level: bool = False) -> None:
        if isinstance(st, PVarDecl):
            out.append(f"{indent}{self._safe(st.name)} = {self._emit_expr(st.expr)}")
        elif isinstance(st, PAssign):
            if top_level and st.name in self.param_overrides:
                out.append(f"{indent}{self._safe(st.name)} = {repr(self.param_overrides[st.name])}")
            elif isinstance(st.expr, PIfExpr):
                self._emit_val_if(st.expr, self._safe(st.name), out, indent)
            elif isinstance(st.expr, PSwitchExpr):
                self._emit_val_switch(st.expr, self._safe(st.name), out, indent)
            else:
                out.append(f"{indent}{self._safe(st.name)} = {self._emit_expr(st.expr)}")
        elif isinstance(st, PReassign):
            target = self._safe(st.name)
            if isinstance(st.expr, PIfExpr):
                if st.op == ":=":
                    self._emit_val_if(st.expr, target, out, indent)
                else:
                    rhs_v = self._new_tmp()
                    self._emit_val_if(st.expr, rhs_v, out, indent)
                    out.append(f"{indent}{target} = _div({target}, {rhs_v})" if st.op == "/=" else f"{indent}{target} = ({target} {st.op[0]} {rhs_v})")
            elif isinstance(st.expr, PSwitchExpr):
                if st.op == ":=":
                    self._emit_val_switch(st.expr, target, out, indent)
                else:
                    rhs_v = self._new_tmp()
                    self._emit_val_switch(st.expr, rhs_v, out, indent)
                    out.append(f"{indent}{target} = _div({target}, {rhs_v})" if st.op == "/=" else f"{indent}{target} = ({target} {st.op[0]} {rhs_v})")
            elif st.op == ":=":
                out.append(f"{indent}{target} = {self._emit_expr(st.expr)}")
            elif st.op == "/=":
                out.append(f"{indent}{target} = _div({target}, {self._emit_expr(st.expr)})")
            else:
                base_op = st.op[0]
                out.append(f"{indent}{target} = ({target} {base_op} ({self._emit_expr(st.expr)}))")
        elif isinstance(st, PAttrAssign):
            obj_tmp = self._new_tmp()
            out.append(f"{indent}{obj_tmp} = {self._emit_expr(st.target.obj)}")
            attr = st.target.attr
            if isinstance(st.expr, PIfExpr):
                rhs_v = self._new_tmp()
                self._emit_val_if(st.expr, rhs_v, out, indent)
            elif isinstance(st.expr, PSwitchExpr):
                rhs_v = self._new_tmp()
                self._emit_val_switch(st.expr, rhs_v, out, indent)
            else:
                rhs_v = f"({self._emit_expr(st.expr)})"
            if st.op == ":=":
                out.append(f"{indent}{obj_tmp}.{attr} = {rhs_v}")
            elif st.op == "/=":
                out.append(f"{indent}{obj_tmp}.{attr} = _div({obj_tmp}.{attr}, {rhs_v})")
            else:
                base_op = st.op[0]
                out.append(f"{indent}{obj_tmp}.{attr} = ({obj_tmp}.{attr} {base_op} {rhs_v})")
        elif isinstance(st, PDestructAssign):
            targets = ", ".join(self._safe(nm) for nm in st.names)
            out.append(f"{indent}{targets} = {self._emit_expr(st.expr)}")
        elif isinstance(st, PIfExpr):
            for idx, (cond, body) in enumerate(st.branches):
                kw = "if" if idx == 0 else "elif"
                out.append(f"{indent}{kw} _pbool({self._emit_expr(cond)}):")
                if not body:
                    out.append(f"{indent}    pass")
                else:
                    for sub in body:
                        self._emit_stmt(sub, out, indent + "    ")
            if st.else_body:
                out.append(f"{indent}else:")
                for sub in st.else_body:
                    self._emit_stmt(sub, out, indent + "    ")
        elif isinstance(st, PSwitchExpr):
            tmp = self._new_tmp()
            self._emit_val_switch(st, tmp, out, indent)
        elif isinstance(st, PForStmt):
            v = self._new_tmp() if st.var_name == "_" else self._safe(st.var_name)
            s_ex = self._emit_expr(st.start_expr)
            e_ex = self._emit_expr(st.end_expr)
            if st.step_expr is not None:
                st_ex = self._emit_expr(st.step_expr)
                st_tmp = self._new_tmp()
                out.append(f"{indent}{st_tmp} = int({st_ex})")
                out.append(f"{indent}for {v} in range(int({s_ex}), int({e_ex}) + (1 if {st_tmp} >= 0 else -1), {st_tmp} or 1):")
            else:
                s_tmp, e_tmp = self._new_tmp(), self._new_tmp()
                out.append(f"{indent}{s_tmp}, {e_tmp} = int({s_ex}), int({e_ex})")
                out.append(f"{indent}for {v} in (range({s_tmp}, {e_tmp} + 1) if {s_tmp} <= {e_tmp} else range({s_tmp}, {e_tmp} - 1, -1)):")
            if not st.body:
                out.append(f"{indent}    pass")
            else:
                for sub in st.body:
                    self._emit_stmt(sub, out, indent + "    ")
        elif isinstance(st, PForInStmt):
            it_ex = self._emit_expr(st.iter_expr)
            if len(st.var_names) == 2:
                v0 = self._new_tmp() if st.var_names[0] == "_" else self._safe(st.var_names[0])
                v1 = self._new_tmp() if st.var_names[1] == "_" else self._safe(st.var_names[1])
                out.append(f"{indent}for {v0}, {v1} in enumerate({it_ex}):")
            else:
                v0 = self._new_tmp() if st.var_names[0] == "_" else self._safe(st.var_names[0])
                out.append(f"{indent}for {v0} in ({it_ex}):")
            if not st.body:
                out.append(f"{indent}    pass")
            else:
                for sub in st.body:
                    self._emit_stmt(sub, out, indent + "    ")
        elif isinstance(st, PWhileStmt):
            guard = self._new_tmp()
            out.append(f"{indent}{guard} = 0")
            out.append(f"{indent}while _pbool({self._emit_expr(st.cond)}) and {guard} < 5000:")
            out.append(f"{indent}    {guard} += 1")
            for sub in st.body:
                self._emit_stmt(sub, out, indent + "    ")
        elif isinstance(st, PBreakStmt):
            out.append(f"{indent}break")
        elif isinstance(st, PContinueStmt):
            out.append(f"{indent}continue")
        elif isinstance(st, PExprStmt):
            out.append(f"{indent}{self._emit_expr(st.expr)}")

    def _state_ref(self, cid: int, factory_key: str) -> str:
        if self.in_func_scope is not None:
            return f"_rt.get_state((_call_cid, {cid}), _S[{repr(factory_key)}])"
        self.state_inits.append(f"    _st_{cid} = _S[{repr(factory_key)}]()")
        return f"_st_{cid}"

    def _emit_expr(self, expr: Any, in_init: bool = False) -> str:
        if isinstance(expr, PLiteral):
            if isinstance(expr.value, float) and math.isnan(expr.value):
                return "_nan"
            return repr(expr.value)

        if isinstance(expr, PIdent):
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
            if nm == "last_bar_index":
                return "(_n - 1)"
            if nm == "hl2":
                return "((_b_high + _b_low) * 0.5)"
            if nm == "hlc3":
                return "((_b_high + _b_low + _b_close) / 3.0)"
            if nm == "ohlc4":
                return "((_b_open + _b_high + _b_low + _b_close) * 0.25)"
            if nm == "hlcc4":
                return "((_b_high + _b_low + _b_close + _b_close) * 0.25)"
            if nm in ("year", "month", "dayofmonth", "dayofweek", "hour", "minute", "second"):
                return f"_S['tpart'](_b_time, {repr(nm)})"
            return self._safe(nm)

        if isinstance(expr, PMember):
            dotted = _callee_dotted_name(expr)
            if dotted in _PINE_CONST_MEMBERS:
                return repr(_PINE_CONST_MEMBERS[dotted])
            if dotted == "strategy.position_size":
                return "_rt.pos_weight"
            if dotted == "strategy.position_avg_price":
                return "_rt.pos_avg_price"
            if dotted == "strategy.opentrades":
                return "_rt.open_entries"
            if dotted == "strategy.closedtrades":
                return "_rt.closed_trades"
            if dotted == "strategy.equity":
                return "_rt.est_equity"
            if dotted == "strategy.initial_capital":
                return "_rt.initial_capital"
            if dotted == "strategy.netprofit":
                return "(_rt.est_equity - _rt.initial_capital)"
            if dotted == "ta.tr":
                return "(_b_high - _b_low if _i == 0 else max(_b_high - _b_low, abs(_b_high - float(_c[_i - 1])), abs(_b_low - float(_c[_i - 1]))))"
            if dotted == "ta.vwap":
                cid = self._new_cid()
                st = self._state_ref(cid, "VWAP")
                return f"{st}.step(_b_high, _b_low, _b_close, _b_volume)"
            if dotted == "ta.obv":
                cid = self._new_cid()
                st = self._state_ref(cid, "OBV")
                return f"{st}.step(_b_close, _b_volume)"
            if dotted == "barstate.isfirst":
                return "(_i == 0)"
            if dotted == "barstate.islast":
                return "(_i == _n - 1)"
            if dotted in ("barstate.isconfirmed", "barstate.ishistory"):
                return "True"
            if dotted == "barstate.isrealtime":
                return "False"
            if dotted == "syminfo.mintick":
                return "0.01"
            if dotted in ("syminfo.ticker", "syminfo.tickerid"):
                return "'BTCUSDT'"
            if dotted == "syminfo.pointvalue":
                return "1.0"
            if dotted == "timeframe.period":
                return "_rt.tf_label"
            if dotted == "timeframe.isintraday":
                return "(_rt.tf_sec < 86400)"
            if dotted == "timeframe.isdaily":
                return "(_rt.tf_sec == 86400)"
            if dotted == "timeframe.isweekly":
                return "(_rt.tf_sec == 604800)"
            return f"getattr({self._emit_expr(expr.obj, in_init)}, {repr(expr.attr)}, _nan)"

        if isinstance(expr, PList):
            return "[" + ", ".join(self._emit_expr(it, in_init) for it in expr.items) + "]"

        if isinstance(expr, PUnary):
            inner = self._emit_expr(expr.operand, in_init)
            if expr.op == "not":
                return f"(not _pbool({inner}))"
            return f"({expr.op}({inner}))"

        if isinstance(expr, PBinary):
            l = self._emit_expr(expr.left, in_init)
            r = self._emit_expr(expr.right, in_init)
            if expr.op == "and":
                return f"(_pbool({l}) and _pbool({r}))"
            if expr.op == "or":
                return f"(_pbool({l}) or _pbool({r}))"
            if expr.op == "/":
                return f"_div({l}, {r})"
            return f"(({l}) {expr.op} ({r}))"

        if isinstance(expr, PTernary):
            c = self._emit_expr(expr.cond, in_init)
            t = self._emit_expr(expr.if_true, in_init)
            f = self._emit_expr(expr.if_false, in_init)
            return f"(({t}) if _pbool({c}) else ({f}))"

        if isinstance(expr, PIndex):
            off = self._emit_expr(expr.offset, in_init)
            if isinstance(expr.target, PIdent):
                nm = expr.target.name
                arr_map = {"open": "_o", "high": "_h", "low": "_l", "close": "_c", "volume": "_v", "time": "_t"}
                if nm in arr_map:
                    arr = arr_map[nm]
                    return f"(float({arr}[_i - int({off})]) if _i >= int({off}) else _nan)"
                if nm in self.indexed_vars:
                    return f"(float(_hist_{nm}[_i - int({off})]) if (_i >= int({off}) and int({off}) > 0) else ({self._safe(nm)} if int({off}) == 0 else _nan))"
            cid = self._new_cid()
            st = self._state_ref(cid, "Ref")
            return f"{st}.step({self._emit_expr(expr.target, in_init)}, int({off}))"

        if isinstance(expr, PCall):
            return self._emit_call(expr, in_init)

        raise PineScriptError(f"不支持的 Pine 表达式节点: {type(expr).__name__}")

    def _emit_kwargs_dict(self, kwargs: List[Tuple[str, Any]], in_init: bool = False) -> str:
        if not kwargs:
            return "{}"
        return "{" + ", ".join(f"{repr(k)}: {self._emit_expr(v, in_init)}" for k, v in kwargs) + "}"

    def _emit_plot_kwargs_dict(
        self,
        kwargs: List[Tuple[str, Any]],
        pos_args: List[Any],
        pos_names: List[str],
        target_expr: Any,
        in_init: bool = False,
    ) -> str:
        combined: List[Tuple[str, Any]] = []
        for idx, val in enumerate(pos_args):
            if idx < len(pos_names):
                combined.append((pos_names[idx], val))
        combined.extend(kwargs)
        pairs = []
        for k, v in combined:
            if (
                self.dep_ctx is not None
                and k in ("title", "name", "label")
                and isinstance(v, PLiteral)
                and isinstance(v.value, str)
            ):
                resolved = _resolve_pine_title(v.value, target_expr, self.dep_ctx)
                pairs.append(f"{repr(k)}: {repr(resolved)}")
            else:
                pairs.append(f"{repr(k)}: {self._emit_expr(v, in_init)}")
        return "{" + ", ".join(pairs) + "}"

    def _emit_call(self, call: PCall, in_init: bool = False) -> str:
        fn = _callee_dotted_name(call.callee)
        fn_low = fn.lower()
        args = [self._emit_expr(a, in_init) for a in call.args]
        kw_map = {k: self._emit_expr(v, in_init) for k, v in call.kwargs}

        # User-defined function
        if fn in self.user_funcs:
            cid = self._new_cid()
            call_args = [str(cid)] + args + [f"{self._safe(k)}={v}" for k, v in kw_map.items()]
            return f"_uf_{fn}({', '.join(call_args)})"

        # --- input.* ---
        if fn_low in ("input", "input.int", "input.float", "input.bool", "input.string", "input.source", "input.color", "input.timeframe", "input.session"):
            defv = kw_map.get("defval", args[0] if args else "_nan")
            return f"({defv})"

        # --- Header declarations ---
        if fn_low in ("indicator", "study"):
            kw = self._emit_plot_kwargs_dict(call.kwargs, call.args, ["title", "shorttitle", "overlay"], None, in_init)
            return f"_rt.decl_indicator(**{kw})"
        if fn_low == "strategy":
            kw = self._emit_plot_kwargs_dict(call.kwargs, call.args, ["title", "shorttitle", "overlay"], None, in_init)
            return f"_rt.decl_strategy(**{kw})"

        # --- Core helpers ---
        if fn_low == "nz":
            x = args[0] if args else "_nan"
            rep = args[1] if len(args) >= 2 else kw_map.get("replacement", "0.0")
            return f"_nz({x}, {rep})"
        if fn_low == "na":
            return f"_isna({args[0]})" if args else "_nan"
        if fn_low == "fixnan":
            cid = self._new_cid()
            st = self._state_ref(cid, "FixNan")
            return f"{st}.step({args[0]})"
        if fn_low in ("int", "float", "bool", "string"):
            if not args:
                return "_nan"
            if fn_low == "bool":
                return f"_pbool({args[0]})"
            if fn_low == "int":
                return f"(int({args[0]}) if not _isna({args[0]}) else _nan)"
            if fn_low == "float":
                return f"float({args[0]})"
            return f"str({args[0]})"

        # --- math.* ---
        if fn_low in ("math.abs", "abs"):
            return f"abs({args[0]})"
        if fn_low in ("math.max", "max"):
            return f"_pmax({', '.join(args)})"
        if fn_low in ("math.min", "min"):
            return f"_pmin({', '.join(args)})"
        if fn_low in ("math.avg", "avg"):
            return f"_pavg({', '.join(args)})"
        if fn_low in ("math.sqrt", "sqrt"):
            return f"(_math.sqrt({args[0]}) if (not _isna({args[0]}) and {args[0]} >= 0) else _nan)"
        if fn_low in ("math.pow", "pow"):
            return f"(_nan if (_isna({args[0]}) or _isna({args[1]})) else pow({args[0]}, {args[1]}))"
        if fn_low in ("math.log", "log"):
            return f"(_math.log({args[0]}) if (not _isna({args[0]}) and {args[0]} > 0) else _nan)"
        if fn_low in ("math.log10", "log10"):
            return f"(_math.log10({args[0]}) if (not _isna({args[0]}) and {args[0]} > 0) else _nan)"
        if fn_low in ("math.exp", "exp"):
            return f"(_nan if _isna({args[0]}) else _math.exp({args[0]}))"
        if fn_low in ("math.round", "round"):
            prec = args[1] if len(args) >= 2 else None
            if prec:
                return f"(_nan if _isna({args[0]}) else round({args[0]}, int({prec})))"
            return f"(_nan if _isna({args[0]}) else round({args[0]}))"
        if fn_low in ("math.floor", "floor"):
            return f"(_nan if _isna({args[0]}) else _math.floor({args[0]}))"
        if fn_low in ("math.ceil", "ceil"):
            return f"(_nan if _isna({args[0]}) else _math.ceil({args[0]}))"
        if fn_low in ("math.sign", "sign"):
            return f"_psign({args[0]})"
        if fn_low in ("math.sin", "math.cos", "math.tan"):
            mfn = fn_low.split(".")[1]
            return f"(_nan if _isna({args[0]}) else _math.{mfn}({args[0]}))"
        if fn_low == "math.sum":
            cid = self._new_cid()
            st = self._state_ref(cid, "Win")
            return f"{st}.sum(float({args[0]}), int({args[1]}))"

        # --- color.* ---
        if fn_low == "color.new":
            t = args[1] if len(args) >= 2 else kw_map.get("transp", "0")
            return f"_S['color_new']({args[0]}, {t})"
        if fn_low == "color.rgb":
            t = args[3] if len(args) >= 4 else kw_map.get("transp", "0")
            return f"_S['color_rgb']({args[0]}, {args[1]}, {args[2]}, {t})"
        if fn_low == "color.from_gradient":
            return f"_S['color_grad']({', '.join(args[:5])})"

        # --- runtime.* ---
        if fn_low == "runtime.error":
            msg = args[0] if args else "'Runtime error'"
            return f"_S['rt_error']({msg})"

        # --- str.* ---
        if fn_low in ("str.tostring", "tostring"):
            if not args:
                return "''"
            fmt = args[1] if len(args) >= 2 else kw_map.get("format", "None")
            return f"_S['tostring']({args[0]}, {fmt})"
        if fn_low == "str.format":
            return f"str({args[0]})" if args else "''"

        # --- time / timeframe ---
        if fn_low == "timestamp":
            return f"_S['timestamp']({', '.join(args)})"
        if fn_low == "timeframe.in_seconds":
            if args:
                return f"_S['parse_tf']({args[0]})"
            return "_rt.tf_sec"
        if fn_low in ("year", "month", "dayofmonth", "dayofweek", "hour", "minute", "second"):
            ts = args[0] if args else "_b_time"
            return f"_S['tpart']({ts}, {repr(fn_low)})"

        # --- array.* ---
        if fn_low.startswith("array."):
            sub = fn_low.split(".", 1)[1]
            if sub == "from":
                return f"_S['array'].from_({', '.join(args)})"
            if sub == "new":
                sz = args[0] if len(args) >= 1 else kw_map.get("size", "0")
                init = args[1] if len(args) >= 2 else kw_map.get("initial_value", "_nan")
                return f"_S['array'].new({sz}, {init})"
            return f"_S['array'].{sub}({', '.join(args)})"

        # --- ta.* (TradingView Pine v5 Technical Analysis Library) ---
        ta_fn = fn_low[3:] if fn_low.startswith("ta.") else fn_low

        if ta_fn == "ema":
            cid = self._new_cid()
            st = self._state_ref(cid, "EMA")
            return f"{st}.step(float({args[0]}), int({args[1]}))"
        if ta_fn == "sma":
            cid = self._new_cid()
            st = self._state_ref(cid, "Win")
            return f"{st}.sma(float({args[0]}), int({args[1]}))"
        if ta_fn == "rma":
            cid = self._new_cid()
            st = self._state_ref(cid, "RMA")
            return f"{st}.step(float({args[0]}), int({args[1]}))"
        if ta_fn == "wma":
            cid = self._new_cid()
            st = self._state_ref(cid, "Win")
            return f"{st}.wma(float({args[0]}), int({args[1]}))"
        if ta_fn == "hma":
            cid = self._new_cid()
            st = self._state_ref(cid, "HMA")
            return f"{st}.step(float({args[0]}), int({args[1]}))"
        if ta_fn == "vwma":
            cid = self._new_cid()
            st = self._state_ref(cid, "VWMA")
            return f"{st}.step(float({args[0]}), _b_volume, int({args[1]}))"
        if ta_fn == "tr":
            return "(_b_high - _b_low if _i == 0 else max(_b_high - _b_low, abs(_b_high - float(_c[_i - 1])), abs(_b_low - float(_c[_i - 1]))))"
        if ta_fn == "atr":
            cid = self._new_cid()
            st = self._state_ref(cid, "RMA")
            tr_expr = "(_b_high - _b_low if _i == 0 else max(_b_high - _b_low, abs(_b_high - float(_c[_i - 1])), abs(_b_low - float(_c[_i - 1]))))"
            return f"{st}.step({tr_expr}, int({args[0]}))"
        if ta_fn == "rsi":
            cid = self._new_cid()
            st = self._state_ref(cid, "RSI")
            return f"{st}.step(float({args[0]}), int({args[1]}))"
        if ta_fn == "macd":
            cid = self._new_cid()
            st = self._state_ref(cid, "MACD")
            f_len = args[1] if len(args) >= 2 else "12"
            s_len = args[2] if len(args) >= 3 else "26"
            sig_len = args[3] if len(args) >= 4 else "9"
            return f"{st}.step(float({args[0]}), int({f_len}), int({s_len}), int({sig_len}), True)"
        if ta_fn == "bb":
            cid = self._new_cid()
            st = self._state_ref(cid, "BOLL")
            # Pine v5 returns [middle, upper, lower]!
            return f"(lambda _b: (_b[1], _b[0], _b[2]))({st}.step(float({args[0]}), int({args[1]}), float({args[2]})))"
        if ta_fn == "bbw":
            cid = self._new_cid()
            st = self._state_ref(cid, "BOLL")
            return f"(lambda _b: _div(_b[0] - _b[2], _b[1]))({st}.step(float({args[0]}), int({args[1]}), float({args[2]})))"
        if ta_fn == "kc":
            cid = self._new_cid()
            st = self._state_ref(cid, "KC")
            use_tr = kw_map.get("useTrueRange", args[3] if len(args) >= 4 else "True")
            return f"{st}.step(float({args[0]}), _b_high, _b_low, _b_close, int({args[1]}), float({args[2]}), _pbool({use_tr}))"
        if ta_fn == "supertrend":
            cid = self._new_cid()
            st = self._state_ref(cid, "SuperTrend")
            return f"{st}.step(_b_high, _b_low, _b_close, float({args[0]}), int({args[1]}))"
        if ta_fn == "dmi":
            cid = self._new_cid()
            st = self._state_ref(cid, "DMI")
            return f"{st}.step(_b_high, _b_low, _b_close, int({args[0]}), int({args[1]}))"
        if ta_fn == "sar":
            cid = self._new_cid()
            st = self._state_ref(cid, "SAR")
            s0 = args[0] if len(args) >= 1 else "0.02"
            s1 = args[1] if len(args) >= 2 else "0.02"
            s2 = args[2] if len(args) >= 3 else "0.2"
            return f"{st}.step(_b_high, _b_low, float({s0}), float({s1}), float({s2}))"
        if ta_fn == "stoch":
            cid = self._new_cid()
            st = self._state_ref(cid, "Stoch")
            return f"{st}.step(float({args[0]}), float({args[1]}), float({args[2]}), int({args[3]}))"
        if ta_fn == "cci":
            cid = self._new_cid()
            st = self._state_ref(cid, "CCI")
            return f"{st}.step(float({args[0]}), int({args[1]}))"
        if ta_fn == "mfi":
            cid = self._new_cid()
            st = self._state_ref(cid, "MFI")
            return f"{st}.step(float({args[0]}), _b_volume, int({args[1]}))"
        if ta_fn == "highest":
            cid = self._new_cid()
            st = self._state_ref(cid, "Win")
            if len(args) == 1:
                return f"{st}.highest(_b_high, int({args[0]}))"
            return f"{st}.highest(float({args[0]}), int({args[1]}))"
        if ta_fn == "lowest":
            cid = self._new_cid()
            st = self._state_ref(cid, "Win")
            if len(args) == 1:
                return f"{st}.lowest(_b_low, int({args[0]}))"
            return f"{st}.lowest(float({args[0]}), int({args[1]}))"
        if ta_fn in ("stdev", "std"):
            cid = self._new_cid()
            st = self._state_ref(cid, "Win")
            return f"{st}.std(float({args[0]}), int({args[1]}))"
        if ta_fn == "variance":
            cid = self._new_cid()
            st = self._state_ref(cid, "Win")
            return f"({st}.std(float({args[0]}), int({args[1]})) ** 2)"
        if ta_fn == "cum":
            cid = self._new_cid()
            st = self._state_ref(cid, "Cum")
            return f"{st}.step(float({args[0]}))"
        if ta_fn == "change":
            cid = self._new_cid()
            st = self._state_ref(cid, "Ref")
            off = args[1] if len(args) >= 2 else "1"
            return f"(float({args[0]}) - {st}.step(float({args[0]}), int({off})))"
        if ta_fn == "mom":
            cid = self._new_cid()
            st = self._state_ref(cid, "Ref")
            return f"(float({args[0]}) - {st}.step(float({args[0]}), int({args[1]})))"
        if ta_fn == "roc":
            cid = self._new_cid()
            st = self._state_ref(cid, "Ref")
            return f"_S['roc'](float({args[0]}), {st}.step(float({args[0]}), int({args[1]})))"
        if ta_fn == "rising":
            cid = self._new_cid()
            st = self._state_ref(cid, "Win")
            return f"(float({args[0]}) > {st}.highest(float({args[0]}), int({args[1]})))"
        if ta_fn == "falling":
            cid = self._new_cid()
            st = self._state_ref(cid, "Win")
            return f"(float({args[0]}) < {st}.lowest(float({args[0]}), int({args[1]})))"
        if ta_fn == "crossover":
            cid = self._new_cid()
            st = self._state_ref(cid, "Cross")
            return f"{st}.up(float({args[0]}), float({args[1]}))"
        if ta_fn == "crossunder":
            cid = self._new_cid()
            st = self._state_ref(cid, "Cross")
            return f"{st}.down(float({args[0]}), float({args[1]}))"
        if ta_fn == "cross":
            cid = self._new_cid()
            st = self._state_ref(cid, "Cross")
            return f"{st}.either(float({args[0]}), float({args[1]}))"
        if ta_fn == "barssince":
            cid = self._new_cid()
            st = self._state_ref(cid, "BarsSince")
            return f"{st}.step(_pbool({args[0]}))"
        if ta_fn == "valuewhen":
            cid = self._new_cid()
            st = self._state_ref(cid, "ValueWhen")
            occ = args[2] if len(args) >= 3 else "0"
            return f"{st}.step(_pbool({args[0]}), float({args[1]}), int({occ}))"
        if ta_fn == "vwap":
            cid = self._new_cid()
            st = self._state_ref(cid, "VWAP")
            return f"{st}.step(_b_high, _b_low, _b_close, _b_volume)"
        if ta_fn == "pivothigh":
            cid = self._new_cid()
            st = self._state_ref(cid, "Pivot")
            if len(args) == 2:
                return f"{st}.high(_b_high, int({args[0]}), int({args[1]}))"
            return f"{st}.high(float({args[0]}), int({args[1]}), int({args[2]}))"
        if ta_fn == "pivotlow":
            cid = self._new_cid()
            st = self._state_ref(cid, "Pivot")
            if len(args) == 2:
                return f"{st}.low(_b_low, int({args[0]}), int({args[1]}))"
            return f"{st}.low(float({args[0]}), int({args[1]}), int({args[2]}))"

        # --- request.security (same-symbol HTF resampling with zero lookahead!) ---
        if fn_low in ("request.security", "security") and len(call.args) >= 3:
            cid = self._new_cid()
            tf_arg = args[1]
            expr_ast = call.args[2]
            # Evaluate expr_ast on resampled HTF bars via a lightweight pre-execution helper
            sub_prog = PProgram([PAssign("__sec_out__", expr_ast, call.line)])
            # Include any top-level scalar params so expressions like `ta.ema(close, htfLen)` resolve!
            param_assigns = [
                st for st in self.program.body
                if isinstance(st, PAssign) and (
                    st.name in self.param_overrides
                    or _eval_pine_const(st.expr) is not None
                    or (isinstance(st.expr, PCall) and _extract_input_call_meta(st.expr) is not None)
                )
            ]
            sub_prog = PProgram(param_assigns + [PAssign("__sec_out__", expr_ast, call.line)])
            sub_tr = _PineTranspiler(sub_prog, self.param_overrides)
            sub_src = sub_tr.compile_to_python()
            self.htf_precomps.append(
                f"    _htf_arr_{cid} = _S['eval_htf'](_rt, {tf_arg}, {repr(sub_src)}, _np, _math, _S)"
            )
            return f"float(_htf_arr_{cid}[_i])"

        # --- Plotting & Alerts ---
        if fn_low == "plot":
            cid = self._new_cid()
            val = args[0] if args else kw_map.get("series", "_nan")
            target_expr = call.args[0] if call.args else next((v for k, v in call.kwargs if k == "series"), None)
            kw = self._emit_plot_kwargs_dict(
                call.kwargs,
                call.args[1:],
                ["title", "color", "linewidth", "style"],
                target_expr,
                in_init,
            )
            return f"_rt.record_plot({cid}, {val}, {kw})"

        if fn_low == "hline":
            cid = self._new_cid()
            px = args[0] if args else kw_map.get("price", "0.0")
            target_expr = call.args[0] if call.args else next((v for k, v in call.kwargs if k == "price"), None)
            kw = self._emit_plot_kwargs_dict(
                call.kwargs,
                call.args[1:],
                ["title", "color", "linestyle", "linewidth"],
                target_expr,
                in_init,
            )
            return f"_rt.record_hline({cid}, {px}, {kw})"

        if fn_low == "fill":
            cid = self._new_cid()
            p1 = args[0] if len(args) >= 1 else kw_map.get("plot1", "None")
            p2 = args[1] if len(args) >= 2 else kw_map.get("plot2", "None")
            kw = self._emit_plot_kwargs_dict(call.kwargs, call.args[2:], ["color", "title"], None, in_init)
            return f"_rt.record_fill({cid}, {p1}, {p2}, {kw})"

        if fn_low in ("plotshape", "plotchar"):
            cond = args[0] if args else kw_map.get("series", "False")
            kw = self._emit_plot_kwargs_dict(
                call.kwargs,
                call.args[1:],
                ["title", "style", "location", "color", "offset", "text", "textcolor"],
                None,
                in_init,
            )
            return f"_rt.record_plotshape({cond}, {kw})"

        if fn_low in ("bgcolor", "barcolor", "plotcandle", "plotbar"):
            return "None"

        if fn_low == "label.new":
            x_ex = args[0] if len(args) >= 1 else kw_map.get("x", "_i")
            y_ex = args[1] if len(args) >= 2 else kw_map.get("y", "_b_close")
            txt_ex = args[2] if len(args) >= 3 else kw_map.get("text", "''")
            filt_kw = [(k, v) for k, v in call.kwargs if k not in ("x", "y", "text")]
            kw = self._emit_plot_kwargs_dict(filt_kw, call.args[3:], ["xloc", "yloc", "color", "style", "textcolor", "size"], None, in_init)
            return f"_rt.record_label({x_ex}, {y_ex}, {txt_ex}, {kw})"

        if fn_low == "line.new":
            kw = self._emit_kwargs_dict(call.kwargs, in_init)
            return f"_rt.create_line([{', '.join(args)}], {kw})"
        if fn_low.startswith("line.") and args:
            meth = fn_low.split(".", 1)[1]
            rest = ", ".join(args[1:])
            return f"(({args[0]}).{meth}({rest}) if ({args[0]}) is not None else None)"

        if fn_low == "box.new":
            kw = self._emit_kwargs_dict(call.kwargs, in_init)
            return f"_rt.create_box([{', '.join(args)}], {kw})"
        if fn_low.startswith("box.") and args:
            meth = fn_low.split(".", 1)[1]
            rest = ", ".join(args[1:])
            return f"(({args[0]}).{meth}({rest}) if ({args[0]}) is not None else None)"

        if fn_low in ("table.new", "polyline.new"):
            return "_S['dummy_ui']()"

        # Gracefully accept TradingView decorative UI/risk helpers so real community scripts never crash
        if any(
            fn_low.startswith(pref)
            for pref in ("table.", "label.", "line.", "box.", "polyline.", "strategy.risk.", "log.")
        ):
            return "None"

        if fn_low == "alertcondition":
            cond = args[0] if args else kw_map.get("condition", "False")
            kw = self._emit_plot_kwargs_dict(call.kwargs, call.args[1:], ["title", "message"], None, in_init)
            return f"_rt.record_alert({cond}, {kw})"

        if fn_low == "alert":
            msg = args[0] if args else kw_map.get("message", "'Alert'")
            return f"_rt.record_alert(True, {{'title': str({msg})}})"

        # --- TradingView strategy.* order calls ---
        if fn_low == "strategy.entry":
            filt_kw = [(k, v) for k, v in call.kwargs if k not in ("id", "direction")]
            kw = self._emit_plot_kwargs_dict(filt_kw, call.args[2:], ["qty", "limit", "stop", "oca_name", "oca_type", "comment"], None, in_init)
            oid = args[0] if len(args) >= 1 else kw_map.get("id", "'Entry'")
            d = args[1] if len(args) >= 2 else kw_map.get("direction", "'long'")
            return f"_rt.strategy_entry({oid}, {d}, **{kw})"

        if fn_low == "strategy.order":
            filt_kw = [(k, v) for k, v in call.kwargs if k not in ("id", "direction")]
            kw = self._emit_plot_kwargs_dict(filt_kw, call.args[2:], ["qty", "limit", "stop", "oca_name", "oca_type", "comment"], None, in_init)
            oid = args[0] if len(args) >= 1 else kw_map.get("id", "'Order'")
            d = args[1] if len(args) >= 2 else kw_map.get("direction", "'long'")
            return f"_rt.strategy_order({oid}, {d}, **{kw})"

        if fn_low == "strategy.close":
            filt_kw = [(k, v) for k, v in call.kwargs if k != "id"]
            kw = self._emit_plot_kwargs_dict(filt_kw, call.args[1:], ["comment", "qty", "qty_percent"], None, in_init)
            oid = args[0] if len(args) >= 1 else kw_map.get("id", "''")
            return f"_rt.strategy_close({oid}, **{kw})"

        if fn_low == "strategy.close_all":
            kw = self._emit_plot_kwargs_dict(call.kwargs, call.args, ["comment"], None, in_init)
            return f"_rt.strategy_close_all(**{kw})"

        if fn_low == "strategy.exit":
            filt_kw = [(k, v) for k, v in call.kwargs if k != "id"]
            kw = self._emit_plot_kwargs_dict(
                filt_kw,
                call.args[1:],
                ["from_entry", "qty", "qty_percent", "profit", "limit", "loss", "stop", "trail_price", "trail_points", "trail_offset"],
                None,
                in_init,
            )
            oid = args[0] if len(args) >= 1 else kw_map.get("id", "'Exit'")
            return f"_rt.strategy_exit({oid}, **{kw})"

        if fn_low == "strategy.cancel":
            oid = args[0] if args else "''"
            return f"_rt.strategy_cancel({oid})"
        if fn_low == "strategy.cancel_all":
            return "_rt.strategy_cancel_all()"
        if fn_low == "strategy.opentrades.entry_price":
            return "_rt.pos_avg_price"
        if fn_low == "strategy.opentrades.entry_bar_index":
            return "_rt.pos_entry_bar"

        # --- UDT constructor (`MyType.new(...)`) & object method calls (`arr.push(...)`, `tb.cell(...)`) ---
        if isinstance(call.callee, PMember):
            if call.callee.attr == "new" and isinstance(call.callee.obj, PIdent) and call.callee.obj.name in self.udt_defs:
                udt_name = call.callee.obj.name
                call_parts = list(args) + [f"{k}={v}" for k, v in kw_map.items()]
                return f"_UDT_{udt_name}({', '.join(call_parts)})"
            obj_code = self._emit_expr(call.callee.obj, in_init)
            meth = call.callee.attr
            call_parts = list(args) + [f"{k}={v}" for k, v in kw_map.items()]
            return f"({obj_code}).{meth}({', '.join(call_parts)})"

        raise PineScriptError(f"第 {call.line} 行暂不支持的 Pine Script v5 函数: {fn}()", lineno=call.line)


def _eval_htf_security(
    parent_rt: PineScriptRuntime,
    tf_str: str,
    sub_py_src: str,
    np_mod: Any,
    math_mod: Any,
    factories: Dict[str, Any],
) -> np.ndarray:
    """Execute a request.security() expression on resampled HTF bars and map back without lookahead."""
    htf_data = parent_rt.get_htf_data(str(tf_str))
    sub_rt = PineScriptRuntime(htf_data)
    # Inject capturing line right after loop body to collect u___sec_out__ per HTF bar
    injected = sub_py_src.replace(
        "    if _n == 0: return",
        "    if _n == 0: return _np.empty(0)\n    _sec_vals = _np.full(_n, _nan, dtype=_np.float64)",
    ).replace(
        "        _weights[_i] = _rt.pos_weight",
        "        _sec_vals[_i] = float(u___sec_out__) if not _isna(u___sec_out__) else _nan",
    ) + "\n    return _sec_vals"
    ns: Dict[str, Any] = {}
    exec(compile(injected, "<pine_htf>", "exec"), ns)
    htf_vals = ns["_pinescript_exec"](sub_rt, np_mod, math_mod, factories)
    return htf_vals[htf_data["map_idx"]]


_PINE_FACTORIES: Dict[str, Any] = {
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
    "SuperTrend": _SuperTrendState,
    "DMI": _DMIState,
    "KC": _KCState,
    "HMA": _HMAState,
    "VWMA": _VWMAState,
    "Stoch": _StochState,
    "CCI": _CCIState,
    "Cum": _CumState,
    "FixNan": _FixNanState,
    "MFI": _MFIState,
    "OBV": _OBVState,
    "Pivot": _PivotState,
    "isna": _pine_is_na,
    "pbool": _pine_bool,
    "nz": _pine_nz,
    "div": _pine_div,
    "pmax": _pine_max,
    "pmin": _pine_min,
    "pavg": _pine_avg,
    "psign": _pine_sign,
    "roc": _pine_roc,
    "color_new": _pine_color_new,
    "color_rgb": _pine_color_rgb,
    "color_grad": _pine_color_from_gradient,
    "tostring": _pine_tostring,
    "rt_error": _pine_runtime_error,
    "dummy_ui": _DummyUIObject,
    "tpart": _pine_time_part,
    "timestamp": _pine_timestamp,
    "parse_tf": _parse_pine_tf_sec,
    "array": _PineArrayNS,
    "eval_htf": _eval_htf_security,
    "Cancelled": BacktestCancelled,
}


def run_pinescript(
    code: str,
    data: Dict[str, Any],
    param_overrides: Optional[Dict[str, Any]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> PineScriptRuntime:
    """Lex, parse, transpile to Python bytecode, and execute a TradingView Pine Script v5 strategy."""
    if cancel_check is not None and cancel_check():
        raise BacktestCancelled()
    tokens = tokenize_pine(code)
    program = PineParser(tokens).parse()

    schema = _extract_pine_params_from_program(code, program)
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

    dep_ctx = _build_pine_dep_ctx(program, schema, coerced)
    transpiler = _PineTranspiler(program, coerced, dep_ctx=dep_ctx)
    py_src = transpiler.compile_to_python()

    ns: Dict[str, Any] = {}
    exec(compile(py_src, "<pinescript_v5>", "exec"), ns)
    rt = PineScriptRuntime(data, coerced, cancel_check=cancel_check, progress_cb=progress_cb)
    ns["_pinescript_exec"](rt, np, math, _PINE_FACTORIES)
    return rt
