/**
 * AICoin AIScript v2 Code Editor with Line Numbers, Native AIScript v2 Syntax Highlighting,
 * Tab/Shift+Tab/Brace Auto-Indent, Error Line Highlighting, and Keyboard Shortcuts.
 */

const AI_KEYWORDS = new Set([
  "var", "if", "else", "true", "false", "nan", "na", "null", "and", "or", "not"
]);

const PINE_KEYWORDS = new Set([
  "var", "varip", "if", "else", "for", "to", "by", "while", "switch",
  "and", "or", "not", "true", "false", "na", "in", "break", "continue",
  "int", "float", "bool", "string", "color", "const", "simple", "series", "export", "import"
]);

const AI_SERIES = new Set([
  "open", "high", "low", "close", "volume", "time", "bar_index", "hl2", "hlc3", "ohlc4", "hlcc4",
  "year", "month", "dayofmonth", "dayofweek", "hour", "minute", "second"
]);

const PINE_NAMESPACES = new Set([
  "ta", "strategy", "input", "math", "color", "request", "array", "str",
  "barstate", "syminfo", "timeframe", "shape", "location", "size", "display",
  "format", "barmerge", "alert", "table", "label", "line", "box", "position", "text"
]);

const AI_INDICATORS = new Set([
  "ma", "sma", "ema", "wma", "rma", "smma", "atr", "tr", "trueRange", "rsi", "macd", "boll", "kdj",
  "highest", "hhv", "lowest", "llv", "std", "stdev", "sum", "ref", "change", "roc", "vwap", "sar",
  "crossup", "crossover", "crossdown", "crossunder", "cross", "barssince", "valuewhen",
  "abs", "max", "min", "sqrt", "pow", "log", "log10", "exp", "round", "floor", "ceil", "sign", "nz", "isnan", "iff", "fixnan"
]);

const AI_ACTIONS = new Set([
  "indicator", "strategy", "study", "plot", "plotColumn", "plotShape", "plotshape", "plotchar",
  "plotText", "hline", "fill", "bgcolor", "barcolor", "alertcondition", "alert",
  "enterLong", "exitLong", "enterShort", "exitShort",
  "enterLongPercent", "exitLongPercent", "enterShortPercent", "exitShortPercent"
]);

function escapeHtml(str) {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function highlightScript(code, language = "aiscript") {
  const isPine = language === "pinescript";
  const kwSet = isPine ? PINE_KEYWORDS : AI_KEYWORDS;
  const tokenRe = /(\/\/[^\n]*|\/\*[\s\S]*?\*\/|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|#[0-9a-fA-F]{6,8}|:=|=>|\b\d+(?:\.\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b)/g;
  let result = "";
  let lastIdx = 0;
  let match;

  while ((match = tokenRe.exec(code)) !== null) {
    if (match.index > lastIdx) {
      result += escapeHtml(code.slice(lastIdx, match.index));
    }
    const tok = match[0];
    if (tok.startsWith("//") || tok.startsWith("/*")) {
      result += `<span class="tok-com">${escapeHtml(tok)}</span>`;
    } else if (tok.startsWith('"') || tok.startsWith("'")) {
      result += `<span class="tok-str">${escapeHtml(tok)}</span>`;
    } else if (tok.startsWith("#")) {
      result += `<span class="tok-str">${escapeHtml(tok)}</span>`;
    } else if (tok === ":=" || tok === "=>") {
      result += `<span class="tok-kw">${escapeHtml(tok)}</span>`;
    } else if (/^\d/.test(tok)) {
      result += `<span class="tok-num">${escapeHtml(tok)}</span>`;
    } else if (kwSet.has(tok)) {
      result += `<span class="tok-kw">${escapeHtml(tok)}</span>`;
    } else if (AI_SERIES.has(tok)) {
      result += `<span class="tok-ctx">${escapeHtml(tok)}</span>`;
    } else if (isPine && PINE_NAMESPACES.has(tok)) {
      result += `<span class="tok-bi">${escapeHtml(tok)}</span>`;
    } else if (AI_ACTIONS.has(tok)) {
      result += `<span class="tok-fn">${escapeHtml(tok)}</span>`;
    } else if (AI_INDICATORS.has(tok)) {
      result += `<span class="tok-bi">${escapeHtml(tok)}</span>`;
    } else {
      result += escapeHtml(tok);
    }
    lastIdx = tokenRe.lastIndex;
  }

  if (lastIdx < code.length) {
    result += escapeHtml(code.slice(lastIdx));
  }
  if (code.endsWith("\n")) {
    result += " ";
  }
  return result;
}

export class ScriptEditor {
  constructor(hostEl, { onRun, onSave, onChange, onCursor } = {}) {
    this.host = hostEl;
    this.onRun = onRun;
    this.onSave = onSave;
    this.onChange = onChange;
    this.onCursor = onCursor;
    this.errorLine = null;
    this.language = "aiscript";

    this.host.innerHTML = `
      <div class="editor-gutter" id="__edGutter"></div>
      <div class="editor-stage">
        <pre class="editor-highlight" id="__edHighlight" aria-hidden="true"></pre>
        <textarea class="editor-textarea" id="__edTextarea" spellcheck="false" autocomplete="off" autocorrect="off" autocapitalize="off"></textarea>
      </div>
    `;

    this.gutter = this.host.querySelector("#__edGutter");
    this.highlight = this.host.querySelector("#__edHighlight");
    this.textarea = this.host.querySelector("#__edTextarea");
    this._bindEvents();
  }

  getValue() {
    return this.textarea.value;
  }

  setValue(code) {
    this.textarea.value = code || "";
    this.errorLine = null;
    this._render();
    this._emitCursor();
  }

  setErrorLine(lineno) {
    this.errorLine = lineno || null;
    this._renderGutter();
  }

  setLanguage(lang) {
    const next = lang === "pinescript" ? "pinescript" : "aiscript";
    if (this.language !== next) {
      this.language = next;
      this._render();
    }
  }

  _render() {
    const val = this.textarea.value;
    this.highlight.innerHTML = highlightScript(val, this.language);
    this._renderGutter();
    this._syncScroll();
  }

  _renderGutter() {
    const lines = this.textarea.value.split("\n").length;
    let html = "";
    for (let i = 1; i <= lines; i++) {
      html += `<div class="${this.errorLine === i ? "err-line" : ""}">${i}</div>`;
    }
    this.gutter.innerHTML = html;
  }

  _syncScroll() {
    this.highlight.scrollTop = this.textarea.scrollTop;
    this.highlight.scrollLeft = this.textarea.scrollLeft;
    this.gutter.scrollTop = this.textarea.scrollTop;
  }

  _emitCursor() {
    if (!this.onCursor) return;
    const pos = this.textarea.selectionStart || 0;
    const before = this.textarea.value.slice(0, pos);
    const lines = before.split("\n");
    this.onCursor(lines.length, lines[lines.length - 1].length + 1);
  }

  _bindEvents() {
    this.textarea.addEventListener("input", () => {
      if (this.errorLine !== null) this.errorLine = null;
      this._render();
      this._emitCursor();
      if (this.onChange) this.onChange(this.textarea.value);
    });

    this.textarea.addEventListener("scroll", () => this._syncScroll());
    this.textarea.addEventListener("click", () => this._emitCursor());
    this.textarea.addEventListener("keyup", () => this._emitCursor());

    this.textarea.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        if (this.onRun) this.onRun();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        if (this.onSave) this.onSave();
        return;
      }
      if (e.key === "Tab") {
        e.preventDefault();
        const ta = this.textarea;
        const start = ta.selectionStart;
        const end = ta.selectionEnd;
        const val = ta.value;

        if (start === end && !e.shiftKey) {
          ta.value = val.slice(0, start) + "    " + val.slice(end);
          ta.selectionStart = ta.selectionEnd = start + 4;
        } else {
          const lineStart = val.lastIndexOf("\n", start - 1) + 1;
          const block = val.slice(lineStart, end);
          const lines = block.split("\n");
          const newBlock = e.shiftKey
            ? lines.map((ln) => ln.replace(/^ {1,4}/, "")).join("\n")
            : lines.map((ln) => "    " + ln).join("\n");
          ta.value = val.slice(0, lineStart) + newBlock + val.slice(end);
          ta.selectionStart = lineStart;
          ta.selectionEnd = lineStart + newBlock.length;
        }
        this._render();
        if (this.onChange) this.onChange(ta.value);
        return;
      }

      if (e.key === "Enter") {
        const ta = this.textarea;
        const start = ta.selectionStart;
        const end = ta.selectionEnd;
        const val = ta.value;
        const lineStart = val.lastIndexOf("\n", start - 1) + 1;
        const curLine = val.slice(lineStart, start);
        const indentMatch = curLine.match(/^(\s*)/);
        let indent = indentMatch ? indentMatch[1] : "";
        const trimmed = curLine.trimEnd();
        if (
          trimmed.endsWith("{") ||
          (this.language === "pinescript" && (/^(if|else|for|while|switch)\b/.test(trimmed.trim()) || trimmed.endsWith("=>")))
        ) {
          indent += "    ";
        }
        e.preventDefault();
        ta.value = val.slice(0, start) + "\n" + indent + val.slice(end);
        ta.selectionStart = ta.selectionEnd = start + 1 + indent.length;
        this._render();
        this._emitCursor();
        if (this.onChange) this.onChange(ta.value);
      }
    });
  }
}
