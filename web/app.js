/**
 * AICoin AIScript v2 Backtest Studio - Frontend Controller
 */

import { QuantChart } from "/chart.js";
import { ScriptEditor } from "/editor.js";

const BLANK_AISCRIPT_TEMPLATE = `// @version=2
// 策略名称：自定义双均线交叉策略 (AIScript v2)
// 适用平台：AICoin PC端自定义指标 / 自动化实盘交易
// 运行周期：1H

fastLen = 20;   // 快线 EMA 周期
slowLen = 60;   // 慢线 EMA 周期

emaFast = ema(close, fastLen);
emaSlow = ema(close, slowLen);

longOpen   = crossup(emaFast, emaSlow);
longClose  = crossdown(emaFast, emaSlow);
shortOpen  = longClose;
shortClose = longOpen;

p1 = plot(emaFast, title='快线 EMA', color='#26A69A', lineWidth=1.5);
p2 = plot(emaSlow, title='慢线 EMA', color='#FF9800', lineWidth=1.5);
fill(p1, p2, color='rgba(38, 166, 154, 0.10)', title='均线区间');

plotShape(longOpen,  title='金叉开多', shape='arrowUp',   color='#00E676', refSeries=low,  placement='bottom', fill=true);
plotShape(shortOpen, title='死叉开空', shape='arrowDown', color='#FF1744', refSeries=high, placement='top',    fill=true);
plotText(longOpen,   title='开多标签', text='开多', refSeries=low,  bgColor='#00C853', color='white', fontSize=11, placement='bottom');
plotText(shortOpen,  title='开空标签', text='开空', refSeries=high, bgColor='#D50000', color='white', fontSize=11, placement='top');

alertcondition(longOpen,  title='双均线金叉开多', direction='buy');
alertcondition(shortOpen, title='双均线死叉开空', direction='sell');

exitLongPercent(longClose,   id='平多', price='market', percent=100);
exitShortPercent(shortClose, id='平空', price='market', percent=100);
enterLongPercent(longOpen,   id='开多', price='market', percent=100);
enterShortPercent(shortOpen, id='开空', price='market', percent=100);
`;

const BLANK_PINESCRIPT_TEMPLATE = `//@version=5
// 策略名称：TradingView Pine v5 双均线 + ATR 动态止损止盈
// 运行周期：1H
strategy("Pine v5 双均线 + ATR 止盈止损", overlay=true, initial_capital=10000, default_qty_type=strategy.percent_of_equity, default_qty_value=100)

fastLen = input.int(20, "快线 EMA", minval=5, maxval=150, step=1)
slowLen = input.int(60, "慢线 EMA", minval=20, maxval=400, step=5)
atrLen  = input.int(14, "ATR 周期", minval=5, maxval=100, step=1)
slMult  = input.float(2.5, "止损倍数(ATR)", minval=0.5, maxval=10.0, step=0.5)
tpMult  = input.float(5.0, "止盈倍数(ATR)", minval=1.0, maxval=15.0, step=0.5)

emaFast = ta.ema(close, fastLen)
emaSlow = ta.ema(close, slowLen)
atrVal  = ta.atr(atrLen)

longCond  = ta.crossover(emaFast, emaSlow)
shortCond = ta.crossunder(emaFast, emaSlow)

if longCond
    strategy.entry("Long", strategy.long, comment="金叉开多")

if shortCond
    strategy.entry("Short", strategy.short, comment="死叉开空")

if strategy.position_size > 0
    strategy.exit("LongExit", from_entry="Long", stop=strategy.position_avg_price - slMult * atrVal, limit=strategy.position_avg_price + tpMult * atrVal, comment="多单止盈/止损")

if strategy.position_size < 0
    strategy.exit("ShortExit", from_entry="Short", stop=strategy.position_avg_price + slMult * atrVal, limit=strategy.position_avg_price - tpMult * atrVal, comment="空单止盈/止损")

p1 = plot(emaFast, title="快线 EMA20", color=color.teal, linewidth=2)
p2 = plot(emaSlow, title="慢线 EMA60", color=color.orange, linewidth=2)
fill(p1, p2, color=color.new(color.teal, 86), title="均线通道")

plotshape(longCond,  title="金叉做多", style=shape.triangleup,   location=location.belowbar, color=color.lime, text="多", textcolor=color.white)
plotshape(shortCond, title="死叉做空", style=shape.triangledown, location=location.abovebar, color=color.red,  text="空", textcolor=color.white)
alertcondition(longCond,  title="Pine 金叉做多预警", message="EMA 金叉做多")
alertcondition(shortCond, title="Pine 死叉做空预警", message="EMA 死叉做空")
`;

const SETTINGS_STORAGE_KEY = "quantlab_aicoin_settings_v1";

const DEFAULT_SETTINGS = {
  theme: "dark",
  colorScheme: "intl",
  tzOffsetHours: 0,
  editorFontSize: 12.5,
  enableDownsampling: true,
  downsampleThreshold: 1.5,
  thinMarkers: true,
  maxChartBars: 60000,
  showKlineTimeAxis: true,
  autoSlice1m: true,
  zoomSensitivity: 1.0,
  autoRun: true,
};

function loadSavedSettings() {
  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) return { ...DEFAULT_SETTINGS };
    return { ...DEFAULT_SETTINGS, ...JSON.parse(raw) };
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

// ---------------- App State ----------------
const state = {
  datasets: [],
  strategies: [],
  currentStrategyId: null,
  currentScriptType: "aiscript",
  currentDatasetId: null,
  selectedRangeDays: 0,
  paramsSchema: [],
  paramValues: {},
  lastResult: null,
  selectedTradeId: null,
  isRunning: false,
  runSeq: 0,
  activeAbort: null,
  pendingRun: null,
  editorDirtySinceSync: false,
  lastCodeHash: "",
  parseTimer: null,
  autoRunTimer: null,
  settings: loadSavedSettings(),
};

const $ = (id) => document.getElementById(id);

const els = {
  datasetSelect: $("datasetSelect"),
  tfQuickGroup: $("tfQuickGroup"),
  quickRangeGroup: $("quickRangeGroup"),
  statusBadge: $("statusBadge"),
  statusProgressFill: $("statusProgressFill"),
  statusBadgeText: $("statusBadgeText"),
  btnRun: $("btnRun"),
  btnBinanceDl: $("btnBinanceDl"),
  binanceModal: $("binanceModal"),
  btnCloseBinanceModal: $("btnCloseBinanceModal"),
  dlSymbolInput: $("dlSymbolInput"),
  dlMarketSelect: $("dlMarketSelect"),
  dlIntervalsBox: $("dlIntervalsBox"),
  dlForceFull: $("dlForceFull"),
  btnStartBinanceDl: $("btnStartBinanceDl"),
  dlProgressList: $("dlProgressList"),
  btnOpenOptimize: $("btnOpenOptimize"),
  btnOpenSettings: $("btnOpenSettings"),

  // Grid Optimization controls
  optComboBadge: $("optComboBadge"),
  btnOptExpand: $("btnOptExpand"),
  optParamsList: $("optParamsList"),
  optObjective: $("optObjective"),
  optOosRatio: $("optOosRatio"),
  optMinTrades: $("optMinTrades"),
  optMaxDdLimit: $("optMaxDdLimit"),
  optWorkers: $("optWorkers"),
  btnStartOptimize: $("btnStartOptimize"),
  btnCancelOptimize: $("btnCancelOptimize"),
  optProgressBox: $("optProgressBox"),
  optProgressText: $("optProgressText"),
  optProgressPct: $("optProgressPct"),
  optProgressFill: $("optProgressFill"),
  optBestLive: $("optBestLive"),
  optHeatmapCard: $("optHeatmapCard"),
  optHeatX: $("optHeatX"),
  optHeatY: $("optHeatY"),
  optHeatMetric: $("optHeatMetric"),
  optHeatmapTable: $("optHeatmapTable"),
  optResultsCard: $("optResultsCard"),
  optResultsTitle: $("optResultsTitle"),
  optResultsNotice: $("optResultsNotice"),
  btnExportOptCsv: $("btnExportOptCsv"),
  optResultsTable: $("optResultsTable"),
  optResultsBody: $("optResultsBody"),

  // Settings
  btnResetSettings: $("btnResetSettings"),
  setThemeGroup: $("setThemeGroup"),
  setColorSchemeGroup: $("setColorSchemeGroup"),
  setTimezone: $("setTimezone"),
  setEditorFontSize: $("setEditorFontSize"),
  setEnableDownsampling: $("setEnableDownsampling"),
  downsampleThresholdRow: $("downsampleThresholdRow"),
  setDownsampleThreshold: $("setDownsampleThreshold"),
  setDownsampleThresholdVal: $("setDownsampleThresholdVal"),
  setThinMarkers: $("setThinMarkers"),
  setMaxChartBars: $("setMaxChartBars"),
  setShowKlineTimeAxis: $("setShowKlineTimeAxis"),
  setAutoSlice1m: $("setAutoSlice1m"),
  setZoomSensitivity: $("setZoomSensitivity"),
  setAutoRunMirror: $("setAutoRunMirror"),

  chartContainer: $("chartContainer"),
  chartInfoText: $("chartInfoText"),
  toggleVolume: $("toggleVolume"),
  toggleIndicatorPanes: $("toggleIndicatorPanes"),
  toggleEquity: $("toggleEquity"),
  btnCollapseSubPanes: $("btnCollapseSubPanes"),
  btnHideAllSubPanes: $("btnHideAllSubPanes"),
  toggleMarkers: $("toggleMarkers"),
  toggleConnectors: $("toggleConnectors"),
  toggleGrid: $("toggleGrid"),
  btnZoomIn: $("btnZoomIn"),
  btnZoomOut: $("btnZoomOut"),
  btnResetZoom: $("btnResetZoom"),
  btnFitAll: $("btnFitAll"),

  analyticsTabs: $("analyticsTabs"),
  tradesCountBadge: $("tradesCountBadge"),
  alertsCountBadge: $("alertsCountBadge"),
  tradeFilterBar: $("tradeFilterBar"),
  tradeFilterSelect: $("tradeFilterSelect"),
  kpiGrid: $("kpiGrid"),
  tradesTableBody: $("tradesTableBody"),
  alertsTableBody: $("alertsTableBody"),
  yearlyTableBody: $("yearlyTableBody"),
  monthlyHeatmapTable: $("monthlyHeatmapTable"),

  dockTabs: $("dockTabs"),
  autoRunCheck: $("autoRunCheck"),
  strategySelect: $("strategySelect"),
  strategyDescBar: $("strategyDescBar"),
  btnSaveStrategy: $("btnSaveStrategy"),
  btnNewStrategy: $("btnNewStrategy"),
  btnSaveAsStrategy: $("btnSaveAsStrategy"),
  btnDeleteStrategy: $("btnDeleteStrategy"),
  editorHost: $("editorHost"),
  editorCursorInfo: $("editorCursorInfo"),
  scriptLangBadge: $("scriptLangBadge"),
  newStrategyModal: $("newStrategyModal"),
  btnCloseNewStrategyModal: $("btnCloseNewStrategyModal"),
  newStrategyLangGroup: $("newStrategyLangGroup"),
  newStrategyNameInput: $("newStrategyNameInput"),
  newStrategyExtHint: $("newStrategyExtHint"),
  btnCancelNewStrategy: $("btnCancelNewStrategy"),
  btnConfirmNewStrategy: $("btnConfirmNewStrategy"),

  dynamicParamsContainer: $("dynamicParamsContainer"),
  btnApplyParams: $("btnApplyParams"),
  btnSaveParamsToFile: $("btnSaveParamsToFile"),
  btnResetParams: $("btnResetParams"),
  cfgCapital: $("cfgCapital"),
  cfgLeverage: $("cfgLeverage"),
  cfgFee: $("cfgFee"),
  cfgSlippage: $("cfgSlippage"),
  cfgFunding: $("cfgFunding"),
  cfgMaxBars: $("cfgMaxBars"),
  cfgStartDate: $("cfgStartDate"),
  cfgEndDate: $("cfgEndDate"),

  uploadZone: $("uploadZone"),
  csvFileInput: $("csvFileInput"),
  toastEl: $("toastEl"),
};

// ---------------- Chart & Editor ----------------
const chart = new QuantChart(els.chartContainer, {
  onPaneStateChange: () => syncSubPaneToolbarButtons(),
});

function syncSubPaneToolbarButtons() {
  els.toggleVolume.classList.toggle("active", Boolean(chart.options.showVolume));
  els.toggleIndicatorPanes.classList.toggle("active", Boolean(chart.options.showIndicatorPanes));
  els.toggleEquity.classList.toggle("active", Boolean(chart.options.showEquity));

  const allCollapsed = chart.areAllSubPanesCollapsed();
  els.btnCollapseSubPanes.classList.toggle("active", allCollapsed);
  els.btnCollapseSubPanes.textContent = allCollapsed ? "展开" : "折叠";

  const allHidden = chart.areAllSubPanesHidden();
  els.btnHideAllSubPanes.classList.toggle("active", allHidden);
  els.btnHideAllSubPanes.textContent = allHidden ? "恢复" : "纯K线";
}

function applyDateRangeForDataset(ds, { allowAutoSlice1m = false } = {}) {
  if (state.selectedRangeDays === "custom") return;
  let days = Number(state.selectedRangeDays) || 0;
  if (allowAutoSlice1m && days === 0 && state.settings.autoSlice1m && ds && ds.timeframe === "1m" && ds.size_mb > 30) {
    days = 90;
    state.selectedRangeDays = 90;
    showToast("1m 全量数据较大，已自动截取近 90 天（如需全量可再点击「全部」或在设置中关闭）");
  }
  if (days === 0 || !ds?.end_date) {
    els.cfgStartDate.value = "";
    els.cfgEndDate.value = "";
  } else {
    const end = new Date(ds.end_date + "T00:00:00Z");
    const start = new Date(end.getTime() - days * 86400 * 1000);
    els.cfgStartDate.value = start.toISOString().slice(0, 10);
    els.cfgEndDate.value = ds.end_date;
  }
  els.quickRangeGroup.querySelectorAll(".pill-btn").forEach((b) => {
    b.classList.toggle("active", String(days) === b.dataset.days);
  });
}

const editor = new ScriptEditor(els.editorHost, {
  onRun: () => runBacktest(true),
  onSave: () => saveCurrentStrategy(),
  onCursor: (ln, col) => {
    els.editorCursorInfo.textContent = `行 ${ln}, 列 ${col}`;
  },
  onChange: (code) => {
    state.editorDirtySinceSync = true;
    clearTimeout(state.parseTimer);
    state.parseTimer = setTimeout(() => syncParamsFromCode(code, true), 420);
  },
});

// ---------------- Utilities ----------------
let toastTimer = null;
function showToast(msg, isError = false) {
  els.toastEl.textContent = msg;
  els.toastEl.classList.toggle("error", isError);
  els.toastEl.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => els.toastEl.classList.add("hidden"), 2800);
}

let btProgressTimer = null;

function stopBacktestProgressPolling() {
  if (btProgressTimer) {
    clearInterval(btProgressTimer);
    btProgressTimer = null;
  }
}

function setStatus(text, kind = "", progressPct = null) {
  els.statusBadgeText.textContent = text;
  els.statusBadge.className = "status-badge" + (kind ? ` ${kind}` : "");
  if (kind === "running" && progressPct !== null && !isNaN(progressPct)) {
    const pct = Math.max(0, Math.min(100, Number(progressPct)));
    els.statusProgressFill.style.width = `${pct.toFixed(0)}%`;
  } else {
    els.statusProgressFill.style.width = "0%";
  }
}

function startBacktestProgressPolling(mySeq) {
  stopBacktestProgressPolling();
  btProgressTimer = setInterval(async () => {
    if (!state.isRunning || mySeq !== state.runSeq) {
      stopBacktestProgressPolling();
      return;
    }
    try {
      const res = await fetch("/api/backtest/progress", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      const prog = data?.progress;
      if (!state.isRunning || mySeq !== state.runSeq) return;
      if (prog && prog.active) {
        const pct = Math.max(1, Math.min(99, Math.round(prog.percent || 0)));
        const stage = prog.stage || "回测中";
        setStatus(`${stage} ${pct}%`, "running", pct);
      }
    } catch {
      // ignore transient poll failures
    }
  }, 200);
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await res.json();
  if (!res.ok || data.ok === false) {
    const err = new Error(data.error || `HTTP ${res.status}`);
    err.payload = data;
    throw err;
  }
  return data;
}

function fmtDate(ms) {
  const offMs = (state.settings.tzOffsetHours || 0) * 3600_000;
  const d = new Date(ms + offMs);
  const y = d.getUTCFullYear();
  const m = String(d.getUTCMonth() + 1).padStart(2, "0");
  const day = String(d.getUTCDate()).padStart(2, "0");
  const hh = String(d.getUTCHours()).padStart(2, "0");
  const mi = String(d.getUTCMinutes()).padStart(2, "0");
  return `${y}-${m}-${day} ${hh}:${mi}`;
}

function fmtSignedPct(val) {
  if (val === null || val === undefined || isNaN(val)) return "--";
  return `${val >= 0 ? "+" : ""}${Number(val).toFixed(2)}%`;
}

function saveSettings() {
  try {
    localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(state.settings));
  } catch {
    // ignore
  }
}

function applySettings(reRenderTables = false) {
  const s = state.settings;
  document.documentElement.setAttribute("data-theme", s.theme);
  document.documentElement.setAttribute("data-color-scheme", s.colorScheme);
  document.documentElement.style.setProperty("--editor-font-size", `${s.editorFontSize}px`);

  chart.setSettings({
    theme: s.theme,
    colorScheme: s.colorScheme,
    enableDownsampling: s.enableDownsampling,
    downsampleThreshold: s.downsampleThreshold,
    thinMarkers: s.thinMarkers,
    showKlineTimeAxis: s.showKlineTimeAxis,
    tzOffsetHours: s.tzOffsetHours,
    zoomSensitivity: s.zoomSensitivity,
  });

  els.setThemeGroup.querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.val === s.theme);
  });
  els.setColorSchemeGroup.querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.val === s.colorScheme);
  });
  els.setTimezone.value = String(s.tzOffsetHours);
  els.setEditorFontSize.value = String(s.editorFontSize);
  els.setEnableDownsampling.checked = Boolean(s.enableDownsampling);
  els.downsampleThresholdRow.classList.toggle("disabled", !s.enableDownsampling);
  els.setDownsampleThreshold.value = String(s.downsampleThreshold);
  els.setDownsampleThresholdVal.textContent = Number(s.downsampleThreshold).toFixed(1);
  els.setThinMarkers.checked = Boolean(s.thinMarkers);
  els.setMaxChartBars.value = String(s.maxChartBars);
  els.setShowKlineTimeAxis.checked = Boolean(s.showKlineTimeAxis);
  els.setAutoSlice1m.checked = Boolean(s.autoSlice1m);
  els.setZoomSensitivity.value = String(s.zoomSensitivity);
  els.autoRunCheck.checked = Boolean(s.autoRun);
  els.setAutoRunMirror.checked = Boolean(s.autoRun);

  if (reRenderTables && state.lastResult) {
    renderTrades(state.lastResult.trades);
    renderAlerts(state.lastResult.alerts, state.lastResult.total_alerts);
    renderYearlyAndMonthly(state.lastResult.yearly, state.lastResult.monthly);
  }
  if (reRenderTables && typeof optState !== "undefined" && optState.lastResult) {
    renderOptHeatmap();
  }
}

function updateSetting(key, value, { reRenderTables = false, rerunBacktest = false } = {}) {
  state.settings[key] = value;
  saveSettings();
  applySettings(reRenderTables);
  if (rerunBacktest && state.lastResult) {
    runBacktest(true);
  }
}

// ---------------- Data & Strategy Loading ----------------
async function loadDatasets(preferId = null) {
  const res = await apiFetch("/api/datasets");
  state.datasets = res.datasets || [];
  if (state.datasets.length === 0) {
    els.datasetSelect.innerHTML = `<option value="">暂无K线数据 · 请点击右上角「K线下载」</option>`;
    state.currentDatasetId = "";
    updateQuickTfBar();
    return;
  }
  els.datasetSelect.innerHTML = state.datasets
    .map((d) => {
      const mktTag = d.market ? d.market.toUpperCase() : "";
      const tfTag = d.timeframe || "";
      const label = d.is_full && tfTag
        ? `${d.symbol} ${mktTag} · ${tfTag} [全量] (${d.size_mb}MB)`
        : `${d.id} (${d.size_mb}MB)`;
      return `<option value="${d.id}" title="${d.id} ${d.start_date || ""} ~ ${d.end_date || ""}">${label}</option>`;
    })
    .join("");

  if (preferId && state.datasets.some((d) => d.id === preferId)) {
    els.datasetSelect.value = preferId;
  } else if (state.datasets.some((d) => d.id === "btcusdt_um_1h_full.csv")) {
    els.datasetSelect.value = "btcusdt_um_1h_full.csv";
  } else if (state.datasets.length > 0) {
    els.datasetSelect.value = state.datasets[0].id;
  }
  state.currentDatasetId = els.datasetSelect.value;
  updateQuickTfBar();
}

function findDatasetForTf(tf) {
  const cur = state.datasets.find((d) => d.id === els.datasetSelect.value);
  const sym = cur?.symbol || "BTCUSDT";
  const mkt = cur?.market || "";
  return (
    state.datasets.find((d) => d.symbol === sym && (!mkt || d.market === mkt) && d.timeframe === tf && d.is_full) ||
    state.datasets.find((d) => d.symbol === sym && d.timeframe === tf && d.is_full) ||
    state.datasets.find((d) => d.symbol === sym && d.timeframe === tf) ||
    null
  );
}

function updateQuickTfBar() {
  const cur = state.datasets.find((d) => d.id === els.datasetSelect.value);
  const curTf = cur?.timeframe || "";
  els.tfQuickGroup.querySelectorAll("[data-tf]").forEach((btn) => {
    const tf = btn.dataset.tf;
    const match = findDatasetForTf(tf);
    btn.classList.toggle("active", tf === curTf);
    btn.classList.toggle("tf-missing", !match);
    btn.title = match ? `切换到 ${match.id}` : `尚未下载 ${tf} 数据，点击打开币安下载器`;
  });
}

function setCurrentScriptType(stype) {
  const norm = stype === "pinescript" ? "pinescript" : "aiscript";
  state.currentScriptType = norm;
  editor.setLanguage(norm);
  if (norm === "pinescript") {
    els.scriptLangBadge.textContent = "Pine Script v5 · .pinescript";
    els.scriptLangBadge.className = "lang-badge lang-pine";
  } else {
    els.scriptLangBadge.textContent = "AIScript v2 · .aiscript";
    els.scriptLangBadge.className = "lang-badge lang-ai";
  }
}

async function loadStrategies(preferId = null) {
  const res = await apiFetch("/api/strategies");
  state.strategies = res.strategies || [];
  els.strategySelect.innerHTML = state.strategies
    .map((s) => {
      const tag = s.script_type === "pinescript" ? "[Pine]" : "[AI]";
      return `<option value="${s.id}" title="${s.filename}">${tag} ${s.name}</option>`;
    })
    .join("");

  const targetId =
    (preferId && state.strategies.some((s) => s.id === preferId) && preferId) ||
    (state.strategies[0] && state.strategies[0].id);

  if (targetId) {
    els.strategySelect.value = targetId;
    await selectStrategy(targetId, false);
  }
}

async function selectStrategy(strategyId, shouldRun = true) {
  const res = await apiFetch(`/api/strategies/${encodeURIComponent(strategyId)}`);
  const strat = res.strategy;
  state.currentStrategyId = strat.id;
  setCurrentScriptType(strat.script_type || "aiscript");
  els.strategyDescBar.textContent = strat.desc || strat.name;
  editor.setValue(strat.code);
  state.editorDirtySinceSync = false;
  state.lastCodeHash = "";
  syncParamsFromCode(strat.code, false);

  state.paramsSchema = strat.params_schema || [];
  state.paramValues = {};
  for (const p of state.paramsSchema) {
    state.paramValues[p.key] = p.default;
  }
  renderDynamicParams();
  renderOptimizeParams();

  if (strat.default_dataset && state.datasets.some((d) => d.id === strat.default_dataset)) {
    els.datasetSelect.value = strat.default_dataset;
    state.currentDatasetId = strat.default_dataset;
    const ds = state.datasets.find((d) => d.id === state.currentDatasetId);
    applyDateRangeForDataset(ds, { allowAutoSlice1m: true });
    updateQuickTfBar();
  }

  if (shouldRun) {
    await runBacktest(false);
  }
}

function updateSaveParamsBtnState() {
  const modifiedCount = (state.paramsSchema || []).filter(
    (p) => p.key in state.paramValues && state.paramValues[p.key] !== p.default
  ).length;
  if (modifiedCount > 0) {
    els.btnSaveParamsToFile.classList.add("active");
    els.btnSaveParamsToFile.textContent = `💾 保存到策略 (${modifiedCount})`;
  } else {
    els.btnSaveParamsToFile.classList.remove("active");
    els.btnSaveParamsToFile.textContent = "💾 保存到策略";
  }
}

async function syncParamsFromCode(code, triggerAutoRun = false) {
  try {
    const res = await apiFetch("/api/parse_params", {
      method: "POST",
      body: JSON.stringify({ code }),
    });
    state.editorDirtySinceSync = false;
    if (res.script_type) {
      setCurrentScriptType(res.script_type);
    }
    if (!res.valid) {
      // User is still mid-typing an incomplete statement; don't disturb chart yet
      return;
    }
    const prevHash = state.lastCodeHash;
    const codeChanged = Boolean(prevHash && res.code_hash && res.code_hash !== prevHash);
    state.lastCodeHash = res.code_hash || "";

    const newSchema = res.params_schema || [];
    const oldDefaults = new Map((state.paramsSchema || []).map((p) => [p.key, p.default]));
    const merged = {};
    let anyParamChanged = false;
    for (const p of newSchema) {
      const isNewParam = !oldDefaults.has(p.key);
      const codeDefaultChanged = oldDefaults.has(p.key) && oldDefaults.get(p.key) !== p.default;
      if (isNewParam || codeDefaultChanged) {
        anyParamChanged = true;
      }
      merged[p.key] = !codeDefaultChanged && p.key in state.paramValues ? state.paramValues[p.key] : p.default;
    }
    state.paramsSchema = newSchema;
    state.paramValues = merged;
    renderDynamicParams();
    renderOptimizeParams();

    // Auto-rerun ONLY when executable code/variable tokens actually changed (editing comments/whitespace keeps same code_hash -> no rerun!)
    if (triggerAutoRun && (anyParamChanged || codeChanged) && els.autoRunCheck.checked) {
      scheduleAutoRun(true, 160);
    }
  } catch {
    // ignore while typing
  }
}

async function saveParamsToStrategyFile() {
  if (!state.currentStrategyId) {
    showToast("请先选择一个策略文件", true);
    return;
  }
  try {
    const res = await apiFetch("/api/strategies/save_params", {
      method: "POST",
      body: JSON.stringify({
        id: state.currentStrategyId,
        code: editor.getValue(),
        params: { ...state.paramValues },
        script_type: state.currentScriptType,
      }),
    });
    const strat = res.strategy;
    setCurrentScriptType(strat.script_type || state.currentScriptType);
    editor.setValue(strat.code);
    state.editorDirtySinceSync = false;
    state.lastCodeHash = strat.code_hash || "";
    state.paramsSchema = strat.params_schema || [];
    state.paramValues = {};
    for (const p of state.paramsSchema) {
      state.paramValues[p.key] = p.default;
    }
    renderDynamicParams();
    renderOptimizeParams();
    showToast(`已将修改后的参数写回并保存到 ${strat.filename}`);
  } catch (err) {
    showToast(`保存参数失败: ${err.message}`, true);
  }
}

// ---------------- Dynamic Params UI ----------------
function renderDynamicParams() {
  const container = els.dynamicParamsContainer;
  if (!state.paramsSchema || state.paramsSchema.length === 0) {
    container.innerHTML = `<div class="txt-muted" style="font-size:12px;">当前 AIScript 脚本未检测到顶层常量参数（如 <code>midLen = 20;</code>），可直接编辑脚本运行。</div>`;
    return;
  }

  container.innerHTML = "";
  for (const p of state.paramsSchema) {
    const curVal = state.paramValues[p.key] ?? p.default;
    const row = document.createElement("div");
    row.className = "param-row";

    if (p.type === "bool") {
      row.innerHTML = `
        <label class="checkbox-row">
          <span style="font-size:12px;color:var(--text-main);">${p.label} <span class="txt-muted" style="font-family:var(--font-mono);font-size:10.5px;">(${p.key})</span></span>
          <input type="checkbox" ${curVal ? "checked" : ""} />
        </label>
      `;
      const cb = row.querySelector("input");
      cb.addEventListener("change", () => {
        state.paramValues[p.key] = cb.checked;
        updateSaveParamsBtnState();
        scheduleAutoRun(true, 60);
      });
    } else if (p.type === "int" || p.type === "float") {
      const hasRange = p.min !== null && p.min !== undefined && p.max !== null && p.max !== undefined;
      row.innerHTML = `
        <div class="form-label">
          <span>${p.label} <span style="font-family:var(--font-mono);font-size:10.5px;color:var(--text-dim);">(${p.key})</span></span>
          <span class="param-val-badge">${curVal}</span>
        </div>
        <div class="param-control-line">
          ${hasRange ? `<input type="range" class="param-range" min="${p.min}" max="${p.max}" step="${p.step || (p.type === "int" ? 1 : 0.1)}" value="${curVal}" />` : ""}
          <input type="number" class="param-num-input" step="${p.step || (p.type === "int" ? 1 : 0.1)}" value="${curVal}" />
        </div>
      `;
      const badge = row.querySelector(".param-val-badge");
      const rangeEl = row.querySelector(".param-range");
      const numEl = row.querySelector(".param-num-input");

      const updateVal = (raw, delayMs = 320) => {
        const parsed = p.type === "int" ? parseInt(raw, 10) : parseFloat(raw);
        if (isNaN(parsed)) return;
        state.paramValues[p.key] = parsed;
        badge.textContent = parsed;
        if (rangeEl && document.activeElement !== rangeEl) rangeEl.value = parsed;
        if (numEl && document.activeElement !== numEl) numEl.value = parsed;
        updateSaveParamsBtnState();
        scheduleAutoRun(true, delayMs);
      };

      if (rangeEl) {
        rangeEl.addEventListener("input", () => updateVal(rangeEl.value, 300));
        rangeEl.addEventListener("change", () => updateVal(rangeEl.value, 180));
      }
      numEl.addEventListener("input", () => updateVal(numEl.value, 320));
      numEl.addEventListener("change", () => updateVal(numEl.value, 320));
    }

    container.appendChild(row);
  }
  updateSaveParamsBtnState();
}

function cancelInFlightBacktest(notifyBackend = true) {
  clearTimeout(state.autoRunTimer);
  stopBacktestProgressPolling();
  state.pendingRun = null;
  if (state.isRunning || state.activeAbort) {
    state.runSeq += 1;
    if (state.activeAbort) {
      try {
        state.activeAbort.abort();
      } catch {
        // ignore
      }
      state.activeAbort = null;
    }
    state.isRunning = false;
    els.btnRun.disabled = false;
    if (notifyBackend) {
      fetch("/api/backtest/cancel", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      }).catch(() => {});
    }
  }
}

function scheduleAutoRun(preserveViewport = true, delayMs = 320) {
  // Immediately interrupt any in-flight backtest (both browser fetch and Python worker)
  cancelInFlightBacktest(true);
  if (!els.autoRunCheck.checked) {
    setStatus("参数已改 · 待运行", "");
    return;
  }
  setStatus("参数已改 · 等待输入...", "");
  state.autoRunTimer = setTimeout(() => runBacktest(preserveViewport), delayMs);
}

// ---------------- Run Backtest ----------------
function getEngineConfig() {
  const parsedMaxChart = parseInt(state.settings.maxChartBars, 10);
  return {
    initial_capital: parseFloat(els.cfgCapital.value) || 10000,
    leverage: parseFloat(els.cfgLeverage.value) || 1.0,
    fee_rate_pct: parseFloat(els.cfgFee.value) || 0.05,
    slippage_pct: parseFloat(els.cfgSlippage.value) || 0.01,
    funding_rate_8h_pct: parseFloat(els.cfgFunding.value) || 0.005,
    max_bars: parseInt(els.cfgMaxBars.value, 10) || 0,
    max_chart_bars: Number.isNaN(parsedMaxChart) ? 60000 : parsedMaxChart,
    start_date: els.cfgStartDate.value || null,
    end_date: els.cfgEndDate.value || null,
  };
}

async function runBacktest(preserveViewport = false) {
  // Proactively interrupt any previous in-flight run (the new /api/backtest also supersedes on backend)
  cancelInFlightBacktest(false);

  const dataset = els.datasetSelect.value;
  const code = editor.getValue();
  if (!dataset) {
    showToast("请先选择回测数据集", true);
    return;
  }

  const mySeq = ++state.runSeq;

  // If user just edited the script text, sync its new parameter values first so old config values never overwrite script edits!
  if (state.editorDirtySinceSync) {
    clearTimeout(state.parseTimer);
    await syncParamsFromCode(code, false);
    if (mySeq !== state.runSeq) return;
  }

  const controller = new AbortController();
  state.activeAbort = controller;
  state.isRunning = true;
  state.pendingRun = null;
  setStatus("回测中 2%", "running", 2);
  startBacktestProgressPolling(mySeq);
  editor.setErrorLine(null);

  try {
    const result = await apiFetch("/api/backtest", {
      method: "POST",
      signal: controller.signal,
      body: JSON.stringify({
        dataset,
        code,
        params: { ...state.paramValues },
        config: getEngineConfig(),
      }),
    });

    if (mySeq !== state.runSeq) return;
    if (result.script_type) setCurrentScriptType(result.script_type);

    state.lastResult = result;
    chart.setData(result, preserveViewport);
    renderMetrics(result.metrics);
    renderTrades(result.trades);
    renderAlerts(result.alerts, result.total_alerts);
    renderYearlyAndMonthly(result.yearly, result.monthly);

    els.chartInfoText.textContent = `${result.tf_label} · ${result.total_bars.toLocaleString()} K线 · ${result.elapsed_ms}ms`;
    els.chartInfoText.title = `${dataset} · ${result.tf_label} · ${result.total_bars.toLocaleString()} K线 · 耗时 ${result.elapsed_ms}ms`;
    setStatus(`完成 · ${result.elapsed_ms}ms`, "ok");
  } catch (err) {
    if (err.name === "AbortError" || err.payload?.cancelled) return;
    if (mySeq !== state.runSeq) return;
    const payload = err.payload || {};
    if (payload.lineno) editor.setErrorLine(payload.lineno);
    setStatus(state.currentScriptType === "pinescript" ? "Pine 报错" : "AIScript 报错", "err");
    console.error("[Script Error]", err.message, payload.traceback || "");
    showToast(err.message, true);
  } finally {
    if (mySeq === state.runSeq) {
      stopBacktestProgressPolling();
      state.isRunning = false;
      state.activeAbort = null;
      els.btnRun.disabled = false;
    }
  }
}

// ---------------- Analytics Renderers ----------------
function renderMetrics(m) {
  if (!m) return;
  const cards = [
    { label: "累计收益率", val: fmtSignedPct(m.total_return_pct), cls: m.total_return_pct >= 0 ? "txt-up" : "txt-dn", sub: `净利 ${m.net_profit >= 0 ? "+" : ""}${m.net_profit.toLocaleString()} USDT` },
    { label: "年化收益 (CAGR)", val: fmtSignedPct(m.cagr_pct), cls: m.cagr_pct >= 0 ? "txt-up" : "txt-dn", sub: `期末净值 ${m.final_equity.toLocaleString()}` },
    { label: "最大回撤 (MaxDD)", val: `-${m.max_dd_pct.toFixed(2)}%`, cls: "txt-dn", sub: `卡玛比率 ${m.calmar.toFixed(2)}` },
    { label: "夏普 / 索提诺", val: `${m.sharpe.toFixed(2)} / ${m.sortino.toFixed(2)}`, cls: m.sharpe >= 1 ? "txt-up" : "", sub: `基准收益 ${fmtSignedPct(m.benchmark_return_pct)}` },
    { label: "超额收益 (Alpha)", val: fmtSignedPct(m.excess_return_pct), cls: m.excess_return_pct >= 0 ? "txt-up" : "txt-dn", sub: "相对买入持有" },
    { label: "胜率 / 盈亏比", val: `${m.win_rate_pct.toFixed(1)}%`, cls: m.win_rate_pct >= 50 ? "txt-up" : "", sub: `盈亏比 ${m.payoff_ratio.toFixed(2)} · 获利因子 ${m.profit_factor.toFixed(2)}` },
    { label: "成交笔数 (多/空)", val: `${m.total_trades}`, cls: "", sub: `多 ${m.long_trades} / 空 ${m.short_trades} · 均持 ${m.avg_bars}根` },
    { label: "交易成本合计", val: `$${(m.total_fees + m.total_funding).toFixed(1)}`, cls: "txt-muted", sub: `手续费 $${m.total_fees.toFixed(1)} · 资费 $${m.total_funding.toFixed(1)}` },
  ];
  els.kpiGrid.innerHTML = cards
    .map((c) => `<div class="kpi-card"><div class="kpi-label">${c.label}</div><div class="kpi-value ${c.cls}">${c.val}</div><div class="kpi-sub">${c.sub}</div></div>`)
    .join("");
}

function renderTrades(trades) {
  const list = trades || [];
  els.tradesCountBadge.textContent = String(list.length);
  const filter = els.tradeFilterSelect.value;
  const filtered = list.filter((t) => {
    if (filter === "LONG") return t.side === "LONG";
    if (filter === "SHORT") return t.side === "SHORT";
    if (filter === "WIN") return t.net_pnl > 0;
    if (filter === "LOSS") return t.net_pnl <= 0;
    return true;
  });

  if (filtered.length === 0) {
    els.tradesTableBody.innerHTML = `<tr><td colspan="12" style="text-align:center;color:var(--text-muted);padding:18px;">暂无交易记录（请确保脚本包含 enterLongPercent / enterShortPercent 等下单指令）</td></tr>`;
    return;
  }

  els.tradesTableBody.innerHTML = filtered
    .map((t) => {
      const win = t.net_pnl >= 0;
      const sideBadge = t.side === "LONG" ? `<span class="tt-badge badge-long">做多</span>` : `<span class="tt-badge badge-short">做空</span>`;
      const selCls = t.id === state.selectedTradeId ? "selected-row" : "";
      return `<tr class="clickable-row ${selCls}" data-trade-id="${t.id}">
        <td>${t.id}</td>
        <td>${sideBadge}</td>
        <td>${fmtDate(t.entry_ts)}</td>
        <td>${fmtDate(t.exit_ts)}</td>
        <td>${t.entry_price}</td>
        <td>${t.exit_price}</td>
        <td>${Math.round(t.weight * 100)}%</td>
        <td>${t.bars}</td>
        <td class="${win ? "txt-up" : "txt-dn"}">${win ? "+" : ""}${t.net_pnl.toFixed(2)}</td>
        <td class="${win ? "txt-up" : "txt-dn"}">${win ? "+" : ""}${t.pnl_pct.toFixed(2)}%</td>
        <td style="font-family:var(--font-sans);">${t.entry_reason || ""}</td>
        <td style="font-family:var(--font-sans);color:var(--text-muted);">${t.exit_reason || ""}</td>
      </tr>`;
    })
    .join("");

  els.tradesTableBody.querySelectorAll("tr[data-trade-id]").forEach((row) => {
    row.addEventListener("click", () => {
      const id = parseInt(row.getAttribute("data-trade-id"), 10);
      const tr = (state.lastResult?.trades || []).find((x) => x.id === id);
      if (!tr) return;
      state.selectedTradeId = id;
      els.tradesTableBody.querySelectorAll("tr").forEach((r) => r.classList.remove("selected-row"));
      row.classList.add("selected-row");
      chart.jumpToTrade(tr);
    });
  });
}

function renderAlerts(alerts, totalAlerts = 0) {
  const list = alerts || [];
  els.alertsCountBadge.textContent = String(totalAlerts || list.length);
  if (list.length === 0) {
    els.alertsTableBody.innerHTML = `<tr><td colspan="5" style="text-align:center;color:var(--text-muted);padding:18px;">暂无 alertcondition() 预警触发记录</td></tr>`;
    return;
  }

  // Show newest alerts first
  const rev = [...list].reverse();
  els.alertsTableBody.innerHTML = rev
    .map((al, idx) => {
      const dir = (al.direction || "").toLowerCase();
      const badge = dir === "buy"
        ? `<span class="tt-badge badge-long">BUY</span>`
        : dir === "sell"
          ? `<span class="tt-badge badge-short">SELL</span>`
          : `<span class="tt-badge badge-exit">ALERT</span>`;
      return `<tr class="clickable-row" data-alert-idx="${al.chart_idx}">
        <td>${list.length - idx}</td>
        <td>${fmtDate(al.ts)}</td>
        <td>${badge}</td>
        <td style="font-family:var(--font-sans);">${al.title}</td>
        <td>${al.price}</td>
      </tr>`;
    })
    .join("");

  els.alertsTableBody.querySelectorAll("tr[data-alert-idx]").forEach((row) => {
    row.addEventListener("click", () => {
      const cIdx = parseInt(row.getAttribute("data-alert-idx"), 10);
      if (cIdx >= 0) chart.jumpToBar(cIdx);
    });
  });
}

function renderYearlyAndMonthly(yearly, monthly) {
  const yList = yearly || [];
  els.yearlyTableBody.innerHTML =
    yList.length === 0
      ? `<tr><td colspan="5" class="txt-muted" style="text-align:center;">暂无年度统计</td></tr>`
      : yList
          .map((y) => `<tr><td><b>${y.year}</b></td><td class="${y.return_pct >= 0 ? "txt-up" : "txt-dn"}">${fmtSignedPct(y.return_pct)}</td><td class="txt-dn">-${y.max_dd_pct.toFixed(2)}%</td><td>${y.trades}</td><td>${y.win_rate.toFixed(1)}%</td></tr>`)
          .join("");

  const years = Object.keys(monthly || {}).sort();
  if (years.length === 0) {
    els.monthlyHeatmapTable.innerHTML = `<tr><td class="txt-muted">暂无月度数据</td></tr>`;
    return;
  }

  let head = `<thead><tr><th>年份</th>${Array.from({ length: 12 }, (_, i) => `<th style="text-align:center;">${i + 1}月</th>`).join("")}</tr></thead>`;
  let body = "<tbody>";
  for (const yr of years) {
    body += `<tr><td><b>${yr}</b></td>`;
    for (let m = 1; m <= 12; m++) {
      const val = monthly[yr]?.[m];
      if (val === undefined) {
        body += `<td class="heatmap-cell txt-muted">-</td>`;
      } else {
        const isLight = state.settings.theme === "light";
        const isCn = state.settings.colorScheme === "cn";
        const intensity = Math.min(0.65, Math.abs(val) / 30 + (isLight ? 0.14 : 0.1));
        const posRgb = isCn ? "239, 83, 80" : "38, 166, 154";
        const negRgb = isCn ? "38, 166, 154" : "239, 83, 80";
        const bg = val >= 0 ? `rgba(${posRgb}, ${intensity})` : `rgba(${negRgb}, ${intensity})`;
        const txtColor = isLight && intensity < 0.35 ? "#0f172a" : "#f8fafc";
        body += `<td class="heatmap-cell" style="background:${bg};color:${txtColor};">${val >= 0 ? "+" : ""}${val.toFixed(1)}</td>`;
      }
    }
    body += "</tr>";
  }
  body += "</tbody>";
  els.monthlyHeatmapTable.innerHTML = head + body;
}

// ---------------- Strategy CRUD ----------------
let pendingNewScriptLang = "pinescript";

function updateNewStrategyExtHint() {
  const raw = (els.newStrategyNameInput.value || "my_strategy").trim().replace(/\.(aiscript|pinescript|txt|pine)$/i, "");
  const ext = pendingNewScriptLang === "pinescript" ? ".pinescript" : ".aiscript";
  els.newStrategyExtHint.textContent = `将保存为：strategies/${raw || "my_strategy"}${ext}`;
}

function openNewStrategyModal() {
  pendingNewScriptLang = state.currentScriptType === "pinescript" ? "pinescript" : "pinescript";
  els.newStrategyLangGroup.querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.lang === pendingNewScriptLang);
  });
  els.newStrategyNameInput.value =
    pendingNewScriptLang === "pinescript" ? "my_pine_v5_strategy" : "my_aicoin_v2_strategy";
  updateNewStrategyExtHint();
  els.newStrategyModal.classList.remove("hidden");
  setTimeout(() => els.newStrategyNameInput.select(), 20);
}

async function confirmCreateNewStrategy() {
  const name = els.newStrategyNameInput.value.trim();
  if (!name) {
    showToast("请输入策略文件名", true);
    return;
  }
  const tpl = pendingNewScriptLang === "pinescript" ? BLANK_PINESCRIPT_TEMPLATE : BLANK_AISCRIPT_TEMPLATE;
  try {
    const res = await apiFetch("/api/strategies", {
      method: "POST",
      body: JSON.stringify({ id: name, code: tpl, script_type: pendingNewScriptLang }),
    });
    els.newStrategyModal.classList.add("hidden");
    await loadStrategies(res.strategy.id);
    const label = res.strategy.script_type === "pinescript" ? "Pine Script v5" : "AIScript v2";
    showToast(`已创建 ${label} 策略: ${res.strategy.filename}`);
    await runBacktest(false);
  } catch (err) {
    showToast(`创建失败: ${err.message}`, true);
  }
}

async function saveCurrentStrategy(customId = null) {
  const targetId = customId || state.currentStrategyId;
  if (!targetId) return saveAsStrategy();
  try {
    const res = await apiFetch("/api/strategies", {
      method: "POST",
      body: JSON.stringify({ id: targetId, code: editor.getValue() }),
    });
    await loadStrategies(res.strategy.id);
    const label = res.strategy.script_type === "pinescript" ? "Pine Script v5" : "AIScript v2";
    showToast(`${label} 策略已保存: ${res.strategy.filename}`);
  } catch (err) {
    showToast(`保存失败: ${err.message}`, true);
  }
}

async function saveAsStrategy() {
  const ext = state.currentScriptType === "pinescript" ? ".pinescript" : ".aiscript";
  const name = prompt(
    `请输入新策略文件名 ID (将自动保存为 ${ext}):`,
    `${state.currentStrategyId || "custom_strategy"}_copy`
  );
  if (!name || !name.trim()) return;
  await saveCurrentStrategy(name.trim());
}

function createNewStrategy() {
  openNewStrategyModal();
}

async function deleteCurrentStrategy() {
  if (!state.currentStrategyId) return;
  if (!confirm(`确定要删除策略脚本 "${state.currentStrategyId}" 吗？`)) return;
  try {
    await apiFetch(`/api/strategies/${encodeURIComponent(state.currentStrategyId)}`, { method: "DELETE" });
    showToast(`已删除策略 ${state.currentStrategyId}`);
    await loadStrategies();
    await runBacktest(false);
  } catch (err) {
    showToast(`删除失败: ${err.message}`, true);
  }
}

// ---------------- Parameter Grid Optimization ----------------
const optState = {
  specs: {}, // key -> { checked, min, max, step, type, label }
  pollTimer: null,
  lastResult: null,
  isWide: false,
};

function defaultGridSpec(p) {
  const cur = Number(state.paramValues[p.key] ?? p.default);
  if (p.type === "bool") {
    return { checked: false, type: "bool", label: p.label, min: 0, max: 1, step: 1 };
  }
  if (p.type === "int") {
    const step = cur <= 15 ? 2 : cur <= 60 ? 5 : cur <= 200 ? 15 : 30;
    const mn = Math.max(p.min ?? 1, cur - step * 2);
    const mx = cur + step * 2;
    return { checked: false, type: "int", label: p.label, min: mn, max: mx, step };
  }
  const absV = Math.abs(cur) || 1;
  const step = absV < 0.2 ? 0.04 : absV < 1.0 ? 0.2 : absV < 5.0 ? 0.5 : absV < 20 ? 2.0 : 5.0;
  const mn = Number(Math.max(p.min ?? 0, cur - step * 2).toFixed(4));
  const mx = Number((cur + step * 2).toFixed(4));
  return { checked: false, type: "float", label: p.label, min: mn, max: mx, step };
}

function countGridSteps(spec) {
  if (!spec || !spec.checked) return 1;
  if (spec.type === "bool") return 2;
  const mn = parseFloat(spec.min);
  const mx = parseFloat(spec.max);
  const st = parseFloat(spec.step);
  if (isNaN(mn) || isNaN(mx) || isNaN(st) || st <= 0 || mx < mn) return 0;
  return Math.min(200, Math.floor((mx - mn + st * 1e-6) / st) + 1);
}

function updateOptComboBadge() {
  const checked = Object.values(optState.specs).filter((s) => s.checked);
  if (checked.length === 0) {
    els.optComboBadge.textContent = "0 组";
    els.optComboBadge.className = "status-badge";
    return 0;
  }
  let total = 1;
  for (const s of checked) total *= countGridSteps(s);
  els.optComboBadge.textContent = `${total.toLocaleString()} 组`;
  els.optComboBadge.className = total > 1000 || total === 0 ? "status-badge err" : "status-badge ok";
  return total;
}

function renderOptimizeParams() {
  const host = els.optParamsList;
  const schema = state.paramsSchema || [];
  if (schema.length === 0) {
    host.innerHTML = `<div class="txt-muted" style="font-size:12px;">当前策略未解析到顶层参数，无法构建参数网格。</div>`;
    optState.specs = {};
    updateOptComboBadge();
    return;
  }

  // Preserve existing checked/range edits for matching keys
  const nextSpecs = {};
  for (const p of schema) {
    nextSpecs[p.key] = optState.specs[p.key]
      ? { ...optState.specs[p.key], label: p.label, type: p.type }
      : defaultGridSpec(p);
  }
  optState.specs = nextSpecs;

  host.innerHTML = "";
  for (const p of schema) {
    const sp = optState.specs[p.key];
    const item = document.createElement("div");
    item.className = `opt-param-item ${sp.checked ? "checked" : ""}`;
    const cnt = sp.checked ? `${countGridSteps(sp)} 档` : `当前: ${state.paramValues[p.key] ?? p.default}`;

    item.innerHTML = `
      <div class="opt-param-top">
        <label class="opt-param-check">
          <input type="checkbox" ${sp.checked ? "checked" : ""} />
          <span>${p.label} <span class="txt-muted" style="font-family:var(--font-mono);font-weight:400;font-size:10.5px;">(${p.key})</span></span>
        </label>
        <span class="opt-param-count">${cnt}</span>
      </div>
      ${
        sp.type !== "bool"
          ? `<div class="opt-param-inputs ${sp.checked ? "" : "hidden"}">
              <div class="opt-mini-field"><span>起始 Min</span><input type="number" data-f="min" step="any" value="${sp.min}" /></div>
              <div class="opt-mini-field"><span>结束 Max</span><input type="number" data-f="max" step="any" value="${sp.max}" /></div>
              <div class="opt-mini-field"><span>步长 Step</span><input type="number" data-f="step" step="any" value="${sp.step}" /></div>
            </div>`
          : ""
      }
    `;

    const cb = item.querySelector('input[type="checkbox"]');
    const countEl = item.querySelector(".opt-param-count");
    const inputsBox = item.querySelector(".opt-param-inputs");

    const refreshRow = () => {
      item.classList.toggle("checked", sp.checked);
      if (inputsBox) inputsBox.classList.toggle("hidden", !sp.checked);
      countEl.textContent = sp.checked ? `${countGridSteps(sp)} 档` : `当前: ${state.paramValues[p.key] ?? p.default}`;
      updateOptComboBadge();
    };

    cb.addEventListener("change", () => {
      sp.checked = cb.checked;
      refreshRow();
    });

    if (inputsBox) {
      inputsBox.querySelectorAll("input[data-f]").forEach((inp) => {
        inp.addEventListener("input", () => {
          sp[inp.dataset.f] = parseFloat(inp.value);
          refreshRow();
        });
      });
    }

    host.appendChild(item);
  }
  updateOptComboBadge();
}

async function startGridOptimization() {
  const dataset = els.datasetSelect.value;
  const code = editor.getValue();
  if (!dataset || !code.trim()) {
    showToast("请先选择数据集与策略脚本", true);
    return;
  }

  const param_specs = Object.entries(optState.specs)
    .filter(([, sp]) => sp.checked)
    .map(([key, sp]) => ({
      key,
      type: sp.type,
      min: parseFloat(sp.min),
      max: parseFloat(sp.max),
      step: parseFloat(sp.step),
    }));

  if (param_specs.length === 0) {
    showToast("请至少勾选 1 个要寻优的参数", true);
    return;
  }

  const total = updateOptComboBadge();
  if (total <= 0 || total > 1000) {
    showToast(total > 1000 ? "参数组合数超过 1,000 组上限，请增大步长或缩小范围" : "请检查起止与步长设置", true);
    return;
  }

  try {
    els.btnStartOptimize.disabled = true;
    els.btnCancelOptimize.classList.remove("hidden");
    els.optProgressBox.classList.remove("hidden");
    els.optProgressFill.classList.remove("done");
    els.optProgressFill.style.width = "2%";
    els.optProgressPct.textContent = "0%";
    els.optProgressText.textContent = `正在启动多核并行寻优 (${total} 组)...`;
    els.optBestLive.textContent = "";

    await apiFetch("/api/optimize/start", {
      method: "POST",
      body: JSON.stringify({
        dataset,
        code,
        base_params: { ...state.paramValues },
        param_specs,
        config: getEngineConfig(),
        objective: els.optObjective.value,
        oos_ratio: parseFloat(els.optOosRatio.value) || 0,
        min_trades: parseInt(els.optMinTrades.value, 10) || 0,
        max_dd_limit: parseFloat(els.optMaxDdLimit.value) || 0,
        workers: parseInt(els.optWorkers.value, 10) || 0,
      }),
    });

    pollOptimizeStatus();
  } catch (err) {
    els.btnStartOptimize.disabled = false;
    els.btnCancelOptimize.classList.add("hidden");
    showToast(`启动网格优化失败: ${err.message}`, true);
  }
}

async function cancelGridOptimization() {
  try {
    await apiFetch("/api/optimize/cancel", { method: "POST" });
    els.optProgressText.textContent = "正在停止并汇总已完成结果...";
  } catch {
    // ignore
  }
}

async function pollOptimizeStatus() {
  try {
    const res = await apiFetch("/api/optimize/status");
    const st = res.status;

    els.optProgressPct.textContent = `${st.percent.toFixed(0)}%`;
    els.optProgressFill.style.width = `${Math.min(100, st.percent)}%`;
    els.optProgressText.textContent = st.active
      ? `已完成 ${st.done} / ${st.total} 组 · 耗时 ${st.elapsed_s}s`
      : st.error
        ? `优化出错: ${st.error}`
        : `优化完成 ${st.done} / ${st.total} 组 · 总耗时 ${st.elapsed_s}s`;

    if (st.best) {
      const pStr = Object.entries(st.best.params || {})
        .map(([k, v]) => `${k}=${v}`)
        .join(", ");
      const oosPart =
        st.best.oos_return_pct !== null && st.best.oos_return_pct !== undefined
          ? ` | OOS ${fmtSignedPct(st.best.oos_return_pct)}`
          : "";
      els.optBestLive.innerHTML = `当前最优：<code>${pStr}</code> → 收益 <b class="${st.best.total_return_pct >= 0 ? "txt-up" : "txt-dn"}">${fmtSignedPct(st.best.total_return_pct)}</b> | 回撤 <b>-${st.best.max_dd_pct}%</b> | 夏普 <b>${st.best.sharpe}</b>${oosPart}`;
    }

    if (st.active) {
      clearTimeout(optState.pollTimer);
      optState.pollTimer = setTimeout(pollOptimizeStatus, 500);
    } else {
      els.btnStartOptimize.disabled = false;
      els.btnCancelOptimize.classList.add("hidden");
      els.optProgressFill.classList.add("done");
      if (st.error) {
        showToast(st.error, true);
      } else if (st.result) {
        optState.lastResult = st.result;
        renderOptimizeResults(st.result);
        showToast(`网格优化完成：共测试 ${st.result.completed_combos} 组 (${st.result.elapsed_s}s, ${st.result.workers} 核)`);
      }
    }
  } catch {
    // ignore transient poll errors
  }
}

async function previewOptParams(paramsObj) {
  Object.assign(state.paramValues, paramsObj);
  renderDynamicParams();
  await runBacktest(true);
  showToast(`已将参数预览到 K 线图: ${Object.entries(paramsObj).map(([k, v]) => `${k}=${v}`).join(", ")}`);
}

async function saveOptParams(paramsObj) {
  Object.assign(state.paramValues, paramsObj);
  renderDynamicParams();
  await saveParamsToStrategyFile();
  await runBacktest(true);
}

function renderOptimizeResults(res) {
  const rows = res.results || [];
  els.optResultsCard.classList.remove("hidden");
  els.optResultsTitle.textContent = `🏆 参数优化排行榜 (${res.passed_combos}/${res.completed_combos} 达标 · ${res.workers}核 · ${res.elapsed_s}s)`;

  if (res.used_fallback) {
    els.optResultsNotice.textContent = "提示：无组合满足当前过滤阈值，以下展示全部已完成组合供参考。";
    els.optResultsNotice.classList.remove("hidden");
  } else {
    els.optResultsNotice.classList.add("hidden");
  }

  // Show/hide IS & OOS columns
  els.optResultsTable.querySelectorAll(".opt-oos-col").forEach((el) => {
    el.classList.toggle("hidden", !res.has_oos);
  });

  if (rows.length === 0) {
    els.optResultsBody.innerHTML = `<tr><td colspan="11" class="txt-muted" style="text-align:center;padding:16px;">暂无优化结果</td></tr>`;
  } else {
    els.optResultsBody.innerHTML = rows
      .slice(0, 200)
      .map((r, idx) => {
        const paramHtml = Object.entries(r.params || {})
          .map(([k, v]) => `<span class="opt-param-pill">${k}=${v}</span>`)
          .join("");
        const isTd = res.has_oos
          ? `<td class="${r.is_return_pct >= 0 ? "txt-up" : "txt-dn"}">${fmtSignedPct(r.is_return_pct)}</td>`
          : "";
        const oosTd = res.has_oos
          ? `<td class="${r.oos_return_pct >= 0 ? "txt-up" : "txt-dn"}">${fmtSignedPct(r.oos_return_pct)}</td>`
          : "";
        return `<tr class="clickable-row" data-opt-idx="${idx}">
          <td><b>${idx + 1}</b></td>
          <td style="white-space:normal;min-width:130px;">${paramHtml}</td>
          <td class="${r.total_return_pct >= 0 ? "txt-up" : "txt-dn"}"><b>${fmtSignedPct(r.total_return_pct)}</b></td>
          ${isTd}
          ${oosTd}
          <td class="txt-dn">-${r.max_dd_pct.toFixed(1)}%</td>
          <td class="${r.sharpe >= 1 ? "txt-up" : ""}">${r.sharpe.toFixed(2)}</td>
          <td>${r.calmar.toFixed(2)}</td>
          <td>${r.win_rate_pct.toFixed(0)}%</td>
          <td>${r.total_trades}</td>
          <td>
            <div style="display:flex;gap:4px;">
              <button class="opt-action-btn" data-opt-preview="${idx}" title="在 K 线图上预览该组参数">预览</button>
              <button class="opt-action-btn save-btn" data-opt-save="${idx}" title="将此组最优参数保存回策略文件">保存</button>
            </div>
          </td>
        </tr>`;
      })
      .join("");

    els.optResultsBody.querySelectorAll("[data-opt-preview]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const r = rows[parseInt(btn.dataset.optPreview, 10)];
        if (r) previewOptParams(r.params);
      });
    });
    els.optResultsBody.querySelectorAll("[data-opt-save]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const r = rows[parseInt(btn.dataset.optSave, 10)];
        if (r) saveOptParams(r.params);
      });
    });
    els.optResultsBody.querySelectorAll("tr[data-opt-idx]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const r = rows[parseInt(tr.dataset.optIdx, 10)];
        if (r) previewOptParams(r.params);
      });
    });
  }

  // Setup 2D Parameter Plateau Heatmap if >= 2 optimized parameters
  const keys = res.keys || [];
  if (keys.length >= 2 && rows.length > 0) {
    els.optHeatmapCard.classList.remove("hidden");
    const opts = keys.map((k) => `<option value="${k}">${k}</option>`).join("");
    els.optHeatX.innerHTML = opts;
    els.optHeatY.innerHTML = opts;
    els.optHeatX.value = keys[0];
    els.optHeatY.value = keys[1];
    renderOptHeatmap();
  } else {
    els.optHeatmapCard.classList.add("hidden");
  }
}

function renderOptHeatmap() {
  const res = optState.lastResult;
  if (!res || !res.results || res.results.length === 0) return;
  const kx = els.optHeatX.value;
  const ky = els.optHeatY.value;
  const metric = els.optHeatMetric.value;
  if (!kx || !ky || kx === ky) {
    els.optHeatmapTable.innerHTML = `<tr><td class="txt-muted">请选择两个不同的参数作为 X / Y 轴</td></tr>`;
    return;
  }

  const xVals = Array.from(new Set(res.results.map((r) => r.params[kx]))).sort((a, b) => Number(a) - Number(b));
  const yVals = Array.from(new Set(res.results.map((r) => r.params[ky]))).sort((a, b) => Number(a) - Number(b));

  // For >2D grids, pick the best row for each (x, y) slice
  const cellMap = new Map();
  let minM = Infinity;
  let maxM = -Infinity;
  const lowerIsBetter = metric === "max_dd_pct";

  for (const r of res.results) {
    const val = r[metric];
    if (val === null || val === undefined) continue;
    const ck = `${r.params[kx]}|${r.params[ky]}`;
    const prev = cellMap.get(ck);
    if (!prev || (lowerIsBetter ? val < prev.val : val > prev.val)) {
      cellMap.set(ck, { val: Number(val), row: r });
    }
  }
  for (const c of cellMap.values()) {
    if (c.val < minM) minM = c.val;
    if (c.val > maxM) maxM = c.val;
  }

  let html = `<thead><tr><th>${ky} \\ ${kx}</th>${xVals.map((xv) => `<th>${xv}</th>`).join("")}</tr></thead><tbody>`;
  const isLight = state.settings.theme === "light";
  const isCn = state.settings.colorScheme === "cn";
  const posRgb = isCn ? "239, 83, 80" : "38, 166, 154";
  const negRgb = isCn ? "38, 166, 154" : "239, 83, 80";

  for (const yv of yVals) {
    html += `<tr><td><b>${yv}</b></td>`;
    for (const xv of xVals) {
      const cell = cellMap.get(`${xv}|${yv}`);
      if (!cell) {
        html += `<td class="txt-muted">-</td>`;
        continue;
      }
      const v = cell.val;
      const norm = maxM > minM ? (v - minM) / (maxM - minM) : 0.5;
      const good = lowerIsBetter ? 1 - norm : norm;
      const isPos = lowerIsBetter ? good >= 0.5 : v >= 0;
      const alpha = isPos ? 0.12 + good * 0.56 : 0.12 + (1 - good) * 0.52;
      const bg = `rgba(${isPos ? posRgb : negRgb}, ${alpha.toFixed(2)})`;
      const txtCol = isLight && alpha < 0.36 ? "#0f172a" : "#f8fafc";
      const suffix = metric.includes("pct") ? "%" : "";
      const txt = `${!lowerIsBetter && v > 0 ? "+" : ""}${v.toFixed(metric === "sharpe" || metric === "calmar" ? 2 : 1)}${suffix}`;
      const pJson = encodeURIComponent(JSON.stringify(cell.row.params));
      html += `<td class="opt-heat-cell" data-heat-params="${pJson}" style="background:${bg};color:${txtCol};" title="${kx}=${xv}, ${ky}=${yv} → ${txt} (点击预览)">${txt}</td>`;
    }
    html += "</tr>";
  }
  html += "</tbody>";
  els.optHeatmapTable.innerHTML = html;

  els.optHeatmapTable.querySelectorAll("[data-heat-params]").forEach((td) => {
    td.addEventListener("click", () => {
      const pObj = JSON.parse(decodeURIComponent(td.dataset.heatParams));
      previewOptParams(pObj);
    });
  });
}

function exportOptimizeCsv() {
  const res = optState.lastResult;
  if (!res || !res.results || res.results.length === 0) return;
  const keys = res.keys || [];
  const cols = [
    ...keys,
    "total_return_pct",
    "cagr_pct",
    "max_dd_pct",
    "sharpe",
    "calmar",
    "win_rate_pct",
    "profit_factor",
    "total_trades",
    ...(res.has_oos ? ["is_return_pct", "oos_return_pct", "oos_max_dd_pct", "oos_sharpe"] : []),
    "score",
  ];
  const lines = [cols.join(",")];
  for (const r of res.results) {
    lines.push(
      cols
        .map((c) => (keys.includes(c) ? r.params[c] : r[c] ?? ""))
        .join(",")
    );
  }
  const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `grid_opt_${state.currentStrategyId || "strategy"}_${els.datasetSelect.value.replace(".csv", "")}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

// ---------------- Binance Downloader ----------------
let dlPollTimer = null;
let dlPrevCompletedCount = 0;

function renderDownloadStatus(st) {
  if (!st || !st.intervals || st.intervals.length === 0) {
    els.dlProgressList.classList.add("hidden");
    return;
  }
  els.dlProgressList.classList.remove("hidden");
  let html = "";
  for (const iv of st.intervals) {
    const p = st.per_interval?.[iv] || { percent: 0, stage: "queued", detail: "等待中..." };
    const done = p.stage === "done" || p.percent >= 100;
    html += `<div class="dl-prog-item">
      <div class="dl-prog-top">
        <span><b>${st.symbol} · ${iv}</b> <span class="txt-muted">(${st.market.toUpperCase()})</span></span>
        <span style="font-family:var(--font-mono);color:${done ? "var(--up)" : "var(--accent)"};">${p.percent.toFixed(0)}%</span>
      </div>
      <div class="dl-prog-bar-track"><div class="dl-prog-bar-fill ${done ? "done" : ""}" style="width:${Math.min(100, p.percent)}%"></div></div>
      <div style="font-size:11px;color:var(--text-muted);margin-top:4px;">${p.detail || ""}</div>
    </div>`;
  }
  if (st.error) {
    html += `<div class="dl-prog-item" style="border-color:var(--dn);color:#fca5a5;">下载出错：${st.error}</div>`;
  }
  els.dlProgressList.innerHTML = html;
}

async function pollBinanceStatus() {
  try {
    const res = await apiFetch("/api/binance/status");
    const st = res.status;
    renderDownloadStatus(st);
    els.btnStartBinanceDl.disabled = Boolean(st.active);
    els.btnStartBinanceDl.textContent = st.active ? "正在从币安下载..." : "开始下载全量数据";
    const compLen = (st.completed || []).length;
    if (compLen > dlPrevCompletedCount) {
      dlPrevCompletedCount = compLen;
      await loadDatasets(els.datasetSelect.value);
    }
    if (st.active) {
      clearTimeout(dlPollTimer);
      dlPollTimer = setTimeout(pollBinanceStatus, 1000);
    } else if (st.finished_at && !st.error && compLen > 0) {
      await loadDatasets(els.datasetSelect.value);
      showToast(`币安 ${st.symbol} 全量K线下载完成 (${compLen} 个周期)`);
    }
  } catch {
    // ignore
  }
}

async function startBinanceDownload() {
  const symbol = els.dlSymbolInput.value.trim().toUpperCase();
  const market = els.dlMarketSelect.value;
  const intervals = Array.from(els.dlIntervalsBox.querySelectorAll("input:checked")).map((i) => i.value);
  const force_full = els.dlForceFull.checked;
  if (!symbol || intervals.length === 0) {
    showToast("请输入交易对并至少选择一个K线周期", true);
    return;
  }
  try {
    dlPrevCompletedCount = 0;
    els.btnStartBinanceDl.disabled = true;
    await apiFetch("/api/binance/download", {
      method: "POST",
      body: JSON.stringify({ symbol, market, intervals, force_full }),
    });
    showToast(`已开始从币安下载 ${symbol} (${intervals.join(", ")})`);
    pollBinanceStatus();
  } catch (err) {
    els.btnStartBinanceDl.disabled = false;
    showToast(err.message, true);
  }
}

async function handleCsvUpload(file) {
  if (!file) return;
  try {
    setStatus("正在导入CSV...", "");
    const content = await file.text();
    const res = await apiFetch("/api/datasets/upload", {
      method: "POST",
      body: JSON.stringify({ filename: file.name, content }),
    });
    await loadDatasets(res.dataset);
    showToast(`成功导入 ${res.dataset} (${res.bars.toLocaleString()} K线)`);
    await runBacktest(false);
  } catch (err) {
    setStatus("导入失败", "err");
    showToast(`CSV 导入失败: ${err.message}`, true);
  }
}

// ---------------- Tabs & Splitters ----------------
function switchAnalyticsTab(tabName) {
  els.analyticsTabs.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  ["overview", "trades", "alerts", "monthly"].forEach((t) => {
    $(`tab-${t}`).classList.toggle("hidden", t !== tabName);
  });
  els.tradeFilterBar.style.display = tabName === "trades" ? "flex" : "none";
}

function switchDockTab(dockName) {
  els.dockTabs.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.dock === dockName);
  });
  ["script", "config", "optimize", "settings"].forEach((d) => {
    $(`dock-${d}`).classList.toggle("hidden", d !== dockName);
  });
  if (dockName !== "optimize" && optState.isWide) {
    optState.isWide = false;
    $("rightDock").classList.remove("opt-wide");
    els.btnOptExpand.textContent = "⛶ 宽屏";
  }
}

function setupSplitters() {
  const vSplit = $("vSplitter");
  const rightDock = $("rightDock");
  let vDragging = false;
  vSplit.addEventListener("mousedown", (e) => {
    vDragging = true;
    vSplit.classList.add("dragging");
    e.preventDefault();
  });

  const hSplit = $("hSplitter");
  const analyticsSec = $("analyticsSection");
  let hDragging = false;
  hSplit.addEventListener("mousedown", (e) => {
    hDragging = true;
    hSplit.classList.add("dragging");
    e.preventDefault();
  });

  window.addEventListener("mousemove", (e) => {
    if (vDragging) {
      rightDock.style.width = `${Math.max(320, Math.min(window.innerWidth * 0.65, window.innerWidth - e.clientX))}px`;
    }
    if (hDragging) {
      analyticsSec.style.height = `${Math.max(110, Math.min(window.innerHeight * 0.65, window.innerHeight - e.clientY))}px`;
    }
  });

  window.addEventListener("mouseup", () => {
    if (vDragging) {
      vDragging = false;
      vSplit.classList.remove("dragging");
    }
    if (hDragging) {
      hDragging = false;
      hSplit.classList.remove("dragging");
    }
  });
}

function bindUIEvents() {
  els.btnRun.addEventListener("click", () => runBacktest(true));

  els.datasetSelect.addEventListener("change", () => {
    state.currentDatasetId = els.datasetSelect.value;
    const ds = state.datasets.find((d) => d.id === state.currentDatasetId);
    applyDateRangeForDataset(ds, { allowAutoSlice1m: true });
    updateQuickTfBar();
    runBacktest(false);
  });

  els.tfQuickGroup.querySelectorAll("[data-tf]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tf = btn.dataset.tf;
      const match = findDatasetForTf(tf);
      if (match) {
        els.datasetSelect.value = match.id;
        els.datasetSelect.dispatchEvent(new Event("change"));
      } else {
        els.binanceModal.classList.remove("hidden");
        pollBinanceStatus();
        showToast(`尚未下载 ${tf} 数据，可在此一键从币安拉取全量K线`);
      }
    });
  });

  els.quickRangeGroup.querySelectorAll(".pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedRangeDays = parseInt(btn.dataset.days, 10);
      const ds = state.datasets.find((d) => d.id === els.datasetSelect.value);
      applyDateRangeForDataset(ds, { allowAutoSlice1m: false });
      runBacktest(false);
    });
  });

  const bindToggle = (el, optKey) => {
    el.addEventListener("click", () => {
      const next = !el.classList.contains("active");
      el.classList.toggle("active", next);
      chart.setOption(optKey, next);
    });
  };
  bindToggle(els.toggleVolume, "showVolume");
  bindToggle(els.toggleIndicatorPanes, "showIndicatorPanes");
  bindToggle(els.toggleEquity, "showEquity");
  bindToggle(els.toggleMarkers, "showMarkers");
  bindToggle(els.toggleConnectors, "showConnectors");
  bindToggle(els.toggleGrid, "showGrid");

  els.btnCollapseSubPanes.addEventListener("click", () => {
    if (chart.areAllSubPanesHidden()) {
      chart.options.showVolume = true;
      chart.options.showIndicatorPanes = true;
      chart.options.showEquity = true;
      chart.hiddenPanes.clear();
    }
    chart.setAllSubPanesCollapsed(!chart.areAllSubPanesCollapsed());
  });

  els.btnHideAllSubPanes.addEventListener("click", () => {
    if (chart.areAllSubPanesHidden()) {
      chart.options.showVolume = true;
      chart.options.showIndicatorPanes = true;
      chart.options.showEquity = true;
      chart.hiddenPanes.clear();
      chart.collapsedPanes.clear();
    } else {
      chart.options.showVolume = false;
      chart.options.showIndicatorPanes = false;
      chart.options.showEquity = false;
    }
    chart.lastLegendState = "";
    chart._scheduleDraw(true, true);
    syncSubPaneToolbarButtons();
  });

  els.btnZoomIn.addEventListener("click", () => chart.zoomBy(0.7));
  els.btnZoomOut.addEventListener("click", () => chart.zoomBy(1.4));
  els.btnResetZoom.addEventListener("click", () => chart.resetZoom());
  els.btnFitAll.addEventListener("click", () => chart.fitAll());

  els.analyticsTabs.querySelectorAll(".tab-btn").forEach((b) => {
    b.addEventListener("click", () => switchAnalyticsTab(b.dataset.tab));
  });
  els.dockTabs.querySelectorAll(".tab-btn").forEach((b) => {
    b.addEventListener("click", () => switchDockTab(b.dataset.dock));
  });

  els.tradeFilterSelect.addEventListener("change", () => {
    if (state.lastResult) renderTrades(state.lastResult.trades);
  });

  els.strategySelect.addEventListener("change", () => selectStrategy(els.strategySelect.value, true));
  els.btnSaveStrategy.addEventListener("click", () => saveCurrentStrategy());
  els.btnSaveAsStrategy.addEventListener("click", () => saveAsStrategy());
  els.btnNewStrategy.addEventListener("click", () => createNewStrategy());
  els.btnDeleteStrategy.addEventListener("click", () => deleteCurrentStrategy());
  els.btnApplyParams.addEventListener("click", () => runBacktest(true));
  els.btnSaveParamsToFile.addEventListener("click", () => saveParamsToStrategyFile());
  els.btnResetParams.addEventListener("click", () => {
    for (const p of state.paramsSchema) state.paramValues[p.key] = p.default;
    renderDynamicParams();
    scheduleAutoRun(true, 60);
  });

  [els.cfgCapital, els.cfgLeverage, els.cfgFee, els.cfgSlippage, els.cfgFunding].forEach((inp) => {
    inp.addEventListener("input", () => scheduleAutoRun(true, 320));
    inp.addEventListener("change", () => scheduleAutoRun(true, 320));
  });
  [els.cfgStartDate, els.cfgEndDate].forEach((inp) =>
    inp.addEventListener("change", () => {
      state.selectedRangeDays = els.cfgStartDate.value || els.cfgEndDate.value ? "custom" : 0;
      els.quickRangeGroup.querySelectorAll(".pill-btn").forEach((b) => {
        b.classList.toggle("active", state.selectedRangeDays === 0 && b.dataset.days === "0");
      });
      scheduleAutoRun(false, 220);
    })
  );
  els.cfgMaxBars.addEventListener("input", () => scheduleAutoRun(false, 320));
  els.cfgMaxBars.addEventListener("change", () => scheduleAutoRun(false, 320));

  els.uploadZone.addEventListener("click", () => els.csvFileInput.click());
  els.csvFileInput.addEventListener("change", (e) => {
    if (e.target.files?.[0]) handleCsvUpload(e.target.files[0]);
    e.target.value = "";
  });
  els.uploadZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.uploadZone.classList.add("dragover");
  });
  els.uploadZone.addEventListener("dragleave", () => els.uploadZone.classList.remove("dragover"));
  els.uploadZone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.uploadZone.classList.remove("dragover");
    if (e.dataTransfer.files?.[0]) handleCsvUpload(e.dataTransfer.files[0]);
  });

  els.btnBinanceDl.addEventListener("click", () => {
    els.binanceModal.classList.remove("hidden");
    pollBinanceStatus();
  });
  els.btnCloseBinanceModal.addEventListener("click", () => els.binanceModal.classList.add("hidden"));
  els.binanceModal.addEventListener("click", (e) => {
    if (e.target === els.binanceModal) els.binanceModal.classList.add("hidden");
  });
  els.btnStartBinanceDl.addEventListener("click", () => startBinanceDownload());
  document.querySelectorAll(".dl-sym-preset").forEach((b) => {
    b.addEventListener("click", () => {
      els.dlSymbolInput.value = b.dataset.sym;
    });
  });

  els.btnCloseNewStrategyModal.addEventListener("click", () => els.newStrategyModal.classList.add("hidden"));
  els.btnCancelNewStrategy.addEventListener("click", () => els.newStrategyModal.classList.add("hidden"));
  els.newStrategyModal.addEventListener("click", (e) => {
    if (e.target === els.newStrategyModal) els.newStrategyModal.classList.add("hidden");
  });
  els.newStrategyLangGroup.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      pendingNewScriptLang = btn.dataset.lang === "aiscript" ? "aiscript" : "pinescript";
      els.newStrategyLangGroup.querySelectorAll(".seg-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.lang === pendingNewScriptLang);
      });
      if (els.newStrategyNameInput.value === "my_pine_v5_strategy" || els.newStrategyNameInput.value === "my_aicoin_v2_strategy") {
        els.newStrategyNameInput.value =
          pendingNewScriptLang === "pinescript" ? "my_pine_v5_strategy" : "my_aicoin_v2_strategy";
      }
      updateNewStrategyExtHint();
    });
  });
  els.newStrategyNameInput.addEventListener("input", () => updateNewStrategyExtHint());
  els.newStrategyNameInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      confirmCreateNewStrategy();
    }
  });
  els.btnConfirmNewStrategy.addEventListener("click", () => confirmCreateNewStrategy());

  // Grid Optimization controls
  els.btnOpenOptimize.addEventListener("click", () => switchDockTab("optimize"));
  els.btnOptExpand.addEventListener("click", () => {
    optState.isWide = !optState.isWide;
    $("rightDock").classList.toggle("opt-wide", optState.isWide);
    els.btnOptExpand.classList.toggle("active", optState.isWide);
    els.btnOptExpand.textContent = optState.isWide ? "🗗 还原" : "⛶ 宽屏";
  });
  els.btnStartOptimize.addEventListener("click", () => startGridOptimization());
  els.btnCancelOptimize.addEventListener("click", () => cancelGridOptimization());
  els.btnExportOptCsv.addEventListener("click", () => exportOptimizeCsv());
  [els.optHeatX, els.optHeatY, els.optHeatMetric].forEach((sel) => {
    sel.addEventListener("change", () => renderOptHeatmap());
  });

  // Settings
  els.btnOpenSettings.addEventListener("click", () => switchDockTab("settings"));
  els.setThemeGroup.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      updateSetting("theme", btn.dataset.val, { reRenderTables: true });
      showToast(btn.dataset.val === "light" ? "已切换为亮色模式" : "已切换为暗色模式");
    });
  });
  els.setColorSchemeGroup.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      updateSetting("colorScheme", btn.dataset.val, { reRenderTables: true });
      showToast(btn.dataset.val === "cn" ? "已切换为红涨绿跌" : "已切换为绿涨红跌");
    });
  });
  els.setTimezone.addEventListener("change", () => updateSetting("tzOffsetHours", parseInt(els.setTimezone.value, 10) || 0, { reRenderTables: true }));
  els.setEditorFontSize.addEventListener("change", () => updateSetting("editorFontSize", parseFloat(els.setEditorFontSize.value) || 12.5));
  els.setEnableDownsampling.addEventListener("change", () => updateSetting("enableDownsampling", els.setEnableDownsampling.checked));
  els.setDownsampleThreshold.addEventListener("input", () => updateSetting("downsampleThreshold", parseFloat(els.setDownsampleThreshold.value) || 1.5));
  els.setThinMarkers.addEventListener("change", () => updateSetting("thinMarkers", els.setThinMarkers.checked));
  els.setMaxChartBars.addEventListener("change", () => {
    const v = parseInt(els.setMaxChartBars.value, 10);
    updateSetting("maxChartBars", Number.isNaN(v) ? 60000 : v, { rerunBacktest: true });
  });
  els.setShowKlineTimeAxis.addEventListener("change", () => updateSetting("showKlineTimeAxis", els.setShowKlineTimeAxis.checked));
  els.setAutoSlice1m.addEventListener("change", () => updateSetting("autoSlice1m", els.setAutoSlice1m.checked));
  els.setZoomSensitivity.addEventListener("change", () => updateSetting("zoomSensitivity", parseFloat(els.setZoomSensitivity.value) || 1.0));
  els.autoRunCheck.addEventListener("change", () => updateSetting("autoRun", els.autoRunCheck.checked));
  els.setAutoRunMirror.addEventListener("change", () => updateSetting("autoRun", els.setAutoRunMirror.checked));
  els.btnResetSettings.addEventListener("click", () => {
    state.settings = { ...DEFAULT_SETTINGS };
    saveSettings();
    applySettings(true);
    showToast("已恢复全部默认系统设置");
  });

  window.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      runBacktest(true);
    }
  });
}

async function init() {
  applySettings(false);
  setupSplitters();
  bindUIEvents();
  try {
    setStatus("加载数据...", "");
    await loadDatasets();
    await loadStrategies();
    if (state.datasets.length > 0) {
      await runBacktest(false);
    } else {
      setStatus("请先下载K线数据", "");
      els.binanceModal.classList.remove("hidden");
      showToast("未检测到本地K线数据，可在此一键下载或导入 CSV");
    }
  } catch (err) {
    setStatus("初始化失败", "err");
    showToast(err.message, true);
  }
}

init();
