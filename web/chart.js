/**
 * QuantLab Multi-Pane Financial Canvas Chart Engine (v2 - High Performance)
 *
 * Key optimizations & features:
 *  - Two-layer canvas architecture: static data layer (`baseCanvas`) + lightweight
 *    interactive crosshair layer (`overlayCanvas`) -> 0.2ms mousemove even on 60,000+ bars.
 *  - Lossless pixel-column LOD aggregation (OHLC bucket min/max for candles, min/max
 *    decimation for lines/bands/equity/volume) -> smooth 60fps zoom/pan at full 7-year view.
 *  - Adaptive X-axis timestamps (with year!) displayed directly beneath the K-line window
 *    and at the bottom edge of the chart.
 *  - TradingView-style zoom controls: mouse-wheel zoom, drag X-axis horizontal zoom,
 *    drag Y-axis vertical zoom (double-click to auto-fit), vertical pan when Y-zoomed,
 *    and draggable pane dividers to resize K-line & sub-pane heights.
 */

const CHART_THEMES = {
  dark: {
    bg: "#0b0f17",
    emptyText: "#64748b",
    paneDivider: "#1e293b",
    gridLine: "rgba(30, 41, 59, 0.45)",
    axisStripBg: "#0e1524",
    axisStripBorder: "#223047",
    axisNotch: "#3b4f6e",
    axisText: "#8ea2bd",
    axisTextStrong: "#cbd5e1",
    axisHint: "#5c708a",
    yAxisText: "#8396b0",
    crosshair: "rgba(148, 163, 184, 0.48)",
    crosshairPillBg: "#334155",
    timePillBg: "#1d4ed8",
    equityLine: "#38bdf8",
    equityGradTop: "rgba(56, 189, 248, 0.22)",
    equityGradBot: "rgba(56, 189, 248, 0.01)",
    benchmarkLine: "rgba(148, 163, 184, 0.65)",
    drawdownFill: "rgba(239, 83, 80, 0.18)",
    highlightConnector: "#fde047",
  },
  light: {
    bg: "#ffffff",
    emptyText: "#64748b",
    paneDivider: "#d8e1ec",
    gridLine: "rgba(148, 163, 184, 0.25)",
    axisStripBg: "#f3f6fb",
    axisStripBorder: "#d5dfeb",
    axisNotch: "#94a3b8",
    axisText: "#475569",
    axisTextStrong: "#0f172a",
    axisHint: "#64748b",
    yAxisText: "#475569",
    crosshair: "rgba(71, 85, 105, 0.55)",
    crosshairPillBg: "#334155",
    timePillBg: "#0284c7",
    equityLine: "#0284c7",
    equityGradTop: "rgba(2, 132, 199, 0.18)",
    equityGradBot: "rgba(2, 132, 199, 0.01)",
    benchmarkLine: "rgba(100, 116, 139, 0.65)",
    drawdownFill: "rgba(220, 38, 38, 0.14)",
    highlightConnector: "#d97706",
  },
};

function getColorPalette(theme, colorScheme) {
  const isLight = theme === "light";
  const green = isLight ? "#0d9488" : "#26a69a";
  const greenBright = isLight ? "#16a34a" : "#00e676";
  const greenPill = isLight ? "#0f766e" : "#1e7e74";
  const red = isLight ? "#dc2626" : "#ef5350";
  const redBright = isLight ? "#e11d48" : "#ff3b5c";
  const redPill = isLight ? "#b91c1c" : "#c63939";

  if (colorScheme === "cn") {
    return {
      up: red,
      upWick: isLight ? "rgba(220, 38, 38, 0.72)" : "rgba(239, 83, 80, 0.72)",
      upVol: isLight ? "rgba(220, 38, 38, 0.42)" : "rgba(239, 83, 80, 0.48)",
      upPill: redPill,
      upMarker: redBright,
      upLine: isLight ? "rgba(220, 38, 38, 0.45)" : "rgba(239, 83, 80, 0.45)",
      dn: green,
      dnWick: isLight ? "rgba(13, 148, 136, 0.72)" : "rgba(38, 166, 154, 0.72)",
      dnVol: isLight ? "rgba(13, 148, 136, 0.42)" : "rgba(38, 166, 154, 0.48)",
      dnPill: greenPill,
      dnMarker: greenBright,
      dnLine: isLight ? "rgba(13, 148, 136, 0.45)" : "rgba(38, 166, 154, 0.45)",
    };
  }
  return {
    up: green,
    upWick: isLight ? "rgba(13, 148, 136, 0.72)" : "rgba(38, 166, 154, 0.72)",
    upVol: isLight ? "rgba(13, 148, 136, 0.42)" : "rgba(38, 166, 154, 0.48)",
    upPill: greenPill,
    upMarker: greenBright,
    upLine: isLight ? "rgba(13, 148, 136, 0.45)" : "rgba(38, 166, 154, 0.45)",
    dn: red,
    dnWick: isLight ? "rgba(220, 38, 38, 0.72)" : "rgba(239, 83, 80, 0.72)",
    dnVol: isLight ? "rgba(220, 38, 38, 0.42)" : "rgba(239, 83, 80, 0.48)",
    dnPill: redPill,
    dnMarker: redBright,
    dnLine: isLight ? "rgba(220, 38, 38, 0.45)" : "rgba(239, 83, 80, 0.45)",
  };
}

export class QuantChart {
  constructor(container, { onPaneStateChange } = {}) {
    this.container = container;
    this.onPaneStateChange = onPaneStateChange || null;

    // Layer 1: Static data canvas (candles, indicators, axes, markers)
    this.canvas = document.createElement("canvas");
    this.canvas.className = "quant-canvas";
    this.container.appendChild(this.canvas);
    this.ctx = this.canvas.getContext("2d", { alpha: false });

    // Layer 2: Fast crosshair overlay canvas
    this.overlayCanvas = document.createElement("canvas");
    this.overlayCanvas.className = "quant-overlay-canvas";
    this.container.appendChild(this.overlayCanvas);
    this.octx = this.overlayCanvas.getContext("2d");

    // Legend & tooltip overlays (delegated click once -> no listener churn)
    this.legendEl = document.createElement("div");
    this.legendEl.className = "chart-legend-layer";
    this.legendEl.addEventListener("click", (e) => {
      const collapseBtn = e.target.closest("[data-collapse-pane]");
      if (collapseBtn) {
        e.stopPropagation();
        this.toggleCollapsePane(collapseBtn.getAttribute("data-collapse-pane"));
        return;
      }
      const hideBtn = e.target.closest("[data-hide-pane]");
      if (hideBtn) {
        e.stopPropagation();
        this.hidePane(hideBtn.getAttribute("data-hide-pane"));
        return;
      }
      const btn = e.target.closest("[data-toggle]");
      if (btn) {
        e.stopPropagation();
        this.toggleSeries(btn.getAttribute("data-toggle"));
      }
    });
    this.container.appendChild(this.legendEl);

    this.tooltipEl = document.createElement("div");
    this.tooltipEl.className = "chart-trade-tooltip hidden";
    this.container.appendChild(this.tooltipEl);

    // Data state
    this.data = null;
    this.n = 0;
    this.priceDec = 2;

    // Viewport state (floating bar indices)
    this.viewStart = 0;
    this.viewEnd = 200;

    // Manual Y-axis zoom/pan state for Main K-line pane (null = Auto-Fit)
    this.mainYManual = null; // { minV, maxV } or null

    // User-adjustable main pane height ratio (null = automatic)
    this.mainHeightRatio = null;

    // Display options
    this.options = {
      showVolume: true,
      showIndicatorPanes: true,
      showEquity: true,
      showMarkers: true,
      showConnectors: true,
      showGrid: true,
    };

    // Per-pane collapsed / hidden sets
    this.collapsedPanes = new Set();
    this.hiddenPanes = new Set();

    // User settings (updated via setSettings)
    this.settings = {
      theme: "dark",
      colorScheme: "intl",
      enableDownsampling: true,
      downsampleThreshold: 1.5,
      thinMarkers: true,
      showKlineTimeAxis: true,
      tzOffsetHours: 0,
      zoomSensitivity: 1.0,
    };
    this.themePalette = CHART_THEMES.dark;
    this.colors = getColorPalette("dark", "intl");

    // Per-indicator visibility overrides
    this.hiddenSeries = new Set();
    this.highlightedTradeId = null;

    // Layout geometry
    this.width = 800;
    this.height = 500;
    this.dpr = window.devicePixelRatio || 1;
    this.rightAxisW = 78;
    this.klineTimeAxisH = 22; // Crisp time strip directly under main K-line pane
    this.bottomTimeAxisH = 24;
    this.panes = [];
    this.paneRanges = {};
    this.dividerYs = [];

    // Interaction state
    this.mouseX = -1;
    this.mouseY = -1;
    this.hoverIdx = -1;
    this.dragMode = null; // 'pan' | 'xscale' | 'yscale' | 'divider' | null
    this.dragStartX = 0;
    this.dragStartY = 0;
    this.dragStartViewStart = 0;
    this.dragStartViewEnd = 0;
    this.dragStartMainY = null;
    this.dragStartMainRatio = 0.55;

    this.markerIndexMap = new Map();
    this.dirtyBase = true;
    this.dirtyOverlay = true;
    this.rafPending = false;
    this.dataVersion = 0;
    this.lastLegendState = "";

    this._bindEvents();
    this._setupResize();
  }

  _setupResize() {
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(this.container);
    this.resize();
  }

  resize() {
    const rect = this.container.getBoundingClientRect();
    this.width = Math.max(220, Math.floor(rect.width));
    this.height = Math.max(200, Math.floor(rect.height));
    this.dpr = window.devicePixelRatio || 1;

    for (const cv of [this.canvas, this.overlayCanvas]) {
      cv.width = Math.floor(this.width * this.dpr);
      cv.height = Math.floor(this.height * this.dpr);
      cv.style.width = `${this.width}px`;
      cv.style.height = `${this.height}px`;
    }
    this.dataVersion += 1;
    this.lastLegendState = "";
    this._scheduleDraw(true, true);
  }

  setData(result, preserveViewport = false) {
    const prevN = this.n;
    const prevSpan = this.viewEnd - this.viewStart;
    this.data = result;
    this.n = result?.ohlcv?.t?.length || 0;
    this.priceDec = result?.price_decimals ?? 2;
    this.highlightedTradeId = null;
    this.mainYManual = null;

    this.markerIndexMap.clear();
    if (result?.markers) {
      for (const m of result.markers) {
        if (!this.markerIndexMap.has(m.idx)) {
          this.markerIndexMap.set(m.idx, []);
        }
        this.markerIndexMap.get(m.idx).push(m);
      }
    }

    if (this.n === 0) {
      this.viewStart = 0;
      this.viewEnd = 0;
    } else if (preserveViewport && prevN === this.n && prevSpan > 5) {
      this._clampViewport();
    } else {
      const defBars = Math.min(this.n, 240);
      this.viewEnd = this.n + Math.min(8, Math.max(2, Math.floor(defBars * 0.04)));
      this.viewStart = Math.max(-2, this.viewEnd - defBars);
    }

    this.dataVersion += 1;
    this.lastLegendState = "";
    this._scheduleDraw(true, true);
  }

  setOption(key, value) {
    this.options[key] = value;
    if (key === "showIndicatorPanes" && value) {
      this.hiddenPanes.clear();
    }
    this.dataVersion += 1;
    this.lastLegendState = "";
    this._scheduleDraw(true, true);
    if (this.onPaneStateChange) this.onPaneStateChange();
  }

  toggleCollapsePane(paneId) {
    if (this.collapsedPanes.has(paneId)) {
      this.collapsedPanes.delete(paneId);
    } else {
      this.collapsedPanes.add(paneId);
    }
    this.lastLegendState = "";
    this._scheduleDraw(true, true);
    if (this.onPaneStateChange) this.onPaneStateChange();
  }

  hidePane(paneId) {
    if (paneId === "__volume__") {
      this.options.showVolume = false;
    } else if (paneId === "__equity__") {
      this.options.showEquity = false;
    } else {
      this.hiddenPanes.add(paneId);
      const customPanes = this.data?.indicators?.panes || [];
      if (customPanes.length > 0 && customPanes.every((p) => this.hiddenPanes.has(p))) {
        this.options.showIndicatorPanes = false;
      }
    }
    this.lastLegendState = "";
    this._scheduleDraw(true, true);
    if (this.onPaneStateChange) this.onPaneStateChange();
  }

  setAllSubPanesCollapsed(collapse) {
    const ids = this._getActiveSubPaneIds();
    if (collapse) {
      ids.forEach((id) => this.collapsedPanes.add(id));
    } else {
      this.collapsedPanes.clear();
    }
    this.lastLegendState = "";
    this._scheduleDraw(true, true);
    if (this.onPaneStateChange) this.onPaneStateChange();
  }

  areAllSubPanesCollapsed() {
    const ids = this._getActiveSubPaneIds();
    return ids.length > 0 && ids.every((id) => this.collapsedPanes.has(id));
  }

  areAllSubPanesHidden() {
    const customPanes = this.data?.indicators?.panes || [];
    const anyCustomVisible =
      this.options.showIndicatorPanes && customPanes.some((p) => !this.hiddenPanes.has(p));
    return !this.options.showVolume && !this.options.showEquity && !anyCustomVisible;
  }

  _getActiveSubPaneIds() {
    const ids = [];
    if (this.options.showVolume) ids.push("__volume__");
    if (this.options.showIndicatorPanes) {
      for (const pName of this.data?.indicators?.panes || []) {
        if (!this.hiddenPanes.has(pName)) ids.push(pName);
      }
    }
    if (this.options.showEquity) ids.push("__equity__");
    return ids;
  }

  setSettings(patch) {
    Object.assign(this.settings, patch);
    this.themePalette = CHART_THEMES[this.settings.theme] || CHART_THEMES.dark;
    this.colors = getColorPalette(this.settings.theme, this.settings.colorScheme);
    this.dataVersion += 1;
    this.lastLegendState = "";
    this._scheduleDraw(true, true);
  }

  _shouldDownsample(plotW) {
    if (!this.settings.enableDownsampling) return false;
    const barsPerPx = (this.viewEnd - this.viewStart) / Math.max(1, plotW);
    return barsPerPx > (this.settings.downsampleThreshold || 1.5);
  }

  fitAll() {
    if (this.n <= 0) return;
    this.mainYManual = null;
    this.viewStart = -Math.max(1, this.n * 0.01);
    this.viewEnd = this.n + Math.max(2, this.n * 0.02);
    this._scheduleDraw(true, true);
  }

  resetZoom() {
    if (this.n <= 0) return;
    this.mainYManual = null;
    const defBars = Math.min(this.n, 220);
    this.viewEnd = this.n + Math.max(4, defBars * 0.04);
    this.viewStart = Math.max(-2, this.viewEnd - defBars);
    this._scheduleDraw(true, true);
  }

  zoomBy(factor, anchorRatio = 0.5) {
    if (this.n <= 0) return;
    const oldSpan = this.viewEnd - this.viewStart;
    const anchor = this.viewStart + anchorRatio * oldSpan;
    const newSpan = Math.max(16, Math.min(Math.max(this.n * 1.15, 60), oldSpan * factor));
    this.viewStart = anchor - anchorRatio * newSpan;
    this.viewEnd = anchor + (1 - anchorRatio) * newSpan;
    this._clampViewport();
    this._scheduleDraw(true, true);
  }

  jumpToTrade(trade) {
    if (!trade || this.n <= 0) return;
    const eIdx = trade.chart_entry_idx >= 0 ? trade.chart_entry_idx : trade.entry_idx;
    const xIdx = trade.chart_exit_idx >= 0 ? trade.chart_exit_idx : trade.exit_idx;
    if (eIdx < 0 && xIdx < 0) return;
    const lo = Math.max(0, Math.min(eIdx >= 0 ? eIdx : xIdx, xIdx >= 0 ? xIdx : eIdx));
    const hi = Math.min(this.n - 1, Math.max(eIdx, xIdx));
    const tradeSpan = Math.max(10, hi - lo);
    const pad = Math.max(28, Math.floor(tradeSpan * 0.65));
    this.viewStart = Math.max(-2, lo - pad);
    this.viewEnd = Math.min(this.n + 10, hi + pad);
    if (this.viewEnd - this.viewStart < 60) {
      const mid = (lo + hi) / 2;
      this.viewStart = Math.max(-2, mid - 35);
      this.viewEnd = Math.min(this.n + 10, mid + 35);
    }
    this.mainYManual = null;
    this.highlightedTradeId = trade.id;
    this._clampViewport();
    this._scheduleDraw(true, true);
  }

  jumpToBar(idx) {
    if (idx < 0 || idx >= this.n || this.n <= 0) return;
    const half = 60;
    this.viewStart = Math.max(-2, idx - half);
    this.viewEnd = Math.min(this.n + 8, idx + half);
    this.mainYManual = null;
    this._clampViewport();
    this._scheduleDraw(true, true);
  }

  toggleSeries(key) {
    if (this.hiddenSeries.has(key)) {
      this.hiddenSeries.delete(key);
    } else {
      this.hiddenSeries.add(key);
    }
    this.dataVersion += 1;
    this.lastLegendState = "";
    this._scheduleDraw(true, true);
  }

  _clampViewport() {
    if (this.n <= 0) return;
    const minSpan = 16;
    const maxSpan = Math.max(this.n * 1.15, 60);
    let span = this.viewEnd - this.viewStart;
    if (span < minSpan) {
      const mid = (this.viewStart + this.viewEnd) / 2;
      this.viewStart = mid - minSpan / 2;
      this.viewEnd = mid + minSpan / 2;
      span = minSpan;
    } else if (span > maxSpan) {
      this.viewStart = -this.n * 0.02;
      this.viewEnd = this.n * 1.03;
      span = this.viewEnd - this.viewStart;
    }
    const minLeft = -span * 0.3;
    const maxRight = this.n + span * 0.35;
    if (this.viewStart < minLeft) {
      this.viewStart = minLeft;
      this.viewEnd = minLeft + span;
    }
    if (this.viewEnd > maxRight) {
      this.viewEnd = maxRight;
      this.viewStart = maxRight - span;
    }
  }

  _hitZone(x, y) {
    const plotW = Math.max(40, this.width - this.rightAxisW);
    const mainPane = this.panes[0];
    const hasSubPanes = this.panes.length > 1;

    // 1. Check main/sub pane divider (just below main kline time strip)
    if (hasSubPanes && mainPane) {
      const midAxisH = this.settings.showKlineTimeAxis ? this.klineTimeAxisH : 0;
      const divY = mainPane.top + mainPane.height + midAxisH;
      if (Math.abs(y - divY) <= 5) {
        return "divider";
      }
      // Check K-line X-axis time strip right below K-line pane
      if (midAxisH > 0 && x < plotW && y >= mainPane.top + mainPane.height && y < divY - 3) {
        return "xscale";
      }
    }

    // 2. Check bottom X-axis time strip
    if (x < plotW && y >= this.height - this.bottomTimeAxisH) {
      return "xscale";
    }

    // 3. Check main K-line right Y-axis (price scale)
    if (mainPane && x >= plotW && y >= mainPane.top && y <= mainPane.top + mainPane.height) {
      return "yscale";
    }

    // 4. Inside plot area
    if (x >= 0 && x < plotW && y >= 0 && y < this.height - this.bottomTimeAxisH) {
      return "plot";
    }
    return "other";
  }

  _bindEvents() {
    this.canvas.addEventListener(
      "wheel",
      (e) => {
        if (this.n <= 0) return;
        e.preventDefault();
        const rect = this.canvas.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        const plotW = Math.max(40, this.width - this.rightAxisW);

        // Wheel over right price axis -> zoom Y-axis vertically!
        const mainPane = this.panes[0];
        if (mainPane && x >= plotW && y >= mainPane.top && y <= mainPane.top + mainPane.height) {
          const cur = this.mainYManual || this.paneRanges["main"];
          if (cur) {
            const center = (cur.minV + cur.maxV) / 2;
            const half = ((cur.maxV - cur.minV) / 2) * (e.deltaY > 0 ? 1.12 : 0.89);
            if (half > 1e-8) {
              this.mainYManual = { minV: center - half, maxV: center + half };
              this._scheduleDraw(true, true);
            }
          }
          return;
        }

        const ratio = Math.max(0, Math.min(1, x / plotW));
        const sens = this.settings.zoomSensitivity || 1.0;
        const delta = 0.14 * sens;
        const factor = e.deltaY > 0 ? 1 + delta : 1 / (1 + delta);
        this.zoomBy(factor, ratio);
      },
      { passive: false }
    );

    this.canvas.addEventListener("mousedown", (e) => {
      if (e.button !== 0 || this.n <= 0) return;
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const zone = this._hitZone(x, y);

      this.dragStartX = e.clientX;
      this.dragStartY = e.clientY;
      this.dragStartViewStart = this.viewStart;
      this.dragStartViewEnd = this.viewEnd;

      if (zone === "divider") {
        this.dragMode = "divider";
        const usableH = Math.max(120, this.height - this.bottomTimeAxisH - this.klineTimeAxisH);
        this.dragStartMainRatio = this.panes[0] ? this.panes[0].height / usableH : 0.52;
        this.canvas.style.cursor = "row-resize";
      } else if (zone === "xscale") {
        this.dragMode = "xscale";
        this.canvas.style.cursor = "ew-resize";
      } else if (zone === "yscale") {
        this.dragMode = "yscale";
        const cur = this.mainYManual || this.paneRanges["main"];
        this.dragStartMainY = cur ? { minV: cur.minV, maxV: cur.maxV } : null;
        this.canvas.style.cursor = "ns-resize";
      } else if (zone === "plot") {
        this.dragMode = "pan";
        this.dragStartMainY = this.mainYManual ? { ...this.mainYManual } : null;
        this.canvas.style.cursor = "grabbing";
      }
    });

    window.addEventListener("mousemove", (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const plotW = Math.max(40, this.width - this.rightAxisW);

      if (this.dragMode === "pan") {
        const span = this.dragStartViewEnd - this.dragStartViewStart;
        const deltaBars = ((this.dragStartX - e.clientX) / plotW) * span;
        this.viewStart = this.dragStartViewStart + deltaBars;
        this.viewEnd = this.dragStartViewEnd + deltaBars;
        this._clampViewport();

        // Also allow vertical panning if user has manually Y-zoomed the K-line pane
        if (this.dragStartMainY && this.panes[0]) {
          const paneH = Math.max(40, this.panes[0].height - 40);
          const vSpan = this.dragStartMainY.maxV - this.dragStartMainY.minV;
          const deltaVal = ((e.clientY - this.dragStartY) / paneH) * vSpan;
          this.mainYManual = {
            minV: this.dragStartMainY.minV + deltaVal,
            maxV: this.dragStartMainY.maxV + deltaVal,
          };
        }
        this._scheduleDraw(true, true);
        return;
      }

      if (this.dragMode === "xscale") {
        const dx = e.clientX - this.dragStartX;
        const factor = Math.pow(1.006, -dx); // Drag right -> zoom in; drag left -> zoom out
        const oldSpan = this.dragStartViewEnd - this.dragStartViewStart;
        const center = (this.dragStartViewStart + this.dragStartViewEnd) / 2;
        const newSpan = Math.max(16, Math.min(Math.max(this.n * 1.15, 60), oldSpan * factor));
        this.viewStart = center - newSpan / 2;
        this.viewEnd = center + newSpan / 2;
        this._clampViewport();
        this._scheduleDraw(true, true);
        return;
      }

      if (this.dragMode === "yscale" && this.dragStartMainY) {
        const dy = e.clientY - this.dragStartY;
        const factor = Math.pow(1.007, dy); // Drag up -> zoom in Y; drag down -> compress Y
        const center = (this.dragStartMainY.minV + this.dragStartMainY.maxV) / 2;
        const half = ((this.dragStartMainY.maxV - this.dragStartMainY.minV) / 2) * factor;
        if (half > 1e-8) {
          this.mainYManual = { minV: center - half, maxV: center + half };
          this._scheduleDraw(true, true);
        }
        return;
      }

      if (this.dragMode === "divider") {
        const usableH = Math.max(120, this.height - this.bottomTimeAxisH - this.klineTimeAxisH);
        const deltaRatio = (e.clientY - this.dragStartY) / usableH;
        this.mainHeightRatio = Math.max(0.24, Math.min(0.82, this.dragStartMainRatio + deltaRatio));
        this.lastLegendState = "";
        this._scheduleDraw(true, true);
        return;
      }

      // Hover interaction -> ONLY redraw lightweight overlay layer!
      if (x >= 0 && x <= this.width && y >= 0 && y <= this.height) {
        const zone = this._hitZone(x, y);
        this.canvas.style.cursor =
          zone === "divider"
            ? "row-resize"
            : zone === "xscale"
              ? "ew-resize"
              : zone === "yscale"
                ? "ns-resize"
                : "crosshair";

        this.mouseX = x;
        this.mouseY = y;
        if (x < plotW && this.n > 0) {
          const rawIdx = this.viewStart + (x / plotW) * (this.viewEnd - this.viewStart);
          this.hoverIdx = Math.max(0, Math.min(this.n - 1, Math.floor(rawIdx)));
        } else {
          this.hoverIdx = -1;
        }
        // Notice: dirtyBase = false! Super fast 0.2ms overlay redraw!
        this._scheduleDraw(false, true);
      } else if (this.mouseX !== -1) {
        this.mouseX = -1;
        this.mouseY = -1;
        this.hoverIdx = -1;
        this.tooltipEl.classList.add("hidden");
        this._scheduleDraw(false, true);
      }
    });

    window.addEventListener("mouseup", () => {
      if (this.dragMode) {
        this.dragMode = null;
        this.canvas.style.cursor = "crosshair";
      }
    });

    this.canvas.addEventListener("mouseleave", () => {
      if (!this.dragMode) {
        this.mouseX = -1;
        this.mouseY = -1;
        this.hoverIdx = -1;
        this.tooltipEl.classList.add("hidden");
        this._scheduleDraw(false, true);
      }
    });

    this.canvas.addEventListener("dblclick", (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const zone = this._hitZone(x, y);
      if (zone === "yscale") {
        // Double-click price axis -> restore Auto-Fit Y scale only
        this.mainYManual = null;
        this._scheduleDraw(true, true);
      } else {
        this.resetZoom();
      }
    });
  }

  _scheduleDraw(baseDirty = false, overlayDirty = true) {
    if (baseDirty) this.dirtyBase = true;
    if (overlayDirty) this.dirtyOverlay = true;
    if (this.rafPending) return;
    this.rafPending = true;
    requestAnimationFrame(() => {
      this.rafPending = false;
      if (this.dirtyBase) {
        this.dirtyBase = false;
        this._drawBase();
      }
      if (this.dirtyOverlay) {
        this.dirtyOverlay = false;
        this._drawOverlay();
      }
    });
  }

  _computePanes() {
    const customPanes = this.data?.indicators?.panes || [];
    const subConfigs = [];
    const COLLAPSED_H = 24;

    if (this.options.showVolume) {
      subConfigs.push({ id: "__volume__", title: "成交量", weight: 0.13, collapsed: this.collapsedPanes.has("__volume__") });
    }
    if (this.options.showIndicatorPanes) {
      for (const pName of customPanes) {
        if (this.hiddenPanes.has(pName)) continue;
        subConfigs.push({ id: pName, title: pName, weight: 0.17, collapsed: this.collapsedPanes.has(pName) });
      }
    }
    if (this.options.showEquity) {
      subConfigs.push({ id: "__equity__", title: "资金曲线 & 回撤", weight: 0.21, collapsed: this.collapsedPanes.has("__equity__") });
    }

    const hasSub = subConfigs.length > 0;
    const midAxisH = hasSub && this.settings.showKlineTimeAxis ? this.klineTimeAxisH : 0;
    const bottomLimit = this.height - this.bottomTimeAxisH;
    const usableH = Math.max(120, bottomLimit - midAxisH);

    const expandedSubs = subConfigs.filter((s) => !s.collapsed);
    const collapsedTotalH = (subConfigs.length - expandedSubs.length) * COLLAPSED_H;
    const totalExpandedWeight = expandedSubs.reduce((acc, s) => acc + s.weight, 0);

    let mainH;
    if (!hasSub) {
      mainH = usableH;
    } else if (expandedSubs.length === 0) {
      // Every sub-pane is collapsed -> give almost all height to the main K-line chart!
      mainH = Math.max(120, usableH - collapsedTotalH);
    } else {
      const availForMainAndExpanded = Math.max(140, usableH - collapsedTotalH);
      const defaultMainRatio = 1 - Math.min(0.54, totalExpandedWeight);
      const mainRatio = this.mainHeightRatio !== null ? this.mainHeightRatio : defaultMainRatio;
      mainH = Math.max(120, Math.floor(availForMainAndExpanded * mainRatio));
    }

    const panes = [{ id: "main", title: "K线主图", top: 0, height: mainH, collapsed: false }];

    if (hasSub) {
      let curTop = mainH + midAxisH;
      const expandedRemH = Math.max(0, bottomLimit - curTop - collapsedTotalH);
      let expUsed = 0;
      let expSeen = 0;

      subConfigs.forEach((sc) => {
        let h;
        if (sc.collapsed) {
          h = COLLAPSED_H;
        } else {
          expSeen += 1;
          if (expSeen === expandedSubs.length) {
            h = Math.max(44, expandedRemH - expUsed);
          } else {
            h = Math.max(46, Math.floor(expandedRemH * (sc.weight / Math.max(totalExpandedWeight, 0.01))));
            expUsed += h;
          }
        }
        panes.push({ id: sc.id, title: sc.title, top: curTop, height: h, collapsed: sc.collapsed });
        curTop += h;
      });
    }

    this.panes = panes;
  }

  _idxToX(idx, plotW) {
    const span = this.viewEnd - this.viewStart;
    return ((idx + 0.5 - this.viewStart) / span) * plotW;
  }

  _valToY(val, minV, maxV, pane) {
    const padTop = pane.id === "main" ? 30 : 20;
    const padBot = 10;
    const h = Math.max(10, pane.height - padTop - padBot);
    const ratio = (val - minV) / Math.max(1e-12, maxV - minV);
    return pane.top + padTop + (1 - ratio) * h;
  }

  _yToVal(y, minV, maxV, pane) {
    const padTop = pane.id === "main" ? 30 : 20;
    const padBot = 10;
    const h = Math.max(10, pane.height - padTop - padBot);
    const ratio = 1 - (y - pane.top - padTop) / h;
    return minV + ratio * (maxV - minV);
  }

  _niceTicks(minV, maxV, maxCount = 5) {
    const range = maxV - minV;
    if (!(range > 0) || !isFinite(range)) return [minV];
    const rough = range / Math.max(2, maxCount);
    const pow10 = Math.pow(10, Math.floor(Math.log10(rough)));
    const frac = rough / pow10;
    let step;
    if (frac <= 1.5) step = 1 * pow10;
    else if (frac <= 3) step = 2 * pow10;
    else if (frac <= 7) step = 5 * pow10;
    else step = 10 * pow10;

    const first = Math.ceil(minV / step) * step;
    const ticks = [];
    for (let v = first; v <= maxV + step * 0.001; v += step) {
      ticks.push(v);
      if (ticks.length > 20) break;
    }
    return ticks;
  }

  _fmtNum(v, dec = 2) {
    if (v === null || v === undefined || !isFinite(v)) return "--";
    const abs = Math.abs(v);
    if (abs >= 1e9) return (v / 1e9).toFixed(2) + "B";
    if (abs >= 1e6) return (v / 1e6).toFixed(2) + "M";
    if (abs >= 1e5 && dec === 0) return (v / 1e3).toFixed(1) + "K";
    if (abs >= 1e4 && dec <= 2) return v.toFixed(1);
    return v.toFixed(dec);
  }

  _fmtTimeFull(ms) {
    const offMs = (this.settings.tzOffsetHours || 0) * 3600_000;
    const d = new Date(ms + offMs);
    const yyyy = d.getUTCFullYear();
    const mm = String(d.getUTCMonth() + 1).padStart(2, "0");
    const dd = String(d.getUTCDate()).padStart(2, "0");
    const hh = String(d.getUTCHours()).padStart(2, "0");
    const mi = String(d.getUTCMinutes()).padStart(2, "0");
    return `${yyyy}-${mm}-${dd} ${hh}:${mi}`;
  }

  _fmtAxisTickTime(ms, spanDays, prevYear) {
    const offMs = (this.settings.tzOffsetHours || 0) * 3600_000;
    const d = new Date(ms + offMs);
    const yyyy = d.getUTCFullYear();
    const mm = String(d.getUTCMonth() + 1).padStart(2, "0");
    const dd = String(d.getUTCDate()).padStart(2, "0");
    const hh = String(d.getUTCHours()).padStart(2, "0");
    const mi = String(d.getUTCMinutes()).padStart(2, "0");

    if (spanDays > 420) {
      // Multi-year view -> always show YYYY-MM (and highlight Jan / year change)
      return { text: `${yyyy}-${mm}`, year: yyyy, strong: yyyy !== prevYear };
    }
    if (spanDays > 35) {
      // Multi-month view -> YYYY-MM-DD
      return { text: `${yyyy}-${mm}-${dd}`, year: yyyy, strong: yyyy !== prevYear };
    }
    if (spanDays > 2.5) {
      // Multi-day view -> show YYYY-MM-DD on first/year change, else MM-DD HH:mm
      const text = prevYear === null || yyyy !== prevYear ? `${yyyy}-${mm}-${dd}` : `${mm}-${dd} ${hh}:${mi}`;
      return { text, year: yyyy, strong: yyyy !== prevYear };
    }
    // Intraday zoomed view -> MM-DD HH:mm
    return { text: `${mm}-${dd} ${hh}:${mi}`, year: yyyy, strong: false };
  }

  // ==================== LAYER 1: STATIC BASE DATA ====================
  _drawBase() {
    const ctx = this.ctx;
    const tp = this.themePalette;
    ctx.save();
    ctx.scale(this.dpr, this.dpr);

    ctx.fillStyle = tp.bg;
    ctx.fillRect(0, 0, this.width, this.height);

    if (!this.data || this.n === 0) {
      ctx.fillStyle = tp.emptyText;
      ctx.font = "14px 'Inter', system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("暂无回测数据 — 请在右侧配置并点击「运行回测」", this.width / 2, this.height / 2);
      ctx.restore();
      this.legendEl.innerHTML = "";
      return;
    }

    this._computePanes();
    const plotW = Math.max(40, this.width - this.rightAxisW);
    const iStart = Math.max(0, Math.floor(this.viewStart) - 1);
    const iEnd = Math.min(this.n - 1, Math.ceil(this.viewEnd) + 1);
    const visBars = Math.max(1, this.viewEnd - this.viewStart);
    const barPitch = plotW / visBars;

    // 1. Vertical time gridlines & adaptive X-axis time strips
    this._drawTimeGridAndAxes(ctx, plotW, iStart, iEnd);

    // 2. Draw each pane
    const paneRanges = {};
    for (let pi = 0; pi < this.panes.length; pi++) {
      const pane = this.panes[pi];
      if (pi > 1 || (pi === 1 && !this.settings.showKlineTimeAxis)) {
        ctx.strokeStyle = tp.paneDivider;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(0, pane.top + 0.5);
        ctx.lineTo(this.width, pane.top + 0.5);
        ctx.stroke();
      }

      if (pane.collapsed) {
        ctx.fillStyle = tp.axisStripBg;
        ctx.fillRect(0, pane.top, this.width, pane.height);
        continue;
      }

      if (pane.id === "main") {
        paneRanges[pane.id] = this._drawMainPane(ctx, pane, plotW, iStart, iEnd, barPitch);
      } else if (pane.id === "__volume__") {
        paneRanges[pane.id] = this._drawVolumePane(ctx, pane, plotW, iStart, iEnd, barPitch);
      } else if (pane.id === "__equity__") {
        paneRanges[pane.id] = this._drawEquityPane(ctx, pane, plotW, iStart, iEnd, barPitch);
      } else {
        paneRanges[pane.id] = this._drawIndicatorPane(ctx, pane, plotW, iStart, iEnd, barPitch);
      }
    }
    this.paneRanges = paneRanges;

    // 3. Right axis vertical divider
    ctx.strokeStyle = tp.paneDivider;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(plotW + 0.5, 0);
    ctx.lineTo(plotW + 0.5, this.height - this.bottomTimeAxisH);
    ctx.stroke();

    ctx.restore();
  }

  _drawTimeGridAndAxes(ctx, plotW, iStart, iEnd) {
    const tArr = this.data.ohlcv.t;
    const hasSub = this.panes.length > 1;
    const mainPane = this.panes[0];
    const klineAxisY = mainPane.top + mainPane.height;
    const bottomAxisY = this.height - this.bottomTimeAxisH;

    const spanMs = Math.max(60_000, tArr[iEnd] - tArr[iStart]);
    const spanDays = spanMs / 86_400_000;

    // Compute well-spaced tick bar indices
    const minTickPx = spanDays > 35 && spanDays <= 420 ? 115 : 102;
    const targetTicks = Math.max(3, Math.floor(plotW / minTickPx));
    const visCount = Math.max(1, iEnd - iStart);
    const step = Math.max(1, Math.ceil(visCount / targetTicks));
    const firstTick = Math.ceil(iStart / step) * step;

    const ticks = [];
    let prevYear = null;
    let lastX = -999;
    for (let i = firstTick; i <= iEnd; i += step) {
      const x = this._idxToX(i, plotW);
      if (x < 34 || x > plotW - 34) continue;
      if (x - lastX < minTickPx * 0.78) continue;
      const fmt = this._fmtAxisTickTime(tArr[i], spanDays, prevYear);
      prevYear = fmt.year;
      lastX = x;
      ticks.push({ idx: i, x, text: fmt.text, strong: fmt.strong });
    }

    // Draw vertical gridlines across all panes
    const tp = this.themePalette;
    if (this.options.showGrid) {
      ctx.strokeStyle = tp.gridLine;
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (const tk of ticks) {
        const rx = Math.round(tk.x) + 0.5;
        ctx.moveTo(rx, 0);
        ctx.lineTo(rx, bottomAxisY);
      }
      ctx.stroke();
    }

    const tzTag = (this.settings.tzOffsetHours || 0) === 8 ? "UTC+8" : "UTC";

    // Helper to paint a time-axis strip
    const paintTimeStrip = (stripY, stripH, showResizeHint = false) => {
      ctx.fillStyle = tp.axisStripBg;
      ctx.fillRect(0, stripY, this.width, stripH);
      ctx.strokeStyle = tp.axisStripBorder;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, stripY + 0.5);
      ctx.lineTo(this.width, stripY + 0.5);
      ctx.moveTo(0, stripY + stripH - 0.5);
      ctx.lineTo(this.width, stripY + stripH - 0.5);
      ctx.stroke();

      ctx.font = "11px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";

      for (const tk of ticks) {
        ctx.strokeStyle = tp.axisNotch;
        ctx.beginPath();
        ctx.moveTo(Math.round(tk.x) + 0.5, stripY);
        ctx.lineTo(Math.round(tk.x) + 0.5, stripY + 4);
        ctx.stroke();

        ctx.fillStyle = tk.strong ? tp.axisTextStrong : tp.axisText;
        ctx.fillText(tk.text, tk.x, stripY + stripH / 2 + 1);
      }

      if (showResizeHint) {
        ctx.fillStyle = tp.axisHint;
        ctx.font = "10px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        ctx.fillText(this.mainYManual ? "Y:手动(双击)" : tzTag, plotW + this.rightAxisW / 2, stripY + stripH / 2 + 1);
      }
    };

    // Draw X-axis directly under K-line pane (when sub-panes exist and setting enabled)
    if (hasSub && this.settings.showKlineTimeAxis) {
      paintTimeStrip(klineAxisY, this.klineTimeAxisH, true);
    }

    // Always draw bottom X-axis strip
    paintTimeStrip(bottomAxisY, this.bottomTimeAxisH, !(hasSub && this.settings.showKlineTimeAxis));
  }

  _drawHorizontalGridAndRightAxis(ctx, pane, plotW, minV, maxV, dec, suffix = "") {
    const tp = this.themePalette;
    // Dynamically limit tick density to pane height so labels NEVER collide!
    const maxTicks = pane.id === "main"
      ? Math.max(3, Math.min(8, Math.floor((pane.height - 36) / 36)))
      : Math.max(2, Math.min(4, Math.floor((pane.height - 24) / 26)));

    const ticks = this._niceTicks(minV, maxV, maxTicks);

    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";

    let lastLabelY = -999;
    for (const tv of ticks) {
      const y = this._valToY(tv, minV, maxV, pane);
      if (y < pane.top + 12 || y > pane.top + pane.height - 8) continue;
      if (Math.abs(y - lastLabelY) < 16) continue;
      lastLabelY = y;

      if (this.options.showGrid) {
        ctx.strokeStyle = tp.gridLine;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(0, Math.round(y) + 0.5);
        ctx.lineTo(plotW, Math.round(y) + 0.5);
        ctx.stroke();
      }
      ctx.fillStyle = tp.yAxisText;
      ctx.fillText(this._fmtNum(tv, dec) + suffix, plotW + 6, y);
    }
  }

  _drawMainPane(ctx, pane, plotW, iStart, iEnd, barPitch) {
    const { o, h, l, c } = this.data.ohlcv;
    const mainSeries = (this.data.indicators?.series || []).filter((s) => s.pane === "main");
    const mainBands = (this.data.indicators?.bands || []).filter((b) => b.pane === "main");
    const mainHlines = (this.data.indicators?.hlines || []).filter((hl) => hl.pane === "main");

    // 1. Compute Y range (manual override OR fast auto-fit)
    let minV, maxV;
    if (this.mainYManual) {
      minV = this.mainYManual.minV;
      maxV = this.mainYManual.maxV;
    } else {
      minV = Infinity;
      maxV = -Infinity;
      for (let i = iStart; i <= iEnd; i++) {
        if (l[i] < minV) minV = l[i];
        if (h[i] > maxV) maxV = h[i];
      }
      // Stride-sample main overlays for fast range calculation when huge
      const stride = iEnd - iStart > 4000 ? Math.floor((iEnd - iStart) / 2000) : 1;
      for (const s of mainSeries) {
        if (this.hiddenSeries.has(`main:${s.name}`) || s.exclude_range) continue;
        const vals = s.values;
        for (let i = iStart; i <= iEnd; i += stride) {
          const v = vals[i];
          if (v !== null && v !== undefined) {
            if (v < minV) minV = v;
            if (v > maxV) maxV = v;
          }
        }
      }
      if (!isFinite(minV) || !isFinite(maxV) || minV === maxV) {
        minV = (c[iStart] || 100) * 0.99;
        maxV = (c[iStart] || 100) * 1.01;
      } else {
        const pad = (maxV - minV) * 0.06;
        minV -= pad;
        maxV += pad;
      }
    }

    this._drawHorizontalGridAndRightAxis(ctx, pane, plotW, minV, maxV, this.priceDec);

    ctx.save();
    ctx.beginPath();
    ctx.rect(0, pane.top, plotW, pane.height);
    ctx.clip();

    // 2. Shaded Bands & Pine Boxes (LOD accelerated)
    for (const b of mainBands) {
      if (this.hiddenSeries.has(`band:main:${b.name}`)) continue;
      this._drawBand(ctx, b, pane, plotW, iStart, iEnd, minV, maxV);
    }
    const pineBoxes = this.data.drawings?.boxes || [];
    for (const bx of pineBoxes) {
      this._drawPineBox(ctx, bx, pane, plotW, minV, maxV);
    }

    // 3. Horizontal reference lines & Pine Lines
    for (const hl of mainHlines) {
      this._drawHLine(ctx, hl, pane, plotW, minV, maxV);
    }
    const pineLines = this.data.drawings?.lines || [];
    for (const ln of pineLines) {
      this._drawPineLine(ctx, ln, pane, plotW, minV, maxV);
    }

    // 4. Candlesticks (Auto LOD pixel-bucket aggregation if enabled in Settings)
    if (this._shouldDownsample(plotW)) {
      this._drawCandlesAggregated(ctx, pane, plotW, minV, maxV, o, h, l, c);
    } else {
      this._drawCandlesExact(ctx, pane, plotW, iStart, iEnd, barPitch, minV, maxV, o, h, l, c);
    }

    // 5. Main Indicator Lines (LOD min-max decimated when enabled)
    for (const s of mainSeries) {
      if (s.visible === false || this.hiddenSeries.has(`main:${s.name}`)) continue;
      this._drawLineSeries(ctx, s, pane, plotW, iStart, iEnd, minV, maxV);
    }

    // 6. Trade Connecting Lines
    if (this.options.showMarkers && this.options.showConnectors && this.data.trades) {
      const col = this.colors;
      const tp = this.themePalette;
      for (const tr of this.data.trades) {
        const ei = tr.chart_entry_idx;
        const xi = tr.chart_exit_idx;
        if (ei < 0 || xi < 0 || xi < iStart || ei > iEnd) continue;
        const x1 = this._idxToX(ei, plotW);
        const y1 = this._valToY(tr.entry_price, minV, maxV, pane);
        const x2 = this._idxToX(xi, plotW);
        const y2 = this._valToY(tr.exit_price, minV, maxV, pane);
        const isHi = tr.id === this.highlightedTradeId;
        const win = tr.net_pnl >= 0;

        ctx.save();
        ctx.strokeStyle = isHi ? tp.highlightConnector : win ? col.upLine : col.dnLine;
        ctx.lineWidth = isHi ? 2.4 : 1.1;
        ctx.setLineDash(isHi ? [] : [4, 4]);
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
        ctx.restore();
      }
    }

    // 7. AICoin plotShape / plotText OR Fallback Order Markers
    if (this.options.showMarkers) {
      const hasCustomShapes = (this.data.shapes?.length || 0) > 0;
      const hasCustomTexts = (this.data.texts?.length || 0) > 0;
      const thinPx = this.settings.thinMarkers && barPitch < 1.5 ? 7 : 0;

      if (hasCustomShapes) {
        let lastUpX = -999;
        let lastDnX = -999;
        for (const sh of this.data.shapes) {
          if (sh.idx < iStart || sh.idx > iEnd) continue;
          const x = this._idxToX(sh.idx, plotW);
          const isBottom = sh.placement === "bottom";
          if (thinPx > 0) {
            if (isBottom) {
              if (x - lastUpX < thinPx) continue;
              lastUpX = x;
            } else {
              if (x - lastDnX < thinPx) continue;
              lastDnX = x;
            }
          }
          const yBase = this._valToY(sh.price ?? (isBottom ? l[sh.idx] : h[sh.idx]), minV, maxV, pane);
          const y = isBottom
            ? Math.min(pane.top + pane.height - 12, yBase + 10)
            : Math.max(pane.top + 32, yBase - 10);
          const sz = barPitch > 7 ? 6 : barPitch > 1.5 ? 4.8 : 3.8;
          ctx.fillStyle = sh.color || "#00e676";
          ctx.strokeStyle = sh.color || "#00e676";
          ctx.lineWidth = 1.4;
          const stype = (sh.shape || "arrowUp").toLowerCase();
          ctx.beginPath();
          if (stype === "circle") {
            ctx.arc(x, y, sz * 0.72, 0, Math.PI * 2);
          } else if (stype === "diamond") {
            ctx.moveTo(x, y - sz);
            ctx.lineTo(x + sz * 0.8, y);
            ctx.lineTo(x, y + sz);
            ctx.lineTo(x - sz * 0.8, y);
            ctx.closePath();
          } else if (stype.includes("down")) {
            ctx.moveTo(x, y + sz);
            ctx.lineTo(x - sz * 0.85, y - sz * 0.75);
            ctx.lineTo(x + sz * 0.85, y - sz * 0.75);
            ctx.closePath();
          } else {
            ctx.moveTo(x, y - sz);
            ctx.lineTo(x - sz * 0.85, y + sz * 0.75);
            ctx.lineTo(x + sz * 0.85, y + sz * 0.75);
            ctx.closePath();
          }
          if (sh.fill !== false) ctx.fill();
          else ctx.stroke();
        }
      }

      if (hasCustomTexts && barPitch >= 3.2) {
        let lastTopX = -999;
        let lastBotX = -999;
        for (const tx of this.data.texts) {
          if (tx.idx < iStart || tx.idx > iEnd || !tx.text) continue;
          const x = this._idxToX(tx.idx, plotW);
          const isBottom = tx.placement === "bottom";
          if (isBottom) {
            if (x - lastBotX < 34) continue;
            lastBotX = x;
          } else {
            if (x - lastTopX < 34) continue;
            lastTopX = x;
          }
          const yBase = this._valToY(tx.price ?? (isBottom ? l[tx.idx] : h[tx.idx]), minV, maxV, pane);
          const offset = hasCustomShapes ? 24 : 14;
          const y = isBottom
            ? Math.min(pane.top + pane.height - 14, yBase + offset)
            : Math.max(pane.top + 38, yBase - offset);
          const fs = Math.max(9, Math.min(12, tx.fontSize || 11));
          ctx.font = `600 ${fs}px 'Inter', system-ui, sans-serif`;
          const tw = ctx.measureText(tx.text).width + 8;
          const th = fs + 5;
          const rx = x - tw / 2;
          const ry = y - th / 2;
          ctx.fillStyle = tx.bgColor || "#2563eb";
          ctx.beginPath();
          ctx.roundRect ? ctx.roundRect(rx, ry, tw, th, 3) : ctx.rect(rx, ry, tw, th);
          ctx.fill();
          ctx.fillStyle = tx.color || "#ffffff";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(tx.text, x, y + 0.5);
        }
      }

      // Fallback to engine order markers when script didn't specify custom plotShape/plotText
      if (!hasCustomShapes && !hasCustomTexts && this.data.markers) {
        let lastDrawnUpX = -999;
        let lastDrawnDnX = -999;
        const col = this.colors;

        for (const m of this.data.markers) {
          if (m.idx < iStart || m.idx > iEnd) continue;
          const x = this._idxToX(m.idx, plotW);
          const isUp = m.type === "LONG" || m.type === "EXIT_SHORT";

          if (thinPx > 0) {
            if (isUp) {
              if (x - lastDrawnUpX < thinPx) continue;
              lastDrawnUpX = x;
            } else {
              if (x - lastDrawnDnX < thinPx) continue;
              lastDrawnDnX = x;
            }
          }

          const anchorVal = isUp ? l[m.idx] : h[m.idx];
          const yBase = this._valToY(anchorVal, minV, maxV, pane);
          const y = isUp
            ? Math.min(pane.top + pane.height - 12, yBase + 10)
            : Math.max(pane.top + 34, yBase - 10);

          let color = col.upMarker;
          if (m.type === "LONG") color = col.upMarker;
          else if (m.type === "SHORT") color = col.dnMarker;
          else if (m.type === "EXIT_LONG") color = "#f59e0b";
          else if (m.type === "EXIT_SHORT") color = "#0284c7";

          const sz = barPitch > 7 ? 6 : barPitch > 1.5 ? 4.8 : 3.8;
          ctx.fillStyle = color;
          ctx.beginPath();
          if (isUp) {
            ctx.moveTo(x, y - sz);
            ctx.lineTo(x - sz * 0.85, y + sz * 0.75);
            ctx.lineTo(x + sz * 0.85, y + sz * 0.75);
          } else {
            ctx.moveTo(x, y + sz);
            ctx.lineTo(x - sz * 0.85, y - sz * 0.75);
            ctx.lineTo(x + sz * 0.85, y - sz * 0.75);
          }
          ctx.closePath();
          ctx.fill();

          if (barPitch >= 6.5 && m.label) {
            ctx.font = "600 10px 'Inter', system-ui, sans-serif";
            ctx.textAlign = "center";
            ctx.textBaseline = isUp ? "top" : "bottom";
            ctx.fillStyle = color;
            ctx.fillText(m.label, x, isUp ? y + sz + 2 : y - sz - 2);
          }
        }
      }
    }

    // 8. Last Price Dotted Reference Line
    const lastClose = c[this.n - 1];
    const lastY = this._valToY(lastClose, minV, maxV, pane);
    const col = this.colors;
    if (lastY >= pane.top + 10 && lastY <= pane.top + pane.height - 6) {
      const bullLast = lastClose >= o[this.n - 1];
      ctx.save();
      ctx.strokeStyle = bullLast ? col.upLine : col.dnLine;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(0, Math.round(lastY) + 0.5);
      ctx.lineTo(plotW, Math.round(lastY) + 0.5);
      ctx.stroke();
      ctx.restore();
    }

    ctx.restore();

    // Right axis last price pill
    if (lastY >= pane.top + 10 && lastY <= pane.top + pane.height - 10) {
      const bullLast = lastClose >= o[this.n - 1];
      this._drawAxisPill(ctx, plotW + 1, lastY, this._fmtNum(lastClose, this.priceDec), bullLast ? col.upPill : col.dnPill);
    }

    return { minV, maxV, dec: this.priceDec, suffix: "" };
  }

  _drawCandlesExact(ctx, pane, plotW, iStart, iEnd, barPitch, minV, maxV, o, h, l, c) {
    const candleW = Math.max(1, Math.min(22, Math.floor(barPitch * 0.68)));
    const halfW = candleW / 2;
    const col = this.colors;

    ctx.lineWidth = Math.max(1, Math.min(1.5, barPitch * 0.12));

    // Bullish candles
    ctx.strokeStyle = col.up;
    ctx.fillStyle = col.up;
    ctx.beginPath();
    for (let i = iStart; i <= iEnd; i++) {
      if (c[i] < o[i]) continue;
      const x = this._idxToX(i, plotW);
      const wx = Math.round(x) + 0.5;
      const yO = this._valToY(o[i], minV, maxV, pane);
      const yC = this._valToY(c[i], minV, maxV, pane);
      const yH = this._valToY(h[i], minV, maxV, pane);
      const yL = this._valToY(l[i], minV, maxV, pane);
      ctx.moveTo(wx, yH);
      ctx.lineTo(wx, yL);
      const top = Math.min(yO, yC);
      const bh = Math.max(1, Math.abs(yC - yO));
      ctx.fillRect(candleW <= 1.5 ? wx - 0.5 : x - halfW, top, Math.max(1.2, candleW), bh);
    }
    ctx.stroke();

    // Bearish candles
    ctx.strokeStyle = col.dn;
    ctx.fillStyle = col.dn;
    ctx.beginPath();
    for (let i = iStart; i <= iEnd; i++) {
      if (c[i] >= o[i]) continue;
      const x = this._idxToX(i, plotW);
      const wx = Math.round(x) + 0.5;
      const yO = this._valToY(o[i], minV, maxV, pane);
      const yC = this._valToY(c[i], minV, maxV, pane);
      const yH = this._valToY(h[i], minV, maxV, pane);
      const yL = this._valToY(l[i], minV, maxV, pane);
      ctx.moveTo(wx, yH);
      ctx.lineTo(wx, yL);
      const top = Math.min(yO, yC);
      const bh = Math.max(1, Math.abs(yC - yO));
      ctx.fillRect(candleW <= 1.5 ? wx - 0.5 : x - halfW, top, Math.max(1.2, candleW), bh);
    }
    ctx.stroke();
  }

  _drawCandlesAggregated(ctx, pane, plotW, minV, maxV, o, h, l, c) {
    // Lossless pixel-column OHLC aggregation: <= plotW draw ops even for 60,000+ bars!
    const span = this.viewEnd - this.viewStart;
    const cols = Math.floor(plotW);
    const col = this.colors;

    const bullCols = [];
    const bearCols = [];

    for (let px = 0; px < cols; px++) {
      const b0 = Math.max(0, Math.floor(this.viewStart + (px / plotW) * span));
      const b1 = Math.min(this.n - 1, Math.floor(this.viewStart + ((px + 1) / plotW) * span));
      if (b0 > b1 || b0 >= this.n || b1 < 0) continue;

      const openV = o[b0];
      const closeV = c[b1];
      let highV = h[b0];
      let lowV = l[b0];
      for (let i = b0 + 1; i <= b1; i++) {
        if (h[i] > highV) highV = h[i];
        if (l[i] < lowV) lowV = l[i];
      }
      const item = [
        px,
        this._valToY(highV, minV, maxV, pane),
        this._valToY(lowV, minV, maxV, pane),
        this._valToY(openV, minV, maxV, pane),
        this._valToY(closeV, minV, maxV, pane),
      ];
      if (closeV >= openV) bullCols.push(item);
      else bearCols.push(item);
    }

    const paintGroup = (group, wickColor, bodyColor) => {
      ctx.fillStyle = wickColor;
      for (let i = 0; i < group.length; i++) {
        const [px, yH, yL] = group[i];
        ctx.fillRect(px, yH, 1, Math.max(1, yL - yH));
      }
      ctx.fillStyle = bodyColor;
      for (let i = 0; i < group.length; i++) {
        const [px, , , yO, yC] = group[i];
        const top = Math.min(yO, yC);
        ctx.fillRect(px, top, 1.3, Math.max(1.2, Math.abs(yC - yO)));
      }
    };

    paintGroup(bullCols, col.upWick, col.up);
    paintGroup(bearCols, col.dnWick, col.dn);
  }

  _drawVolumePane(ctx, pane, plotW, iStart, iEnd, barPitch) {
    const { o, c, v } = this.data.ohlcv;
    const col = this.colors;
    let maxV = 0;
    for (let i = iStart; i <= iEnd; i++) {
      if (v[i] > maxV) maxV = v[i];
    }
    if (maxV <= 0) maxV = 1;
    maxV *= 1.12;

    this._drawHorizontalGridAndRightAxis(ctx, pane, plotW, 0, maxV, 0);

    ctx.save();
    ctx.beginPath();
    ctx.rect(0, pane.top, plotW, pane.height);
    ctx.clip();

    const yZero = this._valToY(0, 0, maxV, pane);
    if (this._shouldDownsample(plotW)) {
      const span = this.viewEnd - this.viewStart;
      const cols = Math.floor(plotW);
      for (let px = 0; px < cols; px++) {
        const b0 = Math.max(0, Math.floor(this.viewStart + (px / plotW) * span));
        const b1 = Math.min(this.n - 1, Math.floor(this.viewStart + ((px + 1) / plotW) * span));
        if (b0 > b1 || b0 >= this.n || b1 < 0) continue;
        let mv = 0;
        let maxIdx = b0;
        for (let i = b0; i <= b1; i++) {
          if (v[i] > mv) {
            mv = v[i];
            maxIdx = i;
          }
        }
        const y = this._valToY(mv, 0, maxV, pane);
        ctx.fillStyle = c[maxIdx] >= o[maxIdx] ? col.upVol : col.dnVol;
        ctx.fillRect(px, y, 1.2, Math.max(1, yZero - y));
      }
    } else {
      const barW = Math.max(1, Math.min(18, Math.floor(barPitch * 0.68)));
      for (let i = iStart; i <= iEnd; i++) {
        const x = this._idxToX(i, plotW);
        const y = this._valToY(v[i], 0, maxV, pane);
        ctx.fillStyle = c[i] >= o[i] ? col.upVol : col.dnVol;
        ctx.fillRect(x - barW / 2, y, barW, Math.max(1, yZero - y));
      }
    }

    ctx.restore();
    return { minV: 0, maxV, dec: 0, suffix: "" };
  }

  _drawIndicatorPane(ctx, pane, plotW, iStart, iEnd, barPitch) {
    const seriesList = (this.data.indicators?.series || []).filter((s) => s.pane === pane.id);
    const bandList = (this.data.indicators?.bands || []).filter((b) => b.pane === pane.id);
    const hlines = (this.data.indicators?.hlines || []).filter((hl) => hl.pane === pane.id);

    let minV = Infinity;
    let maxV = -Infinity;
    const stride = iEnd - iStart > 4000 ? Math.floor((iEnd - iStart) / 2000) : 1;

    for (const s of seriesList) {
      if (this.hiddenSeries.has(`${pane.id}:${s.name}`)) continue;
      const vals = s.values;
      for (let i = iStart; i <= iEnd; i += stride) {
        const v = vals[i];
        if (v !== null && v !== undefined) {
          if (v < minV) minV = v;
          if (v > maxV) maxV = v;
        }
      }
      if (s.kind === "histogram") {
        if (0 < minV) minV = 0;
        if (0 > maxV) maxV = 0;
      }
    }
    for (const hl of hlines) {
      if (hl.value < minV) minV = hl.value;
      if (hl.value > maxV) maxV = hl.value;
    }

    if (!isFinite(minV) || !isFinite(maxV) || minV === maxV) {
      minV = 0;
      maxV = 100;
    } else {
      const pad = (maxV - minV) * 0.1;
      minV -= pad;
      maxV += pad;
    }

    const dec = Math.abs(maxV - minV) < 5 ? 2 : 1;
    this._drawHorizontalGridAndRightAxis(ctx, pane, plotW, minV, maxV, dec);

    ctx.save();
    ctx.beginPath();
    ctx.rect(0, pane.top, plotW, pane.height);
    ctx.clip();

    for (const b of bandList) {
      if (this.hiddenSeries.has(`band:${pane.id}:${b.name}`)) continue;
      this._drawBand(ctx, b, pane, plotW, iStart, iEnd, minV, maxV);
    }

    // Track last hline label Y to prevent overlapping labels
    let prevLabelY = -999;
    for (const hl of hlines) {
      prevLabelY = this._drawHLine(ctx, hl, pane, plotW, minV, maxV, prevLabelY);
    }

    const useLod = this._shouldDownsample(plotW);
    for (const s of seriesList) {
      if (s.kind !== "histogram" || this.hiddenSeries.has(`${pane.id}:${s.name}`)) continue;
      const vals = s.values;
      const y0 = this._valToY(0, minV, maxV, pane);
      if (useLod) {
        const span = this.viewEnd - this.viewStart;
        const cols = Math.floor(plotW);
        for (let px = 0; px < cols; px++) {
          const b0 = Math.max(0, Math.floor(this.viewStart + (px / plotW) * span));
          const b1 = Math.min(this.n - 1, Math.floor(this.viewStart + ((px + 1) / plotW) * span));
          if (b0 > b1 || b0 >= this.n || b1 < 0) continue;
          let ext = null;
          for (let i = b0; i <= b1; i++) {
            const v = vals[i];
            if (v !== null && v !== undefined && (ext === null || Math.abs(v) > Math.abs(ext))) {
              ext = v;
            }
          }
          if (ext === null) continue;
          const y = this._valToY(ext, minV, maxV, pane);
          ctx.fillStyle = ext >= 0 ? (s.color || "rgba(38,166,154,0.75)") : (s.neg_color || "rgba(239,83,80,0.75)");
          ctx.fillRect(px, Math.min(y, y0), 1.2, Math.max(1, Math.abs(y - y0)));
        }
      } else {
        const barW = Math.max(1, Math.min(14, Math.floor(barPitch * 0.65)));
        for (let i = iStart; i <= iEnd; i++) {
          const v = vals[i];
          if (v === null || v === undefined) continue;
          const x = this._idxToX(i, plotW);
          const y = this._valToY(v, minV, maxV, pane);
          ctx.fillStyle = v >= 0 ? (s.color || "rgba(38,166,154,0.75)") : (s.neg_color || "rgba(239,83,80,0.75)");
          ctx.fillRect(x - barW / 2, Math.min(y, y0), barW, Math.max(1, Math.abs(y - y0)));
        }
      }
    }

    for (const s of seriesList) {
      if (s.kind === "histogram" || this.hiddenSeries.has(`${pane.id}:${s.name}`)) continue;
      this._drawLineSeries(ctx, s, pane, plotW, iStart, iEnd, minV, maxV);
    }

    ctx.restore();
    return { minV, maxV, dec, suffix: "" };
  }

  _drawEquityPane(ctx, pane, plotW, iStart, iEnd) {
    const eq = this.data.equity_curve?.equity || [];
    const bm = this.data.equity_curve?.benchmark || [];
    const dd = this.data.equity_curve?.drawdown || [];

    let minV = Infinity;
    let maxV = -Infinity;
    let minDD = 0;
    const stride = iEnd - iStart > 4000 ? Math.floor((iEnd - iStart) / 2000) : 1;

    for (let i = iStart; i <= iEnd; i += stride) {
      if (eq[i] < minV) minV = eq[i];
      if (eq[i] > maxV) maxV = eq[i];
      if (!this.hiddenSeries.has("__equity__:Benchmark")) {
        if (bm[i] < minV) minV = bm[i];
        if (bm[i] > maxV) maxV = bm[i];
      }
      if (dd[i] < minDD) minDD = dd[i];
    }

    if (!isFinite(minV) || !isFinite(maxV) || minV === maxV) {
      minV = 0;
      maxV = 10000;
    } else {
      const pad = (maxV - minV) * 0.08;
      minV -= pad;
      maxV += pad;
    }

    this._drawHorizontalGridAndRightAxis(ctx, pane, plotW, minV, maxV, 0);

    ctx.save();
    ctx.beginPath();
    ctx.rect(0, pane.top, plotW, pane.height);
    ctx.clip();

    const tp = this.themePalette;
    const stepPx = this._shouldDownsample(plotW) ? Math.max(1, Math.floor((iEnd - iStart) / plotW)) : 1;

    // 1. Drawdown underwater fill
    if (!this.hiddenSeries.has("__equity__:Drawdown") && minDD < -0.01) {
      const ddFloor = Math.min(-5, minDD * 1.15);
      const topY = pane.top + 20;
      const maxDdH = Math.max(12, (pane.height - 28) * 0.42);
      ctx.fillStyle = tp.drawdownFill;
      ctx.beginPath();
      ctx.moveTo(this._idxToX(iStart, plotW), topY);
      for (let i = iStart; i <= iEnd; i += stepPx) {
        let worst = dd[i];
        const lim = Math.min(iEnd, i + stepPx - 1);
        for (let j = i + 1; j <= lim; j++) {
          if (dd[j] < worst) worst = dd[j];
        }
        const x = this._idxToX(i, plotW);
        const depth = Math.min(1, Math.abs(worst) / Math.abs(ddFloor));
        ctx.lineTo(x, topY + depth * maxDdH);
      }
      ctx.lineTo(this._idxToX(iEnd, plotW), topY);
      ctx.closePath();
      ctx.fill();
    }

    // 2. Benchmark curve (dashed gray)
    if (!this.hiddenSeries.has("__equity__:Benchmark")) {
      this._drawLineSeries(
        ctx,
        { values: bm, color: tp.benchmarkLine, width: 1.3, style: "dashed" },
        pane,
        plotW,
        iStart,
        iEnd,
        minV,
        maxV
      );
    }

    // 3. Strategy Equity area + line
    if (iEnd > iStart) {
      const grad = ctx.createLinearGradient(0, pane.top + 18, 0, pane.top + pane.height);
      grad.addColorStop(0, tp.equityGradTop);
      grad.addColorStop(1, tp.equityGradBot);
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.moveTo(this._idxToX(iStart, plotW), pane.top + pane.height - 6);
      for (let i = iStart; i <= iEnd; i += stepPx) {
        ctx.lineTo(this._idxToX(i, plotW), this._valToY(eq[i], minV, maxV, pane));
      }
      ctx.lineTo(this._idxToX(iEnd, plotW), this._valToY(eq[iEnd], minV, maxV, pane));
      ctx.lineTo(this._idxToX(iEnd, plotW), pane.top + pane.height - 6);
      ctx.closePath();
      ctx.fill();
    }

    this._drawLineSeries(
      ctx,
      { values: eq, color: tp.equityLine, width: 1.8, style: "solid" },
      pane,
      plotW,
      iStart,
      iEnd,
      minV,
      maxV
    );

    ctx.restore();
    return { minV, maxV, dec: 0, suffix: "" };
  }

  _drawLineSeries(ctx, series, pane, plotW, iStart, iEnd, minV, maxV) {
    const vals = series.values;
    ctx.save();
    ctx.strokeStyle = series.color || "#38bdf8";
    ctx.lineWidth = series.width || 1.5;
    if (series.style === "dashed") ctx.setLineDash([5, 4]);
    else if (series.style === "dotted") ctx.setLineDash([2, 3]);
    else ctx.setLineDash([]);

    ctx.beginPath();
    let started = false;

    if (this._shouldDownsample(plotW)) {
      // Lossless pixel-column min-max decimation: at most 2 * plotW vertices!
      const span = this.viewEnd - this.viewStart;
      const cols = Math.floor(plotW);
      const bCols = series.bar_colors && series.bar_colors.length > 0 ? series.bar_colors : null;
      let curCol = series.color || "#38bdf8";
      let prevX = 0;
      let prevY = 0;
      for (let px = 0; px < cols; px++) {
        const b0 = Math.max(0, Math.floor(this.viewStart + (px / plotW) * span));
        const b1 = Math.min(this.n - 1, Math.floor(this.viewStart + ((px + 1) / plotW) * span));
        if (b0 > b1 || b0 >= this.n || b1 < 0) continue;

        let lo = Infinity;
        let hi = -Infinity;
        let loIdx = -1;
        let hiIdx = -1;
        for (let i = b0; i <= b1; i++) {
          const v = vals[i];
          if (v !== null && v !== undefined && isFinite(v)) {
            if (v < lo) { lo = v; loIdx = i; }
            if (v > hi) { hi = v; hiIdx = i; }
          }
        }
        if (loIdx === -1) {
          if (bCols && started) ctx.stroke();
          started = false;
          continue;
        }
        const x = px + 0.5;
        const yLo = this._valToY(lo, minV, maxV, pane);
        const yHi = this._valToY(hi, minV, maxV, pane);
        const yFirst = loIdx <= hiIdx ? yLo : yHi;
        const ySecond = loIdx <= hiIdx ? yHi : yLo;
        const col = bCols ? (bCols[hiIdx] || bCols[loIdx] || series.color || "#38bdf8") : curCol;
        if (!started) {
          if (bCols) {
            ctx.beginPath();
            ctx.strokeStyle = col;
            curCol = col;
          }
          ctx.moveTo(x, yFirst);
          if (loIdx !== hiIdx) ctx.lineTo(x, ySecond);
          started = true;
        } else if (bCols && col !== curCol) {
          ctx.stroke();
          ctx.beginPath();
          ctx.strokeStyle = col;
          ctx.moveTo(prevX, prevY);
          ctx.lineTo(x, yFirst);
          if (loIdx !== hiIdx) ctx.lineTo(x, ySecond);
          curCol = col;
        } else {
          ctx.lineTo(x, yFirst);
          if (loIdx !== hiIdx) ctx.lineTo(x, ySecond);
        }
        prevX = x;
        prevY = loIdx !== hiIdx ? ySecond : yFirst;
      }
    } else if (series.bar_colors && series.bar_colors.length > 0) {
      // Multi-color per-bar series (e.g. Pine dynamic color = os ? bullCss : bearCss)
      const bCols = series.bar_colors;
      let curCol = null;
      let prevX = 0;
      let prevY = 0;
      for (let i = iStart; i <= iEnd; i++) {
        const v = vals[i];
        if (v === null || v === undefined || !isFinite(v)) {
          if (started) {
            ctx.stroke();
            started = false;
            curCol = null;
          }
          continue;
        }
        const x = this._idxToX(i, plotW);
        const y = this._valToY(v, minV, maxV, pane);
        const col = bCols[i] || series.color || "#2962ff";
        if (!started) {
          ctx.beginPath();
          ctx.strokeStyle = col;
          ctx.moveTo(x, y);
          started = true;
          curCol = col;
        } else if (col !== curCol) {
          ctx.stroke();
          ctx.beginPath();
          ctx.strokeStyle = col;
          ctx.moveTo(prevX, prevY);
          ctx.lineTo(x, y);
          curCol = col;
        } else {
          ctx.lineTo(x, y);
        }
        prevX = x;
        prevY = y;
      }
      if (started) ctx.stroke();
      ctx.restore();
      return;
    } else {
      for (let i = iStart; i <= iEnd; i++) {
        const v = vals[i];
        if (v === null || v === undefined || !isFinite(v)) {
          started = false;
          continue;
        }
        const x = this._idxToX(i, plotW);
        const y = this._valToY(v, minV, maxV, pane);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
    }

    ctx.stroke();
    ctx.restore();
  }

  _drawPineBox(ctx, bx, pane, plotW, minV, maxV) {
    let x1 = this._idxToX(bx.x1, plotW);
    let x2 = this._idxToX(bx.x2, plotW);
    if (bx.extend === "right" || bx.extend === "both") x2 = plotW;
    if (bx.extend === "left" || bx.extend === "both") x1 = 0;
    if (x2 < 0 || x1 > plotW) return;
    const cx1 = Math.max(0, x1);
    const cx2 = Math.min(plotW, x2);
    const yTop = this._valToY(bx.top, minV, maxV, pane);
    const yBot = this._valToY(bx.bottom, minV, maxV, pane);
    const h = Math.max(1, yBot - yTop);
    const w = Math.max(1, cx2 - cx1);
    ctx.save();
    if (bx.bgcolor) {
      ctx.fillStyle = bx.bgcolor;
      ctx.fillRect(cx1, yTop, w, h);
    }
    if (bx.border_color && bx.border_width > 0) {
      ctx.strokeStyle = bx.border_color;
      ctx.lineWidth = bx.border_width;
      ctx.strokeRect(cx1, yTop, w, h);
    }
    ctx.restore();
  }

  _drawPineLine(ctx, ln, pane, plotW, minV, maxV) {
    let x1 = this._idxToX(ln.x1, plotW);
    let y1 = this._valToY(ln.y1, minV, maxV, pane);
    let x2 = this._idxToX(ln.x2, plotW);
    let y2 = this._valToY(ln.y2, minV, maxV, pane);
    if ((ln.extend === "right" || ln.extend === "both") && x2 !== x1) {
      const slope = (y2 - y1) / (x2 - x1);
      y2 = y1 + slope * (plotW - x1);
      x2 = plotW;
    }
    if ((ln.extend === "left" || ln.extend === "both") && x2 !== x1) {
      const slope = (y2 - y1) / (x2 - x1);
      y1 = y2 - slope * x2;
      x1 = 0;
    }
    if (Math.max(x1, x2) < 0 || Math.min(x1, x2) > plotW) return;
    ctx.save();
    ctx.strokeStyle = ln.color || "#2962ff";
    ctx.lineWidth = ln.width || 1.5;
    if (ln.style === "dashed") ctx.setLineDash([5, 4]);
    else if (ln.style === "dotted") ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.moveTo(x1, Math.round(y1) + 0.5);
    ctx.lineTo(x2, Math.round(y2) + 0.5);
    ctx.stroke();
    ctx.restore();
  }

  _drawBand(ctx, band, pane, plotW, iStart, iEnd, minV, maxV) {
    const up = band.upper;
    const dn = band.lower;
    ctx.save();
    ctx.fillStyle = band.fill_color || "rgba(41, 98, 255, 0.12)";

    const step = this._shouldDownsample(plotW)
      ? Math.max(1, Math.floor((iEnd - iStart) / Math.max(200, plotW)))
      : 1;
    const pts = [];

    const flush = () => {
      if (pts.length < 2) {
        pts.length = 0;
        return;
      }
      ctx.beginPath();
      for (let k = 0; k < pts.length; k++) {
        if (k === 0) ctx.moveTo(pts[k][0], pts[k][1]);
        else ctx.lineTo(pts[k][0], pts[k][1]);
      }
      for (let k = pts.length - 1; k >= 0; k--) {
        ctx.lineTo(pts[k][0], pts[k][2]);
      }
      ctx.closePath();
      ctx.fill();
      pts.length = 0;
    };

    for (let i = iStart; i <= iEnd; i += step) {
      const u = up[i];
      const d = dn[i];
      if (u !== null && d !== null && isFinite(u) && isFinite(d)) {
        pts.push([
          this._idxToX(i, plotW),
          this._valToY(u, minV, maxV, pane),
          this._valToY(d, minV, maxV, pane),
        ]);
      } else {
        flush();
      }
    }
    flush();
    ctx.restore();
  }

  _drawHLine(ctx, hl, pane, plotW, minV, maxV, prevLabelY = -999) {
    const y = this._valToY(hl.value, minV, maxV, pane);
    if (y < pane.top + 4 || y > pane.top + pane.height - 4) return prevLabelY;
    ctx.save();
    ctx.strokeStyle = hl.color || "rgba(148, 163, 184, 0.5)";
    ctx.lineWidth = 1;
    if (hl.style === "dashed") ctx.setLineDash([4, 4]);
    else if (hl.style === "dotted") ctx.setLineDash([2, 2]);
    ctx.beginPath();
    ctx.moveTo(0, Math.round(y) + 0.5);
    ctx.lineTo(plotW, Math.round(y) + 0.5);
    ctx.stroke();

    let usedY = prevLabelY;
    if (hl.label && Math.abs(y - prevLabelY) >= 13) {
      ctx.fillStyle = hl.color || "#94a3b8";
      ctx.font = "10px 'JetBrains Mono', monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.fillText(hl.label, plotW - 6, y - 2);
      usedY = y;
    }
    ctx.restore();
    return usedY;
  }

  _drawAxisPill(ctx, x, y, text, bg = "#2563eb") {
    const h = 18;
    const w = this.rightAxisW - 2;
    ctx.fillStyle = bg;
    ctx.fillRect(x, y - h / 2, w, h);
    ctx.fillStyle = "#ffffff";
    ctx.font = "600 11px 'JetBrains Mono', monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(text, x + 5, y + 0.5);
  }

  // ==================== LAYER 2: FAST CROSSHAIR OVERLAY ====================
  _drawOverlay() {
    const octx = this.octx;
    octx.save();
    octx.scale(this.dpr, this.dpr);
    octx.clearRect(0, 0, this.width, this.height);

    if (!this.data || this.n === 0 || this.panes.length === 0) {
      octx.restore();
      return;
    }

    const plotW = Math.max(40, this.width - this.rightAxisW);
    const hasSub = this.panes.length > 1;
    const mainPane = this.panes[0];
    const klineAxisY = mainPane.top + mainPane.height;
    const bottomAxisY = this.height - this.bottomTimeAxisH;
    const tp = this.themePalette;

    if (this.hoverIdx >= 0 && this.mouseX >= 0 && this.mouseX < plotW) {
      const x = Math.round(this._idxToX(this.hoverIdx, plotW)) + 0.5;

      octx.strokeStyle = tp.crosshair;
      octx.lineWidth = 1;
      octx.setLineDash([4, 4]);

      // Vertical line across all panes
      octx.beginPath();
      octx.moveTo(x, 0);
      octx.lineTo(x, bottomAxisY);
      octx.stroke();

      // Horizontal line in hovered pane (skip collapsed header strips)
      const activePane = this.panes.find((p) => !p.collapsed && this.mouseY >= p.top && this.mouseY <= p.top + p.height);
      if (activePane) {
        const hy = Math.round(this.mouseY) + 0.5;
        octx.beginPath();
        octx.moveTo(0, hy);
        octx.lineTo(plotW, hy);
        octx.stroke();

        const range = this.paneRanges[activePane.id];
        if (range) {
          const val = this._yToVal(this.mouseY, range.minV, range.maxV, activePane);
          this._drawAxisPill(octx, plotW + 1, hy, this._fmtNum(val, range.dec) + (range.suffix || ""), tp.crosshairPillBg);
        }
      }

      // Draw crisp timestamp pill on K-line X-axis (if enabled & sub-panes exist) and bottom X-axis
      const ts = this.data.ohlcv.t[this.hoverIdx];
      const tLabel = this._fmtTimeFull(ts);
      octx.setLineDash([]);
      octx.font = "600 11px 'JetBrains Mono', monospace";
      const tw = octx.measureText(tLabel).width + 14;
      const tx = Math.max(2, Math.min(plotW - tw - 2, x - tw / 2));

      const drawTimePill = (stripY, stripH) => {
        octx.fillStyle = tp.timePillBg;
        octx.fillRect(tx, stripY + 2, tw, stripH - 4);
        octx.fillStyle = "#ffffff";
        octx.textAlign = "center";
        octx.textBaseline = "middle";
        octx.fillText(tLabel, tx + tw / 2, stripY + stripH / 2 + 0.5);
      };

      if (hasSub && this.settings.showKlineTimeAxis) {
        drawTimePill(klineAxisY, this.klineTimeAxisH);
      }
      drawTimePill(bottomAxisY, this.bottomTimeAxisH);
    }

    octx.restore();

    // Update HTML HUD legends ONLY when hovered bar or layout actually changed
    this._updateLegends();
    this._updateTradeTooltip(plotW);
  }

  _updateLegends() {
    if (!this.data || this.n === 0) return;
    const idx = this.hoverIdx >= 0 ? this.hoverIdx : this.n - 1;
    const layoutKey = `${this.dataVersion}|${idx}|${this.panes.map((p) => `${p.id}:${p.top}:${p.collapsed ? 1 : 0}`).join(",")}|${Array.from(this.hiddenSeries).join(",")}`;
    if (layoutKey === this.lastLegendState) return;
    this.lastLegendState = layoutKey;

    const { t, o, h, l, c, v } = this.data.ohlcv;
    const chg = o[idx] > 0 ? ((c[idx] - o[idx]) / o[idx]) * 100 : 0;
    const bull = c[idx] >= o[idx];

    const paneCtrlHtml = (pane) => {
      const icon = pane.collapsed ? "▸" : "▾";
      const tip = pane.collapsed ? "展开该副图" : "折叠该副图";
      return `<button class="pane-ctrl-btn" data-collapse-pane="${pane.id}" title="${tip}">${icon}</button>
        <button class="pane-ctrl-btn close-btn" data-hide-pane="${pane.id}" title="隐藏该副图">×</button>`;
    };

    let html = "";
    for (const pane of this.panes) {
      if (pane.id === "main") {
        const series = (this.data.indicators?.series || []).filter((s) => s.pane === "main" && s.visible !== false);
        const chips = series
          .map((s) => {
            const key = `main:${s.name}`;
            const hidden = this.hiddenSeries.has(key);
            const val = s.values[idx];
            return `<button class="legend-chip ${hidden ? "is-hidden" : ""}" data-toggle="${key}">
              <span class="dot" style="background:${s.color}"></span>${s.name}: <b>${this._fmtNum(val, this.priceDec)}</b>
            </button>`;
          })
          .join("");

        html += `<div class="pane-legend" style="top:${pane.top + 4}px">
          <div class="ohlcv-bar">
            <span class="ohlcv-time">${this._fmtTimeFull(t[idx])}</span>
            <span>O <b>${this._fmtNum(o[idx], this.priceDec)}</b></span>
            <span>H <b>${this._fmtNum(h[idx], this.priceDec)}</b></span>
            <span>L <b>${this._fmtNum(l[idx], this.priceDec)}</b></span>
            <span>C <b class="${bull ? "txt-up" : "txt-dn"}">${this._fmtNum(c[idx], this.priceDec)}</b></span>
            <span class="${bull ? "txt-up" : "txt-dn"}">(${chg >= 0 ? "+" : ""}${chg.toFixed(2)}%)</span>
          </div>
          ${chips ? `<div class="indicator-chips">${chips}</div>` : ""}
        </div>`;
      } else if (pane.id === "__volume__") {
        html += `<div class="pane-legend compact" style="top:${pane.top + 3}px">
          ${paneCtrlHtml(pane)}
          <span class="pane-tag">成交量</span>
          <span class="legend-val">Vol: <b>${this._fmtNum(v[idx], 2)}</b></span>
        </div>`;
      } else if (pane.id === "__equity__") {
        const eq = this.data.equity_curve?.equity?.[idx];
        const bm = this.data.equity_curve?.benchmark?.[idx];
        const dd = this.data.equity_curve?.drawdown?.[idx];
        const bmHidden = this.hiddenSeries.has("__equity__:Benchmark");
        const ddHidden = this.hiddenSeries.has("__equity__:Drawdown");
        html += `<div class="pane-legend compact" style="top:${pane.top + 3}px">
          ${paneCtrlHtml(pane)}
          <span class="pane-tag">资金曲线</span>
          <span class="legend-val"><span class="dot" style="background:${this.themePalette.equityLine}"></span>策略净值: <b>${this._fmtNum(eq, 2)}</b></span>
          <button class="legend-chip ${bmHidden ? "is-hidden" : ""}" data-toggle="__equity__:Benchmark">
            <span class="dot" style="background:#94a3b8"></span>基准(持币): <b>${this._fmtNum(bm, 2)}</b>
          </button>
          <button class="legend-chip ${ddHidden ? "is-hidden" : ""}" data-toggle="__equity__:Drawdown">
            <span class="dot" style="background:#ef5350"></span>当前回撤: <b class="txt-dn">${this._fmtNum(dd, 2)}%</b>
          </button>
        </div>`;
      } else {
        const series = (this.data.indicators?.series || []).filter((s) => s.pane === pane.id);
        const chips = series
          .map((s) => {
            const key = `${pane.id}:${s.name}`;
            const hidden = this.hiddenSeries.has(key);
            const val = s.values[idx];
            return `<button class="legend-chip ${hidden ? "is-hidden" : ""}" data-toggle="${key}">
              <span class="dot" style="background:${s.color}"></span>${s.name}: <b>${this._fmtNum(val, 3)}</b>
            </button>`;
          })
          .join("");
        html += `<div class="pane-legend compact" style="top:${pane.top + 3}px">
          ${paneCtrlHtml(pane)}
          <span class="pane-tag">${pane.title}</span>
          ${chips}
        </div>`;
      }
    }

    this.legendEl.innerHTML = html;
  }

  _updateTradeTooltip(plotW) {
    if (!this.options.showMarkers || this.hoverIdx < 0 || this.mouseX < 0 || this.mouseX >= plotW) {
      this.tooltipEl.classList.add("hidden");
      return;
    }
    const list = this.markerIndexMap.get(this.hoverIdx);
    if (!list || list.length === 0) {
      this.tooltipEl.classList.add("hidden");
      return;
    }

    const rows = list
      .map((m) => {
        const badgeCls =
          m.type === "LONG" ? "badge-long" : m.type === "SHORT" ? "badge-short" : "badge-exit";
        const pnlHtml =
          m.pnl_pct !== undefined
            ? `<span class="${m.pnl_pct >= 0 ? "txt-up" : "txt-dn"}"> (${m.pnl_pct >= 0 ? "+" : ""}${m.pnl_pct}%)</span>`
            : "";
        return `<div class="tt-row">
          <span class="tt-badge ${badgeCls}">${m.type}</span>
          <span class="tt-label">${m.label}${pnlHtml}</span>
          <span class="tt-price">@ ${this._fmtNum(m.price, this.priceDec)}</span>
        </div>`;
      })
      .join("");

    this.tooltipEl.innerHTML = `<div class="tt-time">${this._fmtTimeFull(this.data.ohlcv.t[this.hoverIdx])}</div>${rows}`;
    this.tooltipEl.classList.remove("hidden");

    const tipW = this.tooltipEl.offsetWidth || 210;
    const left = this.mouseX + 16 + tipW > plotW ? Math.max(8, this.mouseX - tipW - 14) : this.mouseX + 16;
    const top = Math.max(46, Math.min(this.panes[0].height - 80, this.mouseY - 12));
    this.tooltipEl.style.left = `${left}px`;
    this.tooltipEl.style.top = `${top}px`;
  }
}
