# QuantLab v2 — 双引擎量化回测终端

轻量级、本地优先的加密资产量化回测与策略研究工作台。仅依赖 `Python 3.10+` 与 `NumPy`（零前端构建依赖），原生兼容 **AICoin AIScript v2 (`.aiscript`)** 与 **TradingView Pine Script v5 (`.pinescript`)** 双脚本引擎。

## 核心特性

### 1. 双脚本编译与执行引擎
- **TradingView Pine Script v5 (`.pinescript`)**：
  - 支持缩进代码块、多行续行、`var / varip` 首根原位初始化、用户自定义类型（UDT `type`）、泛型数组与对象方法链（`array.new<T>`、`push / get / avg / min / indexof / percentile_linear_interpolation`）、`for ... in`、`switch / if` 表达式、自定义函数 `f(x) => ...`。
  - 内置标准库：`input.*`（自动解析到调参区并支持写回保存）、`ta.*`（`ema / sma / rma / wma / hma / vwma / atr / rsi / macd / bb / kc / supertrend / dmi / sar / stoch / cci / mfi / highest / lowest / stdev / crossover / crossunder / pivothigh / pivotlow` 等）、`request.security()` 同标的跨周期无未来函数重采样、`math.*`、`color.new / rgb / from_gradient`、`strategy.entry / close / close_all / exit`（含止损、止盈、移动追踪止损）。
  - 完整可视化：`plot`（支持逐根动态变色与 `color = na` 断线）、`fill`、`hline`、`plotshape / plotchar`、`label.new`、`line.new`（虚线/延伸线）、`box.new`（半透明延伸支撑/阻力区）及 `alertcondition`。
- **AICoin AIScript v2 (`.aiscript`)**：
  - 兼容 AICoin PC 端 `// @version=2` 指标与自动化实盘下单脚本（`enterLongPercent` / `exitLongPercent` / `enterShortPercent` / `exitShortPercent`、`plotShape` / `plotText` / `alertcondition`）。
  - 自动提取顶层常量与递推系数（如 `a60 = 2.0 / 61.0`）到调参面板，并动态同步 K 线主图中的指标周期标签。

### 2. 高性能 Canvas K 线与交互体验
- 原生 HTML5 双层 Canvas（底图 + 轻量十字光标层），支持百万级 K 线 **LOD 像素级降采样聚合**，全览多年 1m/5m 数据依然流畅。
- 支持鼠标滚轮缩放、横/纵轴拖拽缩放、K 线主图下方独立时间轴、副图一键折叠/隐藏（纯 K 线模式）、亮/暗主题与绿涨红跌 / 红涨绿跌切换。
- **毫秒级前后端协作打断 + 实时进度条**：连续调整参数（如快点杠杆上下箭头）会即时中止前一次计算并合并防抖；顶部状态胶囊按后端真实执行阶段实时推进进度。

### 3. 多核并行参数网格优化
- 基于 `ProcessPoolExecutor` 的多核并行参数寻优，支持 **IS/OOS 样本内/样本外验证划分**、最少交易笔数与最大回撤过滤。
- 提供 **2D 参数高原热力图**（点击色块直接预览到主图 K 线）、优化排行榜一键 **预览 / 写回保存策略文件 / 导出 CSV**。

### 4. 全量历史 K 线下载器
- 内置 Binance 历史行情下载器（`1m / 5m / 15m / 1h / 4h / 1d / 1w`，支持 U 本位永续合约与现货），通过 Vision 月度归档 + REST 自动增量补齐至最新，并生成 `.npz` 二进制缓存实现秒级加载；亦支持拖拽导入任意自定义 CSV 行情文件。

---

## 快速开始

### 环境要求
- Python `3.10+`（已在 Python `3.14` 验证）
- 仅需安装 `numpy`：

```bash
pip install -r requirements.txt
```

### 启动方式
- **Windows**：直接双击 [`启动.bat`](启动.bat)，服务就绪后自动在浏览器打开 `http://127.0.0.1:8766`。
- **命令行（Windows / macOS / Linux）**：

```bash
python server.py --port 8766 --open
```

> 首次克隆仓库后 `data/` 目录为空，打开页面后会自动提示点击右上角 **「⬇ K线下载」** 拉取历史 K 线（或直接拖拽本地 CSV 导入）。

---

## 目录结构

```text
.
├── server.py                 # 本地 HTTP 服务与 REST API（回测、进度、取消、网格优化、K线下载）
├── engine.py                 # 数据加载 (.npz 缓存)、双引擎分发、逐K线 MTM 撮合与绩效统计
├── aiscript_compiler.py      # AICoin AIScript v2 词法/语法解析、AST 字节码编译器与指标库
├── pinescript_compiler.py    # TradingView Pine Script v5 编译器、UDT/数组/跨周期/绘图运行时
├── grid_optimizer.py         # 多核并行参数网格搜索引擎（IS/OOS 划分与指标排序）
├── binance_downloader.py     # Binance 全量历史 K 线下载与增量更新模块
├── web/                      # 零依赖前端（HTML5 Canvas K线图表、双语代码编辑器、UI 控制器）
│   ├── index.html
│   ├── styles.css
│   ├── chart.js
│   ├── editor.js
│   └── app.js
├── strategies/               # 策略脚本目录（.aiscript 与 .pinescript 自动识别）
├── tests/                    # 自包含烟雾测试（不依赖本地大文件 CSV）
│   └── test_smoke.py
├── data/                     # 本地下载的 K 线 CSV（已 .gitignore）
├── uploads/                  # 手动导入的 CSV（已 .gitignore）
├── 启动.bat                  # Windows 一键启动并自动打开浏览器
├── requirements.txt
└── LICENSE
```

---

## 运行自测

仓库附带无需外部数据的自包含烟雾测试（自动生成模拟行情验证 AIScript v2、Pine Script v5、UDT、绘图对象、参数写回及 HTTP 接口）：

```bash
python tests/test_smoke.py
```

---

## 免责声明与许可

- 本项目仅供量化策略研究、回测与学习交流使用，历史回测表现不代表未来实盘收益，实盘交易请自行评估风险。
- 项目核心代码采用 [MIT License](LICENSE) 开源；如在 `strategies/` 目录中包含第三方社区指标（例如标明 `CC BY-NC-SA 4.0` 的脚本），请遵循原作者对应的开源许可协议。
