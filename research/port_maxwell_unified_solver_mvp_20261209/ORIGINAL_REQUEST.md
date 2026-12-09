# 任务3：Port–Maxwell 规范求解器收口消融（松 CG vs 紧 Jacobi CG vs Woodbury）+ 低成本双支柱 VNA 首件台架预演

请严格遵循工作区 `AGENTS.md`（同机实测墙钟时间、严禁混用预算与统计口径、按独立物体计数、保留未经校正与校正后对比、正反例并陈）。

## 背景与待封堵裂缝
1. **求解器收口谜题**：实验 2 `research/port_maxwell_prsom_material_subspace_20261209/` 发现一个关键反常——在 3D $14^3$ 20 s 在线张量 DBIM 中，精确求解 156 维互易 Woodbury 正规方程比原版松容差 CG（`tol = 0.045`）的 DBIM 在 **6/6 独立 3D 物体全指标完胜**（Rel-L2 `0.615 → 0.557`，H1 `5.39σ → 4.01σ`，H2 `2.03σ → 1.71σ`）；但单步求解基准又显示严格容差无矩阵 Jacobi CG 比 Woodbury 快 `3×–9×`。我们必须立刻查清：`0.615 → 0.557` 究竟只是“收紧内层 CG 容差”就能零代价拿到的红利，还是 Woodbury 精确对偶独有？并把实验 1 的 `PF-Born / Classic Born` 热启动纳入统一消融，冻结一套**唯一、干净、跨 2D TM / 2D TE / 3D PEC 统一口径的标准 Port–Maxwell 求解器**。
2. **双支柱硬件脱节与高成本瓶颈**：实验 4 设计的 4p ADGM1304 全配板需 16–17 颗 MEMS（器件 \$1,500–\$1,850，缺货交期 10 周）且只验证校准（支柱 I），没有覆盖实验 3 的 3 态寄生端口破秩成像（支柱 II）。我们需要验证一套**低成本、数周内可落地的双支柱最小可行台架（MVP Bench）**：用极简 2p ADGM1304 校准首件（或现成开关模块）+ 廉价商用 PIN/GaAs SP3T（如 HMC241A / PE42430，单颗 <\$5，整套寄生墙板 <\$150）在普通 2/4 端口 VNA 上同时验证支柱 I + 支柱 II。

## 输出目录（独享，不修改其他实验目录）
\- 报告与代码：`research/port_maxwell_unified_solver_mvp_20261209/`
\- 大文件与中间产物：`.artifacts/port_maxwell_unified_solver_mvp_20261209/`

## 核心待检验主张与执行清单

### 1. 严格配对的 3D / 2D 规范求解器消融（彻底关闭实验 1 & 2 的算法支线）
复用 `research/port_maxwell_prsom_material_subspace_20261209/` 与 `research/port_maxwell_pfc_ie_20261209/` 的相同独立物体集、相同带噪观测与相同评分器（单线程 CPU 严格同机计时，统一 12 s 与 20 s 两个时间预算）：
\- 在 3D PEC（6 物体，$14^3$ + $20^3$ 扩展性测试）与 2D TE（6 物体）、2D TM（经典+强散射）上，配对对比以下 **6 种配置**：
  1. `Zero + Loose-CG DBIM`（历史基线，`tol = 0.045`）；
  2. `Zero + Tight-Jacobi-CG DBIM`（分别扫 `tol ∈ {1e-2, 1e-3, 1e-4}`，记录每步墙钟时间、总迭代数与早停）；
  3. `Zero + Exact-Woodbury DBIM`（156 维互易对偶）；
  4. `Classic-Born + Tight-Jacobi-CG DBIM`；
  5. `PF-Born + Tight-Jacobi-CG DBIM`（含低/中/高噪 $\sigma = 10^{-2}$ 控制组，验证 EIV 切换门槛）；
  6. `Adaptive-CG DBIM`（外层前期松容差、后期自动收紧至 `1e-4`）。
\- **核心裁决**：
  \- 验证 `Tight-Jacobi-CG DBIM` 能否在**不增加总耗时**的前提下复现甚至超越 `Exact-Woodbury` 的 `0.557 / 4.01σ / 1.71σ`；
  \- 明确给出何时用 `Jacobi CG`、何时用 `Woodbury`（按体素数 $M$ 与通道数 $N\_{\mathrm{ch}}$ 画出精确交叉边界），以及何时启用 `PF-Born` 热启动，彻底冻结一套**唯一规范的 Port–Maxwell 反演引擎**。

### 2. 低成本双支柱 VNA 首件台架（MVP Bench）电路-器件可行性预演
面向 2/4 端口常规 VNA（0.5–4.0 GHz，优先考察 2.4–3.5 GHz 窄/中带以大幅降低硬件难度），设计并做电路级验证一套 **<\$1,200、3 周内可落地** 的分步实物验证路径：
\- **Phase A（支柱 I 最小实物验证）**：复用实验 4 的 `2P_C` 首件 + 最小校准券（C-Y / C-S / 2×Thru），核实是否可砍掉非必要变体把首批流片+贴装控制在 1 块拼板、9 颗 ADGM1304（或替代现成评估板串联）以内，列出明确的第一周实测验收指标（Stale SOLT vs Native 5+1 留出原波对比）。
\- **Phase B（支柱 II 低成本 3 态寄生墙实物验证）**：调研并核实 2–3 款有真实可查原厂 datasheet 与 S 参数的廉价商用 3 态切换方案（例如：反射式 SP3T GaAs 开关 PE42430 / HMC241A / SKY13373 接 Open-Short-50Ω 或 3 个电抗端接，或低电容 PIN 二极管 SMP1340 偏置 3 态），对比其真实插损（0.4–1.0 dB）、关断隔离、开关导通电阻 $R\_{\mathrm{on}}$ 与 2 Ω/3.5 Ω 理想开关的差距，代入实验 3 的 3D 寄生模型评估廉价开关对**有效秩与成像 Rel-L2/IoU** 的实际影响（不编造器件参数，附官方数据表链接）。
\- **Phase A + B 联合闭环检查**：确认同一台 4 端口 VNA 上如何先做 Phase A 在位校准再接 Phase B 3 态寄生腔体成像，给出清晰的分周甘特路线图与总预算表。

### 3. 跨实验统一口径总账（Master Unified Ledger，为最终综合报告做数据底稿）
\- 汇总 V5.1 主报告以及 2026-12-09 四项实验（含本轮更新的规范求解器数字）的全部核心数据，按**统一物理维度（2D TM / 2D TE / 3D PEC / 0.5–4 GHz 电路）**、**统一独立物体数**、**统一时间预算与评价指标（Rel-L2、IoU、H1/H2、加速比）**，生成一份零口径冲突的 `master_ledger.json` 与 `MASTER_LEDGER_ZH.md`，专门标注每条结论的适用条件、反例与未完成的实物空白。

## 交付物
\- `REPORT_ZH.md`、`MASTER_LEDGER_ZH.md`、`master_ledger.json`、规范求解器消融图表、低成本双支柱 MVP BOM/参数对照表与完整复现脚本。
