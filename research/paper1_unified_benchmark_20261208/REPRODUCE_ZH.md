# 资料位置与复算

## 数据

从 Inv_SLAM 项目根运行。新的原波、重建数组、时钟及复算所需的父参考汇集在同一份数据包。 [源码与原始结果](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/paper1-unified-benchmark-20261208)

只读父资料如下。

| 内容 | 文件路径 | 主要字段和来源 |
|---|---|---|
| 二维 TE 端口与真材料 | `research/port_maxwell_wideband_blind_20261208/te/` | `reference` 守恒 240²/320²，`legal` 空场、拟合波，`scoring` 独立 H1/H2，`geometry.py` 连续母几何 |
| 二维 TE 同真材纵向项 | `.artifacts/port_maxwell_wideband_blind_20261208/te/parity/` | 同网格 `z_full`、`z_drop` 及两级收敛；原谱与守恒资格由父目录 `qualification.json` 指定 |
| 三维单 PEC 参考 | `research/port_maxwell_wideband_blind_20261208/em/` | `qualified/qualification.json` 每块两套独立 VIE 的实际数组路径，`qualified/sealed` 真材与独立波。Nédélec 原参考直接读取 |
| TM 经典四件与强散射五件 | `.artifacts/port_maxwell_20261203/w2_classical_graft/data_v2/`、`.artifacts/port_maxwell_20261203/report_revision/nonlinear/data/` | 原 350/425 MHz 空场、目标、留出、材料和射频映射。旧 Table V 及验证脚本在 `report_v3` |
| 支路、桥及移位结构 | `research/port_maxwell_adaptive_20261208/`、`research/port_maxwell_bridge_graph_20261207/`、`research/port_maxwell_wideband_blind_20261208/theory/` | 只复用已表征支路、已比较的拓扑、原噪声观测与推导 |

`reference_inventory.py` 读取实验手册中的完整观察号，并核对三维波包与实际参考阵列。`rf/legal/` 包含新实验的训练矩阵。目标真值、原参考波及评估用射频变化存放在 `rf/sealed/`。反演候选先单独存入 `predictions/`，再由不同入口读取留出资料和细网重解。

## 命令

从同一项目根解压源码与数据包，保留 `research/` 和 `.artifacts/` 的相对位置。Python 依赖 NumPy、SciPy、Matplotlib、Pillow、NetworkX 和 threadpoolctl。网页转换使用 Markdown 和 latex2mathml，图件检查需要 Poppler。数值操作限单线程，重型进程依次使用原宽带研究的内存锁。工程 CPU 表使用中心频率、每件三次的规定顺序。`run_matched_campaign.py` 保存各阶段的完成状态，复跑时可用 `--only` 指定未完成阶段，已封存的候选原样复用。

```sh
study=research/paper1_unified_benchmark_20261208
results=.artifacts/paper1_unified_benchmark_20261208
python=${PAPER1_PYTHON:-python3}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1

"$python" -B "$study/reference_inventory.py"
"$python" -B "$study/rf_acquire.py"
"$python" -B "$study/rf_score.py"
"$python" -B "$study/rf_solt_noise.py"
"$python" -B "$study/rf_dense_controls.py" --paid-dense
"$python" -B "$study/rf_verify.py"
"$python" -B "$study/rf_tm_replay.py"
"$python" -B "$study/forward_controls.py" --phase fixed
"$python" -B "$study/forward_controls.py" --phase point --point-grids 18 24
"$python" -B "$study/forward_controls.py" --phase point --point-grids 18 24 --paired

"$python" -B "$study/run_matched_campaign.py"
"$python" -B "$study/backend_mechanisms.py" --resume-te-spectrum --te-grid 64 --pec-grid 14 --out "$results/backends/current"
"$python" -B "$study/export_tables.py"
"$python" -B "$study/paired_comparisons.py"
"$python" -B "$study/export_rf_mechanisms.py"
"$python" -B "$study/joint_diagnostics.py"
"$python" -B "$study/engineering_timing.py" --repetitions 3
"$python" -B "$study/engineering_bridge.py" --repetitions 1
"$python" -B "$study/engineering_summary.py"

"$python" -B "$study/rf_figure.py"
"$python" -B "$study/render_physics_figure.py"
"$python" -B "$study/backend_figure.py"
"$python" -B "$study/engineering_figure.py"
uv run --with markdown --with latex2mathml python -B "$study/render_report_site.py"
"$python" -B "$study/audit_deliverables.py"
"$python" -B "$study/package_evidence.py"
```

工程原始输出和更细的单独命令见[工程设计](engineering_design.md)，RF 各负载工况与噪声见 [RF 设计](rf_design.md)，四个后端的材料空间和停止条件见[后端设计](backend_design.md)。

## 怎样读误差和时间

- 状态复波误差 $\mathrm{RMS}/\sigma$ 用 40 ms 单次复读数的基准 RMS $2\times10^{-4}$。拟合使用每状态实际积分后的方差。H1 和 H2 的相应参考按其原观察噪声归一化。TM 成像保持原接收噪声尺度和原供给复波，350 MHz 射频重放使用共同的 40 ms 接收噪底。
- H1 取未参与拟合的站点。在新的统一 TE/3D 比较中，H1 用中心频率交叉极化，H2 用 $1.18 f_0$ 和事先表征的新端接。旧 TE 九件研究的 H1 汇总三频，仅用于历史控制。
- 三维张量误差以全体积的真实张量计算。图的三正交截面显示迹除以三。IoU 取对比度 0.5 的支持边界，内部相对误差与背景绝对 RMS 分开。当留出重解的两个网格差仍超过 0.25σ，保留材料误差和完整误差原始数组，统计表同时给网格数和波测试通过数。
- 20 秒是本轮匹配的反演时钟。物理装配、标定拟合、优化的实际墙钟、已支付可用候选、独立评分及实机 CPU 各自记录。VNA 采集预算来自有换档开销的数值模型。旧 TM 逐方法读取同一份完整科学波，训练仅见预定 12×12 块，未填造实际 VNA 接线时间。
- 三维独立评分可用原宽带工程的 Metal 迭代修正。`verify_scoring_acceleration.py` 把同一候选的两组、两级复波与保存的双精度 CPU 结果逐项比对。四块 RMS 差最大 $4.05\times 10^{-9}\sigma$，所有修正状态仍检查原复双精度残差。Mac 扫描之外在纯 CPU 上可按同一网格重放。训练和工程比较的 CPU 时间保持单独可读。
