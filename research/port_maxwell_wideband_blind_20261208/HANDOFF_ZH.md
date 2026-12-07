# 宽带 Port–Maxwell 证据交接

2026-12-08 · 阶段证据

宽带理论、无源电路的正反例、两桥开路的单层布线最优证明及四电端口正控制已经复算。未知支撑数据按本轮冻结合同继续保留。材料恢复和独立双留出结论待逐例数据完成。[报告](index.html) · [宽带定理](theory/index.html) · [容错证明](theory/faults.html)

从现有 B1 完整项目根重放宽带证据。依赖 NumPy、SciPy 和 Matplotlib。理论输入中的 TE 端口数组已经随本页提供。

    python3 research/port_maxwell_wideband_blind_20261208/theory/wideband.py
    python3 research/port_maxwell_wideband_blind_20261208/theory/fault_cuts.py
    python3 research/port_maxwell_wideband_blind_20261208/theory/plot.py

可对相同物理工况重建 \(8,12,18,24,32,40\) 各格。目录内含已得到的原生 \(Z_b,D_Z\) 阻抗阵列，默认命令可从它们重放。

    python3 research/port_maxwell_wideband_blind_20261208/em/forward_gate.py --n 8 12 18 24 32 40
    python3 research/port_maxwell_wideband_blind_20261208/em/feedback_sweep.py

三维同一物体经频率、端接和网格重复均属于同一材料。现有的 \(0.141\sigma\) 细网差与 \(65.43\sigma\) 删反馈差来自单个已暴露强正控。新的独立边元实验、九件二维及六件三维未知支撑的评分在完成封存后另增逐对象编号、原波和误差图。[上轮盲测原协议](../port_maxwell_bridge_graph_20261207/protocol.html)
