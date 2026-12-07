# 宽带 Port–Maxwell 证据交接

2026-12-08 · 阶段证据

宽带理论、四电端口正控制、独立三维前向开发对照及九件二维未知支撑已复算。三维确认物体继续按逐块细网验收和四臂封存。[报告](index.html) · [宽带定理](theory/index.html) · [容错证明](theory/faults.html) · [二维逐例](te/index.html)

从现有 B1 完整项目根重放宽带证据。依赖 NumPy、SciPy 和 Matplotlib。理论输入中的 TE 端口数组已经随本页提供。

    python3 research/port_maxwell_wideband_blind_20261208/theory/wideband.py
    python3 research/port_maxwell_wideband_blind_20261208/theory/fault_cuts.py
    python3 research/port_maxwell_wideband_blind_20261208/theory/plot.py

可对相同物理工况重建 \(8,12,18,24,32,40\) 各格。目录内含已得到的原生 \(Z_b,D_Z\) 阻抗阵列，默认命令可从它们重放。

    python3 research/port_maxwell_wideband_blind_20261208/em/forward_gate.py --n 8 12 18 24 32 40
    python3 research/port_maxwell_wideband_blind_20261208/em/feedback_sweep.py

独立边元、镜像谱和严格无源接收衰减器的开发样本证据可从已保存的四份原始阵列复跑。输出每次端接的网格差、反馈删项差和白化余弦。

    python3 research/port_maxwell_wideband_blind_20261208/em/pad_certificate.py --out /tmp/pec-feedback-certificate.json

二维公开目录 `te/legal/` 含九件的三频训练复波和固定空场测量。`te/sealed/` 含三臂的 30／90／180 s 连续材料系数及计算日志，`te/results/` 按同一对象和臂保存 180 s 端点独立重解的测量、预测及材料评分。可另存一份合法输入后复跑在线拟合，下面以第一件的两种 TE 模型为例。冻结的墙钟预算使跨机器重跑的迭代数可能不同。[完整二维入口](te/REPRODUCE_ZH.md)

    cd research/port_maxwell_wideband_blind_20261208/te
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 invert.py --case TEWB01 --arm te te_drop --seal /tmp/pmwb-te-replay

三维同一物体经频率、端接和网格重复均属于同一材料。未解封的确认几何和未见复波随正式评分归档。[上轮盲测原协议](../port_maxwell_bridge_graph_20261207/protocol.html)
