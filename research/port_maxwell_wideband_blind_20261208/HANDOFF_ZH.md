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

三维同一物体经频率、端接和网格重复均属于同一材料。`em/qualified/legal/` 和 `em/qualified/co_only/` 提供标准及目标训练原波。逐对象保留完整的加载、源与频率合同。`em/blind_data/reference/` 给出两种独立离散的每一级原波及误差方向。`em/qualified/sealed/` 仅供四臂候选封存后的独立评分。下列命令可在 macOS 上从合法包重新拟合第一件确认材料，随后用独立物理在两级谱网重解。若 24→32 未达到 0.25σ，按同一物体的四臂继续用 32→40 重解并保留两套输出。

    cd research/port_maxwell_wideband_blind_20261208/em
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    python3 run_qualified.py --data qualified --out /tmp/pmwb3d-fits --identifiers pmwb3d_blind_01
    python3 score_blind.py --data qualified --predictions /tmp/pmwb3d-fits --out /tmp/pmwb3d-scores --identifiers pmwb3d_blind_01 --n 24 32
    python3 verify_blind_evidence.py --study .

`run_qualified.py` 使用 macOS 的读路径隔离。其他系统可在只包含输出目录与两份合法包的环境里直接调用 `invert_blind.py --chart normalized --stages 10:12 14:10 --seconds 240`，并用 `--data` 和 `--out` 指定该环境的两个路径。CPU 默认双精度。安装 MLX 的 Mac 可设置 `PM_MAXWELL_METAL=1` 让 Metal 解短精度修正，终点仍检查完整复双精度 Maxwell 方程。 [三维对象与逐例原波](em/inversion.html) · [上轮盲测原协议](../port_maxwell_bridge_graph_20261207/protocol.html)

## Mac 细网作业

同一 Mac 用户下，`em/fem/scattered.py` 和需要生成新边元结果的 `closed_case_holdout.py`、`em/prepare_blind.py` 边长格数达到 36 的采集、`te/native_holdout.py` 边长格数达到 180 的重解共享一个运行名额。后启动的作业在组装求解器之前等待。运行进程退出后，系统释放名额。复算日志中的求解计时来自原入口，外层启动到退出的墙钟可能包含排队。 [同机调度代码](em/mac_memory_slot.py)
