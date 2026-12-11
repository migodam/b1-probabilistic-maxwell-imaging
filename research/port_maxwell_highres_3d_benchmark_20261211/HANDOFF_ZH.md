# 数据、运行与计分

[中文报告](REPORT_ZH.md) · [冻结实验合同](FREEZE_ZH.md) · [复算资产和结果](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highres-3d-20261211)

本轮生成六件具有连续解析几何的合成介质。端口、码本、四频带噪训练复波、设备测速、原始迭代材料、Virtual VNA 的逐码留一、所有端点复波、评分真值及失败回执随 Release 保存。下载后可直接复算评分，也可重跑到封存。体模几何由 [acquire.py](acquire.py) 定义，场和功率波由 [physics.py](physics.py) 生成。所有报告引用按物体配对，三个 SNR 共享其标准化噪声方向。

## 从保存预测复算

在已有项目根目录运行。需要 NumPy、SciPy、Matplotlib。实验记录的 SciPy 支持带 `LinearOperator` 和迭代回调的 TRF。外置盘目录可以换成其他保存位置。以下命令使用同一个任务目录。

```sh
STUDY=research/port_maxwell_highres_3d_benchmark_20261211
RUN=.artifacts/port_maxwell_highres_3d_benchmark_20261211
mkdir -p "$RUN"
unzip port-maxwell-highres-3d-20261211-replay.zip -d "$RUN"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python "$STUDY/score.py" --artifacts "$RUN"
python "$STUDY/audit_results.py" --artifacts "$RUN"
python "$STUDY/summarize.py"

```

`score.py` 先检查完整封存收据，再读取 `vault/` 的十六口细网波、实材料、实际开关偏差及两个留出测试。重建输出存于 `predictions/`，每份数组内预算轴依次为紧凑、充裕。H1 形状为 4 频率 × 24 码 × 2 接收 × 4 源。H2 为 24 码 × 4 接收 × 4 源，计分只取互易上三角。所有波均为 (e^{-i\omega t}) 相位约定下的复数。连续对比度为 (x=\Re(\varepsilon_r)-1)。

## 从头重跑

```sh
STUDY=research/port_maxwell_highres_3d_benchmark_20261211
RUN=.artifacts/port_maxwell_highres_3d_benchmark_20261211_replay
mkdir -p "$RUN"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python "$STUDY/microbenchmark.py" --seconds 120 --out "$RUN/microbenchmark_cpu.json"
python "$STUDY/qualify_physics.py" --out "$RUN/physical_sphere_mie.json"
python "$STUDY/acquire.py" --n 12 --workers 3 --artifacts "$RUN"
python "$STUDY/network_stage.py" --workers 3 --artifacts "$RUN"
python "$STUDY/reconstruct.py" --workers 6 --hybrid --snrs 70 65 80 --artifacts "$RUN"
python "$STUDY/extend.py" --workers 2 --artifacts "$RUN"
python "$STUDY/extend.py" --workers 4 --round 2 --artifacts "$RUN"


python "$STUDY/seal.py" --artifacts "$RUN"
python "$STUDY/score.py" --artifacts "$RUN"
python "$STUDY/audit_results.py" --artifacts "$RUN"
python "$STUDY/summarize.py"

```

两阶段网络在每个频率以真实码留一重拟合，不同材料作为独立的聚合单元。 `network_cv/` 为逐码预测和停止记录， `network_selection.json` 为 72 个独立材料外折对应的逐频选择。 `stage1/` 保存两种网络的端点、Fisher 因子和代价。 `trajectories/` 保留四频阶段每次接受后的材料。`legal/` 可单独传给重建工作机，保留原始测量和名义负载。预测封存与 `vault/` 打开由不同入口执行。

## 费用字段

- `seconds` 为本例反演计算墙钟，含适用的逐频网络拟合。`prediction_seconds` 为额外两个留出波的正演。可从 `charged_seconds` 取得两者之和。多进程同机实测墙钟保留调度负载。 `cpu_seconds` 给出不含其他工作进程的本例用户与系统 CPU 时间。
- `stage1_wall_s_allocated_cv` 记录按同一 SNR 六件分摊的先验调参费用。`fixture_shared_setup_seconds` 为可复用的拟合算子装配。采时每臂每频 12 秒，总计 48 秒。端到端解释应标出采用在线费用还是含这些摊销的总费用。
- `mvp` 按每个原体积算子右端计数。`batch_mvp` 是实际批量卷积调用。两者包含计算过的拒绝试步及复验。`prediction_mvp` 为留出额外正演。`total_mvp` 合计反演和留出。每个体积卷积由三分量前向和逆向 FFT 组成。

报告以交付时的固定工作树与在线观测为准。CPU 并发数、芯片及环境版本可能改变计时，原物理残差和材料验证的口径保持一致。

## 16³/32³ Apple GPU 复算

GPU 配对使用同样六件几何、同样四个成像频点和独立的 32³ 参考。保存和重建均用独立任务目录，公开包文件名不同。GPU 复算需要支持 complex64 FFT 与 Metal shader 的 PyTorch MPS。记录设备软件为 NumPy 2.5.3、SciPy 1.18.1、Matplotlib 3.11.1、PyTorch 2.14.0。

```sh
STUDY=research/port_maxwell_highres_3d_benchmark_20261211
RUN=.artifacts/port_maxwell_highres_3d_benchmark_20261211_mps_replay
mkdir -p "$RUN"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTORCH_ENABLE_MPS_FALLBACK=0
python "$STUDY/acquire.py" --n 16 --workers 1 --device mps --artifacts "$RUN"
python "$STUDY/network_stage.py" --workers 2 --snrs 70 --artifacts "$RUN"
python "$STUDY/reconstruct.py" --workers 1 --hybrid --device mps --snrs 70 --artifacts "$RUN"
python "$STUDY/extend.py" --workers 1 --device mps --snrs 70 --artifacts "$RUN"
python "$STUDY/extend.py" --workers 1 --device mps --snrs 70 --round 2 --artifacts "$RUN"

python "$STUDY/seal.py" --snrs 70 --artifacts "$RUN"
python "$STUDY/score.py" --snrs 70 --artifacts "$RUN" --output "$STUDY/mps_16x32"
python "$STUDY/audit_results.py" --snrs 70 --artifacts "$RUN" --output "$STUDY/mps_16x32/evidence"
python "$STUDY/summarize.py" --snrs 70 --evidence "$STUDY/mps_16x32/evidence"
```

也可把 GPU 复算包解压到空的任务目录，从 scoring 开始，评分和图形可用 CPU 读取已保存的预测。GPU 的复验时间、原方程右端数和实际调用 CPU 回退次数均另记。硬件计时比较用生产日志和相同输入的配对前向测速。
