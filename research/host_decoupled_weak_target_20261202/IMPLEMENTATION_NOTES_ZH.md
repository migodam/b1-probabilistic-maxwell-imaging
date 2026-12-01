# 单频实现的物理主张

在未知强宿主中，从已重解的粗网格材料推断宿主的扰动空间，并在该空间之外估计弱材料增减，可能减少宿主残差驱动的反向弱更新。机制成立需同时证明宿主方向衰减、弱方向仍保有可辨认的白化端口响应，更新经同一原频全波接受后改善离线通用材料评分，且宿主空白对照未产生对应假目标。

拟复用 tm_scattering_pathology_20261202 的 12 份训练端口观测，覆盖 weak_dual、austria、strong_weak、closed_shell、open_cavity 和 graded_core 的 full、half 视图。完整观测 ID 由标本名与视图以双下划线连接。生成与既有结果为公开历史，12 份视图属于六个独立材料。闭壳和分离柱的无弱体新观测由主线程冻结生成，阴性有无核对只在离线计分层执行。

在线使用 parent TM 32² 圆脉冲 LU 和同一离散方程的精确实材料 Jacobian，输入为公开观测的 Y、n、k、区域宽度、训练源接几何及噪声标量。每个复通道的 RMS 噪声为 σ，实化乘 √2/σ。已有 96² 方脉冲发生器与反演离散方程不同，因此噪声刻度与模型误差刻度必须单独解释。

## 复跑与输出

在 Inv_SLAM 根目录执行，先由同轮 data_replay.py 准备 single/data。将 study_dir 设为该 single 目录。

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 .artifacts/z_alg_diag_python/bin/python \
  research/host_decoupled_weak_target_20261202/run_single.py \
  "$study_dir"/data/public/*.npz --output "$study_dir"/runs --workers 4 --steps 200 \
  --methods host_projected host_identity joint_gn tsom csi cie_hard cie_soft dbim born

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 .artifacts/z_alg_diag_python/bin/python \
  research/host_decoupled_weak_target_20261202/audit_single.py \
  "$study_dir" "$study_dir"/path_audit.json
```

新臂的 chi 与 white_residual 保留 0–200 步。pre_chi、pre_white_residual、两种实白化梯度、宿主内核和边沿、尚未限幅的阻尼方向、盒和信赖域内的提议、实际有符号增减以及每次试探接收状态均逐步记录。开跑前处理的带噪输入和设置同轨迹保存 SHA-256 和 JSON。经典对照使用父研究现有的写盘格式。

计费用原生路径进程 CPU 加共同口径下的算子安装。三个新臂另计入前八步物理重解，每步用于物理误差和离线追溯。统一 Hard-CIE 前缀整块执行，再重放原物理状态。八步以内的付费前缀用原生逐步时间戳扣除后续 Hard-CIE 增量时间，另保留已包含全部前缀实际费用的第八步及以后时刻。报告磁盘写入耗时之外的原生计算，原频离线留出评分另计。

同机四进程，每进程 BLAS 一线程。并行导致各臂 wall time 受到共享负载影响，因此等费用前缀由进程 CPU 裁定，wall time 用于记录实际历时。
