# 闭腔均值反应实验的复算入口

[实验结论](REPORT_ZH.md) · [推导](THEORY_ZH.md) · [逐件结果](TABLES_ZH.md) · [观测 ID](inputs.csv) · [已有依赖](EXTERNAL_INPUTS.csv) · [本轮文件](PACKAGE_FILES.csv)

## 数据与执行边界

以 [Inv_SLAM 项目仓库](https://github.com/migodam/b1-probabilistic-maxwell-imaging) 的相对路径为准。六个物体仅用 [2026 年 12 月 9 日的高 Q 数据包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-highq-parasitic-20261209) 中的 closed_modal。八件独立程序开发数据和可选的历史复算核验来自[上一轮子体素证据包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/pm-p5-v2-subcells-20261212)。依赖见 [EXTERNAL_INPUTS.csv](EXTERNAL_INPUTS.csv)。主程序复用目录上一级的 implicit.py、cavity/engine.py 与 cavity_refine 下的 common、detail、reconstruct 和 formal。物理算子由项目原有模块提供。实验口径参照[手册](../../experiment_handbook/README.md)、[算子与设备](../../experiment_handbook/OPERATORS_ZH.md)和[对照勘误](../../experiment_handbook/BASELINES_AND_ERRATA_ZH.md)。

2026 年 12 月 12 日新加坡时间，先写[主张和排序](PLAN_ZH.md)，再做约束真解与导数检查。八件独立开发共运行 256.663 秒。22 时 06 分 46 秒执行排序并锁定，22 时 07 分 02 秒写[正式冻结](FREEZE_ZH.md)。此后才向求解进程提供正式带噪测量。只读 contract.json 与 legal.npz 的合法输入。22 时 10 分 13 秒封存 36 个材料、拟合波和逐次试探，22 时 10 分 27 秒封存 72 组裸阵。隔离侧此时才从 sealed.npz 读取 8×8 的名义码 h2_code 并交付给求解进程。22 时 10 分 35 秒全部留出预测封存，22 时 12 分 18 秒本地离线计分。取回文件时曾中断，改用实例文件下载取回同一封存单和预测，无复跑或择优。独立双精度复算和弱方向诊断完成后，专属 CPU 会话已释放。

正式机器为 x86_64 CPU，单线程，Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、PyTorch 2.14.1+cpu 与 threadpoolctl，禁用 GPU。绘图另用 Matplotlib 和 DejaVu Sans。不同机器时钟、BLAS、浮点末位可能不同。所有原计时保留在封存单及逐件表中。原批次拟合 176.494 秒，留出裸阵 14.614 秒，已知码装配流程 0.027 秒。每件预算另外按原合同全额反复扣除公共装配，见[逐件计时](TABLES_ZH.md)。采集、包导入、网络传输、存储打包和离线审计不计入逐件反演。离线打分 0.0216 秒、算术核验 0.0880 秒、双精度重算 56.409 秒、拟合端强弱分解 45.335 秒。

## 从头复演

从仓库根目录执行以下命令。保留所有原文件，工作副本与原目录同级以复用已有算子。独立开发只需要物理合同和八个开发文件。若采用已存 development.csv，可省去 develop.py。choose.py 在已有 LOCK.json 时只比对冻结选择。网络和三线性均不读取任何历史重建。

~~~bash
set -e
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
J=.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212
F="$U/cavity_response_replay"
G="$J/cavity_response_replay"
P=.artifacts/port_maxwell_highq_parasitic_20261209/closed_modal
test ! -e "$F"
test ! -e "$G"
mkdir -p "$F" "$G/inputs"
cp "$U/cavity_response/"*.py "$F/"
cp "$U/cavity_response/"{PLAN_ZH.md,FREEZE_ZH.md,LOCK.json,development.csv} "$F/"
export PM_RESPONSE_OUT="$G"
export PM_RESPONSE_DEV="$J/cavity_refine/independent"
export PM_RESPONSE_HISTORY="$J/cavity_refine/direct"
export P5_CAVITY_INPUT="$G/inputs"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
cp "$P/contract.json" "$G/inputs/"
python "$F/check.py"
python "$F/develop.py"
python "$F/choose.py"
cp "$P/legal.npz" "$G/inputs/"
python "$F/online.py"
P5_CAVITY_INPUT="$P" python "$F/nominal.py"
python "$F/forecast.py"
python "$F/double.py"
python "$F/weak.py"
export P5_CAVITY_INPUT="$P"
python "$F/grade.py"
python "$F/verify.py"
python "$F/prior_replay.py"
python "$F/attribution.py"
python "$F/weak_attribution.py"
python "$F/tables.py"
python "$F/figures.py"
~~~

正式运行时求解进程与持有 sealed.npz 的评分进程位于两台机器。上面的单机命令按进程隔离输入路径，nominal.py 是只导出名义码的单独进程。若需同等物理隔离，只把合同、开发材料和列明的算子发给求解机。排序后发 legal.npz。回传 materials、bare 两对封存文件，离线执行 nominal.py，只送回 nominal.npz。预测封存后回传求解目录和证据。双精度重算可在封存后单独完成。历史比对 prior_replay.py 只在已有上轮证据时执行。

## 仅复核已存预测

从仓库根目录执行下列命令，不重跑任何 3D 正演。保留原求解时钟。离线打分及图表只写入新副本，原证据目录保持只读。也可只读 [scores.csv](scores.csv)、[deltas.csv](deltas.csv) 及 [summary.json](summary.json)。

~~~bash
set -e
U=research/pm_ext_p5_v2_physics_learning_breakthrough_20261212
J=.artifacts/pm_ext_p5_v2_physics_learning_breakthrough_20261212
F="$U/cavity_response_review"
test ! -e "$F"
cp -R "$U/cavity_response" "$F"
export PM_RESPONSE_OUT="$J/cavity_response"
export P5_CAVITY_INPUT=.artifacts/port_maxwell_highq_parasitic_20261209/closed_modal
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
for file in choose grade verify attribution weak_attribution tables figures
do
    python "$F/$file.py"
done
~~~

## 数组与证据白名单

[manifest.txt](manifest.txt) 中每行相对本轮数值子目录。完整仓库相对路径及代码、图表见 [PACKAGE_FILES.csv](PACKAGE_FILES.csv)。核验脚本 [manifest.py](manifest.py) 只允许列明的文件，检查归档可读、几何尺寸、受理顺序、表长和链接。原始母数据、开发介质、历史预测与私有会话信息不在本轮派生清单中。

- 36 份逐件 NPZ 以对象和臂命名，保存均值、起点、材料、引导、试探序列、拟合复波和记录。所有数值数组均可用 NumPy 的 allow_pickle=False 读取。
- materials.npz 保存 6×6 个端点的 x、m0、u、fit 和坐标轴，分别对应 6³、初始块均值、12³ 和 20×4×4 复波。bare.npz 保存 14×14 及 12×12 裸阵。nominal.npz 只含 8×8 设计码。predictions.npz 保存终态两格材料、2×4 的 H1、8×4×4 的 H2、码、标称负载和空场阻抗。
- materials.json、bare.json、seal.json 对应三次封存，记录冻结文件、臂序、各项时钟与可用性。double.npz 为复算，tangent.npz 保存均值与细节导数分解，weak.npz 保存强弱分解。原读出、独立重解及拟合端强弱诊断各自有独立证据。
- 统计与图示均由这些端点计算。每个臂使用相同定义的 12³ 最终材料，体积阈值固定为 χ≥0.35，禁止对留出波另选候选。
