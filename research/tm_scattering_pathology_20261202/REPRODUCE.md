# 复现六件二维 TM 病理切片

可以从头造数，也可以用封存运行数组直接重做离线诊断。登记号为 tm_scattering_pathology_20261202，六个材料各有满环和半环视图。公开拟合文件只提供带噪复场、网格、布阵与噪声尺度。真值、洁净端口、独立留出、删改材料的正演和阶段状态保存在复现包。 [封存代码与数组](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/tm-scattering-pathology-20261202)

## 从头再跑

在本轮目录，以 Python 3.13、NumPy 2.5.3、SciPy 1.18.1 和 Matplotlib 3.11.1 运行。用于整批的机器为 Apple M4 Mac，SciPy 通过 Accelerate。BLAS 环境变量将每个进程限制为一条计算线程。复算进程数可以调整。

    export VECLIB_MAXIMUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export OMP_NUM_THREADS=1
    python generate.py
    python run.py --workers 4
    python diagnose.py
    python slices.py --physical-samples 241 --samples 61 --workers 4
    python figures_main.py
    python plot_slices.py

- generate.py 造 96² 观测和离线对照，存入 data/public 与 data/private。data/manifest.json 记录发生器、种子、每个独立正演的状态残差和实际 CPU。C 形频扫保存在 data/cavity_frequency.json，作为离线物理检查。
- 数据包中的 data/commissioning 保存两份改版前的 C 形频扫，供追溯标定。正式几何和固定工频选半径的全部数据在 data/manifest.json。
- run.py 只读公开端口文件，默认跳过已经存在的各方法数组。可用 --force 覆盖指定方法、视图和标本的既有结果。原始材料和同一步 J 在 runs 中。辅助方法的材料读出前梯度与读出后梯度均有保留。
- diagnose.py 加载封存数组并重解实际材料。它生成 results/checkpoints.csv、timings.csv、gradients.csv、radiation.csv、weak_steps.csv、erasure.csv、detectability.csv、vacuum.csv 及 audit.json。
- slices.py 逐点重解 Maxwell 状态，或在各 CIE 的最后阶段仿射空间最小化辅助电流。它在 results/slices 中保存采样、极值、候选、导数复核与作业摘要。额外离线计算位于独立入口。

## 找到证据

| 需要查的量 | 入口 |
| --- | --- |
| 物理、材料、观测设计 | [实验合同](FROZEN_DESIGN.md) |
| 经典方法、阶段、公式与停止量 | [方法合同](METHOD_CONTRACT_ZH.md) |
| 每个方法的原频重解、留出端口、状态和内部误差 | [检查点表](results/checkpoints.csv) |
| 强、弱、空气、背景和噪声的梯度投影 | [拆分梯度](results/gradients.csv) |
| 成对信号、局域壁电流与有效探测功效 | [辐射](results/radiation.csv) · [功效](results/detectability.csv) |
| 弱体出现或抹平的操作定义和每步实测 | [逐步曲线](results/weak_steps.csv) · [出现和抹平](results/erasure.csv) |
| 直线目标和所有已括住反号的极值 | [采样](results/slices/samples.csv) · [极值](results/slices/extrema.csv) · [选择记录](results/slices/candidates.csv) |
| 实际在线工作量和停机 | [计时表](results/timings.csv) |

每一条直线都用符号括区与更细局部重解。网页保留档案的原始数值精度。复算时间取决于硬件和并发。
