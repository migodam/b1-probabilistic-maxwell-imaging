# 端口反馈计算费用与桥路故障

检验两个主张。第一，同一材料和频率下，多种端接共用一个开路材料方程。复用是否缩短墙钟，取决于开放端口数、单次线性求解费用和端接数。第二，固定每端口导纳预算后，四边连通布线用较弱的单边换取任意两条桥开路后仍能确定全局端口符号。成功恢复全局符号也要求残留原波误差低于分支间距。

## 同一批材料

- 二维 TE 用 `TEWB01/02/04/05/07/08`。时间测试读取六件各自 `te/sealed/*_te.npz` 的 180 s 封存材料系数，采用原 `*_te.json` 的反演网格与合法空场阻抗。桥路试验读取中心频率 `te/reference/n320_f1.00_*.npz` 的 16 端口守恒参考，包括原反演中终端匹配的四个端口。改为全端口读取仅用于桥板诊断。
- 三维用 `pmwb3d_blind_00..05`。时间测试读取 `em/predictions/*__full.npz` 的封存材料系数、表示、最后反演网格及 `em/qualified/legal/` 的空场标准。桥路试验读取 `em/qualified/sealed/` 同一中心频率训练阵列的 12 端口 `T100_zb` 与 `T100_dz`，按公开阵列方位角布相邻桥。不重新计算细网真值或边元参考。两类材料均已经公开评分。

## 时间归因

研究固定封存材料的一次场与切线计算。完整非线性优化的总时间由主对照另计。各候选使用原场表示、同一固定空场、同一频率和同一数组实现。两条求解路线分别是逐端接直接求解闭合电压状态、先解开路状态再按端口 Schur 消元恢复同一端接。六个端接为原板加归一化并联电导 $g\in\{0,0.12,0.28,0.5,0.9,1.4\}$，从第一项开始记录累积时间。二维保留原 12 个驱动端口及另四个原端接，开路场仍需覆盖 16 个端口。三维 12 个驱动端口，保留原误差箱和波归一化。循环换序记录墙钟、进程 CPU、实算右端数量、主要求解迭代数和最大残差。单步墙钟排除双方共用的模型组装。组装时间另有记录。

设 $E=Bi+GXE$，接收项 $CXE$ 使用原互易离散 $C=\gamma B^T$。固定端接 $D$ 下，$i_D=(I+DZ_b)^{-1}Q$，$K_D=(I+DZ_b)^{-1}D$，直接状态的传播为 $G-BK_DC$。开路方案先解 $E_0=(I-GX)^{-1}B$，再算 $Z=Z_b+CXE_0$ 及各端接的 $V=(I+ZD)^{-1}ZQ$。同一材料的接收线性方程与正演方程具有互易关系。互易方案沿用已计算的入射场来收缩材料切线。对称性使用复转置。用独立线性解和中心差分校验切线，核对两条路线的逐端接复波。

## 闭合环与两处开路

与实际读数相容的符号分支在该图的每个分量内锁定。若一个割跨过的所有桥均已开路，翻转该侧全部端口会同时改变估计误差网络和估计差分导纳，对六态原波的预测完全相同。误差范围遍历所有这样的分量翻号。独立测得的硬件约束或材料先验如果提供额外信息，可进一步排除部分分支。

同极化断桥环是两条独立同极化环。单大环每站连本地两极化端口并按相邻站闭合。容错布线沿用邻站周期梯与对角桥，恰有四条边入射各端口。每点导纳预算 $b=0.24$，相邻长桥上界 \(\ell=0.08\)，使用参考阻抗归一化。两种环的每边电导为 \(\min(b/2,\ell)\)，容错布线为 \(\min(b/4,\ell)\)。故障身份独立已知，遍历每一种零、一、二桥开路。相同物体使用相同的热噪声及复泄漏方向，完整矩阵读出的独立元素复 RMS 为 \(2\times10^{-4}\)，每个设计均付五个背景态和一个目标态。固定一个噪声重复时，桥故障集合仍为同一物体的配对条件。

每件从四个无桥锚点估计尺度，只用第五个桥态做符号判决。原始桥态加对称、每条独立非对角读数幅度至多 \(10^{-3}\) 的随机相位残余，因此其单位原波幅度折合 60 dB。它是未建模原波残余的合同，不能直接等同于某颗器件数据手册的关断 S 参数。这里只改变实际桥支路的电导及桥态接收残余。符号估计复用宽度为二的动态规划，最小化锚定导纳坐标的已知支路复残差。断开的分量可各自整体翻号，报全阵列唯一恢复率与分量内恢复率。目标差分导纳误差仍以逐件的细网参考为分母。保存全部故障级误差、各图最弱割、残差超限以及可重放的有噪原波。已有 1–6 GHz 相干泄漏反例给出不同隔离边界，勿把随机相位成功率外推为最坏相位保证。

## Figure caption

CPU cost and bridge continuity in the same six TE and six dual-polarized single-PEC scenes. (a) Direct-to-Schur wall-time ratio for one through six known terminations on each fixed material at the center frequency. Bands span the six paired material timings in each model. In TE the open problem includes 16 electric terminal modes, while 12 modes transmit in the direct solve. Both routes use 12 modes in the single-PEC scene. (b) Wall time for one forward response and its material tangent. Reciprocity uses the same electric fields to form the receive factor. The labels count all material right-hand sides. (c) Differential-admittance error at 60 dB simulated residual coupling and a complex RMS wave noise of \(2\times 10^{-4}\). Each layout is evaluated with every combination of up to two diagnosed opens. Filled symbols mark unique, correct signs. Open symbols select one of several sign assignments with the same calibrated-state predictions. Bars show the median across materials of the worst failure and sign assignment, with per-port conductance budget \(b=0.24\) and neighboring-bridge cap \(\ell=0.08\).

## 复算

在仓库根按顺序执行。两个计算入口使用和原三维研究相同的工作站内存锁。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
Gaussian/.venv_nn/bin/python -B research/paper1_unified_benchmark_20261208/engineering_bridge.py
Gaussian/.venv_nn/bin/python -B research/paper1_unified_benchmark_20261208/engineering_timing.py
Gaussian/.venv_nn/bin/python -B research/paper1_unified_benchmark_20261208/engineering_summary.py
Gaussian/.venv_nn/bin/python -B research/paper1_unified_benchmark_20261208/engineering_figure.py
```

原始时间、六端接复波、逐故障接收数据及 `bridge_fault_trials.csv` 放在任务的 `.artifacts` 目录。工程总表从上述文件生成。
