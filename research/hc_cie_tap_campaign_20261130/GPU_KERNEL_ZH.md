# Torch 二维 TM 求解内核

这部分核验同一离散 Green 核、端口掩码、状态权重和材料先验在 Torch 与历史 CPU 参考中的数值。三步材料优化会改变有限次迭代轨迹，端到端加速和重建质量须在同一观测、预算、先验和付费审计下另外比较。

## 状态与端口算子

输入沿用历史像素主序，电流、场为 $n\times n_s$，各源作为 FFT 批次维。由外部提供 Toeplitz 核的循环嵌入，正演执行零填充、乘核谱和裁剪，伴随使用同一嵌入上的共轭核谱。成批执行的二维变换按实际源数计费。

接收端口为 $J\mapsto P\odot(SJ)$，对应伴随为 $D\mapsto S^H(P\odot D)$。逐源掩码随接收行分块，未观察处可以用 NaN 标记，载入时置零。CIE 更新保留逐源权重 $w_{d,s}=1/\max(\|Y_s\|^2,10^{-300})$，单精度使用其可表示下限。候选审计使用历史整体相对目标 $.5\|P\odot(SJ-Y)\|_F^2/\|Y\|_F^2+\mathcal R(\chi)$。

## 实材料步

固定正实 $\beta$，取 $u=\beta\chi/(1+\beta\chi)$，状态残差为 $\beta J-u(E+\beta J)$。闭式种子用原加权实最小二乘，在 $u$ 对应的合法盒中截断。$\beta=0$ 时状态目标恒零，`beta=None` 对应直接 $J-\chi E$。独立值和梯度入口也支持复 $\beta$，用于验证残差公式。

实现将状态目标写成绕闭式种子的仿射二次型。建立这个二次型时读取和归约全部源矩阵，后续候选只需要实材料向量。材料梯度使用 $u'=\beta/(1+\beta\chi)^2$，方向度量包括一次线性化平方项与 $u''$ 的梯度项绝对值。先验复用历史最近邻差分宽度 $19.5$，即 $d_{ij}=(\chi_j-\chi_i)/19.5$。正则梯度和曲率界分别再乘 $1/19.5$ 和 $1/19.5^2$。

更新先比较旧材料与闭式种子，加速外推后用对角曲率预条件计算方向。每步同时评估四个投影步幅 $1,1/2,1/4,1/8$，用完整状态加先验目标验收。若四个尝试均无下降，保留上一合法材料。三步各计一次梯度和四次目标，初始化另计两次目标。标量盒边界和缓存步幅避免重复从主机向 CUDA 传入标量。该路径和历史 L-BFGS-B 优化同一个材料目标，三步和旧有的较长内循环可能停在不同候选。

## 原 Maxwell 审计

前向解 $A(\chi)J=\chi B$，其中 $A=I-XG(k_0)$。每源为独立 Krylov 问题，Torch 沿源维并行进行两次正交化和小 Hessenberg 最小二乘。先用对角预条件，未通过的源可用 Toeplitz 模板按相对位移次数加权折入原周期网格，再用全域平均材料 $\overline\chi$ 的 FFT 循环逆作预条件。周期算子只出现在预条件步骤。审计最终直接重算整个原非周期方程的每源残差，未通过的候选不入池。

循环预条件所用隐含周期核可写为

\[
g_{\rm per}[a\bmod n_y,b\bmod n_x]\mathrel{+}=
(1-|a|/n_y)(1-|b|/n_x)g[a,b].
\]

小网格支持直接 LU 和失败后仅对未达标源重新求解的 LU。原前向右端是 $\chi B$ 时，精确零材料像素强制给出零电流。LU 用原 Green 滞后索引直接组装非零材料支撑上的子矩阵，求解后在外部补零，并通过完整网格状态残差验收。`active_dense_max` 设定直接优先的支撑大小，`dense_max` 控制全网格直接路径，`lu_fallback_max` 控制失败回退。3,600 像素以上保持矩阵自由。Arnoldi 基按源数和网格线性存储，默认预算为 256 MiB，必要时缩减重启长度。真物理梯度额外求解 $A^H\Lambda=S^H(P\odot(SJ-Y))/\|Y\|^2$，像素梯度为 $\operatorname{Re}\sum_s\overline{\Lambda_{is}}(B+GJ)_{is}$ 加材料先验梯度。

## CPU 复核和短程计时

运行 `Gaussian/.venv_nn/bin/python .artifacts/hc_cie_tap_campaign_20261130/verify_gpu_solver.py --historical-core .artifacts/hc_cie_vl_benchmark_20261129 --active-case-id FoamDielExtTM_6GHz_6tx --stage-graph --output .artifacts/hc_cie_tap_campaign_20261130/verification/GPU_KERNEL_CHECK_CPU.json`。本机 FP64 核验使用小型直接矩阵与公开观测，没有读取真材料。Austria 的随机实材料及 Fresnel 的紧支撑材料都是求解探针。

| 核验 | 最大相对误差 |
|---|---:|
| 小型矩阵原状态残差，含物理伴随 | $2.12\times10^{-12}$ |
| 小型矩阵原物理材料梯度与五点差分 | $1.75\times10^{-13}$ |
| Austria Torch 对历史 FFT 正向/伴随 | $2.49\times10^{-16}$ |
| Austria 闭式种子对旧读出 | $9.42\times10^{-16}$ |
| Austria 先验值/梯度对历史稀疏差分 | $1.80\times10^{-16}$ |
| Austria 源电流对历史 LU | $1.79\times10^{-10}$ |
| Austria 原方程最大逐源残差 | $8.76\times10^{-11}$ |

Austria 强探针用了 348 次 Arnoldi 批迭代。单用对角预条件时停在最大逐源残差 $0.01376$，原方程未达标。Fresnel 60² 探针含 376 个非零像素，支撑 LU 和矩阵自由审计的单次 CPU 墙钟分别为 0.0193 和 0.3022 秒，原方程最大逐源残差分别为 $1.07\times10^{-15}$ 和 $9.57\times10^{-11}$。两条路径的预测复场相差 $1.56\times10^{-10}$。完整计数保存在 [CPU 核验回执](verification/GPU_KERNEL_CHECK_CPU.json)。

以下单次短程运行各执行 15 次 Soft-CIE 外更新，使用公开档案和同一选点先验。墙钟含各自的算子预计算、材料优化和物理审计。Torch 使用三步材料更新及原物理 GMRES，旧参考使用 L-BFGS-B 和原审计调度。表中的材料差反映这两种数值路径的实际端点。

| 公开观测 | 旧 CPU 墙钟，秒 | Torch CPU 墙钟，秒 | 所选材料相对差 |
|---|---:|---:|---:|
| R13 `r13_fresh_0000` | 0.0995 | 0.1655 | $9.50\times10^{-6}$ |
| Austria `austria_eps3p5_600MHz` | 0.2517 | 0.4580 | $5.40\times10^{-6}$ |
| Fresnel `FoamDielExtTM_6GHz_6tx` | 0.4225 | 0.5941 | $7.30\times10^{-6}$ |

完整短程记录见 [CPU 短程回执](verification/GPU_KERNEL_OUTER_CPU_SMOKE.json)。

## 可选 CUDA Graph

每个阶段先执行一次实际 eager 更新，建立 PR+ 的旧梯度和旧方向。`StageGraph` 用当前阶段的固定形状和算子地址捕获一次电流 PR+ 与材料步，在阶段内重放。物理审计、系数累积、停机和续接改动均留在图外。图按算子地址限定重用，重放返回阶段静态缓冲区，外部若需保留快照应复制。图热身的算子和实际重放都计费，捕获时只取得每次重放的计数。可选 `--device cuda --stage-graph` 检查 hard/sourcewise 和 soft/global 重放与 eager 的状态及计数，CPU 端核验 eager 回落入口。
