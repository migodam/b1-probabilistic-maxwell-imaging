# 闭腔迁移的物理链与复算

[封存前固定的物理比较](FREEZE_ZH.md) · [完整观测 ID](inputs.csv) · [结果](REPORT_ZH.md)

## 比较改变了什么

检验的是 B 的三维去噪规则在另一种采集系统中能否改进同一个物理后端。去噪的强度、邻域与对比度尺度沿用主实验。每个几何有自己的 Maxwell 算子、端口和噪声模型。闭腔的阵列、频率安排、码本、网格、材料及边界都与开放域主实验不同。这个迁移试验无法把腔体变化的贡献与其余变量分别估出。闭腔与开放域高分基准各有本组材料，两组不合并做统计。

沿用 [高 Q 装置的连续腔模与立方 Galerkin 离散](../../port_maxwell_highq_parasitic_20261209/GEOMETRY_ZH.md)。在主频波长单位下，矩形 PEC 腔长宽高为 0.80、0.72、0.64，材料立方域边长 0.24。以 exp(−iωt) 和 50 Ω 归一阻抗计算。频率变量 f 以 3 GHz 归一，β=−2πif。系数 x 逐体素在三分量上重复，令 X 为其对角矩阵。每个材料点在主频共享 12 列开路体解。

    E = B₀ + G β X E
    Z = Z₀ − a ΔV B₀ᵀ β X E + ΔZempty
    dZ = −a ΔV β Eᵀ dX E

B₀ 是空场单位端口激励，a 为安装的变压器功率比例，ΔV 为单元体积。ΔZempty 是母合同中细、粗空场阻抗差。这里的模态天线自阻抗独立于材料离散格，预测时可以直接重建空场。由于 G=Gᵀ，用恒等式 (I−βXG)⁻¹=(I−GβX)⁻ᵀ 可得上式。具体地，令 J=βXE，则 dJ=β dX E + βXG dJ。左乘 B₀ᵀ(I−βXG)⁻¹ 后得到 Eᵀ β dX E。转置是普通转置。对零材料单元，J 的相应行严格为零，求解时消去，互易切线仍恢复所有单元的 E。记录的是非零单元开路电场方程 12 列合并的相对 Frobenius 残差，H1 则为 14 列。

对于功率波，设 P=(Z+I)⁻¹、S=I−2P，逆矩阵求导给出 dS=2P dZ P。将被动端口角标记为 p，活动端口角标记为 a。第 k 个码的入射矩阵 L 满足

    Lₐ = I
    Lₚ = (I − Γₖ Sₚₚ)⁻¹ Γₖ Sₚₐ
    Fₖ = Sₐₐ + Sₐₚ Lₚ
    dFₖ = Lᵀ dS L .

对 Lₚ 的隐式方程求导，有 dLₚ=(I−Γₖ Sₚₚ)⁻¹ Γₖ (dSₚₐ+dSₚₚ Lₚ)。由 Sᵀ=S、Γₖ 为对角阵，以及 (I−Γₖ Sₚₚ)⁻¹ Γₖ=Γₖ(I−Sₚₚ Γₖ)⁻¹，得到 Sₐₚ(I−Γₖ Sₚₚ)⁻¹ Γₖ=Lₚᵀ。代入 dFₖ=dSₐₐ+dSₐₚLₚ+SₐₚdLₚ，四项正好合为 Lᵀ dS L。所有码都在端口维度运算，额外体域伴随数为零。

每码只取互易上三角。向量 y 包含 200 个复波，拟合把 (F−y)/σ 的实、虚部分依次拼接，再拼接 x/.75 与三方向面差分 Dx/.55。此处 σ 是每个实分量的热噪声与母轮独立开发材料离散误差的平方和开根。材料是实参数，实值二次型梯度用实向量化雅可比转置，对应复数式的 Re(Jᴴ r)。两臂共用同一盒约束与阻尼，只有 B 在每步接固定局域扩散，见[冻结合同](FREEZE_ZH.md)。不使用拟合误差或留出误差挑选层数。

## 计分和数据隔离

1. [solve.py](solve.py) 的 fit 只读 `closed_modal/contract.json` 和 `legal.npz`。它写入两臂每层材料、拟合波和 12 行时间记录。readout 另起进程，先由封存材料计算两组新裸阵预测，再从母包仅取 h2_code 这一名义设计键。按公开公式算 H2 反射系数并装配每码复波，输出 `predictions.npz`、`seal.json`。
2. [evaluate_closed.py](evaluate_closed.py) 在完整预测清单和数组通过后，才取 `sealed.npz` 的参考材料与留出测量，核对 H1、H2 空场及端接重建。评分复用母轮 [material_metrics 和 holdout_metrics](../../port_maxwell_parasitic_ceiling_break_20261209/evaluate.py)。主表在 6³ 标签上算全域相对 L2、χ≥.35 的 IoU、阈值内部相对 L2、阈值外预测 RMS、预测体积与真体积。这里的背景 RMS 按母口径直接用阈值外预测对比度，包含部分体积效应。细格值将每个预测体素复制到八个 12³ 单元，参照实际参与独立正演的 12³ 标签。
3. H1 是单独的 14 口阵列匹配接收，不是主基准的开路探头。H2 同时更换频率和负载。两者均以额定复 RMS 0.0002 作为 σ 单位。清洁真值和带噪复波各有一列，`*_relative_to_noisy_increment` 以实测减空场为分母。背景下的残余不作额外模型补偿。99% 白噪声参考仅用于一个端点的两组检验，不能表明跨样本统计显著。
4. [plot_closed.py](plot_closed.py) 读取封存材料再绘图。所有体素视图都取固定零基索引 3，按原始格显示，不做插值。体积图只显示超过阈值的体素。结果包含 3 个方向的实际切片和体积计数。

## 复现

在原研究项目根目录运行，使用 Python 3.13、NumPy 2.5、SciPy 1.18、threadpoolctl 和 Matplotlib。若工作树只有主实验代码，先将[强对照包](https://github.com/migodam/b1-probabilistic-maxwell-imaging/releases/tag/port-maxwell-vvna-strong-controls-20261210)的父算子与 closed_modal 输入恢复到原目录，保留同站 [highres 的材料二次模型](../../port_maxwell_highres_3d_benchmark_20261211/material_polish.py)。库中另需 `research/port_maxwell_vector_20261206/pilot_yee.py`。数据目录也可由 P5_CAVITY_INPUT 指定。重算表格和图会覆盖本目录同名产物，保留原版时使用独立工作副本。

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
C=research/pm_ext_p5_physics_learning_20261212/cavity
export P5_CAVITY_OUTPUT=.artifacts/pm_ext_p5_physics_learning_20261212/cavity_replay
python "$C/solve.py" fit
python "$C/solve.py" readout
python "$C/evaluate_closed.py"
python "$C/plot_closed.py"
python "$C/tables.py"
```

已有本轮数值档案时，P5_CAVITY_OUTPUT 指向含 `seal.json` 的目录即可执行最后三条。材料与波的第一、第二维依次为 pmpc09_3d_01 到 06 及 C、B。状态步骤 0 是共同初值，1 到 6 是各步结束后的实际场审计。六步执行完毕后无额外物理精修。共享装配按本批 12 份结果平摊，并另留未平摊实际时间。
