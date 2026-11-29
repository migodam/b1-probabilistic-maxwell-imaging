# 第二轨输入合同

本轨检验临时引入内部衰减后，求解在实际预算内能否找到更好的原始 Maxwell 材料解。所有观测采用二维标量 TM 复场，材料是实标量对比度。D2 以出射 $H^{(1)}$ 约定构造 $G(k_0+i\alpha)$ 的整个圆盘脉冲内算子，包含积分自项。源场 $B$、外部接收 $S$、观测 $Y$、掩膜和盒约束使用归档值。评分所需的物理内算子取 $G(k_0)$。`alpha` 用各数据族的坐标逆长度，`alpha / case.k0` 无量纲。

[输入登记](inputs_manifest.json)记录 16 个完整观测 ID、原文件 SHA-256、数组与掩膜指纹、物理参数和逐例算子复核。原观测未重生成。相同实物的不同频率和源留出，以及相同材料的多观测条件，作为配对条件。

| 数据族 | 复用范围 | 材料或实物口径 |
| --- | --- | --- |
| 论文 Austria 几何，项目 SRAP 历史复建 | `la180_austria_rot0_eps3p5` 使用 HC-CIE ZIP 原始 150²→32² 半环 10×20、10% 定范数噪声数组。与 TOP 的 `austria_eps3p5_400MHz_limited180` 的 $B,S,Y,k_0$、中心、半径和 `delta` 逐元素一致 | 介电常数 3.5 的已曝光配对控制 |
| Austria 无噪声配对 | `la180_austria_rot0_eps3p5_samegrid_clean` 继承前行 32² 逆网格、相同源及接收算子，在该网格对中心判定的同一材料做一次原物理 LU 正演。状态相对残差 $1.35\times10^{-15}$，独立 FFT 构矩阵重算复场相对差 $1.88\times10^{-15}$ | 同一材料 |
| TOP Austria 全环 | `austria_eps4_400MHz`、`austria_eps3p5_600MHz`、`austria_eps7_400MHz`；150²→32²、20×40、10% 原样噪声。历史材料评分使用每格 8×8 面积取样 | eps3.5 是上方同材料的频率与阵列条件，eps4、eps7 为同一几何模板的两个对比度材料条件 |
| 项目 R13 fresh48 | 0007、0016、0029、0037、0044。五例均为原样 24²→24²，原 1% 或 2% 复 RMS 噪声，使用存档圆盘半径与稠密 $G$ 的非周期滞后值 | 五个独立、已评分公开材料 |
| Institut Fresnel 实测，TOP 冻结分割 | Twin 8 GHz 的 13 发射和 6 发射条件，Int、Ext 各 6/8 GHz 的 6 发射条件；60²，几何、复数空场校准、观测和留出复场复用。与原始 `.exp` 的散射复场及有效通道逐元素一致 | Twin、Int、Ext 三个已曝光实物设置 |

TOP 与 legacy 原盒为 $[0,20]$，适配器提供历史零初值。R13 原盒为 $[0.02,20]$，公共初值为 0.1。原目标的接收误差项为 $\lVert M(SJ-Y)\rVert^2/(2\lVert Y\rVert^2)$，TV 和平滑项沿用 R8/R13 原实现，系数均 $10^{-4}$，TV 平滑尺度 0.01，网格边差分尺度为 $1/19.5$。校准后的实测训练数据按源在 360 行接收坐标上展开，缺测位置置零，原物理预测和残差按 `case.mask` 选取有效项。

[输入代码](inputs_model.py) 的 `load(id)` 读取在线合法数组。只有离线评分时调用 `load_truth(id)` 或 `load_heldout(id)`。清洁对照已经存为 [NPZ](inputs/la180_austria_rot0_eps3p5_samegrid_clean.npz)，其中只有观测和生成回执。需要从归档重建时，从项目根运行：

```sh
Gaussian/.venv_nn/bin/python .artifacts/hc_cie_parallel_20261129/track2_complex_homotopy/inputs_model.py prepare-clean
```

`case.green(alpha, counts)` 的 `.apply(X)`、`.adjoint(X)` 支持单个向量及源批次。账本分别记录核的设置 FFT、每次 FFT/IFFT 库调用和按右端列数计的二维变换。三个测试复数右端的原物理动作与原 FFT 实现或 R13 存档稠密 $G$ 的相对差最大 $1.12\times10^{-15}$。取 $\alpha/k_0=0.22$ 时，与独立复波数直接块矩阵的相对差最大 $8.46\times10^{-15}$，两个波数条件的最大伴随内积相对差 $1.11\times10^{-14}$。
