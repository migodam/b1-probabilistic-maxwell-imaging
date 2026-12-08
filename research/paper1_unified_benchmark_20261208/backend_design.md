# 同一测量下的反演比较

四种反演都从均匀背景开始。每件材料的端口、频率、参数上下界与空间正则项在各方法间相同。计时覆盖算法自己的基底生成、全波求解、试探步和候选选择。仪器校准和可共享的背景算子准备单独计时。只有在共同墙钟截止前完成全波检验的候选可提交。留出波与真材料在写完预测后才参与独立评分。

|方法|内部状态如何更新|
|---|---|
|DBIM–GN/LM|全波状态在每个材料候选上重解。利用发射场的互易乘积计算切线，再解材料子问题|
|Port–TSOM|由测量确定高可信接收子空间的电流。其余电流在投影到该子空间正交补的 Green 右奇异空间内更新|
|Port–FFT-TSOM|保留同一确定性电流，使用快速傅里叶逆变换生成的嵌套电流空间。投影后的算子作用预解并计时|
|Shifted State|沿用相同的 Fourier 电流空间，通过实数移位重权状态缺陷，三个阶段使用 0.8、0.4、0.2|

二维 TE 和三维当前实现把确定性电流和三阶段更新放进同一个矢量状态与材料参数空间。Green 右奇异空间由固定起始随机矩阵的矩阵自由分解估计。两个电流基族的最大投影前维数同为 128。三维材料仍可各向异性。Shifted State 实现的是指定实数移位下的有限基变体，原 CIE/NIE 的针对性算子和非线性迭代另有各自的适用假设。

已知网络参照的后端比较读取与固定五态 GLS 完全相同的目标复波和方差，并替换射频映射为已知网络配所测空背景。校准总表里的已知网络方案享有自己独立的等总采集时间安排，目标单次驻留条件与五态方案不同。两者的统计各自有明确口径。

允许射频图更新的两支对照使用同一五态背景和目标波，也从同一个固定 GLS 图出发。每一步在原波 Gauss–Newton 二次模型里消去射频变量。Fisher 分支将更新约束在空背景辨识方向的 95% 置信椭球内，秩阈值相对最大特征值为 \(10^{-10}\)，秩亏方向冻结。图中曲率损失对应当前阻尼的 Schur 补。无源性由预测波矩阵的最大奇异值单列，Fisher 椭球本身没有给出无源保证。

## 标量 TM 同频端口和跨频验证

四件经典目标与五件强散射母几何复用原始 350/425 MHz 观测。预先划分的合法包保留 350 MHz 全部五个背景标准和目标矩阵的 12×12 训练块。其余四个阵元既不作拟合源也不作拟合接收。硬件层仍为原 16 端口全扫，阵元间耦合也保持原有值。425 MHz 每件目标由独立数据评分。训练用原 350 MHz 边界和噪声量级，材料正则项与原 32² 反演一致。

把复数射频映射 \(W=A+T(D+\Delta U)^{-1}T^T\) 吸收到全波状态里后，可以在线性电流坐标中只保留已测 VNA 端口。若 \(\Delta U v=S_{\mathrm{rx}}J\)，则 \(v=D^{-1}(T^Ta-S_{\mathrm{rx}}J)\)。使用这个关系消去 \(v\) 即得训练原波的新激励、Green 反馈及接收项。结果以原 16 端口 LFT 的训练块复核。采用这项变换后，TSOM 的确定性电流也无需利用留出目标波。

`backend_tm.py` 的 `prepare` 或 `fit` 生成只含所需训练字段的本地数据。`score` 阶段读取独立真值，按规定输出同频留出和跨频预测、目标内部误差、背景误差和 IoU。使用 `--mechanisms` 可加上相同材料离散下的 Born 谱半径和三个移位半径。

## 电流可表示性与强散射

`backend_mechanisms.py` 在封存材料上计算完整电流，再正交投影到实际使用的确定性空间与截断空间。这给定了一个对求解器有利的基底表达误差下界，同时可比较剩余电流在端口上产生的可见差异。另行保存实际固定确定性系数下的优化轨迹。谱半径和移位半径是固定材料及离散上的数值量，连同 Ritz 残差报告。TM 旧文的约 16% 只对应其 400 基函数的强散射实验。

## 固定阵列连续扫描的补充比较

主比较将求解器专用基底准备计入同一拟合时限。`backend_warm.py` 衡量固定同一套阵列重复扫多个目标时能节省多少时间。二维 TE 六件的空场阻抗和端口终端逐元素相同，六件三维也共享各自完全相同的空场和四项装置参数。程序分别核对各组的空场阻抗、端口编号、保留端终端和装置参数。准备阶段只打开这些几何输入，随后才加载同一批 R2 目标波。每组的 Green/SVD 基底、Fourier 基底和接收分解分别记录实测秒数。FFT-TSOM 与移位法共用 Fourier 基底的预解。

固定几何再拟合使用相同零初值、三阶段基底维数、正则项、方差及 20 秒在线时限，确定性电流仍由每件目标的测量现场求得。输出包含各次在线 Green 操作、完整状态求解和互易切线次数，以及基底准备阶段的 Green 正向与伴随操作。重复读取可共摊的背景算子和基底时间与逐目标在线时间分开列。首次扫描的计算成本可将实际三项准备时间加回。

```bash
Gaussian/.venv_nn/bin/python -B research/paper1_unified_benchmark_20261208/backend_warm.py
Gaussian/.venv_nn/bin/python -B research/paper1_unified_benchmark_20261208/score_vector_cases.py \
  --predictions .artifacts/paper1_unified_benchmark_20261208/predictions_warm \
  --out .artifacts/paper1_unified_benchmark_20261208/scores_warm
```

## Figure 3

`backend_figure.py` 读取九件 TM 和十二件矢量材料的逐例表与频率诊断。两类波误差都以封存的目标增量范数归一。图中时间包括所有已花的反演尝试。按域、方法和校准计算的配对差与出图记录一同输出。

**Proposed caption.** Comparison of four inverse-scattering solvers with the same target waves, starting material, and fit-wall limit within each physical scene. (a) The unshifted spectral radius is evaluated at the true material. For the multifrequency scenes, both radii are reported at the training frequency with the largest unshifted radius. The horizontal dashed line marks unity for the shifted operator. (b) Final material error for the five-state GLS map and the known-instrument reference. Small horizontal offsets separate overlapping solver markers. (c) and (d) Errors on independent ports and at the withheld frequency, respectively, divided by the norm of the corresponding clean target increment. Wall time includes all attempted optimization steps. Crosses identify wave predictions with unresolved reevaluation-grid differences. The TE and 3D comparisons use the shared strong-coupling condition. The TM measurements use the corresponding fixed 350/425 MHz data.
