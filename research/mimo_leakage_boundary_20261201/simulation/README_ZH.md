# 加载正演和三链恢复复现

第一关将本轮六件二维介质的几何、材料和局域阻抗留给采集器及事后评分器。拟合阶段的文件只包括匿名复波、空夹具、标称负载和激励尺度。两种局域阻抗设置和同一噪声方向的幅度扫描属于同一介质对象的重复条件。实验采用合成仪器和合成噪声。驻留时间未计开关稳定、扫频重锁及网络标定。

## 参考面和正演

导入历史 `research/mimo_material_compensation/environment/probe.py` 内调用的等面积盘元 Green、二维线馈源互作用及 50 Ω 功率波规范。沿用已核验的脉冲读出与馈电尺度，保留空馈口互耦。新装置把 8 个地址移到半径 1.08 m 等角圆周。版本 v2 的 400 MHz 原生观测 ID 为 `g1_32_f400_perimeter8_legacy_disk_anchor_v2`。旧 24 口加一探头的开路回归差为 1.83×10⁻¹⁵ √W。新几何另外联合解体电流和馈口电流，并对辐射、馈口阻耗、材料吸收、负载耗散闭合能量。

在各加载动作令 V = (Z₀ + diag(zseries)) I − i C J、J = X(BI + GJ)。每个动作单独用公用材料分解消去 J，解实际加载后的馈口方程 [(I−Γ)Z + R(I+Γ)] I = 2√R u。由同次馈口电流及全波材料电流求 V，回算 a = (V + RI)/(2√R)、b = (V − RI)/(2√R)，其中 a = u + Γ b。程序中的 S 矩阵只用于拟合、预测、宽带评分和独立验收。开路 Γ=1 由电流方程处理。观测的电压、电流使用有效值。

匹配测量通过 Z = R[2(I−S)⁻¹−I] 还原电流驱动阻抗。局域附加串联阻抗只进入 Z 对角。令 L=(I−S)⁻¹，增量的一阶关系为 δZ = 2R L δS L。在 3 链拟合中第 j 个加载动作的有效输入 Aⱼ=(I−ΓⱼS)⁻¹P，加载响应的导数为 AⱼᵀδS Aⱼ。互易复矩阵用 36 个上三角复坐标拟合。普通对角状态只恢复若干规范等价解，隐藏端口两两耦合约束相对符号。要识别全部隐藏端口同反号，还需已标定的跨界负载。第 0 口在跨界状态留作监测，由另两口照明。已标定 Γ 的幅相与两组由独立接收噪声和链路幅相漂移定义的不确定度分开处理。

## 运行

在研究仓库根目录使用已有 NumPy、SciPy 和 threadpoolctl 环境。

```bash
Gaussian/.venv_nn/bin/python research/mimo_leakage_boundary_20261201/simulation/gate1.py acquire
Gaussian/.venv_nn/bin/python research/mimo_leakage_boundary_20261201/simulation/gate1.py fit
Gaussian/.venv_nn/bin/python research/mimo_leakage_boundary_20261201/simulation/gate1.py score
Gaussian/.venv_nn/bin/python research/mimo_leakage_boundary_20261201/simulation/gate1_audit.py
Gaussian/.venv_nn/bin/python research/mimo_leakage_boundary_20261201/simulation/gate1_calibration.py
Gaussian/.venv_nn/bin/python research/mimo_leakage_boundary_20261201/simulation/gate2_transfer.py
Gaussian/.venv_nn/bin/python research/mimo_leakage_boundary_20261201/simulation/noise_propagation.py
Gaussian/.venv_nn/bin/python research/mimo_leakage_boundary_20261201/simulation/plot_receiver.py
```

`results/gate1/gate_decision.json` 给出冻结判据和守恒回执，`scores.json` 有各状态组的复波、幅度和相位结果，`calibration_scores.json` 单列幅相及两种噪声联合扰动。直接八发与 3 链共用 10⁻⁴ J 发射预算，分别用 8 和 142 个脉冲，驻留 8 ms 和 142 ms。公共留出用 22 个脉冲及单列 10⁻⁴ J 验证预算。审计用 3 个脉冲及独立预算。

`results/gate2_virtual/scores.json` 是 2 件预定装配×3 种变化×2 频的转移试验。它用本轮第二关同一几何生成器、8×1 mW×10 ms 的匹配采集总能量、以及相应接收、幅相和加载抖动参数。直接组每频 8 发，三链组每频 142 发。留出试验沿用第二关的前三链加载。这里给出的去耦误差与物理污染率属于封存目标解封后的转移评分。

两个评分目录的 `thermal_covariance.json` 从已拟合 S、接收独立分量噪声及公开 Γ 出发，给出离对角阻抗的热噪声一阶 RMS（Ω）。装置幅相和加载误差由另表处理。
